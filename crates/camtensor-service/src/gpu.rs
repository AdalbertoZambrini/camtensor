//! GPU slots of `memory: cuda` subscriptions: CUDA VMM allocations shared
//! with the client process.
//!
//! * Allocation: one [`SharedBuffer`] per slot and device (`cuMemCreate`
//!   with the native shareable handle type, rounded up to the granularity).
//! * Handle transfer: `DuplicateHandle` into the client process on Windows
//!   (the process is opened first, which pins its id, then the TCP table
//!   must show that it owns the loopback connection), `SCM_RIGHTS` on the Unix-socket endpoint, and
//!   `pidfd_getfd` by the client over loopback TCP on Linux.
//! * Synchronisation: a batch is copied device-to-device into its slot on a
//!   per-device stream, and the stream is synchronised before the batch is
//!   announced; the slot is not written again before the client releases it.
//! * Same GPU only: every device of the output must be visible to the
//!   client (UUIDs sent in `subscribe`).

use std::sync::Mutex;

use camtensor::{Device, Engine, Error, Tensor};
use camtensor_client::protocol::{CudaSlotDevice, CudaSlots, ServerMsg, Transfer};
use camtensor_cuda::ipc::{OsHandle, SharedBuffer};
use camtensor_cuda::{CudaDevice, CudaStream};

use crate::dataplane::Writer;

/// The other end of a data-plane connection.
#[derive(Debug, Clone)]
pub(crate) enum Peer {
    Tcp {
        peer: std::net::SocketAddr,
        local: std::net::SocketAddr,
    },
    #[cfg(unix)]
    Unix,
}

struct DeviceSlots {
    device: Device,
    stream: CudaStream,
    slots: Vec<SharedBuffer>,
}

/// The CUDA slots of one subscription.
pub(crate) struct GpuSlots {
    devices: Vec<DeviceSlots>,
    desc: CudaSlots,
    /// Exported handles still needed: sent with `subscribed` (SCM_RIGHTS)
    /// or fetched by the client (pidfd_getfd) before `ready`.
    pending: Mutex<Vec<OsHandle>>,
}

/// The client process, opened before checking that it owns the connection
/// (an open handle pins the process id, so it cannot be reused between the
/// check and `DuplicateHandle`).
#[cfg(windows)]
type Target = camtensor_client::os::TargetProcess;
#[cfg(not(windows))]
#[derive(Debug)]
struct Target;

fn transfer_for(peer: &Peer, pid: Option<u32>) -> Result<(Transfer, Option<Target>), String> {
    match peer {
        #[cfg(unix)]
        Peer::Unix => Ok((Transfer::ScmRights, None)),
        Peer::Tcp { peer, local } => {
            if !peer.ip().to_canonical().is_loopback() {
                return Err(format!(
                    "GPU memory needs a client on this machine (connection from {})",
                    peer.ip()
                ));
            }
            if cfg!(windows) {
                let pid = pid.ok_or("the client did not send its process id")?;
                let target = open_target(pid)?;
                check_owner(*peer, *local, pid)?;
                Ok((Transfer::DuplicateHandle, Some(target)))
            } else if cfg!(target_os = "linux") {
                Ok((Transfer::PidfdGetfd, None))
            } else {
                Err("GPU memory sharing is not supported on this operating system".into())
            }
        }
    }
}

#[cfg(windows)]
fn open_target(pid: u32) -> Result<Target, String> {
    camtensor_client::os::TargetProcess::open(pid)
        .map_err(|e| format!("cannot open client process {pid} to share handles: {e}"))
}

#[cfg(not(windows))]
fn open_target(_: u32) -> Result<Target, String> {
    Ok(Target)
}

#[cfg(windows)]
fn check_owner(
    peer: std::net::SocketAddr,
    local: std::net::SocketAddr,
    pid: u32,
) -> Result<(), String> {
    match camtensor_client::os::tcp_owner_pid(peer, local) {
        Ok(Some(owner)) if owner == pid => Ok(()),
        Ok(Some(owner)) => {
            Err(format!("process {pid} does not own the connection (process {owner} does)"))
        }
        Ok(None) => Err("the connection is missing from the TCP table".into()),
        Err(e) => Err(format!("cannot read the TCP table: {e}")),
    }
}

#[cfg(not(windows))]
fn check_owner(_: std::net::SocketAddr, _: std::net::SocketAddr, _: u32) -> Result<(), String> {
    Ok(())
}

impl GpuSlots {
    /// Allocates and exports the slots, or explains why GPU memory cannot be
    /// used (the caller falls back to host memory).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        engine: &Engine,
        output: &str,
        device: Option<Device>,
        slots: usize,
        slot_bytes: usize,
        client_devices: &[String],
        pid: Option<u32>,
        peer: &Peer,
    ) -> Result<Self, String> {
        let devices = match device {
            Some(d) => vec![d],
            None => engine.output_devices(output).map_err(|e| e.to_string())?,
        };
        if let Some(d) = devices.iter().find(|d| !d.is_cuda()) {
            return Err(format!("output '{output}' produces tensors in host memory ({d})"));
        }
        if !camtensor_cuda::is_available() {
            return Err("the service has no CUDA driver".into());
        }
        if client_devices.is_empty() {
            return Err("the client has no CUDA device that can import memory".into());
        }
        let (transfer, target) = transfer_for(peer, pid)?;

        let mut out = Vec::new();
        let mut desc_devices = Vec::new();
        let mut exported: Vec<OsHandle> = Vec::new();
        let mut alloc_bytes = 0;
        for d in devices {
            let Device::Cuda(n) = d else { unreachable!("checked above") };
            let dev = CudaDevice::get(n).map_err(|e| e.to_string())?;
            camtensor_cuda::ipc::check_support(&dev).map_err(|e| format!("{d}: {e}"))?;
            let uuid = dev.uuid_string().map_err(|e| e.to_string())?;
            if !client_devices.contains(&uuid) {
                return Err(format!(
                    "the client cannot use the service GPU {d} ({uuid}): different GPU, \
                     CUDA_VISIBLE_DEVICES or no shareable-handle support"
                ));
            }
            let stream = CudaStream::new(&dev).map_err(|e| e.to_string())?;
            let mut bufs = Vec::with_capacity(slots);
            for _ in 0..slots {
                let b = SharedBuffer::new(&dev, slot_bytes)
                    .map_err(|e| format!("allocating GPU slots on {d}: {e}"))?;
                alloc_bytes = b.alloc_size();
                exported.push(b.export().map_err(|e| format!("exporting GPU slots: {e}"))?);
                bufs.push(b);
            }
            desc_devices.push(CudaSlotDevice { uuid, handles: Vec::new() });
            out.push(DeviceSlots { device: d, stream, slots: bufs });
        }

        // Hand the handles over (or describe where the client finds them).
        let mut pending = Vec::new();
        match transfer {
            Transfer::DuplicateHandle => {
                let target = target.ok_or("the client process was not opened")?;
                duplicate(&mut desc_devices, exported, slots, &target)?
            }
            Transfer::ScmRights => pending = exported,
            Transfer::PidfdGetfd => {
                for (i, d) in desc_devices.iter_mut().enumerate() {
                    d.handles =
                        exported[i * slots..(i + 1) * slots].iter().map(raw_value).collect();
                }
                pending = exported;
            }
        }
        Ok(Self {
            devices: out,
            desc: CudaSlots {
                transfer,
                service_pid: std::process::id(),
                alloc_bytes,
                devices: desc_devices,
            },
            pending: Mutex::new(pending),
        })
    }

    /// The `cuda` part of the `subscribed` message.
    pub(crate) fn description(&self) -> &CudaSlots {
        &self.desc
    }

    /// Sends `subscribed`, with the descriptors attached for `scm_rights`.
    pub(crate) async fn send_subscribed(
        &self,
        wr: &mut Writer,
        msg: &ServerMsg,
    ) -> std::io::Result<()> {
        #[cfg(unix)]
        if self.desc.transfer == Transfer::ScmRights {
            use std::os::fd::AsRawFd;
            let fds: Vec<_> = {
                let p = self.pending.lock().unwrap_or_else(|e| e.into_inner());
                p.iter().map(|f| f.as_raw_fd()).collect()
            };
            if fds.len() > camtensor_client::os::MAX_FDS {
                return Err(std::io::Error::other("too many slots for one SCM_RIGHTS message"));
            }
            wr.write_msg_with_fds(msg, &fds).await?;
            self.pending.lock().unwrap_or_else(|e| e.into_inner()).clear();
            return Ok(());
        }
        wr.write_msg(msg).await
    }

    /// The client confirmed: close the handles it no longer needs.
    pub(crate) fn ready(&self) {
        self.pending.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }

    /// Copies a (complete) batch tensor into `slot` of its device and waits
    /// for the copy; returns the device index for the batch message.
    pub(crate) fn write(&self, slot: usize, t: &Tensor) -> camtensor::Result<usize> {
        let (i, d) =
            self.devices.iter().enumerate().find(|(_, d)| d.device == t.device()).ok_or_else(
                || Error::cuda(format!("no GPU slots for a batch on {}", t.device())),
            )?;
        let dst = d.slots.get(slot).ok_or_else(|| Error::cuda("slot out of range"))?;
        let bytes = t.byte_len();
        if bytes > dst.byte_len() {
            return Err(Error::cuda("batch larger than a GPU slot"));
        }
        // SAFETY: `t` is a live device tensor of `bytes` bytes on this
        // device (kept alive by the caller until we return), `dst` holds at
        // least `bytes` bytes, and we synchronise before returning.
        unsafe { d.stream.memcpy_dtod_async(dst.device_ptr(), t.data_ptr(), bytes)? };
        d.stream.synchronize()?;
        Ok(i)
    }
}

#[cfg(unix)]
fn raw_value(h: &OsHandle) -> u64 {
    std::os::fd::AsRawFd::as_raw_fd(h) as u64
}

#[cfg(windows)]
fn raw_value(h: &OsHandle) -> u64 {
    std::os::windows::io::AsRawHandle::as_raw_handle(h) as usize as u64
}

#[cfg(windows)]
fn duplicate(
    devices: &mut [CudaSlotDevice],
    exported: Vec<OsHandle>,
    slots: usize,
    target: &Target,
) -> Result<(), String> {
    use std::os::windows::io::AsHandle;
    let pid = target.pid();
    let mut done: Vec<u64> = Vec::new();
    for (i, h) in exported.iter().enumerate() {
        match target.duplicate(h.as_handle()) {
            Ok(v) => {
                done.push(v);
                devices[i / slots].handles.push(v);
            }
            Err(e) => {
                for v in done {
                    target.close_remote(v);
                }
                return Err(format!("DuplicateHandle into process {pid}: {e}"));
            }
        }
    }
    // Our own copies are closed when `exported` drops: the client's
    // duplicates keep the allocations shareable.
    Ok(())
}

#[cfg(not(windows))]
fn duplicate(
    _: &mut [CudaSlotDevice],
    _: Vec<OsHandle>,
    _: usize,
    _: &Target,
) -> Result<(), String> {
    Err("DuplicateHandle is Windows-only".into())
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;

    #[test]
    fn duplicate_handle_needs_the_connection_owner() {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let _c = std::net::TcpStream::connect(l.local_addr().unwrap()).unwrap();
        let (_s, peer_addr) = l.accept().unwrap();
        let peer = Peer::Tcp { peer: peer_addr, local: l.local_addr().unwrap() };
        // This process owns the client end: the target is opened and kept.
        let (t, target) = transfer_for(&peer, Some(std::process::id())).unwrap();
        assert_eq!(t, Transfer::DuplicateHandle);
        assert_eq!(target.unwrap().pid(), std::process::id());
        // Another live process (opened fine) does not own it.
        let mut child = std::process::Command::new("cmd")
            .args(["/C", "pause"])
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::null())
            .spawn()
            .unwrap();
        let err = transfer_for(&peer, Some(child.id())).unwrap_err();
        let _ = child.kill();
        let _ = child.wait();
        assert!(err.contains("does not own the connection"), "{err}");
        assert!(transfer_for(&peer, None).is_err());
    }
}
