//! Client for the camtensor service data plane.
//!
//! The service delivers batches through a ring of slots and a small
//! newline-delimited JSON control channel over TCP (or a Unix socket on
//! Linux, `unix:/path`). Slots live in one of two places:
//!
//! * **host shared memory** (default, [`Memory::Host`]): one file per
//!   subscription, mapped by both processes. Receiving a batch costs one
//!   device-to-host copy on the service side and none on the client side;
//! * **GPU memory** ([`Memory::Cuda`], same machine and same GPU): slots are
//!   CUDA VMM allocations of the service, imported once by the client
//!   ([`camtensor_cuda::ipc`]). A batch never leaves the GPU: the service
//!   copies it device-to-device into the slot and the client gets a device
//!   pointer ([`RemoteBatch::cuda`]). When the service, the GPU, the driver
//!   or the transport cannot do it, the client falls back to host memory
//!   and says why ([`Client::fallback`]).
//!
//! ```no_run
//! use camtensor_client::{Client, ClientOptions};
//! use camtensor_core::Detection;
//!
//! // Token from CAMTENSOR_TOKEN, if the service requires one.
//! let opts = ClientOptions::from_env();
//! let mut client = Client::connect_with("127.0.0.1:7071", "detector", &opts)?;
//! loop {
//!     let mut batch = client.recv()?;
//!     println!("{} images {:?} {}", batch.items.len(), batch.shape, batch.dtype);
//!     let _bytes: &[u8] = batch.data(); // released when `batch` is dropped
//!     // Send the model's results back (boxes in tensor pixels): the service
//!     // converts them and fans them out to WebSocket / MQTT subscribers.
//!     batch.publish(0, &[Detection::new([10.0, 20.0, 110.0, 220.0], 0.9, "person")])?;
//! }
//! # Ok::<(), camtensor_core::Error>(())
//! ```
//!
//! GPU memory (same machine and GPU as the service):
//!
//! ```no_run
//! use camtensor_client::{Client, ClientOptions, Memory};
//!
//! let opts = ClientOptions { memory: Memory::Cuda, ..ClientOptions::from_env() };
//! let mut client = Client::connect_with("127.0.0.1:7071", "detector", &opts)?;
//! if let Some(why) = client.fallback() {
//!     eprintln!("host memory: {why}");
//! }
//! let batch = client.recv()?;
//! if let Some(gpu) = batch.cuda() {
//!     // `gpu.ptr`: contiguous tensor on CUDA device `gpu.device` of this
//!     // process, complete; valid until `batch` is dropped (finish GPU work
//!     // reading it first).
//!     println!("{:#x} on cuda:{} ({} bytes)", gpu.ptr, gpu.device, gpu.bytes);
//! }
//! # Ok::<(), camtensor_core::Error>(())
//! ```

#![warn(missing_docs)]

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::sync::Arc;
use std::time::Duration;

use memmap2::Mmap;
use serde::{Deserialize, Serialize};

use camtensor_core::{Error, FrameMeta, Result, TensorSpec};

pub mod os;

pub mod protocol {
    //! Wire protocol (newline-delimited JSON) shared with the service.
    use super::*;

    /// Messages sent by the client.
    #[derive(Clone, Serialize, Deserialize)]
    #[serde(tag = "op", rename_all = "snake_case")]
    pub enum ClientMsg {
        /// Subscribe to an output.
        Subscribe {
            /// Output name.
            output: String,
            /// Number of shared-memory slots (batches in flight).
            #[serde(default = "default_slots")]
            slots: usize,
            /// Only batches produced on this device (multi-GPU), e.g. `cuda:1`.
            #[serde(default, skip_serializing_if = "Option::is_none")]
            device: Option<String>,
            /// Bearer token (services started with a token).
            #[serde(default, skip_serializing_if = "Option::is_none")]
            token: Option<String>,
            /// Where the slots should live (protocol 2; older services
            /// ignore it and answer with host memory).
            #[serde(default, skip_serializing_if = "Memory::is_host")]
            memory: Memory,
            /// Process id of the client (`memory: cuda` on Windows: the
            /// service duplicates its handles into this process).
            #[serde(default, skip_serializing_if = "Option::is_none")]
            pid: Option<u32>,
            /// UUIDs (`GPU-...`) of the CUDA devices the client can import
            /// memory on (`memory: cuda`).
            #[serde(default, skip_serializing_if = "Vec::is_empty")]
            cuda_devices: Vec<String>,
        },
        /// Completes a subscription that asked for `memory: cuda` (whatever
        /// the answer): the client has imported the slots or mapped the
        /// host memory. The service sends no batch before it.
        Ready {},
        /// Opens a publish-only session (no batches), answered with
        /// [`ServerMsg::Connected`].
        Connect {
            /// Bearer token (services started with a token).
            #[serde(default, skip_serializing_if = "Option::is_none")]
            token: Option<String>,
        },
        /// The client is done with a slot.
        Release {
            /// Slot index.
            slot: usize,
        },
        /// Results of a model for one image: converted to normalised source
        /// coordinates and published on the service's metadata channel.
        Publish {
            /// Metadata of the image (from [`RemoteItem::meta`]).
            meta: FrameMeta,
            /// Detections (boxes `[x1, y1, x2, y2]`).
            #[serde(default)]
            objects: Vec<Detection>,
            /// Coordinates of the boxes (default: tensor pixels).
            #[serde(default)]
            coords: Coords,
            /// Free-form data for the message's `extra` field.
            #[serde(default, skip_serializing_if = "serde_json::Value::is_null")]
            extra: serde_json::Value,
        },
    }

    impl std::fmt::Debug for ClientMsg {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            // Never print tokens.
            match self {
                ClientMsg::Subscribe { output, slots, device, memory, .. } => f
                    .debug_struct("Subscribe")
                    .field("output", output)
                    .field("slots", slots)
                    .field("device", device)
                    .field("memory", memory)
                    .finish_non_exhaustive(),
                ClientMsg::Ready {} => f.write_str("Ready"),
                ClientMsg::Connect { .. } => f.debug_struct("Connect").finish_non_exhaustive(),
                ClientMsg::Release { slot } => {
                    f.debug_struct("Release").field("slot", slot).finish()
                }
                ClientMsg::Publish { meta, objects, .. } => f
                    .debug_struct("Publish")
                    .field("stream", &meta.stream_id)
                    .field("seq", &meta.seq)
                    .field("objects", &objects.len())
                    .finish_non_exhaustive(),
            }
        }
    }

    fn default_slots() -> usize {
        4
    }

    fn protocol_v1() -> u32 {
        1
    }

    fn is_zero(v: &usize) -> bool {
        *v == 0
    }

    /// Version of the data-plane protocol spoken by this crate. 1: host
    /// shared memory only; 2: adds `memory: cuda`, `ready` and Unix sockets.
    pub const PROTOCOL_VERSION: u32 = 2;

    /// Where the slots of a subscription live.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Memory {
        /// Host shared memory (a file mapped by both processes).
        #[default]
        Host,
        /// CUDA device memory shared through VMM handles (same GPU).
        Cuda,
    }

    impl Memory {
        /// `true` for [`Memory::Host`].
        pub fn is_host(&self) -> bool {
            *self == Memory::Host
        }
    }

    /// How the service hands its CUDA memory handles to the client.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Transfer {
        /// Windows: NT handles duplicated into the client process; the
        /// values in [`CudaSlotDevice::handles`] are valid in the client.
        DuplicateHandle,
        /// Linux, Unix-socket data plane: file descriptors attached
        /// (`SCM_RIGHTS`) to the `subscribed` message, in order.
        ScmRights,
        /// Linux, TCP data plane: the client fetches descriptors
        /// [`CudaSlotDevice::handles`] of process [`CudaSlots::service_pid`]
        /// with `pidfd_getfd`.
        PidfdGetfd,
    }

    /// CUDA slots of a `memory: cuda` subscription.
    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct CudaSlots {
        /// Handle transfer method.
        pub transfer: Transfer,
        /// Process id of the service.
        pub service_pid: u32,
        /// Size of every allocation (a multiple of the VMM granularity).
        pub alloc_bytes: usize,
        /// One entry per device the output produces on; batch messages
        /// name the entry with [`ServerMsg::Batch`]`::device`.
        pub devices: Vec<CudaSlotDevice>,
    }

    /// Slots of one device.
    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct CudaSlotDevice {
        /// Device UUID (`GPU-...`).
        pub uuid: String,
        /// One handle per slot (see [`Transfer`]; empty for `scm_rights`).
        #[serde(default)]
        pub handles: Vec<u64>,
    }

    /// Messages sent by the service.
    #[derive(Debug, Clone, Serialize, Deserialize)]
    #[serde(tag = "op", rename_all = "snake_case")]
    pub enum ServerMsg {
        /// Subscription accepted.
        Subscribed {
            /// Output name.
            output: String,
            /// Path of the shared-memory file to map.
            shm_path: String,
            /// Number of slots.
            slots: usize,
            /// Bytes per slot (`max_batch * image_bytes`).
            slot_bytes: usize,
            /// Image format.
            tensor: TensorSpec,
            /// Maximum batch size.
            max_batch: usize,
            /// Protocol version of the service (1 when absent).
            #[serde(default = "protocol_v1")]
            protocol: u32,
            /// Where the slots live (`host` when absent).
            #[serde(default)]
            memory: Memory,
            /// CUDA slots (`memory: cuda`).
            #[serde(default, skip_serializing_if = "Option::is_none")]
            cuda: Option<CudaSlots>,
            /// Why `memory: cuda` was asked for but host memory is used.
            #[serde(default, skip_serializing_if = "Option::is_none")]
            fallback: Option<String>,
        },
        /// Publish-only session accepted.
        Connected {},
        /// A batch was written to `slot`.
        Batch {
            /// Slot index.
            slot: usize,
            /// Output batch counter.
            seq: u64,
            /// Tensor shape.
            shape: [usize; 4],
            /// Element type (`u8`, `f16`, `f32`).
            dtype: String,
            /// Bytes written in the slot.
            bytes: usize,
            /// Per-image metadata.
            items: Vec<RemoteItem>,
            /// Index into [`CudaSlots::devices`] (`memory: cuda`, 0 if absent).
            #[serde(default, skip_serializing_if = "is_zero")]
            device: usize,
            /// When the service took the batch from the engine, before
            /// copying it into the slot (ns since the Unix epoch; protocol 2).
            #[serde(default, skip_serializing_if = "Option::is_none")]
            dequeued_ns: Option<u64>,
        },
        /// Fatal error; the connection is closed afterwards.
        Error {
            /// Description.
            message: String,
        },
    }

    /// Metadata of one batch slot.
    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct RemoteItem {
        /// `false` for padding slots.
        pub valid: bool,
        /// Image metadata.
        pub meta: FrameMeta,
    }
}

pub use camtensor_core::{Coords, Detection};
pub use camtensor_cuda::ipc::ImportedBuffer;
use protocol::{ClientMsg, CudaSlots, ServerMsg, Transfer};
pub use protocol::{Memory, RemoteItem};

/// The connection of a client: TCP or (Unix) a Unix domain socket.
#[derive(Debug)]
enum Stream {
    Tcp(TcpStream),
    #[cfg(unix)]
    Unix(std::os::unix::net::UnixStream),
}

impl Stream {
    fn connect(addr: &str) -> Result<Self> {
        if let Some(path) = addr.strip_prefix("unix:") {
            #[cfg(unix)]
            {
                return Ok(Stream::Unix(std::os::unix::net::UnixStream::connect(path)?));
            }
            #[cfg(not(unix))]
            {
                let _ = path;
                return Err(Error::config("unix: data plane addresses need a Unix system"));
            }
        }
        let s = TcpStream::connect(addr)?;
        s.set_nodelay(true)?;
        Ok(Stream::Tcp(s))
    }

    fn try_clone(&self) -> std::io::Result<Self> {
        Ok(match self {
            Stream::Tcp(s) => Stream::Tcp(s.try_clone()?),
            #[cfg(unix)]
            Stream::Unix(s) => Stream::Unix(s.try_clone()?),
        })
    }

    fn set_read_timeout(&self, t: Option<Duration>) -> std::io::Result<()> {
        match self {
            Stream::Tcp(s) => s.set_read_timeout(t),
            #[cfg(unix)]
            Stream::Unix(s) => s.set_read_timeout(t),
        }
    }
}

impl Read for Stream {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            Stream::Tcp(s) => s.read(buf),
            #[cfg(unix)]
            Stream::Unix(s) => s.read(buf),
        }
    }
}

impl Write for Stream {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match self {
            Stream::Tcp(s) => s.write(buf),
            #[cfg(unix)]
            Stream::Unix(s) => s.write(buf),
        }
    }
    fn flush(&mut self) -> std::io::Result<()> {
        match self {
            Stream::Tcp(s) => s.flush(),
            #[cfg(unix)]
            Stream::Unix(s) => s.flush(),
        }
    }
}

/// Imported CUDA slots: `[device][slot]`.
#[derive(Debug)]
struct CudaRing {
    slots: Vec<Vec<Arc<ImportedBuffer>>>,
}

/// Connection to one output of a camtensor service.
#[derive(Debug)]
pub struct Client {
    reader: BufReader<Stream>,
    writer: Stream,
    host: Option<Arc<Mmap>>,
    cuda: Option<CudaRing>,
    /// Output name.
    pub output: String,
    /// Image format of the output.
    pub tensor: TensorSpec,
    /// Maximum batch size.
    pub max_batch: usize,
    slot_bytes: usize,
    fallback: Option<String>,
    protocol: u32,
    line: Vec<u8>,
    partial: bool,
}

/// Options of [`Client::connect_with`].
#[derive(Clone, Default)]
pub struct ClientOptions {
    /// Slots (batches in flight); 0 means 4.
    pub slots: usize,
    /// Only batches produced on this device (multi-GPU), e.g. `cuda:1`.
    pub device: Option<String>,
    /// Bearer token of the service.
    pub token: Option<String>,
    /// Where the slots should live. [`Memory::Cuda`] falls back to host
    /// memory when GPU sharing is not possible ([`Client::fallback`]).
    pub memory: Memory,
}

impl std::fmt::Debug for ClientOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ClientOptions")
            .field("slots", &self.slots)
            .field("device", &self.device)
            .field("token", &self.token.as_ref().map(|_| "***"))
            .field("memory", &self.memory)
            .finish()
    }
}

impl ClientOptions {
    /// Default options with the token taken from the `CAMTENSOR_TOKEN`
    /// environment variable, if set.
    pub fn from_env() -> Self {
        let token = std::env::var("CAMTENSOR_TOKEN").ok().map(|t| t.trim().to_string());
        Self { token: token.filter(|t| !t.is_empty()), ..Default::default() }
    }
}

/// UUIDs of the local CUDA devices that can import shared memory, or why
/// none can.
fn local_cuda_devices() -> std::result::Result<Vec<String>, String> {
    if !camtensor_cuda::is_available() {
        return Err("no CUDA driver or device in the client process".into());
    }
    let mut out = Vec::new();
    let mut why = None;
    for i in 0..camtensor_cuda::device_count() as u32 {
        let dev = camtensor_cuda::CudaDevice::get(i).map_err(|e| e.to_string())?;
        match camtensor_cuda::ipc::check_support(&dev) {
            Ok(()) => out.push(dev.uuid_string().map_err(|e| e.to_string())?),
            Err(e) => why = Some(format!("cuda:{i}: {e}")),
        }
    }
    if out.is_empty() {
        return Err(why.unwrap_or_else(|| "no CUDA device".into()));
    }
    Ok(out)
}

impl Client {
    /// Connects to the data port of a service and subscribes to `output`.
    ///
    /// `addr` is `host:port` (TCP) or `unix:/path` (Unix socket, Linux).
    pub fn connect(addr: &str, output: &str) -> Result<Self> {
        Self::connect_with(addr, output, &ClientOptions::default())
    }

    /// Like [`Client::connect`] with an explicit number of slots.
    pub fn connect_with_slots(addr: &str, output: &str, slots: usize) -> Result<Self> {
        Self::connect_with(addr, output, &ClientOptions { slots, ..Default::default() })
    }

    /// Subscribes to the batches of `output` produced on `device` only
    /// (multi-GPU services).
    pub fn connect_device(addr: &str, output: &str, device: &str) -> Result<Self> {
        let opts = ClientOptions { device: Some(device.to_string()), ..Default::default() };
        Self::connect_with(addr, output, &opts)
    }

    /// Connects with explicit options (token, slots, device, memory).
    pub fn connect_with(addr: &str, output: &str, opts: &ClientOptions) -> Result<Self> {
        if opts.memory == Memory::Host {
            return Self::subscribe(addr, output, opts, None)?.map_err(Error::Ingest);
        }
        let reason = match local_cuda_devices() {
            Ok(uuids) => match Self::subscribe(addr, output, opts, Some(&uuids))? {
                Ok(c) => return Ok(c),
                // The CUDA slots could not be imported: subscribe again with
                // host memory.
                Err(reason) => reason,
            },
            Err(reason) => reason,
        };
        let host = ClientOptions { memory: Memory::Host, ..opts.clone() };
        let mut c = Self::subscribe(addr, output, &host, None)?.map_err(Error::Ingest)?;
        c.fallback = Some(reason);
        Ok(c)
    }

    /// Subscribes once. The inner error is a reason to retry with host
    /// memory (CUDA import failed).
    fn subscribe(
        addr: &str,
        output: &str,
        opts: &ClientOptions,
        cuda_devices: Option<&[String]>,
    ) -> Result<std::result::Result<Self, String>> {
        let stream = Stream::connect(addr)?;
        let mut writer = stream.try_clone()?;
        let want_cuda = cuda_devices.is_some();
        let slots = if opts.slots == 0 { 4 } else { opts.slots };
        let msg = ClientMsg::Subscribe {
            output: output.into(),
            slots,
            device: opts.device.clone(),
            token: opts.token.clone(),
            memory: if want_cuda { Memory::Cuda } else { Memory::Host },
            pid: want_cuda.then(std::process::id),
            cuda_devices: cuda_devices.map(<[String]>::to_vec).unwrap_or_default(),
        };
        send(&mut writer, &msg)?;
        // Descriptors (SCM_RIGHTS) arrive with the first line on Unix
        // sockets; the service sends nothing else before our `ready`.
        #[allow(unused_mut)]
        let mut fds: Vec<camtensor_cuda::ipc::OsHandle> = Vec::new();
        let mut line = Vec::new();
        let (reader, first) = match stream {
            #[cfg(unix)]
            Stream::Unix(mut s) if want_cuda => {
                read_line_with_fds(&mut s, &mut line, &mut fds)?;
                (BufReader::new(Stream::Unix(s)), parse(&line)?)
            }
            stream => {
                let mut r = BufReader::new(stream);
                let m = read_msg(&mut r, &mut line, &mut false)?;
                (r, m)
            }
        };
        match first {
            ServerMsg::Subscribed {
                output,
                shm_path,
                slots,
                slot_bytes,
                tensor,
                max_batch,
                protocol,
                memory,
                cuda,
                fallback,
            } => {
                let mut c = Self {
                    reader,
                    writer,
                    host: None,
                    cuda: None,
                    output,
                    tensor,
                    max_batch,
                    slot_bytes,
                    fallback,
                    protocol,
                    line: Vec::new(),
                    partial: false,
                };
                match (memory, cuda) {
                    (Memory::Cuda, Some(cuda)) => {
                        match import(&cuda, slots, slot_bytes, fds) {
                            Ok(ring) => c.cuda = Some(ring),
                            // Dropping `c` closes the connection.
                            Err(e) => return Ok(Err(format!("importing CUDA slots failed: {e}"))),
                        }
                    }
                    (Memory::Cuda, None) => {
                        return Err(Error::Ingest("memory: cuda without CUDA slots".into()));
                    }
                    (Memory::Host, _) => {
                        let file = std::fs::OpenOptions::new().read(true).open(&shm_path)?;
                        // SAFETY: the service keeps the file alive and only
                        // writes a slot before announcing it and never while
                        // we hold it.
                        let map = unsafe { Mmap::map(&file)? };
                        if slots.checked_mul(slot_bytes).is_none_or(|n| map.len() < n) {
                            return Err(Error::Ingest(
                                "shared memory smaller than announced".into(),
                            ));
                        }
                        c.host = Some(Arc::new(map));
                        if want_cuda && c.fallback.is_none() {
                            c.fallback = Some(format!(
                                "the service speaks data-plane protocol {protocol} (GPU memory needs 2)"
                            ));
                        }
                    }
                }
                if want_cuda && c.protocol >= 2 {
                    send(&mut c.writer, &ClientMsg::Ready {})?;
                }
                Ok(Ok(c))
            }
            ServerMsg::Error { message } => Err(Error::config(message)),
            other => Err(Error::Ingest(format!("unexpected message {other:?}"))),
        }
    }

    /// Where the slots live ([`Memory::Cuda`] only if GPU sharing works).
    pub fn memory(&self) -> Memory {
        if self.cuda.is_some() { Memory::Cuda } else { Memory::Host }
    }

    /// Why [`Memory::Cuda`] was asked for but host memory is used.
    pub fn fallback(&self) -> Option<&str> {
        self.fallback.as_deref()
    }

    /// Data-plane protocol version of the service.
    pub fn protocol(&self) -> u32 {
        self.protocol
    }

    /// Bytes per slot (`max_batch * image_bytes`).
    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    /// Read timeout of [`Client::recv`] (`None`: wait forever). A timed out
    /// receive returns [`Error::Timeout`] and can be retried.
    pub fn set_timeout(&mut self, timeout: Option<Duration>) -> Result<()> {
        self.reader.get_ref().set_read_timeout(timeout)?;
        Ok(())
    }

    /// Publishes results for an image received earlier (boxes in tensor
    /// pixels); see [`Publisher::publish_with`] for other coordinates.
    pub fn publish(&mut self, meta: &FrameMeta, objects: &[Detection]) -> Result<()> {
        publish(&mut self.writer, meta, objects, Coords::Tensor, serde_json::Value::Null)
    }

    /// Like [`Client::publish`] with explicit coordinates and `extra` data.
    pub fn publish_with(
        &mut self,
        meta: &FrameMeta,
        objects: &[Detection],
        coords: Coords,
        extra: serde_json::Value,
    ) -> Result<()> {
        publish(&mut self.writer, meta, objects, coords, extra)
    }

    /// Waits for the next batch. The slot is released when the returned
    /// [`RemoteBatch`] is dropped.
    pub fn recv(&mut self) -> Result<RemoteBatch<'_>> {
        let raw = self.recv_raw()?;
        Ok(RemoteBatch {
            client: self,
            slot: raw.slot,
            device: raw.device,
            seq: raw.seq,
            shape: raw.shape,
            dtype: raw.dtype,
            bytes: raw.bytes,
            items: raw.items,
            dequeued_ns: raw.dequeued_ns,
        })
    }

    /// Waits for the next batch without tying it to the client's lifetime:
    /// the caller must give the slot back with [`Client::release`] (used by
    /// language bindings). Access the data with [`Client::host_slot`] or
    /// [`Client::cuda_slot`].
    pub fn recv_raw(&mut self) -> Result<RawBatch> {
        match read_msg(&mut self.reader, &mut self.line, &mut self.partial)? {
            ServerMsg::Batch { slot, seq, shape, dtype, bytes, items, device, dequeued_ns } => {
                let ok = match (&self.cuda, &self.host) {
                    (Some(ring), _) => ring
                        .slots
                        .get(device)
                        .and_then(|d| d.get(slot))
                        .is_some_and(|b| bytes <= self.slot_bytes && bytes <= b.byte_len()),
                    (None, Some(map)) => {
                        device == 0
                            && bytes <= self.slot_bytes
                            && slot
                                .checked_add(1)
                                .and_then(|n| n.checked_mul(self.slot_bytes))
                                .is_some_and(|end| end <= map.len())
                    }
                    (None, None) => false,
                } && shape_fits(&shape, &dtype, bytes);
                if !ok {
                    return Err(Error::Ingest("batch outside the slots".into()));
                }
                Ok(RawBatch { slot, device, seq, shape, dtype, bytes, items, dequeued_ns })
            }
            ServerMsg::Error { message } => Err(Error::Ingest(message)),
            other => Err(Error::Ingest(format!("unexpected message {other:?}"))),
        }
    }

    /// Gives a slot received with [`Client::recv_raw`] back to the service.
    /// GPU work reading the slot must have completed.
    pub fn release(&mut self, slot: usize) -> Result<()> {
        send(&mut self.writer, &ClientMsg::Release { slot })
    }

    /// Host bytes of a batch (host memory only).
    pub fn host_slot(&self, b: &RawBatch) -> Option<&[u8]> {
        let map = self.host.as_ref()?;
        if b.bytes > self.slot_bytes {
            return None;
        }
        let off = b.slot.checked_mul(self.slot_bytes)?;
        map.get(off..off.checked_add(b.bytes)?)
    }

    /// The shared-memory mapping (host memory only), to keep it alive.
    pub fn host_mapping(&self) -> Option<Arc<Mmap>> {
        self.host.clone()
    }

    /// Device memory of a batch (GPU memory only).
    pub fn cuda_slot(&self, b: &RawBatch) -> Option<CudaSlot> {
        let buf = self.cuda.as_ref()?.slots.get(b.device)?.get(b.slot)?.clone();
        if b.bytes > buf.byte_len() {
            return None;
        }
        Some(CudaSlot {
            ptr: buf.device_ptr(),
            device: buf.device().ordinal(),
            bytes: b.bytes,
            buf,
        })
    }
}

/// A batch received with [`Client::recv_raw`]; not released automatically.
#[derive(Debug, Clone)]
pub struct RawBatch {
    /// Slot index (pass it to [`Client::release`]).
    pub slot: usize,
    /// Device entry of the slot (`memory: cuda`, multi-GPU).
    pub device: usize,
    /// Batch counter.
    pub seq: u64,
    /// Tensor shape.
    pub shape: [usize; 4],
    /// Element type (`u8`, `f16`, `f32`).
    pub dtype: String,
    /// Bytes of the tensor.
    pub bytes: usize,
    /// Per-image metadata.
    pub items: Vec<RemoteItem>,
    /// When the service took the batch from the engine (ns since the Unix
    /// epoch), if the service sends it.
    pub dequeued_ns: Option<u64>,
}

/// A batch in device memory of this process (imported from the service).
#[derive(Debug, Clone)]
pub struct CudaSlot {
    /// Device pointer of the first element (contiguous tensor).
    pub ptr: u64,
    /// Local CUDA device ordinal.
    pub device: u32,
    /// Bytes of the tensor.
    pub bytes: usize,
    /// The imported allocation (keeps the mapping alive).
    pub buf: Arc<ImportedBuffer>,
}

impl CudaSlot {
    /// Copies the tensor to host memory (synchronous).
    pub fn to_vec(&self) -> Result<Vec<u8>> {
        let stream = camtensor_cuda::CudaStream::new(self.buf.device())?;
        let mut v = vec![0u8; self.bytes];
        // SAFETY: `ptr..ptr+bytes` is inside the live imported mapping and
        // `v` outlives the copy (we synchronise).
        unsafe { stream.memcpy_dtoh_async(v.as_mut_ptr(), self.ptr, self.bytes)? };
        stream.synchronize()?;
        Ok(v)
    }
}

/// `true` when a contiguous tensor of `shape` and `dtype` fits in `bytes`
/// (no overflow; an unknown dtype counts one byte per element).
fn shape_fits(shape: &[usize; 4], dtype: &str, bytes: usize) -> bool {
    let size = serde_json::from_value::<camtensor_core::DType>(serde_json::Value::from(dtype))
        .map_or(1, |d| d.size());
    shape.iter().try_fold(size, |n, &d| n.checked_mul(d)).is_some_and(|n| n <= bytes)
}

fn import(
    cuda: &CudaSlots,
    slots: usize,
    slot_bytes: usize,
    fds: Vec<camtensor_cuda::ipc::OsHandle>,
) -> Result<CudaRing> {
    if cuda.alloc_bytes < slot_bytes || cuda.devices.is_empty() {
        return Err(Error::Ingest("invalid CUDA slot description".into()));
    }
    // Take ownership of every handle first, so all of them are closed on
    // any error.
    let mut handles: Vec<Vec<camtensor_cuda::ipc::OsHandle>> = Vec::new();
    match cuda.transfer {
        Transfer::ScmRights => {
            let want = slots.checked_mul(cuda.devices.len());
            if want != Some(fds.len()) {
                return Err(Error::Ingest(format!(
                    "expected {slots} descriptors per device ({} devices), got {}",
                    cuda.devices.len(),
                    fds.len()
                )));
            }
            let mut it = fds.into_iter();
            for _ in &cuda.devices {
                handles.push(it.by_ref().take(slots).collect());
            }
        }
        #[cfg(windows)]
        Transfer::DuplicateHandle => {
            for d in &cuda.devices {
                // SAFETY: the service duplicated these handles into this
                // process for this subscription; nothing else owns them.
                handles
                    .push(d.handles.iter().map(|&v| unsafe { os::handle_from_value(v) }).collect());
            }
        }
        #[cfg(target_os = "linux")]
        Transfer::PidfdGetfd => {
            for d in &cuda.devices {
                let mut v = Vec::new();
                for &fd in &d.handles {
                    let fd =
                        i32::try_from(fd).map_err(|_| Error::Ingest("bad descriptor".into()))?;
                    v.push(os::pidfd_getfd(cuda.service_pid, fd).map_err(|e| {
                        let hint = if e.kind() == std::io::ErrorKind::PermissionDenied {
                            " (no ptrace permission over the service: connect through its \
                             Unix-socket endpoint, `camtensor serve --data-unix PATH` and \
                             address `unix:PATH`, or allow ptrace: same user and \
                             kernel.yama.ptrace_scope=0, or CAP_SYS_PTRACE)"
                        } else {
                            ""
                        };
                        Error::Ingest(format!("pidfd_getfd from the service process: {e}{hint}"))
                    })?);
                }
                handles.push(v);
            }
        }
        #[allow(unreachable_patterns)]
        other => {
            return Err(Error::Ingest(format!("handle transfer {other:?} is not supported here")));
        }
    }
    let mut ring = CudaRing { slots: Vec::new() };
    for (d, hs) in cuda.devices.iter().zip(handles) {
        if hs.len() != slots {
            return Err(Error::Ingest("wrong number of CUDA handles".into()));
        }
        let ordinal = camtensor_cuda::ipc::find_device_by_uuid(&d.uuid)?
            .ok_or_else(|| Error::Ingest(format!("service GPU {} is not visible here", d.uuid)))?;
        let dev = camtensor_cuda::CudaDevice::get(ordinal)?;
        let mut v = Vec::with_capacity(slots);
        for h in hs {
            v.push(Arc::new(ImportedBuffer::import(&dev, h, cuda.alloc_bytes)?));
        }
        ring.slots.push(v);
    }
    Ok(ring)
}

/// A batch living in a slot of the client (host shared memory or GPU).
#[derive(Debug)]
pub struct RemoteBatch<'a> {
    client: &'a mut Client,
    slot: usize,
    device: usize,
    /// Batch counter.
    pub seq: u64,
    /// Tensor shape.
    pub shape: [usize; 4],
    /// Element type (`u8`, `f16`, `f32`).
    pub dtype: String,
    bytes: usize,
    /// Per-image metadata.
    pub items: Vec<RemoteItem>,
    /// When the service took the batch from the engine (ns since the Unix
    /// epoch), if the service sends it.
    pub dequeued_ns: Option<u64>,
}

impl RemoteBatch<'_> {
    /// Publishes the model's results for item `index` of this batch (boxes
    /// `[x1, y1, x2, y2]` in tensor pixels).
    pub fn publish(&mut self, index: usize, objects: &[Detection]) -> Result<()> {
        let item = self.items.get(index).ok_or_else(|| Error::config("item index out of range"))?;
        if !item.valid {
            return Err(Error::config("cannot publish for a padding slot"));
        }
        let meta = item.meta.clone();
        publish(&mut self.client.writer, &meta, objects, Coords::Tensor, serde_json::Value::Null)
    }

    fn raw(&self) -> RawBatch {
        RawBatch {
            slot: self.slot,
            device: self.device,
            seq: self.seq,
            shape: self.shape,
            dtype: self.dtype.clone(),
            bytes: self.bytes,
            items: Vec::new(),
            dequeued_ns: self.dequeued_ns,
        }
    }

    /// Where the batch lives.
    pub fn memory(&self) -> Memory {
        self.client.memory()
    }

    /// Raw tensor bytes (contiguous, native endianness) for host-memory
    /// batches; empty for GPU batches (see [`RemoteBatch::cuda`] and
    /// [`RemoteBatch::to_vec`]).
    pub fn data(&self) -> &[u8] {
        self.client.host_slot(&self.raw()).unwrap_or(&[])
    }

    /// Device memory of a GPU batch: a contiguous tensor at `ptr` on the
    /// local CUDA device `device`, complete when announced. It stays valid
    /// until this batch is dropped, which hands the slot back to the
    /// service: finish (synchronise) GPU work reading it first.
    pub fn cuda(&self) -> Option<CudaSlot> {
        self.client.cuda_slot(&self.raw())
    }

    /// Copy of the tensor bytes in host memory (either memory).
    pub fn to_vec(&self) -> Result<Vec<u8>> {
        match self.cuda() {
            Some(c) => c.to_vec(),
            None => Ok(self.data().to_vec()),
        }
    }

    /// Typed view for `f32` host-memory batches.
    pub fn as_f32(&self) -> Option<&[f32]> {
        if self.dtype != "f32" {
            return None;
        }
        let d = self.data();
        if d.is_empty() || !(d.as_ptr() as usize).is_multiple_of(4) {
            return None;
        }
        // SAFETY: alignment checked, length is a multiple of 4 by construction,
        // and every bit pattern is a valid f32.
        Some(unsafe { std::slice::from_raw_parts(d.as_ptr() as *const f32, d.len() / 4) })
    }
}

impl Drop for RemoteBatch<'_> {
    fn drop(&mut self) {
        let _ = send(&mut self.client.writer, &ClientMsg::Release { slot: self.slot });
    }
}

/// A publish-only connection to the data plane: an inference process that
/// does not read batches through this connection can still publish results.
#[derive(Debug)]
pub struct Publisher {
    writer: Stream,
    _reader: BufReader<Stream>,
}

impl Publisher {
    /// Connects to the data port of a service (`host:port` or `unix:/path`).
    pub fn connect(addr: &str, token: Option<&str>) -> Result<Self> {
        let stream = Stream::connect(addr)?;
        let mut writer = stream.try_clone()?;
        let mut reader = BufReader::new(stream);
        send(&mut writer, &ClientMsg::Connect { token: token.map(str::to_string) })?;
        let mut line = Vec::new();
        match read_msg(&mut reader, &mut line, &mut false)? {
            ServerMsg::Connected {} => Ok(Self { writer, _reader: reader }),
            ServerMsg::Error { message } => Err(Error::config(message)),
            other => Err(Error::Ingest(format!("unexpected message {other:?}"))),
        }
    }

    /// Publishes results for an image (boxes in tensor pixels).
    pub fn publish(&mut self, meta: &FrameMeta, objects: &[Detection]) -> Result<()> {
        self.publish_with(meta, objects, Coords::Tensor, serde_json::Value::Null)
    }

    /// Publishes results with explicit coordinates and `extra` data.
    pub fn publish_with(
        &mut self,
        meta: &FrameMeta,
        objects: &[Detection],
        coords: Coords,
        extra: serde_json::Value,
    ) -> Result<()> {
        publish(&mut self.writer, meta, objects, coords, extra)
    }
}

fn publish(
    w: &mut Stream,
    meta: &FrameMeta,
    objects: &[Detection],
    coords: Coords,
    extra: serde_json::Value,
) -> Result<()> {
    let msg = ClientMsg::Publish { meta: meta.clone(), objects: objects.to_vec(), coords, extra };
    send(w, &msg)
}

fn send(w: &mut Stream, msg: &ClientMsg) -> Result<()> {
    let mut s = serde_json::to_string(msg).map_err(|e| Error::Ingest(e.to_string()))?;
    s.push('\n');
    w.write_all(s.as_bytes())?;
    Ok(())
}

fn parse(line: &[u8]) -> Result<ServerMsg> {
    serde_json::from_slice(line.trim_ascii_end())
        .map_err(|e| Error::Ingest(format!("bad message: {e}")))
}

/// Reads one message. A read timeout keeps the partial line for the next
/// call (`partial`) and returns [`Error::Timeout`].
fn read_msg<R: BufRead>(r: &mut R, line: &mut Vec<u8>, partial: &mut bool) -> Result<ServerMsg> {
    if !*partial {
        line.clear();
    }
    match r.read_until(b'\n', line) {
        Ok(_) if line.last() == Some(&b'\n') => {
            *partial = false;
            parse(line)
        }
        Ok(_) => {
            *partial = false;
            Err(Error::Closed)
        }
        Err(e)
            if matches!(
                e.kind(),
                std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
            ) =>
        {
            *partial = true;
            Err(Error::Timeout)
        }
        Err(e) => {
            *partial = false;
            Err(e.into())
        }
    }
}

/// Reads the first line of a Unix-socket session with the descriptors
/// attached to it. Nothing follows that line before the client's `ready`,
/// so reading past the newline cannot happen.
#[cfg(unix)]
fn read_line_with_fds(
    s: &mut std::os::unix::net::UnixStream,
    line: &mut Vec<u8>,
    fds: &mut Vec<std::os::fd::OwnedFd>,
) -> Result<()> {
    use std::os::fd::AsRawFd;
    let mut buf = vec![0u8; 64 * 1024];
    while line.last() != Some(&b'\n') {
        let (n, got) = os::recv_with_fds(s.as_raw_fd(), &mut buf)?;
        fds.extend(got);
        if n == 0 {
            return Err(Error::Closed);
        }
        line.extend_from_slice(&buf[..n]);
        if line.len() > 16 * 1024 * 1024 {
            return Err(Error::Ingest("subscribed message too long".into()));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::protocol::*;

    #[test]
    fn protocol_roundtrip() {
        let m = ClientMsg::Subscribe {
            output: "det".into(),
            slots: 3,
            device: None,
            token: None,
            memory: Memory::Host,
            pid: None,
            cuda_devices: Vec::new(),
        };
        let s = serde_json::to_string(&m).unwrap();
        assert_eq!(s, r#"{"op":"subscribe","output":"det","slots":3}"#);
        let m = ClientMsg::Subscribe {
            output: "det".into(),
            slots: 3,
            device: None,
            token: Some("secret-token".into()),
            memory: Memory::Host,
            pid: None,
            cuda_devices: Vec::new(),
        };
        assert!(serde_json::to_string(&m).unwrap().contains(r#""token":"secret-token""#));
        assert!(!format!("{m:?}").contains("secret"));
        let p: ClientMsg = serde_json::from_str(
            r#"{"op":"publish","meta":{"stream_id":"c","seq":1,"pts":0,"keyframe":false,
            "src_width":10,"src_height":10,"transform":[1,0,0,0,1,0],"capture_time_ns":null,
            "recv_time_ns":0,"ready_time_ns":0,"dropped_since_last":0},
            "objects":[{"box":[0,0,5,5],"score":0.5}]}"#,
        )
        .unwrap();
        assert!(matches!(p, ClientMsg::Publish { ref objects, .. } if objects.len() == 1));
        let c: ClientMsg = serde_json::from_str(r#"{"op":"connect","token":"t"}"#).unwrap();
        assert!(matches!(c, ClientMsg::Connect { token: Some(_) }));
        let ok: ServerMsg = serde_json::from_str(r#"{"op":"connected"}"#).unwrap();
        assert!(matches!(ok, ServerMsg::Connected {}));
        let back: ClientMsg = serde_json::from_str(r#"{"op":"subscribe","output":"x"}"#).unwrap();
        assert!(matches!(back, ClientMsg::Subscribe { slots: 4, .. }));
        let r: ClientMsg = serde_json::from_str(r#"{"op":"release","slot":2}"#).unwrap();
        assert!(matches!(r, ClientMsg::Release { slot: 2 }));
    }

    #[test]
    fn protocol_negotiation() {
        // A protocol-1 service answers without `protocol`/`memory`.
        let old: ServerMsg = serde_json::from_str(
            r#"{"op":"subscribed","output":"o","shm_path":"/x","slots":2,"slot_bytes":8,
            "tensor":{"width":4,"height":4},"max_batch":1}"#,
        )
        .unwrap();
        assert!(matches!(
            old,
            ServerMsg::Subscribed { protocol: 1, memory: Memory::Host, cuda: None, .. }
        ));
        // A GPU subscription round-trips; batch messages default to device 0.
        let m = ClientMsg::Subscribe {
            output: "o".into(),
            slots: 2,
            device: None,
            token: None,
            memory: Memory::Cuda,
            pid: Some(7),
            cuda_devices: vec!["GPU-1".into()],
        };
        let s = serde_json::to_string(&m).unwrap();
        assert!(s.contains(r#""memory":"cuda""#) && s.contains(r#""pid":7"#), "{s}");
        let c = CudaSlots {
            transfer: Transfer::DuplicateHandle,
            service_pid: 1,
            alloc_bytes: 2 << 20,
            devices: vec![CudaSlotDevice { uuid: "GPU-1".into(), handles: vec![4, 8] }],
        };
        let s = serde_json::to_string(&c).unwrap();
        assert!(s.contains(r#""transfer":"duplicate_handle""#), "{s}");
        let b: ServerMsg = serde_json::from_str(
            r#"{"op":"batch","slot":1,"seq":3,"shape":[1,3,4,4],"dtype":"u8","bytes":48,"items":[]}"#,
        )
        .unwrap();
        assert!(matches!(b, ServerMsg::Batch { device: 0, slot: 1, .. }));
        let r: ClientMsg = serde_json::from_str(r#"{"op":"ready"}"#).unwrap();
        assert!(matches!(r, ClientMsg::Ready {}));
    }

    /// A fake service: answers the subscription with `lines`, one per line.
    fn fake_service(lines: Vec<String>) -> String {
        use std::io::{BufRead, Write};
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap().to_string();
        std::thread::spawn(move || {
            let (s, _) = l.accept().unwrap();
            let mut first = String::new();
            std::io::BufReader::new(&s).read_line(&mut first).unwrap();
            for line in lines {
                (&s).write_all(format!("{line}\n").as_bytes()).unwrap();
            }
            // Keep the connection open until the client is done.
            let _ = std::io::Read::read_to_end(&mut &s, &mut Vec::new());
        });
        addr
    }

    #[test]
    fn server_sizes_are_checked() {
        let dir = std::env::temp_dir().join(format!("ct-client-sizes-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let shm = dir.join("slots");
        std::fs::write(&shm, [7u8; 16]).unwrap();
        let path = serde_json::to_string(&shm.display().to_string()).unwrap();
        let subscribed = |slots: usize, slot_bytes: usize| {
            format!(
                r#"{{"op":"subscribed","output":"o","shm_path":{path},"slots":{slots},
                "slot_bytes":{slot_bytes},"tensor":{{"width":8,"height":1}},"max_batch":1}}"#
            )
            .replace('\n', "")
        };
        let batch = |slot: usize, shape: [usize; 4], bytes: usize| {
            format!(
                r#"{{"op":"batch","slot":{slot},"seq":1,"shape":{shape:?},"dtype":"u8","bytes":{bytes},"items":[]}}"#
            )
        };
        // slots * slot_bytes overflows.
        let addr = fake_service(vec![subscribed(usize::MAX, 2)]);
        assert!(super::Client::connect(&addr, "o").is_err());

        let big = usize::MAX / 2 + 1;
        let addr = fake_service(vec![
            subscribed(2, 8),
            batch(usize::MAX, [1, 1, 1, 8], 8), // slot offset overflows
            batch(0, [big, 2, 1, 1], 8),        // element count overflows
            batch(0, [1, 1, 1, 9], 8),          // shape larger than bytes
            batch(0, [1, 1, 1, 8], 9),          // bytes larger than a slot
            batch(1, [1, 1, 1, 8], 8),
        ]);
        let mut c = super::Client::connect(&addr, "o").unwrap();
        for _ in 0..4 {
            let e = c.recv_raw().unwrap_err();
            assert!(e.to_string().contains("outside the slots"), "{e}");
        }
        let b = c.recv_raw().unwrap();
        assert_eq!(c.host_slot(&b).unwrap(), &[7u8; 8]);
        let forged = super::RawBatch { slot: usize::MAX, ..b.clone() };
        assert!(c.host_slot(&forged).is_none());
        let forged = super::RawBatch { bytes: 9, ..b };
        assert!(c.host_slot(&forged).is_none());
        drop(c);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn partial_lines_survive_timeouts() {
        use std::io::BufReader;
        // A reader that times out in the middle of a line.
        struct Chunks(Vec<std::io::Result<Vec<u8>>>);
        impl std::io::Read for Chunks {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                match self.0.pop() {
                    None => Ok(0),
                    Some(Err(e)) => Err(e),
                    Some(Ok(v)) => {
                        buf[..v.len()].copy_from_slice(&v);
                        Ok(v.len())
                    }
                }
            }
        }
        // Reads happen in this order (popped from the end).
        let mut reads = vec![
            Ok(br#"{"op":"connec"#.to_vec()),
            Err(std::io::ErrorKind::WouldBlock.into()),
            Ok(b"ted\"}\n".to_vec()),
        ];
        reads.reverse();
        let mut r = BufReader::with_capacity(64, Chunks(reads));
        let (mut line, mut partial) = (Vec::new(), false);
        assert!(matches!(
            super::read_msg(&mut r, &mut line, &mut partial),
            Err(camtensor_core::Error::Timeout)
        ));
        assert!(partial);
        assert!(matches!(
            super::read_msg(&mut r, &mut line, &mut partial),
            Ok(ServerMsg::Connected {})
        ));
    }
}
