//! Data plane: newline-delimited JSON over TCP (or a Unix socket) with
//! batches delivered through slots in host shared memory or, for
//! `memory: cuda` subscriptions, CUDA memory shared with the client
//! ([`crate::gpu`]).

use std::path::PathBuf;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpListener;

use camtensor::core::auth::token_matches;
use camtensor::core::redact::redact_text;
use camtensor::{Engine, Error, PublishOptions};
use camtensor_client::protocol::{ClientMsg, Memory, PROTOCOL_VERSION, RemoteItem, ServerMsg};

use crate::gpu::{GpuSlots, Peer};

static SUB_ID: AtomicU64 = AtomicU64::new(0);

/// Longest data-plane line accepted before authentication.
const MAX_FIRST_LINE: u64 = 64 * 1024;
/// Longest data-plane line accepted afterwards (publish messages).
const MAX_LINE: u64 = 4 * 1024 * 1024;
/// How long a `memory: cuda` client may take to import its slots.
const READY_TIMEOUT: Duration = Duration::from_secs(30);
/// Time a data-plane client has to send its first message.
const FIRST_LINE_TIMEOUT: Duration = Duration::from_secs(10);
/// Most concurrent data-plane connections (per listener).
const MAX_DATA_CONNECTIONS: usize = 256;

type Reader = BufReader<Pin<Box<dyn AsyncRead + Send>>>;

/// Write half of a data-plane connection.
pub(crate) enum Writer {
    Tcp(tokio::net::tcp::OwnedWriteHalf),
    #[cfg(unix)]
    Unix(tokio::net::unix::OwnedWriteHalf),
}

impl Writer {
    async fn write_all(&mut self, b: &[u8]) -> std::io::Result<()> {
        match self {
            Writer::Tcp(w) => w.write_all(b).await,
            #[cfg(unix)]
            Writer::Unix(w) => w.write_all(b).await,
        }
    }

    pub(crate) async fn write_msg(&mut self, m: &ServerMsg) -> std::io::Result<()> {
        self.write_all(&encode(m)?).await
    }

    /// Writes `m` with `fds` attached (`SCM_RIGHTS`, Unix sockets only).
    #[cfg(unix)]
    pub(crate) async fn write_msg_with_fds(
        &mut self,
        m: &ServerMsg,
        fds: &[std::os::fd::RawFd],
    ) -> std::io::Result<()> {
        let Writer::Unix(w) = self else {
            return Err(std::io::Error::other("descriptors need a Unix socket"));
        };
        let bytes = encode(m)?;
        let sock: &tokio::net::UnixStream = w.as_ref();
        let raw = std::os::fd::AsRawFd::as_raw_fd(sock);
        let n = sock
            .async_io(tokio::io::Interest::WRITABLE, || {
                camtensor_client::os::send_with_fds(raw, &bytes, fds)
            })
            .await?;
        w.write_all(&bytes[n..]).await
    }
}

fn encode(m: &ServerMsg) -> std::io::Result<Vec<u8>> {
    let mut s = serde_json::to_vec(m).map_err(std::io::Error::other)?;
    s.push(b'\n');
    Ok(s)
}

pub(crate) async fn tcp(
    engine: Engine,
    listener: TcpListener,
    shm_dir: PathBuf,
    token: Option<Arc<str>>,
) {
    let permits = Arc::new(tokio::sync::Semaphore::new(MAX_DATA_CONNECTIONS));
    loop {
        match listener.accept().await {
            Ok((sock, peer)) => {
                let Ok(permit) = permits.clone().try_acquire_owned() else {
                    tracing::warn!(%peer, "data plane: {MAX_DATA_CONNECTIONS} connections already; closing");
                    continue;
                };
                let (engine, dir, token) = (engine.clone(), shm_dir.clone(), token.clone());
                tokio::spawn(async move {
                    let _permit = permit;
                    let run = async {
                        sock.set_nodelay(true)?;
                        let local = sock.local_addr()?;
                        let (rd, wr) = sock.into_split();
                        let rd: Pin<Box<dyn AsyncRead + Send>> = Box::pin(rd);
                        let peer = Peer::Tcp { peer, local };
                        subscriber(engine, BufReader::new(rd), Writer::Tcp(wr), peer, dir, token)
                            .await
                    };
                    if let Err(e) = run.await {
                        tracing::debug!(%peer, "data plane client ended: {}", redact_text(&e.to_string()));
                    }
                });
            }
            Err(e) => {
                tracing::warn!("data plane accept failed: {e}");
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
        }
    }
}

#[cfg(unix)]
pub(crate) async fn unix(
    engine: Engine,
    listener: tokio::net::UnixListener,
    shm_dir: PathBuf,
    token: Option<Arc<str>>,
) {
    let permits = Arc::new(tokio::sync::Semaphore::new(MAX_DATA_CONNECTIONS));
    loop {
        match listener.accept().await {
            Ok((sock, _)) => {
                let Ok(permit) = permits.clone().try_acquire_owned() else {
                    tracing::warn!(
                        "data plane: {MAX_DATA_CONNECTIONS} connections already; closing"
                    );
                    continue;
                };
                let (engine, dir, token) = (engine.clone(), shm_dir.clone(), token.clone());
                tokio::spawn(async move {
                    let _permit = permit;
                    let (rd, wr) = sock.into_split();
                    let rd: Pin<Box<dyn AsyncRead + Send>> = Box::pin(rd);
                    let r = subscriber(
                        engine,
                        BufReader::new(rd),
                        Writer::Unix(wr),
                        Peer::Unix,
                        dir,
                        token,
                    )
                    .await;
                    if let Err(e) = r {
                        tracing::debug!("data plane client ended: {}", redact_text(&e.to_string()));
                    }
                });
            }
            Err(e) => {
                tracing::warn!("data plane accept failed: {e}");
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
        }
    }
}

/// Reads one line of at most `max` bytes (`None` at end of stream).
async fn read_line(r: &mut Reader, max: u64) -> std::io::Result<Option<String>> {
    let mut buf = Vec::new();
    let n = r.take(max).read_until(b'\n', &mut buf).await?;
    if n == 0 {
        return Ok(None);
    }
    if buf.last() != Some(&b'\n') && n as u64 >= max {
        return Err(std::io::Error::other("line too long"));
    }
    String::from_utf8(buf).map(Some).map_err(std::io::Error::other)
}

/// Creates a new shared-memory file in `dir` for a subscription to
/// `output`: an unpredictable name (128 random bits), created exclusively
/// (an existing file or symlink is never opened), readable and writable by
/// the service's user only on Unix (mode 0600). On Windows the file
/// inherits the ACL of `dir` (the user's temp directory by default, which
/// other users cannot read).
fn create_shm_file(
    dir: &std::path::Path,
    output: &str,
) -> std::io::Result<(std::fs::File, PathBuf)> {
    let safe: String = output
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
        .take(64)
        .collect();
    let mut last = None;
    for _ in 0..8 {
        let mut rnd = [0u8; 16];
        getrandom::getrandom(&mut rnd).map_err(std::io::Error::other)?;
        let hex: String = rnd.iter().map(|b| format!("{b:02x}")).collect();
        let path = dir.join(format!(
            "camtensor-{}-{}-{safe}-{hex}.shm",
            std::process::id(),
            SUB_ID.fetch_add(1, Ordering::Relaxed)
        ));
        let mut o = std::fs::OpenOptions::new();
        o.read(true).write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            o.mode(0o600);
        }
        match o.open(&path) {
            Ok(f) => return Ok((f, path)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => last = Some(e),
            Err(e) => return Err(e),
        }
    }
    Err(last.unwrap_or_else(|| std::io::Error::other("cannot create a shared-memory file")))
}

/// Removes the shared-memory file when the subscription ends.
struct ShmFile(PathBuf);

impl Drop for ShmFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn on_publish(engine: &Engine, msg: ClientMsg) {
    if let ClientMsg::Publish { meta, objects, coords, extra } = msg {
        let opts = PublishOptions { coords, extra };
        if let Err(e) = engine.publish_with(&meta, &objects, &opts) {
            tracing::debug!(stream = %meta.stream_id, "data plane publish rejected: {e}");
        }
    }
}

/// Where a subscription's slots live.
enum Slots {
    Host { map: Arc<Shared<memmap2::MmapMut>>, _file: ShmFile },
    Cuda(Arc<GpuSlots>),
}

async fn subscriber(
    engine: Engine,
    mut lines: Reader,
    mut wr: Writer,
    peer: Peer,
    shm_dir: PathBuf,
    token: Option<Arc<str>>,
) -> std::io::Result<()> {
    let first = tokio::time::timeout(FIRST_LINE_TIMEOUT, read_line(&mut lines, MAX_FIRST_LINE))
        .await
        .map_err(|_| std::io::Error::other("no subscribe/connect message within 10 s"))??
        .unwrap_or_default();
    let first = serde_json::from_str::<ClientMsg>(&first);
    let given = match &first {
        Ok(ClientMsg::Subscribe { token, .. } | ClientMsg::Connect { token }) => token.clone(),
        _ => {
            let m = ServerMsg::Error { message: "expected subscribe or connect".into() };
            return wr.write_msg(&m).await;
        }
    };
    // Authenticate before anything else (no GPU memory, no files).
    if let Some(expected) = token.as_deref()
        && !token_matches(expected, given.as_deref())
    {
        tracing::debug!("data plane client rejected: invalid token");
        let m = ServerMsg::Error { message: "unauthorized: invalid or missing token".into() };
        return wr.write_msg(&m).await;
    }
    let (output, slots, device, memory, pid, cuda_devices) = match first {
        Ok(ClientMsg::Subscribe { output, slots, device, memory, pid, cuda_devices, .. }) => {
            (output, slots.clamp(1, 64), device, memory, pid, cuda_devices)
        }
        _ => {
            // Publish-only session.
            wr.write_msg(&ServerMsg::Connected {}).await?;
            while let Some(line) = read_line(&mut lines, MAX_LINE).await? {
                match serde_json::from_str::<ClientMsg>(&line) {
                    Ok(m) => on_publish(&engine, m),
                    Err(e) => tracing::debug!("data plane: bad message: {e}"),
                }
            }
            return Ok(());
        }
    };
    let cfg = match engine.output_config(&output) {
        Ok(c) => c,
        Err(e) => return wr.write_msg(&ServerMsg::Error { message: e.to_string() }).await,
    };
    let device: Option<camtensor::Device> = match device.map(|d| d.parse()).transpose() {
        Ok(d) => d,
        Err(e) => return wr.write_msg(&ServerMsg::Error { message: format!("{e}") }).await,
    };
    let slot_bytes = cfg.tensor.image_bytes() * cfg.batch.max_size;

    // GPU memory when asked for and possible; host memory otherwise.
    let mut fallback = None;
    let gpu = if memory == Memory::Cuda {
        let (e2, out2, peer2) = (engine.clone(), output.clone(), peer.clone());
        let setup = tokio::task::spawn_blocking(move || {
            GpuSlots::new(&e2, &out2, device, slots, slot_bytes, &cuda_devices, pid, &peer2)
        })
        .await
        .map_err(std::io::Error::other)?;
        match setup {
            Ok(g) => Some(Arc::new(g)),
            Err(why) => {
                tracing::info!(%output, "GPU data plane unavailable, using host memory: {why}");
                fallback = Some(why);
                None
            }
        }
    } else {
        None
    };

    let sink = match gpu {
        Some(g) => {
            let msg = ServerMsg::Subscribed {
                output: output.clone(),
                shm_path: String::new(),
                slots,
                slot_bytes,
                tensor: cfg.tensor,
                max_batch: cfg.batch.max_size,
                protocol: PROTOCOL_VERSION,
                memory: Memory::Cuda,
                cuda: Some(g.description().clone()),
                fallback: None,
            };
            g.send_subscribed(&mut wr, &msg).await?;
            tracing::info!(%output, slots, "GPU data plane subscription ({:?})", g.description().transfer);
            Slots::Cuda(g)
        }
        None => {
            let (file, path) = create_shm_file(&shm_dir, &output)?;
            let file_guard = ShmFile(path.clone());
            file.set_len((slot_bytes * slots) as u64)?;
            // SAFETY: the file was just created by us with the right size;
            // the client only reads slots after we announce them.
            let map = unsafe { memmap2::MmapMut::map_mut(&file)? };
            wr.write_msg(&ServerMsg::Subscribed {
                output: output.clone(),
                shm_path: path.to_string_lossy().into_owned(),
                slots,
                slot_bytes,
                tensor: cfg.tensor,
                max_batch: cfg.batch.max_size,
                protocol: PROTOCOL_VERSION,
                memory: Memory::Host,
                cuda: None,
                fallback,
            })
            .await?;
            Slots::Host { map: Arc::new(Shared::new(map)), _file: file_guard }
        }
    };

    // A client that asked for GPU memory confirms (after importing) before
    // batches flow, whatever the answer was.
    if memory == Memory::Cuda {
        let line = tokio::time::timeout(READY_TIMEOUT, read_line(&mut lines, MAX_FIRST_LINE))
            .await
            .map_err(|_| std::io::Error::other("client did not confirm the subscription"))??;
        match line.as_deref().map(serde_json::from_str::<ClientMsg>) {
            Some(Ok(ClientMsg::Ready {})) => {}
            None => return Ok(()),
            _ => return Err(std::io::Error::other("expected ready")),
        }
        if let Slots::Cuda(g) = &sink {
            g.ready();
        }
    }

    // Free-slot bookkeeping: the reader task returns released slots and
    // publishes results sent back by the client. Only slots handed out are
    // accepted back, so the channel never holds more than `slots` entries
    // and a slot is never handed out twice.
    let (free_tx, mut free_rx) = tokio::sync::mpsc::channel::<usize>(slots);
    for i in 0..slots {
        let _ = free_tx.try_send(i);
    }
    let held = Arc::new(HeldSlots::new(slots));
    let held_r = held.clone();
    let engine_r = engine.clone();
    let reader = tokio::spawn(async move {
        while let Ok(Some(line)) = read_line(&mut lines, MAX_LINE).await {
            match serde_json::from_str::<ClientMsg>(&line) {
                Ok(ClientMsg::Release { slot }) => {
                    if !held_r.release(slot) {
                        tracing::debug!("data plane: release of slot {slot} not held, ignored");
                    } else if free_tx.try_send(slot).is_err() {
                        break;
                    }
                }
                Ok(m @ ClientMsg::Publish { .. }) => on_publish(&engine_r, m),
                Ok(_) => {}
                Err(e) => tracing::debug!("data plane: bad message: {e}"),
            }
        }
    });

    let sink = Arc::new(sink);
    let result = async {
        let mut retry: Option<usize> = None;
        loop {
            let slot = match retry.take() {
                Some(s) => s,
                None => match free_rx.recv().await {
                    Some(s) => s,
                    None => return Ok(()),
                },
            };
            // Wait for a batch on a blocking thread (the engine API is synchronous).
            let (engine2, out2, sink2) = (engine.clone(), output.clone(), sink.clone());
            let msg = tokio::task::spawn_blocking(move || -> Result<Option<ServerMsg>, Error> {
                let wait = Some(Duration::from_millis(500));
                let got = match device {
                    Some(d) => engine2.recv_on(&out2, d, wait),
                    None => engine2.recv(&out2, wait),
                };
                let batch = match got {
                    Ok(b) => b,
                    Err(Error::Timeout) => return Ok(None),
                    Err(e) => return Err(e),
                };
                let dequeued_ns = camtensor::core::time::now_ns();
                let t = batch.tensor();
                let bytes = t.byte_len();
                // The batch is complete here: `recv` waited for its GPU work.
                let dev_index = match &*sink2 {
                    Slots::Host { map, .. } => {
                        let off = slot * slot_bytes;
                        map.with_mut(|m| engine2.copy_to_host(t, &mut m[off..off + bytes]))?;
                        0
                    }
                    // Device-to-device copy into the shared slot, finished
                    // before the batch is announced.
                    Slots::Cuda(g) => g.write(slot, t)?,
                };
                Ok(Some(ServerMsg::Batch {
                    slot,
                    seq: batch.seq(),
                    shape: t.shape(),
                    dtype: format!("{:?}", t.dtype()).to_lowercase(),
                    bytes,
                    items: batch
                        .items()
                        .iter()
                        .map(|i| RemoteItem { valid: i.valid, meta: i.meta.clone() })
                        .collect(),
                    device: dev_index,
                    dequeued_ns: Some(dequeued_ns),
                }))
            })
            .await
            .map_err(std::io::Error::other)?;
            match msg {
                Ok(Some(m)) => {
                    // Held before the client can see (and release) it.
                    held.hand_out(slot);
                    wr.write_msg(&m).await?
                }
                Ok(None) => {
                    // No batch yet: give the slot back and try again.
                    if reader.is_finished() {
                        return Ok(());
                    }
                    retry = Some(slot);
                }
                Err(Error::Closed) => return Ok(()),
                Err(e) => {
                    let message = redact_text(&e.to_string());
                    wr.write_msg(&ServerMsg::Error { message }).await?;
                    return Ok(());
                }
            }
        }
    }
    .await;
    reader.abort();
    result
}

/// The slots a client holds (announced in a batch, not yet released).
struct HeldSlots(std::sync::Mutex<Vec<bool>>);

impl HeldSlots {
    fn new(slots: usize) -> Self {
        Self(std::sync::Mutex::new(vec![false; slots]))
    }

    fn hand_out(&self, slot: usize) {
        let mut g = self.0.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(h) = g.get_mut(slot) {
            *h = true;
        }
    }

    /// `true` when the client held `slot` (it is free again); `false` for
    /// a slot out of range, never handed out or already released.
    fn release(&self, slot: usize) -> bool {
        let mut g = self.0.lock().unwrap_or_else(|p| p.into_inner());
        g.get_mut(slot).is_some_and(|h| std::mem::replace(h, false))
    }
}

/// A tiny mutex-protected shared mapping.
struct Shared<T>(std::sync::Mutex<T>);

impl<T> Shared<T> {
    fn new(v: T) -> Self {
        Self(std::sync::Mutex::new(v))
    }
    fn with_mut<R>(&self, f: impl FnOnce(&mut T) -> R) -> R {
        let mut g = self.0.lock().unwrap_or_else(|p| p.into_inner());
        f(&mut g)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_held_slots_are_released() {
        let h = HeldSlots::new(2);
        // Never handed out, out of range: ignored.
        assert!(!h.release(0));
        assert!(!h.release(2));
        assert!(!h.release(usize::MAX));
        h.hand_out(1);
        assert!(h.release(1));
        // A double release does not free the slot twice.
        assert!(!h.release(1));
        h.hand_out(1);
        assert!(h.release(1));
    }
}
