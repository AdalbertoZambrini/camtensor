//! GPU data plane across processes: the service runs in a child process
//! (this test binary re-executed), the test process is the client. Batches
//! received in shared GPU memory (CUDA VMM IPC) must equal the host-memory
//! path bit for bit; the token is enforced; unsupported cases fall back to
//! host memory. Skipped without CUDA or the FFmpeg CLI.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use camtensor::{
    Backpressure, BatchConfig, DType, Device, Engine, EngineConfig, OutputConfig, PlaybackConfig,
    StreamConfig, TensorSpec,
};
use camtensor_client::{Client, ClientOptions, Memory};

const TOKEN: &str = "gpu-ipc-token-0123456789";
const CHILD: &str = "CAMTENSOR_GPU_IPC_CHILD";

fn ffmpeg_cli() -> Option<PathBuf> {
    [
        std::env::var("CAMTENSOR_FFMPEG").ok().map(PathBuf::from),
        Some(PathBuf::from(r"C:\mediamtx-ffmpeg\ffmpeg\bin\ffmpeg.exe")),
        Some(PathBuf::from("/usr/bin/ffmpeg")),
    ]
    .into_iter()
    .flatten()
    .find(|p| p.exists())
}

fn clip() -> Option<PathBuf> {
    let dir = std::env::temp_dir().join(format!("camtensor-gpu-ipc-{}", std::process::id()));
    std::fs::create_dir_all(&dir).ok()?;
    let clip = dir.join("clip.mkv");
    let ok = Command::new(ffmpeg_cli()?)
        .args(["-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i"])
        .arg("testsrc2=size=320x240:rate=25")
        .args(["-frames:v", "50", "-c:v", "mjpeg", "-q:v", "5", "-pix_fmt", "yuvj420p"])
        .arg(&clip)
        .status()
        .ok()?
        .success();
    ok.then_some(clip)
}

fn output(device: Option<Device>) -> OutputConfig {
    OutputConfig {
        tensor: TensorSpec { width: 96, height: 64, dtype: DType::F16, ..Default::default() },
        batch: BatchConfig { max_size: 1, ..Default::default() },
        backpressure: Backpressure::Block,
        device,
        ..Default::default()
    }
}

/// The service side, run in the child process.
#[test]
fn child_service() {
    let Ok(ports) = std::env::var(CHILD) else { return };
    let clip = std::env::var("CAMTENSOR_GPU_IPC_CLIP").unwrap();
    let mut ports = ports.split(',');
    let (http, data) = (ports.next().unwrap(), ports.next().unwrap());
    // Unix: also the Unix-socket endpoint (handles travel as SCM_RIGHTS).
    let data_unix = ports.next().map(std::path::PathBuf::from);
    let mut cfg = EngineConfig { device: Device::Cuda(0), ..Default::default() };
    // Same images into two outputs: one read through host memory, one
    // through GPU memory. `Block` keeps them in lockstep (no drops).
    cfg.outputs.insert("host".into(), output(None));
    cfg.outputs.insert("gpu".into(), output(None));
    cfg.outputs.insert("cpu".into(), output(Some(Device::Cpu)));
    let mut s = StreamConfig::new("cam", format!("file:{clip}"), &["host", "gpu"]);
    s.playback = PlaybackConfig { realtime: false, looped: true };
    cfg.streams.push(s);
    let engine = Engine::new(cfg).unwrap();
    let opts = camtensor_service::ServeOptions {
        http: http.parse().unwrap(),
        data: data.parse().unwrap(),
        data_unix,
        auth: camtensor_service::AuthOptions { token: Some(TOKEN.into()), ..Default::default() },
        ..Default::default()
    };
    let rt = tokio::runtime::Runtime::new().unwrap();
    // Runs until the parent kills the process.
    rt.block_on(camtensor_service::serve(engine, opts, std::future::pending())).unwrap();
}

struct KillOnDrop(Child);

impl Drop for KillOnDrop {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
}

fn connect(
    data: &str,
    output: &str,
    memory: Memory,
    token: Option<&str>,
) -> camtensor::Result<Client> {
    let opts =
        ClientOptions { token: token.map(str::to_string), memory, slots: 2, ..Default::default() };
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        match Client::connect_with(data, output, &opts) {
            Err(camtensor::Error::Io(_)) if Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(100))
            }
            r => return r,
        }
    }
}

/// Receives `n` batches: `(seq of the frame, tensor bytes)`.
fn receive(mut c: Client, n: usize) -> Vec<(u64, Vec<u8>)> {
    let mut v = Vec::new();
    for _ in 0..n {
        let b = c.recv().unwrap();
        assert_eq!(b.shape, [1, 3, 64, 96]);
        assert_eq!(b.dtype, "f16");
        let bytes = b.to_vec().unwrap();
        assert_eq!(bytes.len(), 3 * 64 * 96 * 2);
        v.push((b.items[0].meta.seq, bytes));
    }
    v
}

#[test]
fn gpu_batches_equal_host_batches_across_processes() {
    if std::env::var_os(CHILD).is_some() {
        return;
    }
    if !camtensor_cuda::is_available() {
        eprintln!("skipped: no CUDA device");
        return;
    }
    let dev = camtensor_cuda::CudaDevice::get(0).unwrap();
    let support = camtensor_cuda::ipc::check_support(&dev);
    if std::env::var_os("CAMTENSOR_FFMPEG_DIR").is_none() {
        let d =
            Path::new(r"D:\github\portfolio\.devdeps\ffmpeg-n8.1-latest-win64-lgpl-shared-8.1\bin");
        if d.is_dir() {
            // SAFETY: no other thread of this test reads the environment yet.
            unsafe { std::env::set_var("CAMTENSOR_FFMPEG_DIR", d) };
        }
    }
    let Some(clip) = clip() else {
        eprintln!("skipped: FFmpeg CLI not found");
        return;
    };
    let (http, data) = (free_port(), free_port());
    let mut ports = format!("127.0.0.1:{http},127.0.0.1:{data}");
    let unix_dir =
        std::env::temp_dir().join(format!("camtensor-gpu-ipc-sock-{}", std::process::id()));
    let unix = cfg!(unix).then(|| {
        std::fs::create_dir_all(&unix_dir).unwrap();
        let path = unix_dir.join("data.sock");
        ports.push_str(&format!(",{}", path.display()));
        format!("unix:{}", path.display())
    });
    let _child = KillOnDrop(
        Command::new(std::env::current_exe().unwrap())
            .args(["child_service", "--exact", "--nocapture", "--test-threads", "1"])
            .env(CHILD, &ports)
            .env("CAMTENSOR_GPU_IPC_CLIP", &clip)
            .stdout(Stdio::null())
            .spawn()
            .unwrap(),
    );
    let addr = format!("127.0.0.1:{data}");

    // The token protects GPU subscriptions too (before any allocation).
    let e = connect(&addr, "gpu", Memory::Cuda, None).unwrap_err();
    assert!(e.to_string().contains("unauthorized"), "{e}");
    let e = connect(&addr, "gpu", Memory::Cuda, Some("wrong-token-0123456789")).unwrap_err();
    assert!(e.to_string().contains("unauthorized"), "{e}");

    // An output in host memory cannot be shared on the GPU: clear fallback.
    let c = connect(&addr, "cpu", Memory::Cuda, Some(TOKEN)).unwrap();
    assert_eq!(c.memory(), Memory::Host);
    assert!(c.fallback().unwrap().contains("host memory"), "{:?}", c.fallback());
    drop(c);

    let gpu = connect(&addr, "gpu", Memory::Cuda, Some(TOKEN)).unwrap();
    if let Err(why) = support {
        assert_eq!(gpu.memory(), Memory::Host);
        eprintln!("GPU sharing unsupported here ({why}); fallback checked only");
        return;
    }
    let gpu = match &unix {
        // Linux over TCP: the client fetches the descriptors with
        // `pidfd_getfd`, which needs ptrace permission over the service
        // (refused by default under Yama or in containers): either it works
        // or the fallback says what to do. The Unix socket always works.
        Some(unix) => {
            if gpu.memory() == Memory::Host {
                let why = gpu.fallback().unwrap_or_default().to_string();
                assert!(why.contains("ptrace") && why.contains("--data-unix"), "{why}");
                eprintln!("GPU memory over TCP fell back to host memory: {why}");
            }
            drop(gpu);
            connect(unix, "gpu", Memory::Cuda, Some(TOKEN)).unwrap()
        }
        None => gpu,
    };
    assert_eq!(gpu.memory(), Memory::Cuda, "fallback: {:?}", gpu.fallback());
    assert_eq!(gpu.protocol(), 2);
    let host = connect(&addr, "host", Memory::Host, Some(TOKEN)).unwrap();
    assert_eq!(host.memory(), Memory::Host);

    // Read both outputs concurrently (they advance in lockstep).
    let n = 40;
    let h = std::thread::spawn(move || receive(host, n));
    let g = receive(gpu, n);
    let h = h.join().unwrap();
    let host_by_seq: HashMap<u64, Vec<u8>> = h.into_iter().collect();
    let mut compared = 0;
    for (seq, bytes) in &g {
        if let Some(hb) = host_by_seq.get(seq) {
            assert_eq!(bytes, hb, "frame {seq} differs between GPU and host memory");
            compared += 1;
        }
    }
    eprintln!("{compared} frames identical in GPU and host memory");
    assert!(compared >= n / 2, "only {compared} common frames");
    // Images are not blank.
    assert!(g.iter().any(|(_, b)| b.iter().any(|&x| x != 0)));
}
