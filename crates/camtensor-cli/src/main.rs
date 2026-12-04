//! `camtensor` command line tool.

use std::sync::Arc;

mod threads;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};

use camtensor::core::Seconds;
use camtensor::{
    BatchConfig, DType, DecodeSize, DecoderPref, Device, Engine, EngineConfig, GatingConfig,
    GatingMode, OutputConfig, RecordConfig, StreamConfig, TensorSpec,
};

#[derive(Parser)]
#[command(name = "camtensor", version, about = "Camera streams to inference-ready tensors")]
struct Cli {
    /// Log filter (e.g. `info`, `camtensor=debug`). Also read from RUST_LOG.
    #[arg(long, global = true, default_value = "info")]
    log: String,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Show available backends (CUDA/NVDEC, libavcodec, JPEG).
    Caps,
    /// List capture devices (webcams); use one as `device:<name>`.
    Devices {
        /// Backend (dshow, v4l2, avfoundation); default: the platform's.
        #[arg(long)]
        backend: Option<String>,
    },
    /// Find ONVIF cameras (WS-Discovery); with credentials, list their
    /// profiles (codec, resolution, fps) and stream URIs.
    Discover(DiscoverArgs),
    /// Connect to a camera and report codec, resolution, decoder and rates.
    Probe {
        /// rtsp://, rtsps:// or onvif:// URL.
        url: String,
        /// Seconds to observe.
        #[arg(long, default_value_t = 5)]
        seconds: u64,
        /// Device (auto, cpu, cuda:N).
        #[arg(long, default_value = "auto")]
        device: String,
    },
    /// Run a pipeline from a config file and print statistics.
    Run {
        /// YAML/JSON engine configuration.
        #[arg(short, long)]
        config: String,
        /// Seconds between statistics lines.
        #[arg(long, default_value_t = 2)]
        interval: u64,
        /// Stop after this many seconds (0 = until Ctrl+C).
        #[arg(long, default_value_t = 0)]
        duration: u64,
    },
    /// Run the standalone service (REST control plane + shared-memory data plane).
    Serve {
        /// YAML/JSON engine configuration (optional: streams can be added over REST).
        #[arg(short, long)]
        config: Option<String>,
        /// Control plane address.
        #[arg(long, default_value = "127.0.0.1:7070")]
        http: String,
        /// Data plane address.
        #[arg(long, default_value = "127.0.0.1:7071")]
        data: String,
        /// Additional data plane endpoint on a Unix socket (Unix only), e.g.
        /// `/run/camtensor/data.sock`; GPU-memory clients on Linux receive
        /// their CUDA handles over it.
        #[arg(long)]
        data_unix: Option<String>,
        /// Device override (auto, cpu, cuda:N).
        #[arg(long)]
        device: Option<String>,
        /// Several devices, comma separated (multi-GPU), e.g. `cuda:0,cuda:1` or `auto`.
        #[arg(long, value_delimiter = ',')]
        devices: Vec<String>,
        #[command(flatten)]
        security: SecurityArgs,
        #[command(flatten)]
        record: RecordArgs,
    },
    /// Benchmark: N streams into one batched output, report throughput,
    /// latency and resource usage.
    Bench(BenchArgs),
    /// Receive batches from a running service through its shared-memory
    /// data plane (must run on the same machine / IPC namespace).
    Client {
        /// Output name.
        output: String,
        /// Data plane address (`host:port`, or `unix:/path` on Linux).
        #[arg(long, default_value = "127.0.0.1:7071")]
        data: String,
        /// Receive batches in GPU memory shared with the service (CUDA VMM,
        /// same GPU); falls back to host memory with a message.
        #[arg(long)]
        gpu: bool,
        /// Copy every host-memory batch to the GPU, as an inference process
        /// would (to compare latency with --gpu).
        #[arg(long)]
        upload: bool,
        /// Only print the summary.
        #[arg(long, short)]
        quiet: bool,
        /// Number of batches to receive.
        #[arg(long, default_value_t = 10)]
        count: usize,
        /// File holding the service token (default: the CAMTENSOR_TOKEN
        /// environment variable).
        #[arg(long)]
        token_file: Option<String>,
        /// Publish a synthetic box for every image back to the service
        /// (exercises the metadata channel).
        #[arg(long)]
        publish_test_boxes: bool,
    },
}

/// Event clip recording options of `serve` (override the config's
/// `record:`; any of them turns the pre-event buffer on for every stream).
#[derive(clap::Args)]
struct RecordArgs {
    /// Directory for event clips (POST /v1/streams/{id}/clips, GET /v1/clips).
    #[arg(long)]
    record_dir: Option<String>,
    /// Seconds kept before a trigger (pre-event buffer), e.g. `5` or `5s`.
    #[arg(long)]
    record_pre: Option<String>,
    /// Seconds recorded after the last trigger, e.g. `10s`.
    #[arg(long)]
    record_post: Option<String>,
    /// Start a clip whenever the motion gate turns active (gating: auto).
    #[arg(long)]
    record_on_motion: bool,
    /// Start a clip when published metadata contains one of these classes
    /// (comma separated), e.g. `person,car`.
    #[arg(long, value_delimiter = ',')]
    record_classes: Vec<String>,
}

impl RecordArgs {
    fn apply(self, cfg: &mut EngineConfig) -> Result<()> {
        let any = self.record_dir.is_some()
            || self.record_pre.is_some()
            || self.record_post.is_some()
            || self.record_on_motion
            || !self.record_classes.is_empty();
        if !any {
            return Ok(());
        }
        let r = cfg.record.get_or_insert_with(RecordConfig::default);
        if let Some(d) = self.record_dir {
            r.dir = d;
        }
        if let Some(p) = self.record_pre {
            r.pre = Seconds::parse(&p).context("--record-pre")?;
        }
        if let Some(p) = self.record_post {
            r.post = Seconds::parse(&p).context("--record-post")?;
        }
        r.triggers.motion |= self.record_on_motion;
        if !self.record_classes.is_empty() {
            r.triggers.classes = self.record_classes;
        }
        r.validate()?;
        Ok(())
    }
}

/// Authentication and TLS options of `serve`.
#[derive(clap::Args)]
struct SecurityArgs {
    /// File holding the bearer token required by the REST API and the data
    /// plane (at least 16 printable characters). The CAMTENSOR_TOKEN
    /// environment variable is used when this is not given.
    #[arg(long)]
    token_file: Option<String>,
    /// Require the token for /health too (open by default for probes).
    #[arg(long)]
    protect_health: bool,
    /// Serve /metrics without the token.
    #[arg(long)]
    public_metrics: bool,
    /// Serve the REST API over HTTPS with this certificate chain (PEM).
    #[arg(long, requires = "tls_key")]
    tls_cert: Option<String>,
    /// Private key (PEM) for --tls-cert.
    #[arg(long, requires = "tls_cert")]
    tls_key: Option<String>,
    /// Require client certificates signed by this CA (PEM): mutual TLS.
    #[arg(long, requires = "tls_cert")]
    tls_client_ca: Option<String>,
    /// Allow non-loopback addresses without a token (not recommended).
    #[arg(long)]
    insecure: bool,
}

/// Token from `--token-file`, else from CAMTENSOR_TOKEN.
fn load_token(file: Option<&str>) -> Result<Option<String>> {
    if let Some(f) = file {
        return Ok(Some(camtensor::core::auth::read_token_file(f)?));
    }
    match std::env::var("CAMTENSOR_TOKEN") {
        Ok(t) if !t.trim().is_empty() => {
            let t = t.trim().to_string();
            camtensor::core::auth::validate_token(&t).context("CAMTENSOR_TOKEN")?;
            Ok(Some(t))
        }
        _ => Ok(None),
    }
}

/// Log writer that redacts credentials (camera URLs, passwords, tokens)
/// from every line before it reaches stderr.
struct RedactingStderr;

impl std::io::Write for RedactingStderr {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let text = String::from_utf8_lossy(buf);
        std::io::stderr().write_all(camtensor::core::redact::redact_text(&text).as_bytes())?;
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        std::io::stderr().flush()
    }
}

#[derive(clap::Args)]
struct DiscoverArgs {
    /// Seconds to wait for answers.
    #[arg(long, default_value_t = 3.0)]
    timeout: f64,
    /// ONVIF user name: query every device for its profiles and stream URIs.
    #[arg(long)]
    user: Option<String>,
    /// Password (default: the CAMTENSOR_ONVIF_PASSWORD environment variable,
    /// which keeps it out of the process list).
    #[arg(long)]
    password: Option<String>,
    /// Send the probe to this address (`host[:port]`, repeatable) instead
    /// of the multicast group, e.g. for cameras on another subnet.
    #[arg(long)]
    target: Vec<String>,
    /// Local address to send from (selects the network interface).
    #[arg(long)]
    bind: Option<std::net::IpAddr>,
    /// Answer HTTP Basic challenges over plain http:// (the password is
    /// sent in clear text). Off by default: such devices report an error.
    #[arg(long)]
    allow_basic_over_http: bool,
    /// Print JSON.
    #[arg(long)]
    json: bool,
}

#[derive(clap::Args)]
struct BenchArgs {
    /// Camera URLs (repeated round-robin to reach --streams).
    #[arg(required = true)]
    urls: Vec<String>,
    /// Number of streams to open.
    #[arg(long, default_value_t = 1)]
    streams: usize,
    /// Device (auto, cpu, cuda:N).
    #[arg(long, default_value = "auto")]
    device: String,
    /// Decoder (auto, nvdec, cpu).
    #[arg(long, default_value = "auto")]
    decoder: String,
    /// Output width and height.
    #[arg(long, default_value_t = 640)]
    size: u32,
    /// Output dtype (u8, f16, f32).
    #[arg(long, default_value = "f16")]
    dtype: String,
    /// Batch size.
    #[arg(long, default_value_t = 8)]
    batch: usize,
    /// Batch deadline in milliseconds.
    #[arg(long, default_value_t = 20)]
    max_wait_ms: u64,
    /// Several devices, comma separated (multi-GPU), e.g. `cuda:0,cuda:1`.
    #[arg(long, value_delimiter = ',')]
    devices: Vec<String>,
    /// Output tensor device (auto = the engine device, cpu = host memory).
    #[arg(long, default_value = "auto")]
    output_device: String,
    /// Gating mode (always, keyframes, auto).
    #[arg(long, default_value = "always")]
    gating: String,
    /// Decode size (full, auto, or a WxH bounding box); NVDEC only.
    #[arg(long, default_value = "full")]
    decode_size: String,
    /// Warm-up seconds (not measured).
    #[arg(long, default_value_t = 3)]
    warmup: u64,
    /// Measured seconds.
    #[arg(long, default_value_t = 15)]
    seconds: u64,
    /// Keep a pre-event recording buffer of this many seconds on every
    /// stream (measures its cost; no clip is written).
    #[arg(long)]
    record_pre: Option<f64>,
    /// Print a Markdown table row.
    #[arg(long)]
    markdown: bool,
    /// Write the result as JSON to this file.
    #[arg(long)]
    json: Option<String>,
    /// Print where the time goes: per-stage latency (receive, gate, decode,
    /// preprocess, batch, delivery, release) and CPU time per thread type,
    /// measured over the run (not the warm-up).
    #[arg(long)]
    profile: bool,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let filter = std::env::var("RUST_LOG").unwrap_or(cli.log.clone());
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::new(filter))
        .with_target(false)
        .with_writer(|| RedactingStderr)
        .init();
    match cli.cmd {
        Cmd::Caps => {
            println!("camtensor {}", camtensor::VERSION);
            println!("{}", serde_json::to_string_pretty(&camtensor::capabilities())?);
            Ok(())
        }
        Cmd::Discover(args) => discover(args),
        Cmd::Probe { url, seconds, device } => probe(&url, seconds, &device),
        Cmd::Devices { backend } => {
            let list = camtensor::list_capture_devices(backend.as_deref())?;
            if list.is_empty() {
                println!("no capture devices found");
            }
            for (name, desc) in list {
                // dshow accepts the friendly name; other backends use the
                // device path/name.
                if !desc.is_empty()
                    && cfg!(windows)
                    && backend.as_deref().unwrap_or("dshow") == "dshow"
                {
                    println!("device:{desc}");
                } else if desc.is_empty() || desc == name {
                    println!("device:{name}");
                } else {
                    println!("device:{name}    ({desc})");
                }
            }
            Ok(())
        }
        Cmd::Run { config, interval, duration } => run(&config, interval, duration),
        Cmd::Serve { config, http, data, data_unix, device, devices, security, record } => {
            serve(config, &http, &data, data_unix, device, devices, security, record)
        }
        Cmd::Bench(args) => bench(args),
        Cmd::Client { output, data, gpu, upload, quiet, count, token_file, publish_test_boxes } => {
            let token = load_token(token_file.as_deref())?;
            let opts = ClientArgs { count, gpu, upload, quiet, publish_test_boxes };
            client(&output, &data, token, &opts)
        }
    }
}

fn ctrl_c_flag() -> Arc<AtomicBool> {
    let flag = Arc::new(AtomicBool::new(false));
    let f = flag.clone();
    std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build();
        if let Ok(rt) = rt {
            rt.block_on(async {
                let _ = tokio::signal::ctrl_c().await;
            });
            f.store(true, Ordering::Relaxed);
        }
    });
    flag
}

fn discover(a: DiscoverArgs) -> Result<()> {
    use std::net::ToSocketAddrs;
    let mut targets = Vec::new();
    for t in &a.target {
        let addr = if let Ok(sa) = t.parse::<std::net::SocketAddr>() {
            Some(sa)
        } else if let Ok(ip) = t.trim_matches(['[', ']']).parse::<std::net::IpAddr>() {
            Some(std::net::SocketAddr::new(ip, 3702))
        } else if t.contains(':') {
            t.to_socket_addrs().with_context(|| format!("--target {t}"))?.next()
        } else {
            (t.as_str(), 3702).to_socket_addrs().with_context(|| format!("--target {t}"))?.next()
        };
        targets.push(addr.with_context(|| format!("--target {t}: no address"))?);
    }
    if !a.timeout.is_finite() || a.timeout <= 0.0 || a.timeout > 600.0 {
        bail!("--timeout must be in (0, 600] seconds");
    }
    let password = a.password.or_else(|| std::env::var("CAMTENSOR_ONVIF_PASSWORD").ok());
    let opts = camtensor::onvif::DiscoverOptions {
        timeout: Duration::from_secs_f64(a.timeout),
        username: a.user.clone(),
        password,
        bind: a.bind,
        targets,
        allow_basic_over_http: a.allow_basic_over_http,
    };
    let devices = camtensor::discover_onvif(&opts)?;
    if a.json {
        println!("{}", serde_json::to_string_pretty(&devices)?);
        return Ok(());
    }
    println!("found {} ONVIF device(s)", devices.len());
    for d in &devices {
        println!();
        let name = d.name.as_deref().unwrap_or("(no name)");
        match &d.hardware {
            Some(hw) => println!("{name} ({hw})  {}  {}", d.address, d.endpoint),
            None => println!("{name}  {}  {}", d.address, d.endpoint),
        }
        for x in &d.xaddrs {
            println!("  service    {x}");
        }
        if let Some(i) = &d.info {
            println!(
                "  device     {} {}  firmware {}  serial {}",
                i.manufacturer, i.model, i.firmware_version, i.serial_number
            );
        }
        if let Some(e) = &d.error {
            println!("  error      {e}");
        }
        let authority = d
            .xaddrs
            .iter()
            .find_map(|x| {
                let rest = x.strip_prefix("http://")?;
                Some(rest.split('/').next().unwrap_or(rest).to_owned())
            })
            .unwrap_or_else(|| d.address.clone());
        for (i, p) in d.profiles.iter().enumerate() {
            let size = match (p.width, p.height) {
                (Some(w), Some(h)) => format!("{w}x{h}"),
                _ => "?".into(),
            };
            let fps = p.fps.map(|f| format!(" @ {f} fps")).unwrap_or_default();
            println!(
                "  profile {i}  {} \"{}\"  {} {size}{fps}  (media{})",
                p.token,
                p.name,
                p.codec.as_deref().unwrap_or("no video"),
                p.media
            );
            if let Some(u) = &p.stream_uri {
                println!("             {u}");
                let user = a.user.as_deref().unwrap_or("user");
                println!("             onvif://{user}:***@{authority}/?profile={}", p.token);
            }
        }
    }
    Ok(())
}

fn probe(url: &str, seconds: u64, device: &str) -> Result<()> {
    let mut cfg = EngineConfig { device: device.parse()?, ..Default::default() };
    cfg.outputs.insert(
        "probe".into(),
        OutputConfig {
            tensor: TensorSpec { width: 64, height: 64, dtype: DType::U8, ..Default::default() },
            ..Default::default()
        },
    );
    cfg.streams.push(StreamConfig::new("probe", url, &["probe"]));
    let engine = Engine::new(cfg)?;
    let deadline = Instant::now() + Duration::from_secs(seconds);
    let mut images = 0u64;
    let mut first: Option<Duration> = None;
    let t0 = Instant::now();
    while Instant::now() < deadline {
        if let Ok(b) = engine.recv("probe", Some(Duration::from_millis(200))) {
            images += b.valid_count() as u64;
            first.get_or_insert(t0.elapsed());
        }
    }
    let st = engine.stats();
    let s = st.streams.first().context("no stream")?;
    println!("url          {}", camtensor::core::redact::redact_url(&s.url));
    println!("connected    {}", s.connected);
    println!("codec        {}", s.codec.as_deref().unwrap_or("?"));
    println!("resolution   {}x{}", s.width, s.height);
    if (s.decode_width, s.decode_height) != (s.width, s.height) && s.decode_width > 0 {
        println!("decoded at   {}x{}", s.decode_width, s.decode_height);
    }
    println!("decoder      {}", s.decoder.as_deref().unwrap_or("?"));
    println!("device       {}", st.device);
    println!("packets      {} ({:.1}/s)", s.packets, s.packets as f64 / seconds as f64);
    println!("bitrate      {:.2} Mbit/s", s.bytes as f64 * 8.0 / seconds as f64 / 1e6);
    println!("frames       {} ({:.1}/s)", s.frames, s.frames as f64 / seconds as f64);
    println!("delivered    {images}");
    if let Some(f) = first {
        println!("first image  {:.0} ms after start", f.as_secs_f64() * 1e3);
    }
    println!("latency      {:.2} ms (receive -> tensor ready)", s.avg_latency_ms);
    if let Some(e) = &s.last_error {
        println!("last error   {}", camtensor::core::redact::redact_text(e));
    }
    engine.shutdown();
    if s.frames == 0 {
        bail!("no frame decoded");
    }
    Ok(())
}

fn drain_all(engine: &Engine, stop: Arc<AtomicBool>) -> Vec<std::thread::JoinHandle<()>> {
    engine
        .outputs()
        .into_iter()
        .map(|o| {
            let e = engine.clone();
            let stop = stop.clone();
            std::thread::spawn(move || {
                while !stop.load(Ordering::Relaxed) {
                    let _ = e.recv(&o, Some(Duration::from_millis(200)));
                }
            })
        })
        .collect()
}

fn run(config: &str, interval: u64, duration: u64) -> Result<()> {
    let engine = Engine::from_config_file(config)?;
    let stop = ctrl_c_flag();
    let drains = drain_all(&engine, stop.clone());
    let t0 = Instant::now();
    while !stop.load(Ordering::Relaxed) {
        std::thread::sleep(Duration::from_secs(interval.max(1)));
        let st = engine.stats();
        for s in &st.streams {
            println!(
                "{:<16} {:<7} {:<8} {:>5}x{:<5} dec={:<6} gate={:<7} in={:>5.1}fps dec={:>5.1}fps lat={:>6.2}ms err={}",
                s.id,
                s.device,
                s.codec.as_deref().unwrap_or("-"),
                s.width,
                s.height,
                s.decoder.as_deref().unwrap_or("-"),
                s.gate,
                s.input_fps,
                s.decode_fps,
                s.avg_latency_ms,
                s.decode_errors
            );
        }
        for (name, o) in &st.outputs {
            println!(
                "  output {name}: batches={} images={} dropped={} queued={}",
                o.batches, o.images, o.dropped_images, o.queued
            );
        }
        if duration > 0 && t0.elapsed() >= Duration::from_secs(duration) {
            stop.store(true, Ordering::Relaxed);
        }
    }
    engine.shutdown();
    for d in drains {
        let _ = d.join();
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn serve(
    config: Option<String>,
    http: &str,
    data: &str,
    data_unix: Option<String>,
    device: Option<String>,
    devices: Vec<String>,
    sec: SecurityArgs,
    record: RecordArgs,
) -> Result<()> {
    let token = load_token(sec.token_file.as_deref())?;
    let opts = camtensor_service::ServeOptions {
        http: http.parse().context("--http")?,
        data: data.parse().context("--data")?,
        data_unix: data_unix.map(Into::into),
        auth: camtensor_service::AuthOptions {
            token,
            protect_health: sec.protect_health,
            public_metrics: sec.public_metrics,
        },
        tls: sec.tls_cert.map(|cert| camtensor_service::TlsOptions {
            cert: cert.into(),
            key: sec.tls_key.unwrap_or_default().into(),
            client_ca: sec.tls_client_ca.map(Into::into),
        }),
        insecure: sec.insecure,
        ..Default::default()
    };
    // Fail before starting cameras: no token on a public address, bad TLS flags.
    if let Err(e) = camtensor_service::check_options(&opts) {
        eprintln!("error: {e}");
        std::process::exit(2);
    }
    if opts.insecure && opts.auth.token.is_none() {
        tracing::warn!("--insecure: the service is reachable without a token");
    }
    let mut cfg = match config {
        Some(p) => EngineConfig::from_path(p)?,
        None => EngineConfig::default(),
    };
    if let Some(d) = device {
        cfg.device = d.parse()?;
    }
    if !devices.is_empty() {
        cfg.devices = devices.iter().map(|d| d.parse()).collect::<camtensor::Result<_>>()?;
    }
    record.apply(&mut cfg)?;
    if let Some(r) = &cfg.record {
        tracing::info!(dir = %r.dir, pre = %r.pre, post = %r.post, "event clips enabled");
    }
    let engine = Engine::new(cfg)?;
    let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build()?;
    rt.block_on(camtensor_service::serve(engine.clone(), opts, async {
        let _ = tokio::signal::ctrl_c().await;
    }))?;
    engine.shutdown();
    Ok(())
}

#[derive(serde::Serialize)]
struct BenchResult {
    streams: usize,
    device: String,
    decoders: Vec<String>,
    codec: String,
    resolution: String,
    decode_size: String,
    decode_resolution: String,
    dtype: String,
    size: u32,
    batch: usize,
    seconds: f64,
    images_per_sec: f64,
    per_stream_fps: f64,
    latency_avg_ms: f64,
    latency_p50_ms: f64,
    latency_p99_ms: f64,
    dropped: u64,
    cpu_percent: f64,
    rss_mb: f64,
    gpu: Option<String>,
    /// Device memory used (nvidia-smi, all processes) at mid-run minus
    /// before the engine started.
    vram_delta_mib: Option<i64>,
    /// Per-stage breakdown and CPU per thread type (`--profile`).
    #[serde(skip_serializing_if = "Option::is_none")]
    profile: Option<BenchProfile>,
    /// Pre-event buffer seconds (`--record-pre`).
    record_pre_s: Option<f64>,
    /// Payload held by the pre-event buffers at the end (all streams).
    record_buffer_mib: f64,
    /// Packets held by the pre-event buffers at the end (all streams).
    record_buffer_packets: u64,
}

#[derive(serde::Serialize)]
struct BenchProfile {
    /// Stages of the images delivered by the bench output.
    output: camtensor::StageLatencies,
    /// Stages of every stream's frames, merged.
    streams: camtensor::StageLatencies,
    /// CPU time per thread type, in percent of one core.
    cpu_by_thread: Vec<(String, f64)>,
}

fn bench(a: BenchArgs) -> Result<()> {
    let dtype = match a.dtype.as_str() {
        "u8" => DType::U8,
        "f16" => DType::F16,
        "f32" => DType::F32,
        o => bail!("invalid dtype {o}"),
    };
    let gating = match a.gating.as_str() {
        "always" => GatingMode::Always,
        "keyframes" => GatingMode::Keyframes,
        "auto" => GatingMode::Auto,
        o => bail!("invalid gating {o}"),
    };
    let decoder = match a.decoder.as_str() {
        "auto" => DecoderPref::Auto,
        "nvdec" => DecoderPref::Nvdec,
        "cpu" => DecoderPref::Cpu,
        o => bail!("invalid decoder {o}"),
    };
    let device: Device = a.device.parse()?;
    let decode_size: DecodeSize = a.decode_size.parse()?;
    let mut cfg = EngineConfig { device, decoder, decode_size, ..Default::default() };
    cfg.devices = a.devices.iter().map(|d| d.parse()).collect::<camtensor::Result<_>>()?;
    cfg.outputs.insert(
        "bench".into(),
        OutputConfig {
            tensor: TensorSpec { width: a.size, height: a.size, dtype, ..Default::default() },
            batch: BatchConfig { max_size: a.batch, max_wait_ms: a.max_wait_ms, pad_to_max: false },
            queue_depth: 8,
            device: Some(a.output_device.parse()?),
            ..Default::default()
        },
    );
    for i in 0..a.streams {
        let url = &a.urls[i % a.urls.len()];
        let mut s = StreamConfig::new(format!("s{i:03}"), url.clone(), &["bench"]);
        s.gating = GatingConfig { mode: gating, ..Default::default() };
        cfg.streams.push(s);
    }
    if let Some(pre) = a.record_pre {
        cfg.record = Some(RecordConfig {
            pre: Seconds(pre),
            max_bytes: camtensor::core::ByteSize(256 << 20),
            dir: std::env::temp_dir().join("camtensor-bench-clips").display().to_string(),
            ..Default::default()
        });
    }
    let vram_before = nvidia_smi_mib();
    let engine = Engine::new(cfg)?;
    eprintln!("warming up {} s on {} ...", a.warmup, engine.device());
    let warm_end = Instant::now() + Duration::from_secs(a.warmup);
    while Instant::now() < warm_end {
        let _ = engine.recv("bench", Some(Duration::from_millis(100)));
    }

    let pid = sysinfo::get_current_pid().ok();
    let mut sys = sysinfo::System::new().ok();
    let cpu_snapshot = |sys: &mut Option<sysinfo::System>| -> (f64, f64) {
        match (sys.as_mut(), pid) {
            (Some(s), Some(p)) => {
                s.refresh_processes(sysinfo::ProcessesToUpdate::Some(&[p]), true);
                s.process(p)
                    .map(|pr| (pr.cpu_usage() as f64, pr.memory() as f64 / 1048576.0))
                    .unwrap_or((0.0, 0.0))
            }
            _ => (0.0, 0.0),
        }
    };
    let _ = cpu_snapshot(&mut sys);
    let main_tid = threads::current_thread_id();
    let threads_before = a.profile.then(threads::snapshot);
    let before = engine.stats();
    let mut lat: Vec<f64> = Vec::with_capacity(100_000);
    let mut images = 0u64;
    let mut cpu_samples = Vec::new();
    let mut rss = 0.0f64;
    let t0 = Instant::now();
    let mut next_sample = Instant::now() + Duration::from_secs(1);
    let mut gpu_sample = None;
    while t0.elapsed() < Duration::from_secs(a.seconds) {
        if let Ok(b) = engine.recv("bench", Some(Duration::from_millis(100))) {
            for it in b.items().iter().filter(|i| i.valid) {
                images += 1;
                // Receive -> tensor ready (the camera clock from RTCP is not reliable
                // for file-based publishers).
                lat.push(it.meta.ready_time_ns.saturating_sub(it.meta.recv_time_ns) as f64 / 1e6);
            }
        }
        if Instant::now() >= next_sample {
            let (c, m) = cpu_snapshot(&mut sys);
            cpu_samples.push(c);
            rss = rss.max(m);
            if gpu_sample.is_none() && t0.elapsed() >= Duration::from_secs(a.seconds / 2) {
                // On its own thread: nvidia-smi takes long enough for the
                // output queue to overflow while nobody receives.
                gpu_sample = Some(std::thread::spawn(|| (nvidia_smi(), nvidia_smi_mib())));
            }
            next_sample += Duration::from_secs(1);
        }
    }
    let secs = t0.elapsed().as_secs_f64();
    let after = engine.stats();
    let threads_after = a.profile.then(threads::snapshot);
    let (gpu, vram_now) = gpu_sample.and_then(|h| h.join().ok()).unwrap_or_default();
    let vram_delta_mib = vram_now.zip(vram_before).map(|(n, b)| n - b);
    engine.shutdown();
    let profile = threads_before.zip(threads_after).map(|(tb, ta)| {
        let output = match (before.outputs.get("bench"), after.outputs.get("bench")) {
            (Some(b), Some(x)) => x.stages.since(&b.stages),
            _ => Default::default(),
        };
        let mut streams = camtensor::StageLatencies::default();
        for s in &after.streams {
            match before.streams.iter().find(|b| b.id == s.id) {
                Some(b) => streams.merge(&s.stages.since(&b.stages)),
                None => streams.merge(&s.stages),
            }
        }
        let cpu_by_thread = threads::by_type(&tb, &ta, main_tid)
            .into_iter()
            .map(|(k, v)| (k, v / secs * 100.0))
            .collect();
        BenchProfile { output, streams, cpu_by_thread }
    });

    lat.sort_by(|x, y| x.total_cmp(y));
    let pct =
        |p: f64| if lat.is_empty() { 0.0 } else { lat[((lat.len() - 1) as f64 * p) as usize] };
    let first = after.streams.first();
    let mut decoders: Vec<String> =
        after.streams.iter().filter_map(|s| s.decoder.clone()).collect();
    decoders.sort();
    decoders.dedup();
    let dropped = after.outputs.get("bench").map_or(0, |o| o.dropped_images)
        - before.outputs.get("bench").map_or(0, |o| o.dropped_images);
    let r = BenchResult {
        streams: a.streams,
        device: after.device.clone(),
        decoders,
        codec: first.and_then(|s| s.codec.clone()).unwrap_or_default(),
        resolution: first.map(|s| format!("{}x{}", s.width, s.height)).unwrap_or_default(),
        decode_size: decode_size.to_string(),
        decode_resolution: first
            .map(|s| format!("{}x{}", s.decode_width, s.decode_height))
            .unwrap_or_default(),
        dtype: a.dtype.clone(),
        size: a.size,
        batch: a.batch,
        seconds: secs,
        images_per_sec: images as f64 / secs,
        per_stream_fps: images as f64 / secs / a.streams as f64,
        latency_avg_ms: if lat.is_empty() {
            0.0
        } else {
            lat.iter().sum::<f64>() / lat.len() as f64
        },
        latency_p50_ms: pct(0.5),
        latency_p99_ms: pct(0.99),
        dropped,
        cpu_percent: if cpu_samples.is_empty() {
            0.0
        } else {
            cpu_samples.iter().sum::<f64>() / cpu_samples.len() as f64
        },
        rss_mb: rss,
        gpu,
        vram_delta_mib,
        profile,
        record_pre_s: a.record_pre,
        record_buffer_mib: after.streams.iter().map(|s| s.record_buffer_bytes).sum::<u64>() as f64
            / 1048576.0,
        record_buffer_packets: after.streams.iter().map(|s| s.record_buffer_packets).sum(),
    };
    if let Some(p) = &r.profile {
        print_profile(p, r.streams);
    }
    if a.markdown {
        println!(
            "| {} | {} {} | {} | {} | {:.0} | {:.1} | {:.1} / {:.1} | {:.0}% | {:.0} MB | {} |",
            r.streams,
            r.codec,
            r.resolution,
            r.decoders.join("+"),
            r.device,
            r.images_per_sec,
            r.per_stream_fps,
            r.latency_p50_ms,
            r.latency_p99_ms,
            r.cpu_percent,
            r.rss_mb,
            r.gpu.as_deref().unwrap_or("-")
        );
    } else {
        println!("{}", serde_json::to_string_pretty(&r)?);
    }
    if let Some(p) = a.json {
        std::fs::write(p, serde_json::to_string_pretty(&r)?)?;
    }
    Ok(())
}

/// Prints the `--profile` breakdown.
fn print_profile(p: &BenchProfile, streams: usize) {
    let o = &p.output;
    println!("Per-stage latency of delivered images ({} images):", o.total.count());
    println!(
        "  {:<11} {:>9} {:>9} {:>9} {:>9} {:>7}",
        "stage", "mean ms", "p50 ms", "p90 ms", "p99 ms", "share"
    );
    let sum: f64 = o.iter().iter().take(6).map(|(_, l)| l.mean_ms()).sum();
    for (name, l) in o.iter() {
        let share = match name {
            "release" | "total" => String::new(),
            _ if sum > 0.0 => format!("{:.0}%", l.mean_ms() / sum * 100.0),
            _ => String::new(),
        };
        println!(
            "  {:<11} {:>9.3} {:>9.3} {:>9.3} {:>9.3} {:>7}",
            name,
            l.mean_ms(),
            l.quantile_ms(0.5),
            l.quantile_ms(0.9),
            l.quantile_ms(0.99),
            share
        );
    }
    println!(
        "  (gate: receive to decoder; submit: decoder call; decode: reordering; preprocess: \
         into the batch, CUDA = enqueued; batch: fill/deadline wait; deliver: queue + GPU \
         fence; release: consumer hold; share: of the mean receive-to-delivery time)"
    );
    let s = &p.streams;
    if s.decode.count() > 0 {
        println!(
            "  all decoded frames ({}): gate {:.3} / submit {:.3} / decode {:.3} ms (p50)",
            s.decode.count(),
            s.gate.quantile_ms(0.5),
            s.submit.quantile_ms(0.5),
            s.decode.quantile_ms(0.5)
        );
    }
    let worst = o.iter().into_iter().take(6).max_by(|a, b| a.1.mean_ms().total_cmp(&b.1.mean_ms()));
    if let Some((name, l)) = worst.filter(|(_, l)| l.count() > 0) {
        println!("  most time: {name} ({:.3} ms mean per image)", l.mean_ms());
    }
    if !p.cpu_by_thread.is_empty() {
        let total: f64 = p.cpu_by_thread.iter().map(|x| x.1).sum();
        println!(
            "CPU by thread type ({total:.0}% of one core, {:.1}% per stream):",
            total / streams.max(1) as f64
        );
        for (k, v) in &p.cpu_by_thread {
            if *v >= 0.05 {
                let share = if total > 0.0 { v / total * 100.0 } else { 0.0 };
                println!("  {k:<44} {v:>6.1}%  ({share:.0}%)");
            }
        }
    }
}

/// Device memory in use on the first GPU (MiB, every process), if
/// nvidia-smi is available.
fn nvidia_smi_mib() -> Option<i64> {
    let out = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=memory.used", "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    String::from_utf8_lossy(&out.stdout).lines().next()?.trim().parse().ok()
}

/// GPU utilisation snapshot (`gpu%, dec%, MiB`) if nvidia-smi is available.
fn nvidia_smi() -> Option<String> {
    let out = std::process::Command::new("nvidia-smi")
        .args([
            "--query-gpu=utilization.gpu,utilization.decoder,memory.used",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout);
    let v: Vec<&str> = s.lines().next()?.split(',').map(str::trim).collect();
    (v.len() == 3).then(|| format!("gpu {}% / nvdec {}% / {} MiB", v[0], v[1], v[2]))
}

struct ClientArgs {
    count: usize,
    gpu: bool,
    upload: bool,
    quiet: bool,
    publish_test_boxes: bool,
}

/// `p`-th percentile of sorted values.
fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

fn client(output: &str, data: &str, token: Option<String>, a: &ClientArgs) -> Result<()> {
    let memory =
        if a.gpu { camtensor_client::Memory::Cuda } else { camtensor_client::Memory::Host };
    let opts = camtensor_client::ClientOptions { token, memory, ..Default::default() };
    let mut c = camtensor_client::Client::connect_with(data, output, &opts)
        .with_context(|| format!("connect to data plane {data}"))?;
    println!(
        "subscribed to '{}': {}x{} {:?}, up to {} per batch, {} memory",
        c.output,
        c.tensor.width,
        c.tensor.height,
        c.tensor.dtype,
        c.max_batch,
        match c.memory() {
            camtensor_client::Memory::Cuda => "GPU (CUDA IPC)",
            camtensor_client::Memory::Host => "host shared",
        }
    );
    if let Some(why) = c.fallback() {
        println!("GPU memory unavailable, using host memory: {why}");
    }
    // Host batches copied to the GPU (--upload) land here.
    let staging = if a.upload && c.memory() == camtensor_client::Memory::Host {
        let dev = camtensor_cuda::CudaDevice::get(0).context("--upload needs a CUDA device")?;
        let buf = camtensor_cuda::DeviceBuffer::alloc(&dev, c.slot_bytes())?;
        Some((camtensor_cuda::CudaStream::new(&dev)?, buf))
    } else {
        None
    };
    let (tw, th) = (c.tensor.width as f32, c.tensor.height as f32);
    // Announced -> usable on the GPU, and dequeued by the service -> usable.
    let (mut usable, mut end_to_end) = (Vec::new(), Vec::new());
    let (mut first, mut total_bytes): (Option<Instant>, usize) = (None, 0);
    for _ in 0..a.count {
        let mut b = c.recv()?;
        let announced = Instant::now();
        let first_batch = *first.get_or_insert(announced);
        if first_batch != announced {
            total_bytes += b.cuda().map_or(b.data().len(), |g| g.bytes);
        }
        let on_gpu = match (b.cuda(), &staging) {
            (Some(_), _) => true,
            (None, Some((stream, buf))) => {
                stream.upload(buf, 0, b.data())?;
                true
            }
            (None, None) => false,
        };
        let t = announced.elapsed().as_secs_f64() * 1e3;
        let now = camtensor::core::time::now_ns();
        if on_gpu {
            usable.push(t);
        }
        if let Some(d) = b.dequeued_ns {
            end_to_end.push(now.saturating_sub(d) as f64 / 1e6);
        }
        if !a.quiet {
            let lat: Vec<String> = b
                .items
                .iter()
                .filter(|i| i.valid)
                .map(|i| {
                    format!(
                        "{}:{:.1}ms",
                        i.meta.stream_id,
                        now.saturating_sub(i.meta.recv_time_ns) as f64 / 1e6
                    )
                })
                .collect();
            let bytes = b.cuda().map_or(b.data().len(), |g| g.bytes);
            println!(
                "batch #{:<5} {:?} {} {} bytes  [{}]",
                b.seq,
                b.shape,
                b.dtype,
                bytes,
                lat.join(" ")
            );
        }
        if a.publish_test_boxes {
            // A box covering the centre of the tensor.
            let bx = [tw * 0.25, th * 0.25, tw * 0.75, th * 0.75];
            for i in 0..b.items.len() {
                if b.items[i].valid {
                    let d = camtensor::Detection::new(bx, 1.0, "test");
                    b.publish(i, &[d])?;
                }
            }
        }
    }
    if let Some(t0) = first {
        let secs = t0.elapsed().as_secs_f64();
        println!(
            "received {} batches, {:.1} batches/s, {:.0} MB/s of tensor data",
            a.count,
            a.count.saturating_sub(1) as f64 / secs,
            total_bytes as f64 / secs / 1e6
        );
    }
    let on_gpu = !usable.is_empty();
    for (name, v) in [("announced -> on GPU", &mut usable), ("dequeued -> on GPU", &mut end_to_end)]
    {
        if v.is_empty() || !on_gpu {
            continue;
        }
        v.sort_by(f64::total_cmp);
        let mean = v.iter().sum::<f64>() / v.len() as f64;
        println!(
            "{name}: mean {mean:.3} ms, p50 {:.3} ms, p95 {:.3} ms ({} batches)",
            percentile(v, 0.5),
            percentile(v, 0.95),
            v.len()
        );
    }
    Ok(())
}
