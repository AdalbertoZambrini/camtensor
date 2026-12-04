//! # camtensor
//!
//! Camera streams to inference-ready tensors.
//!
//! camtensor connects to RTSP cameras (directly or through MediaMTX),
//! decodes them on NVDEC or the CPU, and writes each frame **once**, already
//! colour-converted, resized/letterboxed, normalised and laid out
//! (NCHW/NHWC, f32/f16/u8), straight into pooled batch tensors on the GPU or
//! in host memory. Optional compressed-domain motion gating skips decoding
//! static scenes, and the crop API turns detector keypoints into aligned
//! crops (boxes, affine warps, keypoint alignment) without leaving the GPU.
//!
//! ```no_run
//! use camtensor::{Engine, EngineConfig};
//!
//! let engine = Engine::new(EngineConfig::from_yaml(r#"
//! device: auto
//! outputs:
//!   detector:
//!     tensor: { width: 640, height: 640, dtype: f16, resize: letterbox, normalize: unit }
//!     batch: { max_size: 8, max_wait_ms: 15 }
//!     keep_frame: true
//! streams:
//!   - { id: cam1, url: "rtsp://127.0.0.1:8554/cam1", outputs: [detector], gating: { mode: auto } }
//! "#)?)?;
//!
//! for batch in engine.subscribe("detector")? {
//!     let t = batch.tensor(); // [N, 3, 640, 640] f16 on cuda:0 (or CPU)
//!     for item in batch.items() {
//!         let _box_in_source = item.meta.box_to_source([10.0, 20.0, 110.0, 220.0]);
//!     }
//!     # let _ = t;
//! }
//! # Ok::<(), camtensor::Error>(())
//! ```

#![warn(missing_docs)]

#[cfg(feature = "ffmpeg")]
mod capture;
mod device;
mod engine;
#[cfg(feature = "ffmpeg")]
mod filesrc;
mod image_stats;
mod mediamtx;
mod metadata;
pub mod metadata_ws;
#[cfg(feature = "mqtt")]
mod mqtt;
mod nvtx;
mod output;
pub mod profile;
mod record;
mod stats;
mod stream;
mod tensor;
pub mod track;

pub use camtensor_core::{
    self as core, Affine2, Backpressure, BatchConfig, Codec, ColorOrder, Coords, DType, DecodeSize,
    DecoderPref, Detection, Device, EngineConfig, Error, Frame, FrameMeta, GatingConfig,
    GatingMode, Interp, Keypoint, Layout, MediaMtxConfig, MetadataConfig, MetadataMessage,
    MqttConfig, Normalize, ObjectMeta, OutputConfig, PlaybackConfig, RecordConfig, RecordTriggers,
    Region, ResizeMode, Result, Roi, StreamConfig, StreamRecordConfig, TensorDesc, TensorSpec,
    TlsConfig, Transport,
};
/// ONVIF discovery and stream URI resolution (see [`discover_onvif`] and
/// `onvif://` stream URLs).
pub use camtensor_ingest::onvif;
pub use engine::{Engine, SnapshotOptions, Subscription};
pub use image_stats::ImageStats;
pub use metadata::{MetadataReceiver, PublishOptions, Published};
pub use metadata_ws::MetadataServerOptions;
pub use output::OutputStats;
pub use profile::{Latency, StageLatencies};
pub use record::{ClipFile, ClipHandle, ClipInfo};
pub use stats::{EngineStats, MetadataStats, StreamStats};
pub use tensor::{AlignedBuf, Batch, BatchItem, Tensor, TensorStorage};

/// Version of the camtensor crate.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Lists capture devices (webcams) as `(name, description)`, using the
/// platform's backend (`dshow`, `v4l2`, `avfoundation`) unless `backend` is
/// given. Use a name as `device:<name>` in a stream URL.
#[cfg(feature = "ffmpeg")]
pub fn list_capture_devices(backend: Option<&str>) -> Result<Vec<(String, String)>> {
    capture::list_devices(backend)
}

/// Finds ONVIF cameras with one WS-Discovery probe (blocking for
/// `opts.timeout`); with credentials, also reads every device's
/// information, profiles and RTSP URIs. Use a profile as
/// `onvif://user:pass@<address>/?profile=<token>`.
///
/// Must not be called from inside a tokio runtime; use
/// [`onvif::discover`] there.
pub fn discover_onvif(opts: &onvif::DiscoverOptions) -> Result<Vec<onvif::OnvifDevice>> {
    let rt =
        tokio::runtime::Builder::new_current_thread().enable_all().build().map_err(Error::Io)?;
    rt.block_on(onvif::discover(opts)).map_err(Error::Io)
}

/// Reports which optional backends are usable on this machine.
pub fn capabilities() -> Capabilities {
    Capabilities {
        cuda: cfg!(feature = "cuda") && cuda_available(),
        ffmpeg: cfg!(feature = "ffmpeg"),
        jpeg: cfg!(feature = "jpeg"),
        tls: cfg!(feature = "tls"),
        mqtt: cfg!(feature = "mqtt"),
    }
}

#[cfg(feature = "cuda")]
fn cuda_available() -> bool {
    camtensor_cuda::is_available()
}

#[cfg(not(feature = "cuda"))]
fn cuda_available() -> bool {
    false
}

/// Backends compiled in / available at runtime.
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct Capabilities {
    /// CUDA driver and NVDEC usable.
    pub cuda: bool,
    /// libavcodec support compiled in (the library is loaded on first use).
    pub ffmpeg: bool,
    /// Pure-Rust MJPEG decoder compiled in.
    pub jpeg: bool,
    /// RTSPS (`rtsps://`) support compiled in.
    pub tls: bool,
    /// MQTT metadata publishing compiled in.
    pub mqtt: bool,
}
