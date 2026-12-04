//! Core types shared by every camtensor crate.
//!
//! This crate defines the *output contract* (what a consumer receives), the
//! configuration schema, the encoded-packet and decoded-frame types that flow
//! between the ingest, decode and preprocess stages, and small geometry helpers
//! (letterbox transforms, affine warps, keypoint alignment).
//!
//! It has no heavy dependencies and no `unsafe` code.

#![forbid(unsafe_code)]

pub mod auth;
pub mod codec;
pub mod config;
pub mod decode_size;
pub mod error;
pub mod frame;
pub mod geometry;
pub mod meta;
pub mod metadata;
pub mod record;
pub mod redact;
pub mod tensor;
pub mod time;

pub use codec::{Codec, EncodedPacket, StreamParams};
pub use config::{
    Backpressure, BatchConfig, CaptureConfig, DecoderPref, EngineConfig, GatingConfig, GatingMode,
    MediaMtxConfig, MetadataConfig, MqttConfig, OutputConfig, PlaybackConfig, Region, SourceKind,
    StreamConfig, TlsConfig, Transport,
};
pub use decode_size::{DecodePolicy, DecodeSize};
pub use error::{Error, Result};
pub use frame::{
    ColorMatrix, ColorRange, ColorSpec, DeviceMemory, Frame, FrameData, FrameDesc, PixelFormat,
    PlaneDesc,
};
pub use geometry::{Affine2, KEYPOINT_TEMPLATE_112, Roi};
pub use meta::FrameMeta;
pub use metadata::{Coords, Detection, Keypoint, MetadataMessage, ObjectMeta};
pub use record::{ByteSize, RecordConfig, RecordTriggers, Seconds, StreamRecordConfig};
pub use tensor::{
    ColorOrder, DType, Device, Interp, Layout, Normalize, ResizeMode, TensorDesc, TensorSpec,
};
