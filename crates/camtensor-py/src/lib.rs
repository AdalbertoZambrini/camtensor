//! Python bindings for camtensor (`import camtensor`).
//!
//! Tensors are exported zero-copy through DLPack (`torch.from_dlpack`,
//! `numpy.from_dlpack`, `cupy.from_dlpack`, ...), `__cuda_array_interface__`
//! and, for host tensors, the NumPy `__array_interface__`.

use std::time::Duration;

use pyo3::exceptions::{PyKeyError, PyRuntimeError, PyTimeoutError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

use camtensor::{
    Backpressure, BatchConfig, DType, DecodeSize, Device, Engine as RsEngine, EngineConfig, Error,
    Frame, FrameMeta, GatingConfig, GatingMode, MetadataServerOptions, OutputConfig,
    PlaybackConfig, PublishOptions, Region, Roi, SnapshotOptions, StreamConfig, StreamRecordConfig,
    Tensor as RsTensor, TensorSpec, TlsConfig,
};

mod client;
mod dlpack;
mod publish;
mod track;

fn to_py(e: Error) -> PyErr {
    match e {
        Error::Timeout => PyTimeoutError::new_err("timed out"),
        Error::NotFound(m) => PyKeyError::new_err(m),
        Error::Config(m) => PyValueError::new_err(m),
        other => PyRuntimeError::new_err(other.to_string()),
    }
}

/// A `timeout` argument in seconds: `None`, infinity and values too large
/// for a deadline wait forever (`None`), negative values do not wait, NaN
/// is an error.
fn timeout_arg(timeout: Option<f64>) -> PyResult<Option<Duration>> {
    match timeout {
        None => Ok(None),
        Some(s) if s.is_nan() => Err(PyValueError::new_err("timeout must be a number, not NaN")),
        Some(s) => Ok(Duration::try_from_secs_f64(s.max(0.0))
            .ok()
            .filter(|d| std::time::Instant::now().checked_add(*d).is_some())),
    }
}

/// The deadline of a `timeout` argument (see [`timeout_arg`]).
fn deadline_arg(timeout: Option<f64>) -> PyResult<Option<std::time::Instant>> {
    Ok(timeout_arg(timeout)?.and_then(|d| std::time::Instant::now().checked_add(d)))
}

/// A duration argument in seconds: negative values are zero, infinity and
/// huge values saturate, NaN is an error.
fn seconds_arg(seconds: f64, what: &str) -> PyResult<Duration> {
    if seconds.is_nan() {
        return Err(PyValueError::new_err(format!("{what} must be a number, not NaN")));
    }
    Ok(Duration::try_from_secs_f64(seconds.max(0.0)).unwrap_or(Duration::MAX))
}

fn from_py_json<T: serde::de::DeserializeOwned>(obj: &Bound<'_, PyAny>, what: &str) -> PyResult<T> {
    let json = obj.py().import("json")?.call_method1("dumps", (obj,))?;
    let s: String = json.extract()?;
    serde_norway::from_str(&s).map_err(|e| PyValueError::new_err(format!("invalid {what}: {e}")))
}

fn json_to_py<'py>(py: Python<'py>, v: &impl serde::Serialize) -> PyResult<Bound<'py, PyAny>> {
    let s = serde_json::to_string(v).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    py.import("json")?.call_method1("loads", (s,))
}

/// A camtensor engine: RTSP streams in, batches of tensors out.
#[pyclass(module = "camtensor._camtensor", name = "Engine", frozen, subclass)]
struct PyEngine {
    inner: RsEngine,
}

#[pymethods]
impl PyEngine {
    /// Create an engine.
    ///
    /// `config` may be `None`, a dict, a YAML/JSON string, or a path to a
    /// YAML/JSON file. `device` ("auto", "cpu", "cuda:0") overrides the
    /// configured device; `devices` (e.g. `["cuda:0", "cuda:1"]` or
    /// `["auto"]` for every GPU) enables multi-GPU placement.
    #[new]
    #[pyo3(signature = (config=None, device=None, devices=None))]
    fn new(
        py: Python<'_>,
        config: Option<&Bound<'_, PyAny>>,
        device: Option<&str>,
        devices: Option<Vec<String>>,
    ) -> PyResult<Self> {
        let mut cfg = match config {
            None => EngineConfig::default(),
            Some(obj) if obj.is_instance_of::<PyDict>() => {
                let c: EngineConfig = from_py_json(obj, "config")?;
                c
            }
            Some(obj) => {
                let s: String = obj.extract()?;
                let path = std::path::Path::new(&s);
                if !s.contains('\n') && path.is_file() {
                    EngineConfig::from_path(path).map_err(to_py)?
                } else {
                    EngineConfig::from_yaml(&s).map_err(to_py)?
                }
            }
        };
        if let Some(d) = device {
            cfg.device = d.parse().map_err(to_py)?;
        }
        if let Some(list) = devices {
            cfg.devices = list
                .iter()
                .map(|d| d.parse::<Device>())
                .collect::<Result<_, _>>()
                .map_err(to_py)?;
        }
        let inner = py.detach(|| RsEngine::new(cfg)).map_err(to_py)?;
        Ok(Self { inner })
    }

    /// Primary device ("cpu" or "cuda:N").
    #[getter]
    fn device(&self) -> String {
        self.inner.device().to_string()
    }

    /// Every device of the engine (several with multi-GPU).
    #[getter]
    fn devices(&self) -> Vec<String> {
        self.inner.devices().iter().map(ToString::to_string).collect()
    }

    /// Names of the outputs.
    #[getter]
    fn outputs(&self) -> Vec<String> {
        self.inner.outputs()
    }

    /// Ids of the running streams.
    #[getter]
    fn streams(&self) -> Vec<String> {
        self.inner.streams()
    }

    /// Add a named output (a tensor format + batching policy).
    #[pyo3(signature = (
        name, width=640, height=640, *, dtype="f32", layout="nchw", color="rgb",
        resize="letterbox", interp="bilinear", normalize=None, pad=None,
        batch=1, max_wait_ms=0, pad_to_max=false, keep_frame=false, max_fps=None,
        backpressure="drop_oldest", queue_depth=4, device=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn add_output(
        &self,
        name: &str,
        width: u32,
        height: u32,
        dtype: &str,
        layout: &str,
        color: &str,
        resize: &str,
        interp: &str,
        normalize: Option<&Bound<'_, PyAny>>,
        pad: Option<&Bound<'_, PyAny>>,
        batch: usize,
        max_wait_ms: u64,
        pad_to_max: bool,
        keep_frame: bool,
        max_fps: Option<f64>,
        backpressure: &str,
        queue_depth: usize,
        device: Option<&str>,
    ) -> PyResult<()> {
        let tensor =
            build_spec(width, height, dtype, layout, color, resize, interp, normalize, pad)?;
        let cfg = OutputConfig {
            tensor,
            batch: BatchConfig { max_size: batch, max_wait_ms, pad_to_max },
            max_fps,
            keep_frame,
            backpressure: parse_enum::<Backpressure>(backpressure, "backpressure")?,
            queue_depth,
            device: device.map(|d| d.parse::<Device>()).transpose().map_err(to_py)?,
        };
        self.inner.add_output(name, cfg).map_err(to_py)
    }

    /// Start consuming a camera (`rtsp://`, `rtsps://`,
    /// `onvif://user:pass@host/?profile=<token|index>`), a video file
    /// (`file:path`) or a capture device (`device:name`).
    ///
    /// `region=(x, y, w, h)` in normalised coordinates (0..1) restricts the
    /// outputs to that part of the frame. For files, `realtime` paces at the
    /// file's frame rate and `loop` restarts at the end. `decode_size`
    /// (`"full"`, `"auto"`, `"960x540"` or `{"max_width": 960}`) lets NVDEC
    /// decode at a smaller size; coordinates stay in camera pixels. `tls` (for
    /// `rtsps://`) is a dict `{"verify": bool, "ca": path, "fingerprint":
    /// sha256}`.
    #[pyo3(signature = (
        id, url, outputs, *, gating=None, transport="tcp", decoder=None, username=None,
        password=None, region=None, realtime=true, r#loop=true, device=None, decode_size=None,
        tls=None, record=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn add_stream(
        &self,
        py: Python<'_>,
        id: &str,
        url: &str,
        outputs: Vec<String>,
        gating: Option<&Bound<'_, PyAny>>,
        transport: &str,
        decoder: Option<&str>,
        username: Option<String>,
        password: Option<String>,
        region: Option<(f32, f32, f32, f32)>,
        realtime: bool,
        r#loop: bool,
        device: Option<&str>,
        decode_size: Option<&Bound<'_, PyAny>>,
        tls: Option<&Bound<'_, PyAny>>,
        record: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let record: Option<StreamRecordConfig> = match record {
            None => None,
            Some(r) => match r.extract::<bool>() {
                Ok(on) => Some(StreamRecordConfig { enabled: Some(on), ..Default::default() }),
                Err(_) => Some(from_py_json(r, "record")?),
            },
        };
        let decode_size: Option<DecodeSize> = match decode_size {
            None => None,
            Some(d) => match d.extract::<String>() {
                Ok(s) => Some(s.parse().map_err(to_py)?),
                Err(_) => Some(from_py_json(d, "decode_size")?),
            },
        };
        let tls: TlsConfig = match tls {
            None => TlsConfig::default(),
            Some(t) => from_py_json(t, "tls")?,
        };
        let gating = match gating {
            None => GatingConfig::default(),
            Some(g) if g.extract::<String>().is_ok() => GatingConfig {
                mode: parse_enum::<GatingMode>(&g.extract::<String>()?, "gating")?,
                ..Default::default()
            },
            Some(g) => from_py_json(g, "gating")?,
        };
        let cfg = StreamConfig {
            id: id.to_string(),
            url: url.to_string(),
            username,
            password,
            transport: parse_enum(transport, "transport")?,
            tls,
            outputs,
            gating,
            decoder: decoder.map(|d| parse_enum(d, "decoder")).transpose()?,
            region: region.map(|(x, y, w, h)| Region { x, y, w, h }),
            playback: PlaybackConfig { realtime, looped: r#loop },
            device: device.map(|d| d.parse::<Device>()).transpose().map_err(to_py)?,
            decode_size,
            record,
            ..Default::default()
        };
        py.detach(|| self.inner.add_stream(cfg)).map_err(to_py)
    }

    /// Record an event clip of `stream` without re-encoding: the pre-event
    /// buffer from the last keyframe at or before `now - pre`, then `post`
    /// seconds of live video (defaults: the stream's `record` settings).
    /// Returns a `Clip` at once; the MP4 and its JSON sidecar are written
    /// when the clip ends (`clip.wait()`). A trigger while a clip of the
    /// stream is recording extends it and returns the same clip.
    #[pyo3(signature = (stream, pre=None, post=None, reason="api"))]
    fn record_clip(
        &self,
        py: Python<'_>,
        stream: &str,
        pre: Option<f64>,
        post: Option<f64>,
        reason: &str,
    ) -> PyResult<PyClip> {
        let secs = |v: Option<f64>, what: &str| -> PyResult<Option<Duration>> {
            v.map(|s| {
                Duration::try_from_secs_f64(s)
                    .map_err(|_| PyValueError::new_err(format!("{what} must be >= 0 seconds")))
            })
            .transpose()
        };
        let (pre, post) = (secs(pre, "pre")?, secs(post, "post")?);
        let clip =
            py.detach(|| self.inner.record_clip(stream, pre, post, reason)).map_err(to_py)?;
        Ok(PyClip { inner: clip })
    }

    /// Finished clip files in the clips directory (newest first): dicts
    /// with `name`, `bytes`, `modified_ns`.
    fn list_clips<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let list = py.detach(|| self.inner.list_clips()).map_err(to_py)?;
        json_to_py(py, &list)
    }

    /// Directory where clips are written.
    #[getter]
    fn clips_dir(&self) -> String {
        self.inner.clips_dir().display().to_string()
    }

    /// Stop and remove a stream.
    fn remove_stream(&self, py: Python<'_>, id: &str) -> PyResult<()> {
        py.detach(|| self.inner.remove_stream(id)).map_err(to_py)
    }

    /// Bypass gating (decode everything) on a stream for `seconds`.
    fn force_active(&self, id: &str, seconds: f64) -> PyResult<()> {
        self.inner.force_active(id, seconds_arg(seconds, "seconds")?).map_err(to_py)
    }

    /// Wait for the next batch of `output`. Raises `TimeoutError` after
    /// `timeout` seconds (None waits forever, releasing the GIL).
    #[pyo3(signature = (output, timeout=None, device=None))]
    fn recv(
        &self,
        py: Python<'_>,
        output: &str,
        timeout: Option<f64>,
        device: Option<&str>,
    ) -> PyResult<PyBatch> {
        let device = device.map(|d| d.parse::<Device>()).transpose().map_err(to_py)?;
        let deadline = deadline_arg(timeout)?;
        loop {
            // Wake up periodically so Ctrl+C (KeyboardInterrupt) works.
            let mut wait = Duration::from_millis(200);
            if let Some(d) = deadline {
                wait = wait.min(d.saturating_duration_since(std::time::Instant::now()));
            }
            let got = py.detach(|| match device {
                Some(d) => self.inner.recv_on(output, d, Some(wait)),
                None => self.inner.recv(output, Some(wait)),
            });
            match got {
                Ok(b) => return Ok(PyBatch::from(b)),
                Err(Error::Timeout) => {
                    py.check_signals()?;
                    if deadline.is_some_and(|d| std::time::Instant::now() >= d) {
                        return Err(PyTimeoutError::new_err("no batch within timeout"));
                    }
                }
                Err(e) => return Err(to_py(e)),
            }
        }
    }

    /// Return the next batch if one is ready, else None.
    fn try_recv(&self, output: &str) -> PyResult<Option<PyBatch>> {
        Ok(self.inner.try_recv(output).map_err(to_py)?.map(PyBatch::from))
    }

    /// Iterate over the batches of `output` until the engine is closed.
    #[pyo3(signature = (output, device=None))]
    fn batches(slf: Py<Self>, output: String, device: Option<&str>) -> PyResult<PyBatchIter> {
        let device = device.map(|d| d.parse::<Device>()).transpose().map_err(to_py)?;
        Ok(PyBatchIter { engine: slf, output, device })
    }

    /// Extract crops of a kept frame as a tensor `[len(rois), ...]`.
    ///
    /// Each ROI is one of: `(x, y, w, h)` box, a dict `{"kind": "box", ...}`,
    /// `{"kind": "affine", "matrix": [6 floats]}` (OpenCV convention),
    /// `{"kind": "keypoints", "points": [[x, y] x 5]}`, or a 5x2 list of
    /// keypoints (aligned crop).
    #[pyo3(signature = (
        frame, rois, width=112, height=112, *, dtype="f32", layout="nchw", color="rgb",
        resize="stretch", interp="bilinear", normalize=None, pad=None, device=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn crop(
        &self,
        py: Python<'_>,
        frame: &PyFrame,
        rois: &Bound<'_, PyAny>,
        width: u32,
        height: u32,
        dtype: &str,
        layout: &str,
        color: &str,
        resize: &str,
        interp: &str,
        normalize: Option<&Bound<'_, PyAny>>,
        pad: Option<&Bound<'_, PyAny>>,
        device: Option<&str>,
    ) -> PyResult<PyTensor> {
        let spec = build_spec(width, height, dtype, layout, color, resize, interp, normalize, pad)?;
        let rois = parse_rois(rois)?;
        let device = device.map(|d| d.parse::<Device>()).transpose().map_err(to_py)?;
        let t = py.detach(|| self.inner.crop(&frame.inner, &rois, &spec, device)).map_err(to_py)?;
        Ok(PyTensor { inner: t })
    }

    /// Encode a kept frame (or a region of it, in pixels) as JPEG bytes.
    ///
    /// `width`/`height` resize the result (one of them keeps the aspect
    /// ratio). Conversion runs on the GPU when the frame lives there.
    #[pyo3(signature = (frame, *, region=None, width=None, height=None, quality=90))]
    fn snapshot<'py>(
        &self,
        py: Python<'py>,
        frame: &PyFrame,
        region: Option<(f32, f32, f32, f32)>,
        width: Option<u32>,
        height: Option<u32>,
        quality: u8,
    ) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
        let opts = SnapshotOptions {
            region: region.map(|(x, y, w, h)| [x, y, w, h]),
            width,
            height,
            quality,
        };
        let jpeg = py.detach(|| self.inner.snapshot(&frame.inner, &opts)).map_err(to_py)?;
        Ok(pyo3::types::PyBytes::new(py, &jpeg))
    }

    /// Publish the results of a model for the frame `meta` (an `Item` of a
    /// batch, or its metadata as a dict).
    ///
    /// `objects` may be a list of dicts (`{"box": [x1, y1, x2, y2],
    /// "score", "class", "class_id", "track_id", "keypoints", "attributes"}`),
    /// an array `[N, 4..7]` (`x1, y1, x2, y2[, score[, class_id[,
    /// track_id]]]`, e.g. a NumPy or torch tensor), a
    /// `supervision.Detections`, an Ultralytics `Results` / `Boxes`
    /// (not `boxes.data`, whose tracked rows are `x1 y1 x2 y2 id conf cls`),
    /// or a `TrackResult` of `Tracker.update` (its confirmed tracks with
    /// their ids; `labels` may then map class ids to names). Per-object
    /// arrays (`boxes`, `scores`,
    /// `class_ids`, `labels`, `track_ids`, `keypoints` `[N, K, 2|3]`,
    /// `attributes`) can be given instead or in addition.
    ///
    /// Coordinates are tensor pixels by default (`coords="source"` for
    /// source pixels, `"normalized"` for 0..1); boxes are `xyxy` unless
    /// `box_format` is `"xywh"` or `"cxcywh"`. They are converted to
    /// normalised source coordinates and sent to every metadata subscriber
    /// (WebSocket, MQTT, `subscribe_metadata`). Never blocks.
    #[pyo3(signature = (
        meta, objects=None, *, boxes=None, scores=None, class_ids=None, labels=None,
        track_ids=None, keypoints=None, attributes=None, coords="tensor", box_format="xyxy",
        extra=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn publish(
        &self,
        meta: &Bound<'_, PyAny>,
        objects: Option<&Bound<'_, PyAny>>,
        boxes: Option<&Bound<'_, PyAny>>,
        scores: Option<&Bound<'_, PyAny>>,
        class_ids: Option<&Bound<'_, PyAny>>,
        labels: Option<&Bound<'_, PyAny>>,
        track_ids: Option<&Bound<'_, PyAny>>,
        keypoints: Option<&Bound<'_, PyAny>>,
        attributes: Option<&Bound<'_, PyAny>>,
        coords: &str,
        box_format: &str,
        extra: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let meta: FrameMeta = match meta.cast::<PyItem>() {
            Ok(item) => item.get().inner.meta.clone(),
            Err(_) if meta.is_instance_of::<PyDict>() => publish::from_json(meta, "meta")?,
            Err(_) => return Err(PyValueError::new_err("meta must be an Item or a dict")),
        };
        // Tracker results: confirmed tracks with ids, in source pixels.
        if let Some(r) = objects.and_then(|o| o.cast::<track::PyTrackResult>().ok()) {
            let r = r.get();
            let mut objects = r.update.to_detections(Some(&r.dets));
            if let Some(l) = labels.filter(|l| !l.is_none()) {
                // One label per class id ({id: name} or a list indexed by id).
                for d in &mut objects {
                    if let Some(c) = d.class_id {
                        let name = l.get_item(c).ok().filter(|n| !n.is_none());
                        d.label = name.map(|n| n.str().map(|s| s.to_string())).transpose()?;
                    }
                }
            }
            let opts = PublishOptions {
                coords: camtensor::Coords::Source,
                extra: match extra {
                    Some(e) if !e.is_none() => publish::from_json(e, "extra")?,
                    _ => serde_json::Value::Null,
                },
            };
            return self.inner.publish_with(&meta, &objects, &opts).map_err(to_py);
        }
        let arrays =
            publish::Arrays { boxes, scores, class_ids, labels, track_ids, keypoints, attributes };
        let objects = publish::detections(objects, &arrays, box_format)?;
        let opts = PublishOptions {
            coords: parse_enum(coords, "coords")?,
            extra: match extra {
                Some(e) if !e.is_none() => publish::from_json(e, "extra")?,
                _ => serde_json::Value::Null,
            },
        };
        self.inner.publish_with(&meta, &objects, &opts).map_err(to_py)
    }

    /// Start a WebSocket server streaming published metadata (endpoints
    /// `/v1/metadata` and `/v1/streams/{id}/metadata`); returns the bound
    /// address (`listen` may use port 0). A non-loopback address needs a
    /// `token` unless `insecure=True`.
    #[pyo3(signature = (listen="127.0.0.1:7072", *, token=None, insecure=false))]
    fn serve_metadata(
        &self,
        py: Python<'_>,
        listen: &str,
        token: Option<String>,
        insecure: bool,
    ) -> PyResult<String> {
        let opts = MetadataServerOptions { token, insecure };
        let addr = py.detach(|| self.inner.serve_metadata(listen, opts)).map_err(to_py)?;
        Ok(addr.to_string())
    }

    /// Receive published metadata in this process (e.g. to forward it
    /// elsewhere); `streams` limits it to some stream ids.
    #[pyo3(signature = (streams=None))]
    fn subscribe_metadata(&self, streams: Option<Vec<String>>) -> PyMetadataSubscription {
        let refs: Option<Vec<&str>> =
            streams.as_ref().map(|v| v.iter().map(String::as_str).collect());
        let rx = self.inner.subscribe_metadata(refs.as_deref());
        PyMetadataSubscription { rx: std::sync::Mutex::new(rx) }
    }

    /// Runtime statistics as a dict.
    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        json_to_py(py, &self.inner.stats())
    }

    /// Runtime statistics in Prometheus text format.
    fn prometheus(&self) -> String {
        self.inner.stats().to_prometheus()
    }

    /// Current configuration as a dict.
    fn config<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        json_to_py(py, &self.inner.config())
    }

    /// Stop every stream and wake up consumers.
    fn close(&self, py: Python<'_>) {
        py.detach(|| self.inner.shutdown());
    }

    fn __enter__(slf: Py<Self>) -> Py<Self> {
        slf
    }

    #[pyo3(signature = (*_args))]
    fn __exit__(&self, py: Python<'_>, _args: &Bound<'_, PyTuple>) {
        self.close(py);
    }

    fn __repr__(&self) -> String {
        format!(
            "Engine(device={}, outputs={:?}, streams={:?})",
            self.inner.device(),
            self.inner.outputs(),
            self.inner.streams()
        )
    }
}

/// An event clip being recorded (from `Engine.record_clip`).
#[pyclass(module = "camtensor._camtensor", name = "Clip", frozen)]
struct PyClip {
    inner: camtensor::ClipHandle,
}

#[pymethods]
impl PyClip {
    /// Clip name (file stem).
    #[getter]
    fn name(&self) -> &str {
        self.inner.name()
    }

    /// Stream id.
    #[getter]
    fn stream(&self) -> &str {
        self.inner.stream()
    }

    /// Path of the (first) MP4 file; it exists once the clip is done.
    #[getter]
    fn path(&self) -> String {
        self.inner.path().display().to_string()
    }

    /// Path of the JSON sidecar.
    #[getter]
    fn sidecar_path(&self) -> String {
        self.inner.sidecar_path().display().to_string()
    }

    /// MP4 files written so far (several after a reconnect or a resolution
    /// change).
    #[getter]
    fn files(&self) -> Vec<String> {
        self.inner.files().iter().map(|p| p.display().to_string()).collect()
    }

    /// `True` once every file is written.
    #[getter]
    fn done(&self) -> bool {
        self.inner.is_done()
    }

    /// Wait until the clip is written (`timeout` in seconds, `None` waits
    /// forever, releasing the GIL); returns its summary as a dict.
    #[pyo3(signature = (timeout=None))]
    fn wait<'py>(&self, py: Python<'py>, timeout: Option<f64>) -> PyResult<Bound<'py, PyAny>> {
        let t = timeout_arg(timeout)?;
        let info = py.detach(|| self.inner.wait(t)).map_err(to_py)?;
        json_to_py(py, &info)
    }

    /// The summary once the clip is done, else `None`.
    fn info<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        self.inner.info().map(|i| json_to_py(py, &i)).transpose()
    }

    fn __repr__(&self) -> String {
        format!(
            "Clip(name={:?}, stream={:?}, done={})",
            self.inner.name(),
            self.inner.stream(),
            self.inner.is_done()
        )
    }
}

/// Published metadata messages (dicts), from `Engine.subscribe_metadata`.
#[pyclass(module = "camtensor._camtensor", name = "MetadataSubscription", frozen)]
struct PyMetadataSubscription {
    rx: std::sync::Mutex<camtensor::MetadataReceiver>,
}

#[pymethods]
impl PyMetadataSubscription {
    /// Wait for the next message (a dict). Raises `TimeoutError` after
    /// `timeout` seconds; `RuntimeError` once the engine is closed.
    #[pyo3(signature = (timeout=None))]
    fn recv<'py>(&self, py: Python<'py>, timeout: Option<f64>) -> PyResult<Bound<'py, PyAny>> {
        let deadline = deadline_arg(timeout)?;
        loop {
            let mut wait = Duration::from_millis(200);
            if let Some(d) = deadline {
                wait = wait.min(d.saturating_duration_since(std::time::Instant::now()));
            }
            let got = py.detach(|| {
                let mut rx = self.rx.lock().unwrap_or_else(|p| p.into_inner());
                rx.recv_timeout(Some(wait))
            });
            match got {
                Ok(p) => return py.import("json")?.call_method1("loads", (&*p.json,)),
                Err(Error::Timeout) => {
                    py.check_signals()?;
                    if deadline.is_some_and(|d| std::time::Instant::now() >= d) {
                        return Err(PyTimeoutError::new_err("no metadata within timeout"));
                    }
                }
                Err(e) => return Err(to_py(e)),
            }
        }
    }

    /// Messages skipped because this subscription fell behind.
    #[getter]
    fn lost(&self) -> u64 {
        self.rx.lock().unwrap_or_else(|p| p.into_inner()).lost()
    }

    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        match self.recv(py, None) {
            Ok(v) => Ok(Some(v)),
            Err(e) if e.is_instance_of::<PyRuntimeError>(py) => Ok(None),
            Err(e) => Err(e),
        }
    }
}

#[pyclass(module = "camtensor._camtensor", name = "BatchIterator")]
struct PyBatchIter {
    engine: Py<PyEngine>,
    output: String,
    device: Option<Device>,
}

#[pymethods]
impl PyBatchIter {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(&self, py: Python<'_>) -> PyResult<Option<PyBatch>> {
        let engine = self.engine.get();
        loop {
            let wait = Some(Duration::from_millis(200));
            let got = py.detach(|| match self.device {
                Some(d) => engine.inner.recv_on(&self.output, d, wait),
                None => engine.inner.recv(&self.output, wait),
            });
            match got {
                Ok(b) => return Ok(Some(PyBatch::from(b))),
                Err(Error::Timeout) => py.check_signals()?,
                Err(Error::Closed) => return Ok(None),
                Err(e) => return Err(to_py(e)),
            }
        }
    }
}

/// A batch of preprocessed images. Supports `torch.from_dlpack(batch)`.
#[pyclass(module = "camtensor._camtensor", name = "Batch", frozen)]
struct PyBatch {
    inner: camtensor::Batch,
}

impl From<camtensor::Batch> for PyBatch {
    fn from(inner: camtensor::Batch) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyBatch {
    /// The batch tensor.
    #[getter]
    fn tensor(&self) -> PyTensor {
        PyTensor { inner: self.inner.tensor().clone() }
    }

    /// Output name.
    #[getter]
    fn output(&self) -> &str {
        self.inner.output()
    }

    /// Batch counter.
    #[getter]
    fn seq(&self) -> u64 {
        self.inner.seq()
    }

    /// Per-slot metadata.
    #[getter]
    fn items(&self) -> Vec<PyItem> {
        self.inner.items().iter().map(|i| PyItem { inner: i.clone() }).collect()
    }

    /// Number of valid (non-padding) slots.
    #[getter]
    fn valid_count(&self) -> usize {
        self.inner.valid_count()
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn __getitem__(&self, i: isize) -> PyResult<PyItem> {
        let n = self.inner.len() as isize;
        let idx = if i < 0 { n + i } else { i };
        if idx < 0 || idx >= n {
            return Err(pyo3::exceptions::PyIndexError::new_err("batch index out of range"));
        }
        Ok(PyItem { inner: self.inner.items()[idx as usize].clone() })
    }

    #[pyo3(signature = (*, stream=None, max_version=None, dl_device=None, copy=None))]
    fn __dlpack__<'py>(
        &self,
        py: Python<'py>,
        stream: Option<&Bound<'py, PyAny>>,
        max_version: Option<&Bound<'py, PyAny>>,
        dl_device: Option<&Bound<'py, PyAny>>,
        copy: Option<bool>,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.tensor().__dlpack__(py, stream, max_version, dl_device, copy)
    }

    fn __dlpack_device__(&self) -> (i32, i32) {
        self.tensor().__dlpack_device__()
    }

    /// Copy (or view, for host tensors) as a NumPy array.
    fn numpy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let t = Bound::new(py, self.tensor())?;
        PyTensor::numpy(&t, py)
    }

    fn __repr__(&self) -> String {
        let t = self.inner.tensor();
        format!(
            "Batch(output={:?}, len={}, valid={}, shape={:?}, dtype={:?}, device={})",
            self.inner.output(),
            self.inner.len(),
            self.inner.valid_count(),
            t.shape(),
            t.dtype(),
            t.device()
        )
    }
}

/// Metadata of one batch slot.
#[pyclass(module = "camtensor._camtensor", name = "Item", frozen)]
struct PyItem {
    inner: camtensor::BatchItem,
}

#[pymethods]
impl PyItem {
    #[getter]
    fn stream_id(&self) -> &str {
        &self.inner.meta.stream_id
    }
    #[getter]
    fn valid(&self) -> bool {
        self.inner.valid
    }
    #[getter]
    fn seq(&self) -> u64 {
        self.inner.meta.seq
    }
    #[getter]
    fn pts(&self) -> i64 {
        self.inner.meta.pts
    }
    #[getter]
    fn keyframe(&self) -> bool {
        self.inner.meta.keyframe
    }
    #[getter]
    fn src_width(&self) -> u32 {
        self.inner.meta.src_width
    }
    #[getter]
    fn src_height(&self) -> u32 {
        self.inner.meta.src_height
    }
    /// Continuous dst_from_src affine `(a, b, c, d, e, f)`.
    #[getter]
    fn transform(&self) -> [f32; 6] {
        self.inner.meta.transform.0
    }
    #[getter]
    fn capture_time_ns(&self) -> Option<u64> {
        self.inner.meta.capture_time_ns
    }
    /// RTP timestamp of the frame (RTSP sources), as sent by the server.
    #[getter]
    fn rtp_timestamp(&self) -> Option<u32> {
        self.inner.meta.rtp_timestamp
    }
    /// The full metadata as a dict (what `Engine.publish` accepts as `meta`).
    #[getter]
    fn meta<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        json_to_py(py, &self.inner.meta)
    }
    #[getter]
    fn recv_time_ns(&self) -> u64 {
        self.inner.meta.recv_time_ns
    }
    #[getter]
    fn ready_time_ns(&self) -> u64 {
        self.inner.meta.ready_time_ns
    }
    #[getter]
    fn latency_ms(&self) -> f64 {
        self.inner.meta.latency_ms()
    }
    #[getter]
    fn dropped_since_last(&self) -> u64 {
        self.inner.meta.dropped_since_last
    }
    /// The full-resolution frame (outputs with `keep_frame=True`).
    #[getter]
    fn frame(&self) -> Option<PyFrame> {
        self.inner.frame.clone().map(|inner| PyFrame { inner })
    }
    /// Map a point from tensor pixels to source pixels.
    fn to_source(&self, x: f32, y: f32) -> (f32, f32) {
        self.inner.meta.to_source(x, y)
    }
    /// Map a box `(x1, y1, x2, y2)` from tensor pixels to source pixels.
    /// The parameter is named `box` in Python (as in the stub), so
    /// `item.box_to_source(box=...)` works too.
    fn box_to_source(&self, r#box: [f32; 4]) -> [f32; 4] {
        self.inner.meta.box_to_source(r#box)
    }
    /// Map many boxes (list of `(x1, y1, x2, y2)`).
    fn boxes_to_source(&self, boxes: Vec<[f32; 4]>) -> Vec<[f32; 4]> {
        boxes.into_iter().map(|b| self.inner.meta.box_to_source(b)).collect()
    }
    fn __repr__(&self) -> String {
        let m = &self.inner.meta;
        format!(
            "Item(stream={:?}, seq={}, pts={}, src={}x{}, valid={}, latency_ms={:.2})",
            &*m.stream_id,
            m.seq,
            m.pts,
            m.src_width,
            m.src_height,
            self.inner.valid,
            m.latency_ms()
        )
    }
}

/// A decoded full-resolution frame (opaque; pass it to `Engine.crop`).
#[pyclass(module = "camtensor._camtensor", name = "Frame", frozen)]
struct PyFrame {
    inner: Frame,
}

#[pymethods]
impl PyFrame {
    #[getter]
    fn width(&self) -> u32 {
        self.inner.desc.width
    }
    #[getter]
    fn height(&self) -> u32 {
        self.inner.desc.height
    }
    /// Width of the camera picture in source pixels (the coordinate system
    /// of `Engine.crop` regions). Differs from `width` when the stream was
    /// scaled while decoding (`decode_size`).
    #[getter]
    fn source_width(&self) -> u32 {
        self.inner.source_size().0
    }
    /// Height of the camera picture in source pixels.
    #[getter]
    fn source_height(&self) -> u32 {
        self.inner.source_size().1
    }
    #[getter]
    fn format(&self) -> String {
        format!("{:?}", self.inner.desc.format).to_lowercase()
    }
    #[getter]
    fn device(&self) -> &'static str {
        if self.inner.is_device() { "cuda" } else { "cpu" }
    }
    #[getter]
    fn pts(&self) -> i64 {
        self.inner.pts
    }
    fn __repr__(&self) -> String {
        format!("Frame({}x{}, {}, {})", self.width(), self.height(), self.format(), self.device())
    }
}

/// A dense tensor on the CPU or a CUDA device (zero-copy via DLPack).
#[pyclass(module = "camtensor._camtensor", name = "Tensor", frozen)]
struct PyTensor {
    inner: RsTensor,
}

fn dtype_str(d: DType) -> &'static str {
    match d {
        DType::U8 => "uint8",
        DType::F16 => "float16",
        DType::F32 => "float32",
    }
}

fn typestr(d: DType) -> &'static str {
    match d {
        DType::U8 => "|u1",
        DType::F16 => "<f2",
        DType::F32 => "<f4",
    }
}

#[pymethods]
impl PyTensor {
    #[getter]
    fn shape(&self) -> Vec<usize> {
        self.inner.shape().to_vec()
    }
    #[getter]
    fn dtype(&self) -> &'static str {
        dtype_str(self.inner.dtype())
    }
    #[getter]
    fn device(&self) -> String {
        self.inner.device().to_string()
    }
    #[getter]
    fn data_ptr(&self) -> u64 {
        self.inner.data_ptr()
    }
    #[getter]
    fn nbytes(&self) -> usize {
        self.inner.byte_len()
    }

    #[pyo3(signature = (*, stream=None, max_version=None, dl_device=None, copy=None))]
    fn __dlpack__<'py>(
        &self,
        py: Python<'py>,
        stream: Option<&Bound<'py, PyAny>>,
        max_version: Option<&Bound<'py, PyAny>>,
        dl_device: Option<&Bound<'py, PyAny>>,
        copy: Option<bool>,
    ) -> PyResult<Bound<'py, PyAny>> {
        // Tensors are fully written (stream-synchronised) before delivery,
        // so the consumer stream needs no extra synchronisation.
        let _ = (stream, dl_device);
        if copy == Some(true) {
            return Err(pyo3::exceptions::PyBufferError::new_err("copy=True is not supported"));
        }
        let versioned = match max_version {
            Some(v) if !v.is_none() => {
                let (major, _minor): (u32, u32) = v.extract()?;
                major >= 1
            }
            _ => false,
        };
        dlpack::export(py, &self.inner, versioned)
    }

    fn __dlpack_device__(&self) -> (i32, i32) {
        dlpack::device(&self.inner)
    }

    /// NumPy array interface (host tensors only).
    #[getter]
    fn __array_interface__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        if self.inner.device().is_cuda() {
            return Err(pyo3::exceptions::PyAttributeError::new_err(
                "device tensor: use __cuda_array_interface__ or DLPack",
            ));
        }
        self.interface(py, 3)
    }

    /// CUDA array interface (device tensors only; Numba, CuPy).
    #[getter]
    fn __cuda_array_interface__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        if !self.inner.device().is_cuda() {
            return Err(pyo3::exceptions::PyAttributeError::new_err("host tensor"));
        }
        let d = self.interface(py, 3)?;
        d.set_item("stream", py.None())?;
        Ok(d)
    }

    /// View (host) or copy (device, needs the optional CPU fallback) as NumPy.
    fn numpy<'py>(slf: &Bound<'py, Self>, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        if slf.get().inner.device().is_cuda() {
            return Err(PyRuntimeError::new_err(
                "device tensor: use torch.from_dlpack / cupy.from_dlpack, or an output with device='cpu'",
            ));
        }
        py.import("numpy")?.call_method1("asarray", (slf,))
    }

    fn __repr__(&self) -> String {
        format!(
            "Tensor(shape={:?}, dtype={}, device={})",
            self.inner.shape(),
            dtype_str(self.inner.dtype()),
            self.inner.device()
        )
    }
}

impl PyTensor {
    fn interface<'py>(&self, py: Python<'py>, version: u32) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("shape", PyTuple::new(py, self.inner.shape())?)?;
        d.set_item("typestr", typestr(self.inner.dtype()))?;
        d.set_item("data", (self.inner.data_ptr(), false))?;
        d.set_item("version", version)?;
        d.set_item("strides", py.None())?;
        Ok(d)
    }
}

#[allow(clippy::too_many_arguments)]
fn build_spec(
    width: u32,
    height: u32,
    dtype: &str,
    layout: &str,
    color: &str,
    resize: &str,
    interp: &str,
    normalize: Option<&Bound<'_, PyAny>>,
    pad: Option<&Bound<'_, PyAny>>,
) -> PyResult<TensorSpec> {
    let mut spec = TensorSpec {
        width,
        height,
        dtype: parse_enum(dtype, "dtype")?,
        layout: parse_enum(layout, "layout")?,
        color: parse_enum(color, "color")?,
        resize: parse_enum(resize, "resize")?,
        interp: parse_enum(interp, "interp")?,
        ..Default::default()
    };
    if let Some(n) = normalize {
        spec.normalize = from_py_json(n, "normalize")?;
    }
    if let Some(p) = pad {
        spec.pad = match p.extract::<f32>() {
            Ok(v) => [v; 3],
            Err(_) => p.extract::<[f32; 3]>()?,
        };
    }
    spec.validate().map_err(to_py)?;
    Ok(spec)
}

fn parse_enum<T: serde::de::DeserializeOwned>(s: &str, what: &str) -> PyResult<T> {
    let norm = match s.to_ascii_lowercase().as_str() {
        "float32" => "f32".to_string(),
        "float16" | "half" => "f16".to_string(),
        "uint8" => "u8".to_string(),
        "nvdec" | "gpu" if what == "decoder" => "nvdec".to_string(),
        other => other.replace('-', "_"),
    };
    serde_norway::from_str::<T>(&norm)
        .map_err(|_| PyValueError::new_err(format!("invalid {what}: {s:?}")))
}

fn parse_rois(obj: &Bound<'_, PyAny>) -> PyResult<Vec<Roi>> {
    let list = obj.cast::<PyList>().map_err(|_| PyValueError::new_err("rois must be a list"))?;
    let mut out = Vec::with_capacity(list.len());
    for item in list.iter() {
        if item.is_instance_of::<PyDict>() {
            out.push(from_py_json::<Roi>(&item, "roi")?);
        } else if let Ok(b) = item.extract::<[f32; 4]>() {
            out.push(Roi::Box { x: b[0], y: b[1], w: b[2], h: b[3] });
        } else if let Ok(points) = item.extract::<[[f32; 2]; 5]>() {
            out.push(Roi::Keypoints { points });
        } else if let Ok(m) = item.extract::<[f32; 6]>() {
            out.push(Roi::Affine { matrix: m });
        } else {
            return Err(PyValueError::new_err(
                "roi must be (x, y, w, h), 5x2 keypoints, 6 affine values or a dict",
            ));
        }
    }
    Ok(out)
}

/// Version of the native extension.
#[pyfunction]
fn version() -> &'static str {
    camtensor::VERSION
}

/// Capture devices (webcams) as a list of `(name, description)`; use
/// `"device:" + name` (dshow on Windows: the description) as a stream URL.
#[pyfunction]
#[pyo3(signature = (backend=None))]
fn list_devices(backend: Option<&str>) -> PyResult<Vec<(String, String)>> {
    camtensor::list_capture_devices(backend).map_err(to_py)
}

/// Find ONVIF cameras with one WS-Discovery probe and wait `timeout`
/// seconds for answers. With `user`/`password`, every device is also
/// queried for its information, profiles and RTSP URIs. `targets` (list of
/// `"host"` or `"host:port"`) sends the probe to those addresses instead of
/// the multicast group. `allow_basic_over_http` lets devices that only
/// accept HTTP Basic receive the password in clear text. Returns a list of
/// dicts.
#[pyfunction]
#[pyo3(signature = (timeout=3.0, user=None, password=None, targets=None, bind=None, allow_basic_over_http=false))]
fn discover_onvif<'py>(
    py: Python<'py>,
    timeout: f64,
    user: Option<String>,
    password: Option<String>,
    targets: Option<Vec<String>>,
    bind: Option<&str>,
    allow_basic_over_http: bool,
) -> PyResult<Bound<'py, PyAny>> {
    use std::net::{IpAddr, SocketAddr, ToSocketAddrs};
    if !timeout.is_finite() || timeout <= 0.0 || timeout > 600.0 {
        return Err(PyValueError::new_err("timeout must be in (0, 600] seconds"));
    }
    let mut addrs = Vec::new();
    for t in targets.unwrap_or_default() {
        let addr = if let Ok(sa) = t.parse::<SocketAddr>() {
            Some(sa)
        } else if let Ok(ip) = t.trim_matches(['[', ']']).parse::<IpAddr>() {
            Some(SocketAddr::new(ip, 3702))
        } else if t.contains(':') {
            t.to_socket_addrs().ok().and_then(|mut a| a.next())
        } else {
            (t.as_str(), 3702).to_socket_addrs().ok().and_then(|mut a| a.next())
        };
        addrs.push(addr.ok_or_else(|| PyValueError::new_err(format!("invalid target {t:?}")))?);
    }
    let bind = bind
        .map(|b| {
            b.parse::<IpAddr>().map_err(|_| PyValueError::new_err(format!("invalid bind {b:?}")))
        })
        .transpose()?;
    let opts = camtensor::onvif::DiscoverOptions {
        timeout: Duration::from_secs_f64(timeout),
        username: user,
        password,
        bind,
        targets: addrs,
        allow_basic_over_http,
    };
    let devices = py.detach(|| camtensor::discover_onvif(&opts)).map_err(to_py)?;
    json_to_py(py, &devices)
}

/// Which optional backends are available on this machine.
#[pyfunction]
fn capabilities<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
    json_to_py(py, &camtensor::capabilities())
}

/// Python module definition.
///
/// `gil_used = false`: the module is safe without the GIL (free-threaded
/// CPython 3.14t+). The engine is `Send + Sync`, exposed objects are frozen
/// (immutable) or guarded by PyO3, and every blocking call releases the
/// thread state.
#[pymodule(gil_used = false)]
fn _camtensor(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyEngine>()?;
    m.add_class::<PyBatch>()?;
    m.add_class::<PyBatchIter>()?;
    m.add_class::<PyMetadataSubscription>()?;
    m.add_class::<PyClip>()?;
    m.add_class::<PyItem>()?;
    m.add_class::<PyFrame>()?;
    m.add_class::<PyTensor>()?;
    m.add_class::<client::PyServiceClient>()?;
    m.add_class::<client::PyRemoteBatch>()?;
    m.add_class::<track::PyTracker>()?;
    m.add_class::<track::PyTrackResult>()?;
    m.add_class::<track::PyTrack>()?;
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(capabilities, m)?)?;
    m.add_function(wrap_pyfunction!(list_devices, m)?)?;
    m.add_function(wrap_pyfunction!(discover_onvif, m)?)?;
    m.add("__version__", camtensor::VERSION)?;
    Ok(())
}
