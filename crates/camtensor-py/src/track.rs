//! Python bindings of the tracker (`camtensor.Tracker`, `TrackResult`,
//! `Track`).

use std::sync::{Arc, Mutex};

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use camtensor::track::{Track, TrackDetection, TrackUpdate, Tracker, TrackerConfig};
use camtensor::{BatchItem, Coords, Keypoint};

use super::{PyBatch, PyEngine, PyItem, json_to_py, parse_enum, publish, to_py};

/// Multi-object tracker (ByteTrack-style, one state per stream).
///
/// ```python
/// tracker = ct.Tracker(eng, name="objects")
/// for batch in eng.batches("det"):
///     dets = detector(batch)                        # per item: boxes, scores
///     results = tracker.update(batch, [d.boxes for d in dets], [d.scores for d in dets],
///                              classes=[d.classes for d in dets])
///     for item, r in zip(batch.items, results):
///         eng.publish(item, r)                      # boxes with track ids
/// ```
#[pyclass(module = "camtensor._camtensor", name = "Tracker", frozen)]
pub(crate) struct PyTracker {
    tracker: Mutex<Tracker>,
}

/// Detections of one frame parsed from Python arrays.
fn parse_dets(
    boxes: &Bound<'_, PyAny>,
    scores: Option<&Bound<'_, PyAny>>,
    keypoints: Option<&Bound<'_, PyAny>>,
    classes: Option<&Bound<'_, PyAny>>,
    box_format: &str,
) -> PyResult<Vec<TrackDetection>> {
    let rows: Vec<Vec<f64>> = if boxes.is_none() {
        Vec::new()
    } else {
        publish::plain(boxes)?
            .extract()
            .map_err(|_| PyValueError::new_err("boxes must be an [N, 4+] array or list"))?
    };
    let n = rows.len();
    let mut dets = Vec::with_capacity(n);
    for r in &rows {
        if r.len() < 4 {
            return Err(PyValueError::new_err("each box needs 4 values"));
        }
        let b = [r[0] as f32, r[1] as f32, r[2] as f32, r[3] as f32];
        // [N, 5+] rows without separate scores: the 5th value is the score.
        let score =
            if r.len() > 4 && scores.is_none_or(|s| s.is_none()) { r[4] as f32 } else { 1.0 };
        dets.push(TrackDetection {
            bbox: publish::to_xyxy(b, box_format)?,
            score,
            class_id: None,
            keypoints: Vec::new(),
        });
    }
    if let Some(s) = scores.filter(|s| !s.is_none()) {
        let v: Vec<f64> = publish::plain(s)?.extract()?;
        if v.len() != n {
            return Err(PyValueError::new_err(format!(
                "scores has {} entries for {n} boxes",
                v.len()
            )));
        }
        for (d, x) in dets.iter_mut().zip(v) {
            d.score = x as f32;
        }
    }
    if let Some(c) = classes.filter(|c| !c.is_none()) {
        let v: Vec<f64> = publish::plain(c)?.extract()?;
        if v.len() != n {
            return Err(PyValueError::new_err(format!(
                "classes has {} entries for {n} boxes",
                v.len()
            )));
        }
        for (d, x) in dets.iter_mut().zip(v) {
            d.class_id = x.is_finite().then_some(x.round() as i64);
        }
    }
    if let Some(k) = keypoints.filter(|k| !k.is_none()) {
        let p = publish::plain(k)?;
        let list =
            p.cast::<PyList>().map_err(|_| PyValueError::new_err("keypoints must be an array"))?;
        if list.len() != n {
            return Err(PyValueError::new_err(format!(
                "keypoints has {} entries for {n} boxes",
                list.len()
            )));
        }
        for (d, row) in dets.iter_mut().zip(list.iter()) {
            d.keypoints = match row.extract::<Vec<f64>>() {
                // Flat [K*2] or [K*3] rows (e.g. 10 values for five points).
                Ok(flat) => {
                    let step = if flat.len() % 3 == 0 && flat.len() % 2 != 0 { 3 } else { 2 };
                    flat.chunks_exact(step)
                        .map(|c| Keypoint {
                            x: c[0] as f32,
                            y: c[1] as f32,
                            score: (step == 3).then(|| c[2] as f32),
                        })
                        .collect()
                }
                Err(_) => publish::keypoints(&row)?,
            };
        }
    }
    Ok(dets)
}

impl PyTracker {
    fn lock(&self) -> std::sync::MutexGuard<'_, Tracker> {
        self.tracker.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[allow(clippy::too_many_arguments)]
    fn update_item(
        &self,
        py: Python<'_>,
        item: &BatchItem,
        boxes: &Bound<'_, PyAny>,
        scores: Option<&Bound<'_, PyAny>>,
        keypoints: Option<&Bound<'_, PyAny>>,
        classes: Option<&Bound<'_, PyAny>>,
        coords: Coords,
        box_format: &str,
        timestamp: Option<f64>,
    ) -> PyResult<PyTrackResult> {
        let dets = parse_dets(boxes, scores, keypoints, classes, box_format)?;
        if !item.valid {
            if !dets.is_empty() {
                return Err(PyValueError::new_err("detections given for a padding slot"));
            }
            return Ok(PyTrackResult {
                update: TrackUpdate {
                    stream_id: item.meta.stream_id.clone(),
                    ..Default::default()
                },
                dets: Arc::new(Vec::new()),
            });
        }
        let dets = camtensor::track::to_source(&item.meta, &dets, coords).map_err(to_py)?;
        let time = timestamp.unwrap_or_else(|| camtensor::track::frame_time(&item.meta));
        let update = py.detach(|| self.lock().update(&item.meta.stream_id, time, &dets));
        Ok(PyTrackResult { update, dets: Arc::new(dets) })
    }
}

#[pymethods]
impl PyTracker {
    /// Create a tracker.
    ///
    /// With `engine`, statistics are reported under `name`
    /// (`eng.stats()["trackers"]`, Prometheus). Tracker parameters (see
    /// `docs/tracking.md`) can be given as keywords or in `config`.
    #[new]
    #[pyo3(signature = (
        engine=None, *, name=None, config=None, high_thresh=None,
        low_thresh=None, new_track_thresh=None, match_thresh=None, min_hits=None,
        max_lost=None, per_class=None, matching=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        engine: Option<&PyEngine>,
        name: Option<&str>,
        config: Option<&Bound<'_, PyAny>>,
        high_thresh: Option<f32>,
        low_thresh: Option<f32>,
        new_track_thresh: Option<f32>,
        match_thresh: Option<f32>,
        min_hits: Option<u32>,
        max_lost: Option<f64>,
        per_class: Option<bool>,
        matching: Option<&str>,
    ) -> PyResult<Self> {
        let mut cfg: TrackerConfig = match config {
            Some(c) if !c.is_none() => super::from_py_json(c, "tracker config")?,
            _ => TrackerConfig::default(),
        };
        if let Some(v) = high_thresh {
            cfg.high_thresh = v;
        }
        if let Some(v) = low_thresh {
            cfg.low_thresh = v;
        }
        if let Some(v) = new_track_thresh {
            cfg.new_track_thresh = v;
        }
        if let Some(v) = match_thresh {
            cfg.match_thresh = v;
        }
        if let Some(v) = min_hits {
            cfg.min_hits = v;
        }
        if let Some(v) = max_lost {
            cfg.max_lost = v;
        }
        if let Some(v) = per_class {
            cfg.per_class = v;
        }
        if let Some(m) = matching {
            cfg.matching = parse_enum(m, "matching")?;
        }
        let tracker = Tracker::new(cfg).map_err(to_py)?;
        if let Some(e) = engine {
            e.inner.register_tracker(name.unwrap_or("tracker"), tracker.counters());
        }
        Ok(Self { tracker: Mutex::new(tracker) })
    }

    /// Update the tracks with the detections of a frame.
    ///
    /// `frame` is an `Item` (then `boxes` is `[N, 4]`, `scores` `[N]`,
    /// `keypoints` `[N, K, 2|3]` or `[N, 2K]`, `classes` `[N]`) or a `Batch`
    /// (then each argument is a list with one such entry per item). Boxes
    /// and keypoints are in tensor pixels by default (`coords="source"`,
    /// `"normalized"`); boxes are `xyxy` unless `box_format` is `"xywh"` or
    /// `"cxcywh"`. The time is the frame's presentation time unless
    /// `timestamp` (seconds) is given. Returns a `TrackResult` (list of them
    /// for a batch).
    #[pyo3(signature = (
        frame, boxes, scores=None, *, keypoints=None, classes=None, coords="tensor",
        box_format="xyxy", timestamp=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn update<'py>(
        &self,
        py: Python<'py>,
        frame: &Bound<'py, PyAny>,
        boxes: &Bound<'py, PyAny>,
        scores: Option<&Bound<'py, PyAny>>,
        keypoints: Option<&Bound<'py, PyAny>>,
        classes: Option<&Bound<'py, PyAny>>,
        coords: &str,
        box_format: &str,
        timestamp: Option<f64>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let coords: Coords = parse_enum(coords, "coords")?;
        if let Ok(item) = frame.cast::<PyItem>() {
            let r = self.update_item(
                py,
                &item.get().inner,
                boxes,
                scores,
                keypoints,
                classes,
                coords,
                box_format,
                timestamp,
            )?;
            return Ok(Bound::new(py, r)?.into_any());
        }
        if frame.is_instance_of::<PyDict>() {
            // Frame metadata as a dict (e.g. from another process).
            let item =
                BatchItem { meta: publish::from_json(frame, "meta")?, valid: true, frame: None };
            let r = self.update_item(
                py, &item, boxes, scores, keypoints, classes, coords, box_format, timestamp,
            )?;
            return Ok(Bound::new(py, r)?.into_any());
        }
        let Ok(batch) = frame.cast::<PyBatch>() else {
            return Err(PyValueError::new_err("frame must be an Item, a Batch or a meta dict"));
        };
        let items = batch.get().inner.items();
        let per_item = |x: Option<&Bound<'py, PyAny>>,
                        what: &str|
         -> PyResult<Vec<Option<Bound<'py, PyAny>>>> {
            match x.filter(|x| !x.is_none()) {
                None => Ok(vec![None; items.len()]),
                Some(x) => {
                    let v: Vec<Bound<'py, PyAny>> = x
                        .try_iter()
                        .map_err(|_| {
                            PyValueError::new_err(format!("{what} must be a list per item"))
                        })?
                        .collect::<PyResult<_>>()?;
                    if v.len() != items.len() {
                        return Err(PyValueError::new_err(format!(
                            "{what} has {} entries for a batch of {}",
                            v.len(),
                            items.len()
                        )));
                    }
                    Ok(v.into_iter().map(Some).collect())
                }
            }
        };
        let b = per_item(Some(boxes), "boxes")?;
        let s = per_item(scores, "scores")?;
        let k = per_item(keypoints, "keypoints")?;
        let c = per_item(classes, "classes")?;
        let out = PyList::empty(py);
        for (i, item) in items.iter().enumerate() {
            let none = py.None().into_bound(py);
            let bx = b[i].as_ref().unwrap_or(&none);
            let r = self.update_item(
                py,
                item,
                bx,
                s[i].as_ref(),
                k[i].as_ref(),
                c[i].as_ref(),
                coords,
                box_format,
                timestamp,
            )?;
            out.append(Bound::new(py, r)?)?;
        }
        Ok(out.into_any())
    }

    /// End every track (end of input). Returns the ended track ids
    /// (confirmed tracks only).
    fn flush(&self) -> Vec<u64> {
        confirmed_ids(&self.lock().flush())
    }

    /// End the tracks of one stream (e.g. after `eng.remove_stream`).
    fn remove_stream(&self, stream_id: &str) -> Vec<u64> {
        confirmed_ids(&self.lock().remove_stream(stream_id))
    }

    /// Live tracks over all streams (tentative and lost included).
    #[getter]
    fn active(&self) -> usize {
        self.lock().active()
    }

    /// Counters: tracks, updates, detections and CPU time.
    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let s = self.lock().counters().snapshot();
        json_to_py(py, &s)
    }

    /// Effective configuration.
    fn config<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let cfg = *self.lock().config();
        json_to_py(py, &cfg)
    }

    fn __repr__(&self) -> String {
        format!("Tracker(active={})", self.lock().active())
    }
}

fn confirmed_ids(ended: &[Track]) -> Vec<u64> {
    ended.iter().filter(|t| t.confirmed).map(|t| t.id).collect()
}

/// Result of `Tracker.update` for one frame.
#[pyclass(module = "camtensor._camtensor", name = "TrackResult", frozen)]
pub(crate) struct PyTrackResult {
    pub(crate) update: TrackUpdate,
    pub(crate) dets: Arc<Vec<TrackDetection>>,
}

#[pymethods]
impl PyTrackResult {
    /// Stream id.
    #[getter]
    fn stream_id(&self) -> &str {
        &self.update.stream_id
    }

    /// Stream time of the update (seconds).
    #[getter]
    fn time(&self) -> f64 {
        self.update.time
    }

    /// Per input detection: the confirmed track id, or `None`.
    #[getter]
    fn track_ids(&self) -> Vec<Option<u64>> {
        self.update.det_track_ids.clone()
    }

    /// Live tracks (`Track`), tentative and lost included; filter on
    /// `state == "confirmed"` for the objects seen in this frame.
    #[getter]
    fn tracks(&self) -> Vec<PyTrack> {
        self.update.tracks.iter().map(|t| PyTrack { inner: t.clone() }).collect()
    }

    /// Confirmed tracks matched in this frame.
    #[getter]
    fn confirmed(&self) -> Vec<PyTrack> {
        self.update.confirmed().map(|t| PyTrack { inner: t.clone() }).collect()
    }

    /// Ids of the confirmed tracks that ended in this update.
    #[getter]
    fn ended(&self) -> Vec<u64> {
        self.update.ended.iter().filter(|t| t.confirmed).map(|t| t.id).collect()
    }

    /// `True` when the stream clock jumped and its tracks were reset.
    #[getter]
    fn reset(&self) -> bool {
        self.update.reset
    }

    /// The confirmed tracks as publishable dicts (source pixels).
    fn objects<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        json_to_py(py, &self.update.to_detections(Some(&self.dets)))
    }

    fn __len__(&self) -> usize {
        self.update.confirmed().count()
    }

    fn __repr__(&self) -> String {
        format!(
            "TrackResult(stream={:?}, confirmed={}, live={}, ended={})",
            &*self.update.stream_id,
            self.update.confirmed().count(),
            self.update.tracks.len(),
            self.ended().len()
        )
    }
}

/// One track (boxes in source pixels).
#[pyclass(module = "camtensor._camtensor", name = "Track", frozen)]
pub(crate) struct PyTrack {
    inner: Track,
}

#[pymethods]
impl PyTrack {
    /// Track id.
    #[getter]
    fn id(&self) -> u64 {
        self.inner.id
    }
    /// `"tentative"`, `"confirmed"`, `"lost"` or `"removed"`.
    #[getter]
    fn state(&self) -> String {
        serde_json::to_value(self.inner.state)
            .ok()
            .and_then(|v| v.as_str().map(str::to_string))
            .unwrap_or_default()
    }
    /// Filtered box `[x1, y1, x2, y2]` in source pixels.
    #[getter(r#box)]
    fn bbox(&self) -> [f32; 4] {
        self.inner.bbox
    }
    /// Score of the last matched detection.
    #[getter]
    fn score(&self) -> f32 {
        self.inner.score
    }
    /// Class id.
    #[getter]
    fn class_id(&self) -> Option<i64> {
        self.inner.class_id
    }
    /// Index of the matched detection in this update, or `None`.
    #[getter]
    fn det_index(&self) -> Option<usize> {
        self.inner.det_index
    }
    /// Matched detections so far.
    #[getter]
    fn hits(&self) -> u32 {
        self.inner.hits
    }
    /// Seconds since the first detection.
    #[getter]
    fn age(&self) -> f64 {
        self.inner.last_seen.max(self.inner.start_time) - self.inner.start_time
    }
    /// Velocity of the box centre (pixels per second).
    #[getter]
    fn velocity(&self) -> [f32; 2] {
        self.inner.velocity
    }
    /// All fields as a dict.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        json_to_py(py, &self.inner)
    }
    fn __repr__(&self) -> String {
        format!(
            "Track(id={}, state={}, box={:?}, score={:.2})",
            self.inner.id,
            self.state(),
            self.inner.bbox,
            self.inner.score
        )
    }
}
