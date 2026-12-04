//! Conversion of Python detection results (dicts, NumPy/torch arrays,
//! `supervision.Detections`, Ultralytics `Boxes` / `Results`) into
//! `Detection`s for `Engine.publish`.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

use camtensor::{Detection, Keypoint};

/// Per-object arrays given as keyword arguments.
pub(crate) struct Arrays<'a, 'py> {
    pub boxes: Option<&'a Bound<'py, PyAny>>,
    pub scores: Option<&'a Bound<'py, PyAny>>,
    pub class_ids: Option<&'a Bound<'py, PyAny>>,
    pub labels: Option<&'a Bound<'py, PyAny>>,
    pub track_ids: Option<&'a Bound<'py, PyAny>>,
    pub keypoints: Option<&'a Bound<'py, PyAny>>,
    pub attributes: Option<&'a Bound<'py, PyAny>>,
}

/// Parses a JSON-compatible Python object (dict, list, numbers...).
pub(crate) fn from_json<T: serde::de::DeserializeOwned>(
    obj: &Bound<'_, PyAny>,
    what: &str,
) -> PyResult<T> {
    let s: String = obj.py().import("json")?.call_method1("dumps", (obj,))?.extract()?;
    serde_json::from_str(&s).map_err(|e| PyValueError::new_err(format!("invalid {what}: {e}")))
}

/// `x.tolist()` for arrays/tensors (moved to the CPU first when needed),
/// the object itself otherwise.
pub(crate) fn plain<'py>(obj: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let mut o = obj.clone();
    // torch tensors on a GPU: .detach().cpu()
    if o.hasattr("detach")? && o.hasattr("cpu")? {
        o = o.call_method0("detach")?.call_method0("cpu")?;
    }
    if o.hasattr("tolist")? { o.call_method0("tolist") } else { Ok(o) }
}

fn none(o: Option<&Bound<'_, PyAny>>) -> bool {
    o.is_none_or(|x| x.is_none())
}

fn list<'py>(obj: &Bound<'py, PyAny>, what: &str) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let p = plain(obj)?;
    if let Ok(l) = p.cast::<PyList>() {
        return Ok(l.iter().collect());
    }
    if let Ok(t) = p.cast::<PyTuple>() {
        return Ok(t.iter().collect());
    }
    Err(PyValueError::new_err(format!("{what} must be a list or an array")))
}

fn opt_f32(o: &Bound<'_, PyAny>) -> PyResult<Option<f32>> {
    if o.is_none() { Ok(None) } else { Ok(Some(o.extract::<f64>()? as f32)) }
}

fn opt_i64(o: &Bound<'_, PyAny>) -> PyResult<Option<i64>> {
    if o.is_none() {
        return Ok(None);
    }
    match o.extract::<i64>() {
        Ok(v) => Ok(Some(v)),
        Err(_) => {
            let f: f64 = o.extract()?;
            if f.is_finite() && f.fract() == 0.0 {
                Ok(Some(f as i64))
            } else {
                Err(PyValueError::new_err(format!("expected an integer id, got {f}")))
            }
        }
    }
}

pub(crate) fn to_xyxy(b: [f32; 4], fmt: &str) -> PyResult<[f32; 4]> {
    Ok(match fmt {
        "xyxy" => b,
        "xywh" | "ltwh" => [b[0], b[1], b[0] + b[2], b[1] + b[3]],
        "cxcywh" => [b[0] - b[2] * 0.5, b[1] - b[3] * 0.5, b[0] + b[2] * 0.5, b[1] + b[3] * 0.5],
        other => {
            return Err(PyValueError::new_err(format!(
                "invalid box_format {other:?} (xyxy, xywh, cxcywh)"
            )));
        }
    })
}

fn bbox(o: &Bound<'_, PyAny>, fmt: &str) -> PyResult<[f32; 4]> {
    let v: Vec<f64> = plain(o)?.extract()?;
    let b: [f64; 4] = v
        .get(..4)
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| PyValueError::new_err("a box needs 4 values"))?;
    to_xyxy(b.map(|x| x as f32), fmt)
}

pub(crate) fn keypoints(o: &Bound<'_, PyAny>) -> PyResult<Vec<Keypoint>> {
    let rows: Vec<Vec<f64>> = plain(o)?.extract()?;
    rows.into_iter()
        .map(|r| match r.as_slice() {
            [x, y] => Ok(Keypoint { x: *x as f32, y: *y as f32, score: None }),
            [x, y, c] => Ok(Keypoint { x: *x as f32, y: *y as f32, score: Some(*c as f32) }),
            _ => Err(PyValueError::new_err("keypoints must be [K, 2] or [K, 3]")),
        })
        .collect()
}

fn attributes(o: &Bound<'_, PyAny>) -> PyResult<serde_json::Map<String, serde_json::Value>> {
    if o.is_none() {
        return Ok(Default::default());
    }
    from_json(o, "attributes")
}

/// One dict: known keys become fields, unknown keys become attributes.
fn from_dict(d: &Bound<'_, PyDict>, fmt: &str) -> PyResult<Detection> {
    let mut det = Detection::default();
    let mut has_box = false;
    for (k, v) in d.iter() {
        let key: String = k.extract()?;
        match key.as_str() {
            "box" | "bbox" | "xyxy" => {
                det.bbox = bbox(&v, if key == "xyxy" { "xyxy" } else { fmt })?;
                has_box = true;
            }
            "score" | "confidence" | "conf" => det.score = opt_f32(&v)?,
            "class" | "label" | "class_name" | "name" => {
                if !v.is_none() {
                    det.label = Some(v.str()?.to_string());
                }
            }
            "class_id" | "cls" => det.class_id = opt_i64(&v)?,
            "track_id" | "tracker_id" | "id" => det.track_id = opt_i64(&v)?,
            "keypoints" | "kpts" | "landmarks" => {
                if !v.is_none() {
                    det.keypoints = keypoints(&v)?;
                }
            }
            "attributes" | "attrs" => det.attributes.extend(attributes(&v)?),
            _ => {
                let value: serde_json::Value = from_json(&v, &key)?;
                det.attributes.insert(key, value);
            }
        }
    }
    if !has_box {
        return Err(PyValueError::new_err("each object needs a \"box\" [x1, y1, x2, y2]"));
    }
    Ok(det)
}

/// Rows `[x1, y1, x2, y2, score?, class_id?, track_id?]`.
fn from_rows(rows: &[Bound<'_, PyAny>], fmt: &str) -> PyResult<Vec<Detection>> {
    let mut out = Vec::with_capacity(rows.len());
    for r in rows {
        let v: Vec<Option<f64>> = plain(r)?.extract()?;
        if !(4..=7).contains(&v.len()) || v[..4].iter().any(Option::is_none) {
            return Err(PyValueError::new_err(
                "array rows must be [x1, y1, x2, y2, score?, class_id?, track_id?]",
            ));
        }
        let b = [v[0], v[1], v[2], v[3]].map(|x| x.unwrap_or(0.0) as f32);
        let id = |x: Option<f64>| x.filter(|f| f.is_finite()).map(|f| f.round() as i64);
        out.push(Detection {
            bbox: to_xyxy(b, fmt)?,
            score: v.get(4).copied().flatten().map(|x| x as f32),
            class_id: v.get(5).copied().and_then(id),
            track_id: v.get(6).copied().and_then(id),
            ..Default::default()
        });
    }
    Ok(out)
}

fn is_supervision(o: &Bound<'_, PyAny>) -> PyResult<bool> {
    Ok(o.hasattr("xyxy")? && o.hasattr("confidence")? && o.hasattr("class_id")?)
}

/// Ultralytics `Boxes` (`xyxy`, `conf`, `cls`, `id`). Their `data` rows
/// are `[x1, y1, x2, y2, (id,) conf, cls]`, which `from_rows` would
/// misread once tracked, so the named columns are used instead.
fn is_ultralytics_boxes(o: &Bound<'_, PyAny>) -> PyResult<bool> {
    Ok(o.hasattr("xyxy")? && o.hasattr("conf")? && o.hasattr("cls")? && o.hasattr("is_track")?)
}

/// An Ultralytics `Results` with boxes (`boxes`, `names`).
fn is_ultralytics_results(o: &Bound<'_, PyAny>) -> PyResult<bool> {
    Ok(o.hasattr("boxes")?
        && o.hasattr("names")?
        && o.getattr("boxes")
            .is_ok_and(|b| !b.is_none() && is_ultralytics_boxes(&b).unwrap_or(false)))
}

/// One value per box from a per-object array argument.
fn column<'py>(
    x: &Option<Bound<'py, PyAny>>,
    what: &str,
    n: usize,
) -> PyResult<Option<Vec<Bound<'py, PyAny>>>> {
    let Some(x) = x.as_ref().filter(|x| !x.is_none()) else { return Ok(None) };
    let v = list(x, what)?;
    if v.len() != n {
        return Err(PyValueError::new_err(format!("{what} has {} entries for {n} boxes", v.len())));
    }
    Ok(Some(v))
}

/// Builds the detections from `objects` and the per-object arrays.
pub(crate) fn detections(
    objects: Option<&Bound<'_, PyAny>>,
    a: &Arrays<'_, '_>,
    fmt: &str,
) -> PyResult<Vec<Detection>> {
    let mut a_boxes = a.boxes.cloned();
    let mut a_scores = a.scores.cloned();
    let mut a_classes = a.class_ids.cloned();
    let mut a_labels = a.labels.cloned();
    let mut a_tracks = a.track_ids.cloned();
    let mut fmt = fmt.to_string();
    let mut dets: Vec<Detection> = Vec::new();
    // Class names of an Ultralytics `Results` (class id -> label).
    let mut names: Option<Bound<'_, PyAny>> = None;
    let mut objects = objects.cloned();
    if let Some(o) = objects.as_ref().filter(|o| is_ultralytics_results(o).unwrap_or(false)) {
        names = Some(o.getattr("names")?);
        objects = Some(o.getattr("boxes")?);
    }
    match objects.as_ref() {
        Some(o) if o.is_none() => {}
        None => {}
        Some(o) if is_ultralytics_boxes(o)? => {
            a_boxes = a_boxes.or(Some(o.getattr("xyxy")?));
            a_scores = a_scores.or(Some(o.getattr("conf")?));
            a_classes = a_classes.or(Some(o.getattr("cls")?));
            a_tracks = a_tracks.or(Some(o.getattr("id")?));
            fmt = "xyxy".into();
        }
        Some(o) if is_supervision(o)? => {
            // supervision.Detections: xyxy in the model's pixel space.
            a_boxes = a_boxes.or(Some(o.getattr("xyxy")?));
            a_scores = a_scores.or(Some(o.getattr("confidence")?));
            a_classes = a_classes.or(Some(o.getattr("class_id")?));
            a_tracks = a_tracks.or(Some(o.getattr("tracker_id")?));
            if a_labels.is_none()
                && let Ok(data) = o.getattr("data")
                && let Ok(d) = data.cast::<PyDict>()
                && let Some(names) = d.get_item("class_name")?
            {
                a_labels = Some(names);
            }
            fmt = "xyxy".into();
        }
        Some(o) => {
            let items = list(o, "objects")?;
            if items.first().is_some_and(|x| x.is_instance_of::<PyDict>()) {
                for it in &items {
                    let d = it
                        .cast::<PyDict>()
                        .map_err(|_| PyValueError::new_err("objects: mix of dicts and arrays"))?;
                    dets.push(from_dict(d, &fmt)?);
                }
            } else {
                dets = from_rows(&items, &fmt)?;
            }
        }
    }
    let present = |x: &Option<Bound<'_, PyAny>>| !none(x.as_ref());
    if present(&a_boxes) {
        if !dets.is_empty() {
            return Err(PyValueError::new_err("give boxes either in objects or in boxes="));
        }
        let rows = list(a_boxes.as_ref().expect("present"), "boxes")?;
        dets = rows
            .iter()
            .map(|r| Ok(Detection { bbox: bbox(r, &fmt)?, ..Default::default() }))
            .collect::<PyResult<_>>()?;
    }
    let n = dets.len();
    if let Some(v) = column(&a_scores, "scores", n)? {
        for (d, x) in dets.iter_mut().zip(v) {
            d.score = opt_f32(&x)?;
        }
    }
    if let Some(v) = column(&a_classes, "class_ids", n)? {
        for (d, x) in dets.iter_mut().zip(v) {
            d.class_id = opt_i64(&x)?;
        }
    }
    if let Some(v) = column(&a_labels, "labels", n)? {
        for (d, x) in dets.iter_mut().zip(v) {
            d.label = if x.is_none() { None } else { Some(x.str()?.to_string()) };
        }
    } else if let Some(names) = names.filter(|n| !n.is_none()) {
        for d in dets.iter_mut() {
            if let Some(c) = d.class_id
                && let Ok(Some(label)) = names.get_item(c).map(|l| (!l.is_none()).then_some(l))
            {
                d.label = Some(label.str()?.to_string());
            }
        }
    }
    if let Some(v) = column(&a_tracks, "track_ids", n)? {
        for (d, x) in dets.iter_mut().zip(v) {
            d.track_id = opt_i64(&x)?;
        }
    }
    let kp = a.keypoints.cloned();
    if let Some(v) = column(&kp, "keypoints", n)? {
        for (d, x) in dets.iter_mut().zip(v) {
            d.keypoints = keypoints(&x)?;
        }
    }
    let at = a.attributes.cloned();
    if let Some(v) = column(&at, "attributes", n)? {
        for (d, x) in dets.iter_mut().zip(v) {
            d.attributes.extend(attributes(&x)?);
        }
    }
    Ok(dets)
}
