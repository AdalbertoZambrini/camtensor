"""Run Ultralytics models on camtensor streams, with zero-copy GPU input and
results in source-camera pixels.

::

    import camtensor as ct
    from ultralytics import YOLO

    model = YOLO("yolo11n.pt")
    eng = ct.Engine(device="cuda:0")
    eng.add_output("det", **ct.ultralytics.output_spec(640, 384), batch=8, max_wait_ms=20)
    eng.add_stream("cam1", "rtsp://127.0.0.1:8554/cam1", ["det"])

    for r in ct.ultralytics.track(model, eng, "det"):
        print(r.stream_id, r.result.boxes.xyxy, r.result.boxes.id)   # camera pixels

How it works: the camtensor batch (``[N, 3, H, W]`` RGB in 0..1, already
letterboxed on the GPU) is handed to ``model.predict`` as a torch tensor
through DLPack. Ultralytics skips its own loader and letterbox for tensor
input, so its boxes are in tensor pixels; they are mapped back to each
image's source frame with the item's transform (``Item.transform``), which
also covers per-stream ``region`` crops and mixed camera resolutions.

Tracking keeps **one tracker per stream**. ``model.track(tensor,
persist=True)`` would feed every image of a multi-camera batch to a single
tracker (tensor input is not a "stream" source in Ultralytics), mixing the
cameras' tracks; :func:`track` and :class:`StreamTrackers` avoid that.

Ultralytics is licensed under AGPL-3.0. camtensor does not include or depend
on it: this module imports it only when you call it
(``pip install camtensor[ultralytics]``), and your application is subject to
Ultralytics' license terms when you use it.
"""

from __future__ import annotations

import itertools
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, Iterator, List, Optional, Tuple, Union

from ._interop import (
    blank_image,
    full_frame,
    invert_affine,
    map_boxes,
    map_points,
    uniform_scale,
    warp_masks,
)

if TYPE_CHECKING:
    import numpy as np
    import supervision as sv
    import torch
    from ultralytics.engine.results import Results

    from . import Batch, Engine, Item

__all__ = [
    "StreamResult",
    "StreamTrackers",
    "check_batch",
    "check_output",
    "full_frame",
    "output_spec",
    "predict",
    "predict_batch",
    "to_source",
    "track",
    "track_batch",
]

#: Default network stride: Ultralytics models need input sides that are a
#: multiple of their largest stride (32 for YOLOv8/11/26).
STRIDE = 32

ModelLike = Union[str, "os.PathLike[str]", Any]

# Track ids handed out by every StreamTrackers tracker (newer Ultralytics
# releases number each tracker's tracks separately).
_TRACK_IDS = itertools.count(1)


def output_spec(
    width: int = 640,
    height: int = 640,
    *,
    dtype: str = "f16",
    resize: str = "letterbox",
    **overrides: Any,
) -> Dict[str, Any]:
    """Keyword arguments for :meth:`camtensor.Engine.add_output` that produce
    exactly what Ultralytics expects from a tensor: NCHW, RGB, values in 0..1
    (``normalize="unit"``), letterboxed with grey (114) padding like
    Ultralytics' own ``LetterBox``.

    * ``width``/``height`` must be multiples of 32. ``640x640`` fits any
      camera; for a fleet of 16:9 cameras ``640x384`` holds the same picture
      with 40 % fewer pixels and matches Ultralytics' own rectangular
      inference on 1080p/720p frames.
    * ``dtype="f16"`` halves the memory traffic and runs the model in FP16
      (the default of :func:`predict`/:func:`track` follows the tensor dtype);
      use ``"f32"`` for FP32 inference without any conversion.

    Extra keyword arguments (``batch``, ``max_wait_ms``, ``keep_frame``, ...)
    are passed through::

        eng.add_output("det", **ct.ultralytics.output_spec(640, 384, batch=8, max_wait_ms=20))
    """
    spec: Dict[str, Any] = dict(
        width=width,
        height=height,
        dtype=dtype,
        layout="nchw",
        color="rgb",
        resize=resize,
        normalize="unit",
        pad=114,
    )
    spec.update(overrides)
    return spec


def _is_unit(norm: Any) -> bool:
    if isinstance(norm, str):
        return norm == "unit"
    if not isinstance(norm, dict):
        return False
    scale = float(norm.get("scale", 0.0))
    mean = [float(v) for v in norm.get("mean", [0.0])]
    std = [float(v) for v in norm.get("std", [1.0])]
    return abs(scale - 1.0 / 255.0) < 1e-6 and all(v == 0.0 for v in mean) and all(v == 1.0 for v in std)


def check_output(eng: "Engine", output: str, *, stride: int = STRIDE) -> None:
    """Checks that camtensor output ``output`` can feed an Ultralytics model
    directly; raises ``ValueError`` naming every mismatch otherwise (``KeyError``
    for an unknown output)."""
    outputs = eng.config().get("outputs", {})
    if output not in outputs:
        raise KeyError(f"unknown camtensor output {output!r} (have {sorted(outputs)})")
    t = outputs[output]["tensor"]
    problems = []
    if t.get("layout") != "nchw":
        problems.append(f"layout={t.get('layout')!r} (needs 'nchw')")
    if t.get("color") != "rgb":
        problems.append(f"color={t.get('color')!r} (needs 'rgb')")
    if t.get("dtype") not in ("f16", "f32"):
        problems.append(f"dtype={t.get('dtype')!r} (needs 'f16' or 'f32')")
    if not _is_unit(t.get("normalize")):
        problems.append(f"normalize={t.get('normalize')!r} (needs 'unit': values in 0..1)")
    if t.get("resize") == "none":
        problems.append("resize='none' (the tensor size would follow each source; use 'letterbox')")
    for side in ("width", "height"):
        if int(t.get(side, 0)) % stride:
            problems.append(f"{side}={t.get(side)} (needs a multiple of {stride})")
    if problems:
        raise ValueError(
            f"camtensor output {output!r} cannot feed an Ultralytics model: "
            + "; ".join(problems)
            + f". Create it with eng.add_output({output!r}, **camtensor.ultralytics.output_spec(640, 640, ...))."
        )


def check_batch(batch: "Batch", *, stride: int = STRIDE) -> None:
    """Checks the shape and dtype of a batch tensor (``[N, 3, H, W]``, float,
    sides a multiple of ``stride``); raises ``ValueError`` otherwise. Colour
    order and normalisation are not visible in the tensor: see
    :func:`check_output`."""
    t = batch.tensor
    shape = list(t.shape)
    problems = []
    if len(shape) != 4 or shape[1] != 3:
        problems.append(f"shape {shape} is not [N, 3, H, W] (needs layout='nchw', color='rgb')")
    elif shape[2] % stride or shape[3] % stride:
        problems.append(f"size {shape[3]}x{shape[2]} is not a multiple of {stride}")
    if t.dtype not in ("float16", "float32"):
        problems.append(f"dtype {t.dtype} (needs 'f16' or 'f32' with normalize='unit')")
    if problems:
        raise ValueError(
            f"camtensor batch from output {batch.output!r} cannot feed an Ultralytics model: "
            + "; ".join(problems)
            + ". Use camtensor.ultralytics.output_spec() for the output."
        )


@dataclass(frozen=True)
class StreamResult:
    """The model's result for one image, in source-camera pixels.

    Attributes:
        item: camtensor metadata of the image (``stream_id``, ``pts``,
            ``frame``, ``latency_ms``, ...).
        result: an Ultralytics ``Results`` whose boxes, keypoints, masks and
            oriented boxes are in **source** pixels; ``orig_shape`` is the
            source size and ``path`` the stream id. ``orig_img`` is the
            full-resolution BGR frame when requested with ``frames=True``,
            otherwise a black placeholder of the source size (pass
            ``img=`` to ``result.plot``).
        frame: the full-resolution BGR frame (``frames=True``), else ``None``.
    """

    item: "Item"
    result: "Results"
    frame: Optional["np.ndarray"] = None

    @property
    def stream_id(self) -> str:
        """Stream the image came from."""
        return self.item.stream_id

    @property
    def boxes(self) -> Any:
        """``result.boxes`` (Ultralytics ``Boxes`` in source pixels, or ``None``)."""
        return self.result.boxes

    def to_supervision(self) -> "sv.Detections":
        """This result as ``supervision.Detections`` (see
        :func:`camtensor.supervision.to_detections`)."""
        from .supervision import to_detections

        return to_detections(self)


def to_source(result: "Results", item: "Item", frame: Optional["np.ndarray"] = None) -> StreamResult:
    """Maps an Ultralytics ``Results`` computed on a camtensor tensor image back
    to the source frame of ``item``.

    Boxes are mapped and clipped to the frame, keypoints mapped, masks
    resampled to source resolution (on the result's device), oriented boxes
    mapped (uniform-scale transforms only); class probabilities pass through.
    Boxes, keypoints and oriented boxes come back as float32 even from a
    half-precision model: float16 cannot hold 4K pixel coordinates or track
    ids above 2048 exactly.
    """
    import torch
    from ultralytics.engine.results import Results

    src_w, src_h = int(item.src_width), int(item.src_height)
    inv = invert_affine(item.transform)
    boxes = keypoints = masks = obb = probs = None
    if result.boxes is not None:
        data = result.boxes.data.to(torch.float32, copy=True)
        data[:, :4] = map_boxes(data[:, :4], inv, clip_wh=(src_w, src_h))
        boxes = data
    if result.keypoints is not None:
        data = result.keypoints.data.to(torch.float32, copy=True)
        data[..., :2] = map_points(data[..., :2], inv)
        if data.shape[-1] == 3:  # keep invisible points at (0, 0), as Ultralytics does
            data[..., :2] *= (data[..., 2:3] >= 0.5).to(data.dtype)
        keypoints = data
    if result.masks is not None:
        masks = warp_masks(result.masks.data, item.transform, src_w, src_h)
    if getattr(result, "obb", None) is not None:
        data = result.obb.data.to(torch.float32, copy=True)
        s = uniform_scale(inv)
        data[:, :2] = map_points(data[:, :2], inv)
        data[:, 2:4] *= s
        obb = data
    if result.probs is not None:
        probs = result.probs.data
    orig = frame if frame is not None else blank_image(src_w, src_h)
    out = Results(
        orig,
        path=item.stream_id,
        names=result.names,
        boxes=boxes,
        masks=masks,
        probs=probs,
        keypoints=keypoints,
        obb=obb,
        speed=getattr(result, "speed", None),
    )
    return StreamResult(item=item, result=out, frame=frame)


# --------------------------------------------------------------------------- inference


def _load_model(model: ModelLike) -> Any:
    if isinstance(model, (str, os.PathLike)):
        from ultralytics import YOLO

        return YOLO(os.fspath(model))
    return model


def _model_stride(model: Any) -> int:
    try:
        s = model.model.stride
        return int(max(s.tolist() if hasattr(s, "tolist") else s))
    except Exception:
        return STRIDE


def _precision_kwargs(fp16: bool) -> Dict[str, Any]:
    """Ultralytics >= 8.4 selects FP16 with ``quantize=16`` (``half`` is
    deprecated); older releases use ``half=True``."""
    import ultralytics.cfg

    if hasattr(ultralytics.cfg, "QUANTIZE_ALIASES"):
        return {"quantize": 16 if fp16 else 32}
    return {"half": fp16}


def _predict_kwargs(x: "torch.Tensor", kwargs: Dict[str, Any]) -> Dict[str, Any]:
    import torch

    kw = dict(kwargs)
    kw.setdefault("verbose", False)
    if "device" not in kw:
        kw["device"] = str(x.device) if x.is_cuda else "cpu"
    if "half" not in kw and "quantize" not in kw:
        kw.update(_precision_kwargs(x.dtype == torch.float16 and x.is_cuda))
    for k in ("stream", "source", "imgsz", "persist", "tracker"):
        if k in kw:
            raise TypeError(f"{k}= is not supported here (camtensor provides the images)")
    return kw


def _run(model: Any, batch: "Batch", kwargs: Dict[str, Any], check: bool) -> Tuple[List["Item"], List["Results"]]:
    """Runs ``model.predict`` on the valid images of ``batch``; returns the
    valid items and their results in tensor pixels."""
    import torch

    if check:
        check_batch(batch, stride=_model_stride(model))
    items = batch.items
    valid = [i for i, it in enumerate(items) if it.valid]
    if not valid:
        return [], []
    x = torch.from_dlpack(batch)  # zero-copy view of camtensor's buffer
    if valid != list(range(len(valid))):
        x = x[valid]
    elif len(valid) < x.shape[0]:
        x = x[: len(valid)]  # padding slots (pad_to_max) are at the end: still a view
    results = model.predict(x, **_predict_kwargs(x, kwargs))
    # `batch` (and so the buffer behind `x`) stays referenced until here;
    # Ultralytics has finished reading it when predict() returns.
    return [items[i] for i in valid], list(results)


def _frames(eng: Optional["Engine"], items: List["Item"], frames: bool) -> List[Optional["np.ndarray"]]:
    if not frames:
        return [None] * len(items)
    if eng is None:
        raise ValueError("frames=True needs the engine (eng=...) to read the full-resolution frames")
    return [full_frame(eng, it) for it in items]


def predict_batch(
    model: ModelLike,
    batch: "Batch",
    *,
    eng: Optional["Engine"] = None,
    frames: bool = False,
    check: bool = True,
    **kwargs: Any,
) -> List[StreamResult]:
    """Runs ``model`` on one camtensor batch; returns one :class:`StreamResult`
    per valid image, in source pixels.

    ``kwargs`` go to ``model.predict`` (``conf``, ``iou``, ``classes``,
    ``max_det``, ``agnostic_nms``, ``retina_masks``, ...). ``device`` defaults
    to the batch's device and the precision to the tensor dtype (FP16 for an
    ``f16`` CUDA tensor); pass ``half``/``quantize`` to override.
    ``frames=True`` also copies each full-resolution BGR frame to host memory
    (needs ``eng`` and ``keep_frame=True`` on the output).
    """
    model = _load_model(model)
    items, results = _run(model, batch, kwargs, check)
    imgs = _frames(eng, items, frames)
    return [to_source(r, it, f) for r, it, f in zip(results, items, imgs)]


class StreamTrackers:
    """One Ultralytics multi-object tracker per camera stream.

    ``tracker`` is an Ultralytics tracker config (``"bytetrack.yaml"``,
    ``"botsort.yaml"`` or a path to your own YAML); ``overrides`` replace
    single keys (e.g. ``track_buffer=60``). Trackers work in tensor pixels,
    one per stream id, and are created on first use. A stream whose
    transform changes (new resolution) gets a fresh tracker.

    Supported: ByteTrack, BoT-SORT (``with_reid`` only with an explicit ReID
    ``model``, not ``"auto"``), OC-SORT, Deep OC-SORT (explicit ReID model)
    and FastTrack; not TrackTrack, which needs Ultralytics' predictor internals.
    """

    def __init__(self, tracker: str = "bytetrack.yaml", **overrides: Any) -> None:
        from ultralytics.trackers.track import TRACKER_MAP
        from ultralytics.utils import YAML, IterableSimpleNamespace
        from ultralytics.utils.checks import check_yaml

        cfg = dict(YAML.load(check_yaml(tracker)))
        cfg.update(overrides)
        kind = cfg.get("tracker_type")
        if kind not in TRACKER_MAP:
            raise ValueError(f"unknown tracker_type {kind!r} in {tracker!r} (have {sorted(TRACKER_MAP)})")
        cls = TRACKER_MAP[kind]
        if hasattr(cls, "setup_predictor") or hasattr(cls, "compute_frame_extras"):
            raise NotImplementedError(
                f"tracker {kind!r} needs Ultralytics' predictor internals; use 'bytetrack.yaml' or 'botsort.yaml'"
            )
        if cfg.get("with_reid") and str(cfg.get("model", "auto")) == "auto":
            raise ValueError(
                f"{kind}: with_reid with model='auto' reuses the detector's features, which are not "
                "available here; set with_reid=False or model='yolo11n-cls.pt' (a separate ReID model)"
            )
        cfg.setdefault("device", None)
        self._cfg = IterableSimpleNamespace(**cfg)
        self._cls = cls
        self._trackers: Dict[str, Tuple[Any, Tuple[float, ...]]] = {}

    @property
    def tracker_type(self) -> str:
        """Ultralytics tracker type (``"bytetrack"``, ``"botsort"``, ...)."""
        return str(self._cfg.tracker_type)

    @property
    def streams(self) -> List[str]:
        """Stream ids with a live tracker."""
        return list(self._trackers)

    def tracker(self, stream_id: str) -> Any:
        """The Ultralytics tracker of ``stream_id`` (``None`` if not created yet)."""
        entry = self._trackers.get(stream_id)
        return entry[0] if entry else None

    def reset(self, stream_id: Optional[str] = None) -> None:
        """Drops the tracker of ``stream_id`` (all trackers if ``None``).

        Track ids keep increasing: a new tracker never reuses an id that
        another stream (or the dropped tracker) handed out.
        """
        if stream_id is None:
            self._trackers.clear()
        else:
            self._trackers.pop(stream_id, None)

    def _new_tracker(self) -> Any:
        # Track ids must stay unique across streams and across the trackers
        # one stream goes through (reset, new transform). Ultralytics either
        # restarts a process-wide counter when a tracker is created
        # (BaseTrack.reset_id(), older releases) or numbers each tracker's
        # tracks from 1 (`_ids`, newer releases). Keep the former monotonic
        # and give every tracker the same counter in the latter case.
        from ultralytics.trackers.basetrack import BaseTrack

        saved = getattr(BaseTrack, "_count", 0)
        try:
            tracker = self._cls(args=self._cfg)
        finally:
            if hasattr(BaseTrack, "_count"):
                BaseTrack._count = max(saved, BaseTrack._count)
        if hasattr(tracker, "_ids"):
            tracker._ids = _TRACK_IDS
            # tracker.reset() would restart its ids at 1.
            tracker.reset_id = lambda t=tracker: setattr(t, "_ids", _TRACK_IDS)
        return tracker

    def update(self, result: "Results", item: "Item") -> "Results":
        """Feeds one image's detections (tensor pixels) to its stream's tracker.

        Returns the tracked subset with track ids in ``boxes.id`` (or
        ``obb.id``). Detections that no confirmed track claims are dropped,
        so every returned box has an id.
        """
        import torch

        transform = tuple(item.transform)
        entry = self._trackers.get(item.stream_id)
        if entry is None or entry[1] != transform:
            if self._cfg.device is None and result.boxes is not None:
                self._cfg.device = result.boxes.data.device
            entry = (self._new_tracker(), transform)
            self._trackers[item.stream_id] = entry
        tracker = entry[0]
        is_obb = getattr(result, "obb", None) is not None
        src = result.obb if is_obb else result.boxes
        if src is None:
            raise ValueError("tracking needs a detection, segmentation, pose or OBB model")
        if src.data.dtype != torch.float32:
            # float16 boxes lose pixels at high resolutions; keep the
            # tracker's maths (and the ids it returns) in float32.
            src = type(src)(src.data.float(), src.orig_shape)
        tracks = tracker.update(src.cpu().numpy(), result.orig_img)
        if len(tracks) == 0:
            return result[:0]
        idx = tracks[:, -1].astype(int)
        out = result[idx]
        # float32 holds track ids exactly up to 2**24 (float16: 2048).
        data = torch.as_tensor(tracks[:, :-1], dtype=torch.float32, device=src.data.device)
        out.update(**{"obb" if is_obb else "boxes": data})
        return out


def track_batch(
    model: ModelLike,
    batch: "Batch",
    trackers: StreamTrackers,
    *,
    eng: Optional["Engine"] = None,
    frames: bool = False,
    check: bool = True,
    **kwargs: Any,
) -> List[StreamResult]:
    """Like :func:`predict_batch`, then updates each image's stream tracker in
    ``trackers``; boxes carry track ids (``result.boxes.id``)."""
    model = _load_model(model)
    items, results = _run(model, batch, kwargs, check)
    imgs = _frames(eng, items, frames)
    return [to_source(trackers.update(r, it), it, f) for r, it, f in zip(results, items, imgs)]


def predict(
    model: ModelLike,
    eng: "Engine",
    output: str,
    *,
    frames: bool = False,
    check: bool = True,
    device: Optional[str] = None,
    **kwargs: Any,
) -> Iterator[StreamResult]:
    """Runs ``model`` on every batch of ``output`` and yields one
    :class:`StreamResult` per image (source pixels) until the engine closes.

    The output spec is validated first (:func:`check_output`). ``device``
    selects one GPU's batches on a multi-GPU engine (as in
    ``eng.batches(output, device=...)``); ``kwargs`` go to ``model.predict``.
    """
    model = _load_model(model)
    if check:
        check_output(eng, output, stride=_model_stride(model))
    for batch in eng.batches(output, device=device):
        yield from predict_batch(model, batch, eng=eng, frames=frames, check=False, **kwargs)


def track(
    model: ModelLike,
    eng: "Engine",
    output: str,
    *,
    tracker: Union[str, StreamTrackers] = "bytetrack.yaml",
    frames: bool = False,
    check: bool = True,
    device: Optional[str] = None,
    **kwargs: Any,
) -> Iterator[StreamResult]:
    """Like :func:`predict`, with one tracker per stream (see
    :class:`StreamTrackers`). ``tracker`` is a tracker config name/path or a
    :class:`StreamTrackers` you keep (to reset streams or inspect trackers).

    Trackers advance one step per delivered image: rate caps (``max_fps``),
    backpressure drops and motion gating (``gating="auto"`` sends one frame
    per GOP while a scene is static) all make objects move further between
    steps. Track with ``gating="always"``, or call ``eng.force_active`` while
    objects are present, and raise ``track_buffer`` for low frame rates.
    """
    model = _load_model(model)
    trackers = tracker if isinstance(tracker, StreamTrackers) else StreamTrackers(tracker)
    if check:
        check_output(eng, output, stride=_model_stride(model))
    for batch in eng.batches(output, device=device):
        yield from track_batch(model, batch, trackers, eng=eng, frames=frames, check=False, **kwargs)
