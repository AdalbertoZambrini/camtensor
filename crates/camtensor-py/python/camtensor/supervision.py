"""Roboflow supervision helpers for camtensor results.

::

    import camtensor as ct
    import supervision as sv

    for r in ct.ultralytics.track(model, eng, "det"):
        det = ct.supervision.to_detections(r)      # sv.Detections in camera pixels
        zone = zones[r.stream_id]                 # polygons drawn on the camera image
        inside = zone.trigger(det)

Detections are in source-camera pixels, so zones, lines and annotations use
the coordinates of the camera image itself, whatever the model input size.
Annotation needs the full-resolution frame: create the output with
``keep_frame=True`` and use :func:`frame` / :func:`annotate`.

supervision (MIT) is an optional dependency: ``pip install camtensor[supervision]``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional, Sequence, Union

from ._interop import full_frame

if TYPE_CHECKING:
    import numpy as np
    import supervision as sv
    from ultralytics.engine.results import Results

    from . import Engine, Frame, Item
    from .ultralytics import StreamResult

__all__ = ["annotate", "frame", "labels", "to_detections", "to_keypoints"]


def _results(result: Union["StreamResult", "Results"]) -> "Results":
    return getattr(result, "result", result)


def to_detections(result: Union["StreamResult", "Results"]) -> "sv.Detections":
    """Converts a :class:`camtensor.ultralytics.StreamResult` (or an Ultralytics
    ``Results`` already in source pixels) to ``supervision.Detections``.

    ``xyxy`` is in source-camera pixels; ``class_id``, ``confidence``,
    ``tracker_id`` (when tracked), ``data["class_name"]`` and masks (source
    resolution) are filled in. For a ``StreamResult``, ``metadata`` holds
    ``stream_id``, ``pts`` and ``seq`` of the image.
    """
    import supervision as sv

    det = sv.Detections.from_ultralytics(_results(result))
    item = getattr(result, "item", None)
    if item is not None and hasattr(det, "metadata"):
        det.metadata.update(stream_id=item.stream_id, pts=item.pts, seq=item.seq)
    return det


def to_keypoints(result: Union["StreamResult", "Results"]) -> "sv.KeyPoints":
    """Pose keypoints of a result as ``supervision.KeyPoints`` (source pixels)."""
    import supervision as sv

    return sv.KeyPoints.from_ultralytics(_results(result))


def labels(detections: "sv.Detections") -> list:
    """``"#<track id> <class> <conf>"`` labels for ``LabelAnnotator``."""
    names = detections.data.get("class_name")
    out = []
    for i in range(len(detections)):
        parts = []
        if detections.tracker_id is not None:
            parts.append(f"#{int(detections.tracker_id[i])}")
        if names is not None:
            parts.append(str(names[i]))
        elif detections.class_id is not None:
            parts.append(str(int(detections.class_id[i])))
        if detections.confidence is not None:
            parts.append(f"{float(detections.confidence[i]):.2f}")
        out.append(" ".join(parts))
    return out


def frame(eng: "Engine", item: Union["Item", "Frame", "StreamResult"], *, color: str = "bgr") -> "np.ndarray":
    """The full-resolution frame as an ``H x W x 3`` uint8 NumPy array (BGR by
    default, as supervision and OpenCV expect).

    Accepts an ``Item``, a ``Frame`` or a ``StreamResult``. The output must be
    created with ``keep_frame=True``; the colour conversion runs on the
    engine's device and only the final image is copied to host memory.
    """
    cached = getattr(item, "frame", None)
    if cached is not None and hasattr(cached, "shape") and color == "bgr":
        return cached  # StreamResult with frames=True
    target = getattr(item, "item", item)
    return full_frame(eng, target, color=color)


def annotate(
    result: "StreamResult",
    *,
    eng: Optional["Engine"] = None,
    scene: Optional["np.ndarray"] = None,
    annotators: Optional[Sequence[Any]] = None,
    detections: Optional["sv.Detections"] = None,
) -> "np.ndarray":
    """Draws ``result`` on its full-resolution frame and returns the image.

    The frame is ``scene`` if given, ``result.frame`` (``frames=True``), or read
    from ``eng`` (needs ``keep_frame=True``). ``annotators`` defaults to a box
    annotator plus a label annotator with track ids, class names and scores;
    any supervision annotator works (``annotate(scene, detections)``; label
    annotators get :func:`labels`).
    """
    import supervision as sv

    if scene is None:
        if result.frame is not None:
            scene = result.frame
        elif eng is not None:
            scene = frame(eng, result.item)
        else:
            raise ValueError("annotate needs scene=, a result made with frames=True, or eng=")
    scene = scene.copy()
    det = detections if detections is not None else to_detections(result)
    if annotators is None:
        annotators = [sv.BoxAnnotator(), sv.LabelAnnotator()]
    text = labels(det)
    for ann in annotators:
        if isinstance(ann, sv.LabelAnnotator) or type(ann).__name__.endswith("LabelAnnotator"):
            scene = ann.annotate(scene, det, labels=text)
        else:
            scene = ann.annotate(scene, det)
    return scene
