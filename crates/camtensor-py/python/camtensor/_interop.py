"""Shared helpers for the framework integrations (:mod:`camtensor.ultralytics`,
:mod:`camtensor.supervision`): coordinate mapping from tensor pixels back to
source pixels, and full-resolution frame extraction.

Private module: the public entry points are re-exported by the integrations.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Sequence, Tuple, Union

if TYPE_CHECKING:
    import numpy as np
    import torch

    from . import Engine, Frame, Item

Affine = Tuple[float, float, float, float, float, float]

#: Masks are resampled to source resolution this many at a time, to bound the
#: temporary memory (N x H x W half floats).
_MASK_CHUNK = 16


def invert_affine(m: Sequence[float]) -> Affine:
    """Inverse of a 2x3 affine ``(a, b, c, d, e, f)`` (``x' = a*x + b*y + c``,
    ``y' = d*x + e*y + f``). Raises ``ValueError`` if it is singular."""
    a, b, c, d, e, f = (float(v) for v in m)
    det = a * e - b * d
    if abs(det) < 1e-12:
        raise ValueError(f"singular transform {tuple(m)}")
    inv = 1.0 / det
    return (e * inv, -b * inv, (b * f - c * e) * inv, -d * inv, a * inv, (c * d - a * f) * inv)


def map_points(xy: "torch.Tensor", m: Sequence[float]) -> "torch.Tensor":
    """Applies the affine ``m`` to points ``[..., 2]`` (returns a new tensor)."""
    a, b, c, d, e, f = (float(v) for v in m)
    x, y = xy[..., 0], xy[..., 1]
    out = xy.clone()
    out[..., 0] = x * a + y * b + c
    out[..., 1] = x * d + y * e + f
    return out


def map_boxes(
    xyxy: "torch.Tensor", m: Sequence[float], clip_wh: Union[None, Tuple[int, int]] = None
) -> "torch.Tensor":
    """Maps axis-aligned boxes ``[N, 4]`` through ``m`` (corner-wise, then
    re-sorted) and optionally clips them to ``[0, w] x [0, h]``."""
    import torch

    a, b, c, d, e, f = (float(v) for v in m)
    if b == 0.0 and d == 0.0 and a > 0.0 and e > 0.0:
        # Scale + translation (every camtensor output transform): a few
        # in-place scalar ops instead of corner mapping and sorting.
        out = xyxy.clone()
        out[:, 0::2].mul_(a).add_(c)
        out[:, 1::2].mul_(e).add_(f)
    else:
        p1 = map_points(xyxy[:, 0:2], m)
        p2 = map_points(xyxy[:, 2:4], m)
        out = torch.cat([torch.minimum(p1, p2), torch.maximum(p1, p2)], dim=1)
    if clip_wh is not None:
        w, h = clip_wh
        out[:, 0::2].clamp_(0, w)
        out[:, 1::2].clamp_(0, h)
    return out


def uniform_scale(m: Sequence[float], tol: float = 1e-4) -> float:
    """Scale of a rotation-free transform with equal x/y scale (letterbox,
    centre crop); raises ``ValueError`` otherwise."""
    a, b, _, d, e, _ = (float(v) for v in m)
    if abs(b) > tol or abs(d) > tol or abs(a - e) > tol * max(abs(a), 1.0):
        raise ValueError(
            "oriented boxes can only be mapped through a uniform-scale transform "
            f"(resize='letterbox' or 'crop_center'), got {tuple(m)}"
        )
    return a


def warp_masks(masks: "torch.Tensor", dst_from_src: Sequence[float], src_w: int, src_h: int) -> "torch.Tensor":
    """Resamples masks ``[N, Ht, Wt]`` that cover the whole tensor image into
    source resolution ``[N, src_h, src_w]`` (same dtype and device).

    ``dst_from_src`` is the camtensor item transform (continuous source pixels
    to tensor pixels). Pixels outside the tensor image are 0.
    """
    import torch
    import torch.nn.functional as F

    n, ht, wt = masks.shape
    out = torch.zeros((n, src_h, src_w), dtype=masks.dtype, device=masks.device)
    if n == 0:
        return out
    a, b, c, d, e, f = (float(v) for v in dst_from_src)
    w, h = float(src_w), float(src_h)
    # affine_grid maps normalised output (source) coords to normalised input
    # (tensor) coords, both with align_corners=False: x = (xn + 1) * W / 2.
    theta = torch.tensor(
        [
            [a * w / wt, b * h / wt, (a * w + b * h + 2 * c) / wt - 1],
            [d * w / ht, e * h / ht, (d * w + e * h + 2 * f) / ht - 1],
        ],
        dtype=torch.float32,
        device=masks.device,
    )
    work = torch.float16 if masks.is_cuda else torch.float32
    grid = F.affine_grid(theta[None], [1, 1, src_h, src_w], align_corners=False).to(work)
    for i in range(0, n, _MASK_CHUNK):
        chunk = masks[i : i + _MASK_CHUNK].to(work)[None]
        sampled = F.grid_sample(chunk, grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0]
        out[i : i + _MASK_CHUNK] = (sampled > 0.5).to(masks.dtype)
    return out


def full_frame(
    eng: "Engine",
    item: Union["Item", "Frame"],
    *,
    color: str = "bgr",
    device: str = "cpu",
) -> Any:
    """The full-resolution frame of ``item`` as an ``H x W x 3`` uint8 image.

    Needs an output created with ``keep_frame=True``. ``color`` is ``"bgr"``
    (OpenCV, supervision) or ``"rgb"``. With ``device="cpu"`` (default) the
    result is a NumPy array; otherwise a torch tensor on that device.
    """
    frame = getattr(item, "frame", item)
    if frame is None:
        raise ValueError(
            "this item carries no full-resolution frame: create the output with keep_frame=True"
        )
    # Crop regions are in camera (source) pixels; the output keeps the
    # decoded size, so a frame scaled while decoding is not up-sampled.
    w, h = frame.width, frame.height
    sw = getattr(frame, "source_width", w)
    sh = getattr(frame, "source_height", h)
    t = eng.crop(
        frame,
        [(0, 0, sw, sh)],
        w,
        h,
        dtype="u8",
        layout="nhwc",
        color=color,
        resize="stretch",
        normalize="none",
        device=device,
    )
    if device == "cpu":
        import numpy as np

        return np.array(t.numpy()[0], copy=True)  # own the memory: crop buffers are pooled
    import torch

    return torch.from_dlpack(t)[0]


def blank_image(width: int, height: int) -> "np.ndarray":
    """A zero-cost ``H x W x 3`` black uint8 placeholder (read-only, broadcast)."""
    import numpy as np

    return np.broadcast_to(np.zeros((1, 1, 3), dtype=np.uint8), (height, width, 3))
