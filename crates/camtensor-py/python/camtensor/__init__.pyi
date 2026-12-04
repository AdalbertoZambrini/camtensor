from typing import (
    Any,
    AsyncIterator,
    Iterator,
    Literal,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    TypedDict,
    Union,
    overload,
)

from . import supervision as supervision
from . import ultralytics as ultralytics

__version__: str
KEYPOINT_TEMPLATE_112: Tuple[Tuple[float, float], ...]

DType = Literal["u8", "uint8", "f16", "float16", "f32", "float32"]
Layout = Literal["nchw", "nhwc"]
Color = Literal["rgb", "bgr", "gray"]
Resize = Literal["stretch", "letterbox", "letterbox_top_left", "crop_center", "none"]
Interp = Literal["bilinear", "nearest"]
Normalize = Union[
    Literal["none", "unit", "imagenet", "symmetric"],
    Mapping[str, Any],
]
Coords = Literal["tensor", "source", "normalized"]
BoxFormat = Literal["xyxy", "xywh", "cxcywh"]
# A list of dicts ({"box": [x1, y1, x2, y2], "score", "class", "class_id", "track_id",
# "keypoints", "attributes"}), an array [N, 4..7] (x1, y1, x2, y2, score, class_id,
# track_id; NumPy, torch, ...), a supervision.Detections, or a TrackResult.
Objects = Any
TrackState = Literal["tentative", "confirmed", "lost", "removed"]
Roi = Union[
    Tuple[float, float, float, float],
    Sequence[Sequence[float]],
    Sequence[float],
    Mapping[str, Any],
]

class TlsOptions(TypedDict, total=False):
    """Certificate checks of ``rtsps://`` streams."""

    verify: bool  # default True; False accepts any certificate (insecure)
    ca: str  # PEM file with the trusted CA certificate(s)
    fingerprint: str  # SHA-256 of the camera's certificate (pinning)

class RecordTriggers(TypedDict, total=False):
    motion: bool
    classes: Sequence[str]
    min_score: float

class StreamRecord(TypedDict, total=False):
    enabled: bool
    pre: Union[float, str]
    post: Union[float, str]
    max_bytes: Union[int, str]
    triggers: RecordTriggers

class ClipInfo(TypedDict, total=False):
    name: str
    stream: str
    files: list[str]
    sidecar: str
    reasons: list[str]
    start_time_ns: Optional[int]
    duration_s: float
    frames: int
    bytes: int
    end_reason: str
    error: str

class ClipFile(TypedDict):
    name: str
    bytes: int
    modified_ns: int

class OnvifProfile(TypedDict):
    token: str
    name: str
    codec: Optional[str]
    width: Optional[int]
    height: Optional[int]
    fps: Optional[float]
    stream_uri: Optional[str]
    media: int

class OnvifDeviceInfo(TypedDict):
    manufacturer: str
    model: str
    firmware_version: str
    serial_number: str
    hardware_id: str

class OnvifDevice(TypedDict, total=False):
    endpoint: str
    address: str
    xaddrs: list[str]
    name: Optional[str]
    hardware: Optional[str]
    location: Optional[str]
    types: list[str]
    scopes: list[str]
    info: OnvifDeviceInfo  # with credentials
    profiles: list[OnvifProfile]  # with credentials
    error: str  # querying the device failed

def version() -> str: ...
def capabilities() -> dict: ...
def list_devices(backend: Optional[str] = None) -> list[Tuple[str, str]]: ...
def discover_onvif(
    timeout: float = 3.0,
    user: Optional[str] = None,
    password: Optional[str] = None,
    targets: Optional[Sequence[str]] = None,
    bind: Optional[str] = None,
    allow_basic_over_http: bool = False,
) -> list[OnvifDevice]: ...

class Tensor:
    @property
    def shape(self) -> list[int]: ...
    @property
    def dtype(self) -> str: ...
    @property
    def device(self) -> str: ...
    @property
    def data_ptr(self) -> int: ...
    @property
    def nbytes(self) -> int: ...
    def __dlpack__(self, *, stream: Any = None, max_version: Any = None, dl_device: Any = None, copy: Optional[bool] = None) -> Any: ...
    def __dlpack_device__(self) -> Tuple[int, int]: ...
    @property
    def __array_interface__(self) -> dict: ...
    @property
    def __cuda_array_interface__(self) -> dict: ...
    def numpy(self) -> Any: ...

class RemoteBatch:
    """A batch received from ``camtensor serve``; holds a service slot until
    released (``release()``, ``with`` block, or garbage collection)."""

    @property
    def tensor(self) -> Tensor: ...
    @property
    def seq(self) -> int: ...
    @property
    def shape(self) -> list[int]: ...
    @property
    def device(self) -> str: ...
    @property
    def items(self) -> list[dict]: ...
    def publish(self, index: int, objects: Sequence[Mapping[str, Any]]) -> None: ...
    def release(self) -> None: ...
    def __enter__(self) -> "RemoteBatch": ...
    def __exit__(self, *args: Any) -> None: ...
    def __dlpack__(self, *, stream: Any = None, max_version: Any = None, dl_device: Any = None, copy: Optional[bool] = None) -> Any: ...
    def __dlpack_device__(self) -> Tuple[int, int]: ...
    @property
    def __cuda_array_interface__(self) -> dict: ...

class ServiceClient(Iterator[RemoteBatch]):
    """Data-plane client of ``camtensor serve``. ``gpu=True`` receives
    batches in GPU memory shared with the service (CUDA VMM IPC, same GPU),
    falling back to host memory (reason in ``fallback``)."""

    def __init__(
        self,
        output: str,
        address: str = "127.0.0.1:7071",
        *,
        token: Optional[str] = None,
        slots: int = 4,
        device: Optional[str] = None,
        gpu: bool = False,
    ) -> None: ...
    @property
    def output(self) -> str: ...
    @property
    def memory(self) -> Literal["cuda", "host"]: ...
    @property
    def fallback(self) -> Optional[str]: ...
    @property
    def tensor_spec(self) -> dict: ...
    @property
    def max_batch(self) -> int: ...
    def recv(self, timeout: Optional[float] = None) -> RemoteBatch: ...
    def publish(self, meta: Mapping[str, Any], objects: Sequence[Mapping[str, Any]]) -> None: ...
    def close(self) -> None: ...
    def __iter__(self) -> "ServiceClient": ...
    def __next__(self) -> RemoteBatch: ...
    def __enter__(self) -> "ServiceClient": ...
    def __exit__(self, *args: Any) -> None: ...

class Frame:
    @property
    def width(self) -> int: ...
    @property
    def height(self) -> int: ...
    @property
    def source_width(self) -> int:
        """Camera picture width in source pixels (``Engine.crop`` region coordinates)."""
    @property
    def source_height(self) -> int:
        """Camera picture height in source pixels."""
    @property
    def format(self) -> str: ...
    @property
    def device(self) -> str: ...
    @property
    def pts(self) -> int: ...

class Item:
    stream_id: str
    valid: bool
    seq: int
    pts: int
    keyframe: bool
    src_width: int
    src_height: int
    transform: Tuple[float, float, float, float, float, float]
    capture_time_ns: Optional[int]
    rtp_timestamp: Optional[int]
    recv_time_ns: int
    ready_time_ns: int
    latency_ms: float
    dropped_since_last: int
    frame: Optional[Frame]
    meta: dict
    def to_source(self, x: float, y: float) -> Tuple[float, float]: ...
    def box_to_source(self, box: Sequence[float]) -> list[float]: ...
    def boxes_to_source(self, boxes: Sequence[Sequence[float]]) -> list[list[float]]: ...

class Batch:
    tensor: Tensor
    output: str
    seq: int
    items: list[Item]
    valid_count: int
    def __len__(self) -> int: ...
    def __getitem__(self, i: int) -> Item: ...
    def __dlpack__(self, *, stream: Any = None, max_version: Any = None, dl_device: Any = None, copy: Optional[bool] = None) -> Any: ...
    def __dlpack_device__(self) -> Tuple[int, int]: ...
    def numpy(self) -> Any: ...

class MetadataSubscription(Iterator[dict]):
    lost: int
    def recv(self, timeout: Optional[float] = None) -> dict: ...
    def __iter__(self) -> "MetadataSubscription": ...
    def __next__(self) -> dict: ...

class Clip:
    @property
    def name(self) -> str: ...
    @property
    def stream(self) -> str: ...
    @property
    def path(self) -> str: ...
    @property
    def sidecar_path(self) -> str: ...
    @property
    def files(self) -> list[str]: ...
    @property
    def done(self) -> bool: ...
    def wait(self, timeout: Optional[float] = None) -> ClipInfo: ...
    def info(self) -> Optional[ClipInfo]: ...

class BatchIterator(Iterator[Batch]):
    def __iter__(self) -> "BatchIterator": ...
    def __next__(self) -> Batch: ...

class Engine:
    def __init__(
        self,
        config: Union[None, str, Mapping[str, Any]] = None,
        device: Optional[str] = None,
        devices: Optional[Sequence[str]] = None,
    ) -> None: ...
    @property
    def device(self) -> str: ...
    @property
    def devices(self) -> list[str]: ...
    @property
    def outputs(self) -> list[str]: ...
    @property
    def streams(self) -> list[str]: ...
    def add_output(
        self,
        name: str,
        width: int = 640,
        height: int = 640,
        *,
        dtype: DType = "f32",
        layout: Layout = "nchw",
        color: Color = "rgb",
        resize: Resize = "letterbox",
        interp: Interp = "bilinear",
        normalize: Optional[Normalize] = None,
        pad: Union[None, float, Sequence[float]] = None,
        batch: int = 1,
        max_wait_ms: int = 0,
        pad_to_max: bool = False,
        keep_frame: bool = False,
        max_fps: Optional[float] = None,
        backpressure: Literal["drop_oldest", "latest_only", "block"] = "drop_oldest",
        queue_depth: int = 4,
        device: Optional[str] = None,
    ) -> None: ...
    def add_stream(
        self,
        id: str,
        url: str,
        outputs: Sequence[str],
        *,
        gating: Union[None, Literal["always", "keyframes", "auto"], Mapping[str, Any]] = None,
        transport: Literal["tcp", "udp"] = "tcp",
        decoder: Optional[Literal["auto", "nvdec", "cpu"]] = None,
        username: Optional[str] = None,
        password: Optional[str] = None,
        region: Optional[Tuple[float, float, float, float]] = None,
        realtime: bool = True,
        loop: bool = True,
        device: Optional[str] = None,
        decode_size: Union[None, str, Mapping[str, int]] = None,
        tls: Optional[TlsOptions] = None,
        record: Union[None, bool, StreamRecord] = None,
    ) -> None: ...
    def remove_stream(self, id: str) -> None: ...
    def record_clip(
        self,
        stream: str,
        pre: Optional[float] = None,
        post: Optional[float] = None,
        reason: str = "api",
    ) -> Clip: ...
    def list_clips(self) -> list[ClipFile]: ...
    @property
    def clips_dir(self) -> str: ...
    def force_active(self, id: str, seconds: float) -> None: ...
    def recv(self, output: str, timeout: Optional[float] = None, device: Optional[str] = None) -> Batch: ...
    def try_recv(self, output: str) -> Optional[Batch]: ...
    def batches(self, output: str, device: Optional[str] = None) -> BatchIterator: ...
    async def arecv(self, output: str, timeout: Optional[float] = None, device: Optional[str] = None) -> Batch: ...
    def abatches(self, output: str, poll: float = 0.25, device: Optional[str] = None) -> AsyncIterator[Batch]: ...
    def crop(
        self,
        frame: Frame,
        rois: Sequence[Roi],
        width: int = 112,
        height: int = 112,
        *,
        dtype: DType = "f32",
        layout: Layout = "nchw",
        color: Color = "rgb",
        resize: Resize = "stretch",
        interp: Interp = "bilinear",
        normalize: Optional[Normalize] = None,
        pad: Union[None, float, Sequence[float]] = None,
        device: Optional[str] = None,
    ) -> Tensor: ...
    def snapshot(
        self,
        frame: Frame,
        *,
        region: Optional[Tuple[float, float, float, float]] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
        quality: int = 90,
    ) -> bytes: ...
    def publish(
        self,
        meta: Union[Item, Mapping[str, Any]],
        objects: Objects = None,
        *,
        boxes: Any = None,
        scores: Any = None,
        class_ids: Any = None,
        labels: Optional[Sequence[Optional[str]]] = None,
        track_ids: Any = None,
        keypoints: Any = None,
        attributes: Optional[Sequence[Optional[Mapping[str, Any]]]] = None,
        coords: Coords = "tensor",
        box_format: BoxFormat = "xyxy",
        extra: Optional[Mapping[str, Any]] = None,
    ) -> None: ...
    def serve_metadata(
        self, listen: str = "127.0.0.1:7072", *, token: Optional[str] = None, insecure: bool = False
    ) -> str: ...
    def subscribe_metadata(self, streams: Optional[Sequence[str]] = None) -> MetadataSubscription: ...
    # Engine statistics; streams[i]["stages"] and outputs[name]["stages"] hold the
    # per-stage latencies (gate, submit, decode, preprocess, batch, deliver, release,
    # total), each {count, mean_ms, p50_ms, p90_ms, p99_ms}; see docs/profiling.md.
    def stats(self) -> dict: ...
    def prometheus(self) -> str: ...
    def config(self) -> dict: ...
    def close(self) -> None: ...
    def __enter__(self) -> "Engine": ...
    def __exit__(self, *args: Any) -> None: ...

class Track:
    id: int
    state: TrackState
    box: list[float]
    score: float
    class_id: Optional[int]
    det_index: Optional[int]
    hits: int
    age: float
    velocity: list[float]
    def to_dict(self) -> dict: ...

class TrackResult:
    stream_id: str
    time: float
    track_ids: list[Optional[int]]
    tracks: list[Track]
    confirmed: list[Track]
    ended: list[int]
    reset: bool
    def objects(self) -> list[dict]: ...
    def __len__(self) -> int: ...

class Tracker:
    active: int
    def __init__(
        self,
        engine: Optional[Engine] = None,
        *,
        name: Optional[str] = None,
        config: Optional[Mapping[str, Any]] = None,
        high_thresh: Optional[float] = None,
        low_thresh: Optional[float] = None,
        new_track_thresh: Optional[float] = None,
        match_thresh: Optional[float] = None,
        min_hits: Optional[int] = None,
        max_lost: Optional[float] = None,
        per_class: Optional[bool] = None,
        matching: Optional[Literal["hungarian", "greedy"]] = None,
    ) -> None: ...
    @overload
    def update(
        self,
        frame: Item,
        boxes: Any,
        scores: Any = None,
        *,
        keypoints: Any = None,
        classes: Any = None,
        coords: Coords = "tensor",
        box_format: BoxFormat = "xyxy",
        timestamp: Optional[float] = None,
    ) -> TrackResult: ...
    @overload
    def update(
        self,
        frame: Batch,
        boxes: Sequence[Any],
        scores: Optional[Sequence[Any]] = None,
        *,
        keypoints: Optional[Sequence[Any]] = None,
        classes: Optional[Sequence[Any]] = None,
        coords: Coords = "tensor",
        box_format: BoxFormat = "xyxy",
        timestamp: Optional[float] = None,
    ) -> list[TrackResult]: ...
    def flush(self) -> list[int]: ...
    def remove_stream(self, stream_id: str) -> list[int]: ...
    def stats(self) -> dict: ...
    def config(self) -> dict: ...
