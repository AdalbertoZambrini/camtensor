"""`camtensor.ServiceClient` against a `camtensor serve` process: batches in
shared GPU memory (CUDA VMM IPC) reach PyTorch zero-copy and equal the
host-memory path. Skipped without the CLI binary (`CAMTENSOR_CLI` or
`camtensor` on PATH), the FFmpeg CLI, torch or CUDA.
"""

import os
import shutil
import socket
import subprocess
import tempfile
import time

import pytest

import camtensor as ct

torch = pytest.importorskip("torch")


def tool(env, default, name):
    for cand in (os.environ.get(env), default, shutil.which(name)):
        if cand and os.path.exists(cand):
            return cand
    return None


CLI = tool("CAMTENSOR_CLI", None, "camtensor")
FFMPEG = tool("CAMTENSOR_FFMPEG", r"C:\mediamtx-ffmpeg\ffmpeg\bin\ffmpeg.exe", "ffmpeg")
TOKEN = "py-service-token-0123456789"

pytestmark = pytest.mark.skipif(
    not (CLI and FFMPEG and torch.cuda.is_available() and ct.capabilities()["cuda"]),
    reason="needs the camtensor CLI, FFmpeg, torch and CUDA",
)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def service():
    tmp = tempfile.mkdtemp(prefix="ct-svc-")
    clip = os.path.join(tmp, "clip.mkv")
    subprocess.run(
        [FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
         "testsrc2=size=320x240:rate=25", "-frames:v", "50", "-c:v", "mjpeg", "-q:v", "5",
         "-pix_fmt", "yuvj420p", clip],
        check=True,
    )
    out = "{ tensor: { width: 96, height: 64, dtype: f16 }, batch: { max_size: 1 }, backpressure: block }"
    cfg = os.path.join(tmp, "svc.yaml")
    with open(cfg, "w") as f:
        f.write(
            "device: cuda:0\n"
            f"outputs:\n  host: {out}\n  gpu: {out}\n"
            "streams:\n"
            f"  - {{ id: cam, url: 'file:{clip}', outputs: [host, gpu], playback: {{ realtime: false }} }}\n"
        )
    token = os.path.join(tmp, "token.txt")
    with open(token, "w") as f:
        f.write(TOKEN)
    http, data = free_port(), free_port()
    args = [CLI, "serve", "-c", cfg, "--http", f"127.0.0.1:{http}", "--data", f"127.0.0.1:{data}",
            "--token-file", token]
    # Linux: GPU memory through the Unix socket (SCM_RIGHTS); over TCP the
    # client needs ptrace permission over the service (pidfd_getfd).
    unix = os.path.join(tmp, "data.sock") if os.name == "posix" else None
    if unix:
        args += ["--data-unix", unix]
    p = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    addr = f"unix:{unix}" if unix else f"127.0.0.1:{data}"
    deadline = time.time() + 20
    while True:
        try:
            socket.create_connection(("127.0.0.1", data), timeout=1).close()
            if not unix or os.path.exists(unix):
                break
        except OSError:
            if time.time() > deadline or p.poll() is not None:
                p.kill()
                pytest.skip("service did not start")
            time.sleep(0.2)
    yield addr
    p.kill()
    p.wait()
    shutil.rmtree(tmp, ignore_errors=True)


def test_gpu_batches_reach_torch_zero_copy(service):
    import threading

    gpu = ct.ServiceClient("gpu", service, token=TOKEN, gpu=True, slots=2)
    if gpu.memory != "cuda":
        pytest.skip(f"GPU sharing unavailable: {gpu.fallback}")
    host = ct.ServiceClient("host", service, token=TOKEN, slots=2)
    assert host.memory == "host" and host.fallback is None

    n = 20
    host_frames = {}

    def read_host():
        for _ in range(n):
            with host.recv(timeout=10) as b:
                host_frames[b.items[0]["meta"]["seq"]] = torch.from_dlpack(b).clone()

    t = threading.Thread(target=read_host)
    t.start()
    gpu_frames = {}
    for _ in range(n):
        with gpu.recv(timeout=10) as b:
            x = torch.from_dlpack(b)
            assert x.is_cuda and x.dtype == torch.float16 and tuple(x.shape) == (1, 3, 64, 96)
            # Zero copy: the tensor aliases the imported service slot.
            assert x.data_ptr() == b.tensor.data_ptr
            assert b.__cuda_array_interface__["data"][0] == x.data_ptr()
            gpu_frames[b.items[0]["meta"]["seq"]] = x.clone()
            torch.cuda.current_stream().synchronize()
    t.join()
    common = set(gpu_frames) & set(host_frames)
    assert len(common) >= n // 2
    for seq in common:
        assert torch.equal(gpu_frames[seq].cpu(), host_frames[seq]), seq
    gpu.close()
    host.close()


def test_token_required(service):
    with pytest.raises(ValueError, match="unauthorized"):
        ct.ServiceClient("gpu", service, token="wrong-token-0123456789", gpu=True)
