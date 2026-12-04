"""Event clip recording from Python: Engine.record_clip, Clip, list_clips.

Needs the FFmpeg CLI to make an input video (the clip itself is written by
camtensor's own MP4 writer); skipped otherwise.
"""

import json
import os
import shutil
import subprocess
import time

import pytest

import camtensor as ct


def tool(env, default, name):
    for cand in (os.environ.get(env), default, shutil.which(name)):
        if cand and os.path.exists(cand):
            return cand
    return None


FFMPEG = tool("CAMTENSOR_FFMPEG", r"C:\mediamtx-ffmpeg\ffmpeg\bin\ffmpeg.exe", "ffmpeg")


@pytest.mark.skipif(not FFMPEG, reason="ffmpeg not available")
def test_record_clip_from_file_source(tmp_path):
    src = tmp_path / "src.mp4"
    subprocess.run(
        [FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
         "testsrc2=size=640x360:rate=25", "-frames:v", "100", "-c:v", "libx264", "-g", "25",
         "-pix_fmt", "yuv420p", str(src)],
        check=True,
    )
    clips = tmp_path / "clips"
    cfg = {"device": "cpu", "record": {"dir": str(clips), "pre": "1s", "post": 1.5}}
    with ct.Engine(cfg) as eng:
        assert eng.clips_dir == str(clips)
        eng.add_output("o", 64, 64, dtype="u8", layout="nhwc")
        eng.add_stream("cam", f"file:{src}", ["o"], realtime=True, loop=True,
                       record={"pre": 1.0, "triggers": {"motion": False}})
        eng.add_stream("off", f"file:{src}", ["o"], record=False)
        deadline = time.time() + 20
        while eng.stats()["streams"][0]["record_buffer_seconds"] < 1.0:
            assert time.time() < deadline, eng.stats()
            time.sleep(0.1)
        off = [s for s in eng.stats()["streams"] if s["id"] == "off"][0]
        assert off["record_buffer_bytes"] == 0, "record=False disables the pre-event buffer"

        clip = eng.record_clip("cam", pre=1.0, post=1.5, reason="python")
        assert isinstance(clip, ct.Clip)
        assert clip.stream == "cam" and clip.path.endswith(".mp4") and not clip.done
        again = eng.record_clip("cam", reason="again")
        assert again.name == clip.name, "overlapping triggers extend the clip"
        info = clip.wait(timeout=30)
        assert clip.done and clip.info() == info
        # Infinite or huge timeouts wait forever instead of panicking.
        assert clip.wait(timeout=float("inf")) == info
        assert clip.wait(timeout=1e300) == info
        with pytest.raises(ValueError):
            clip.wait(timeout=float("nan"))
        assert info["reasons"] == ["python", "again"]
        assert info["frames"] >= 50 and 2.4 <= info["duration_s"] <= 4.0, info
        assert info["files"] == [clip.path] == clip.files
        with open(clip.path, "rb") as f:
            head = f.read(8)
        assert head[4:8] == b"ftyp"
        with open(clip.sidecar_path) as f:
            side = json.load(f)
        assert side["stream"] == "cam" and side["reason"] == "python"
        names = [c["name"] for c in eng.list_clips()]
        assert f"{clip.name}.mp4" in names and f"{clip.name}.json" in names

        with pytest.raises(KeyError):
            eng.record_clip("missing")
        with pytest.raises(ValueError):
            eng.record_clip("cam", pre=-1.0)

        # The recorded clip decodes as a file source.
        eng.add_output("check", 32, 32, dtype="u8", layout="nhwc", backpressure="block")
        eng.add_stream("replay", f"file:{clip.path}", ["check"], realtime=False, loop=False)
        n, last = 0, time.time()
        while time.time() - last < 2.0:
            try:
                n += eng.recv("check", timeout=0.2).valid_count
                last = time.time()
            except TimeoutError:
                pass
        assert n == info["frames"]
