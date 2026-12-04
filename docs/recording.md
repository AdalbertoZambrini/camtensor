# Event clips

camtensor can save short MP4 clips around an event (a detection, motion, a
doorbell, an API call) **without re-encoding**: the camera's compressed
H.264 / H.265 / MJPEG packets are written into the file as they arrived.
Recording costs no decode, no encode and no GPU time, and it does not depend
on FFmpeg being installed.

```
           ┌──────── every packet (also those the gate skips) ────────┐
ingest ──► │ pre-event buffer: last `pre` s, starts at a keyframe     │ ──► gate ──► decoder
           └───────────────┬───────────────────────────────────────────┘
       trigger ──►  clip = buffer from the last keyframe ≤ now − pre
                          + live packets until `post` s after the last trigger
                          ──► writer thread ──► clips/<stream>-<time>.mp4 + .json
```

## Configuration

```yaml
record:                 # engine defaults; every stream keeps a pre-event buffer
  dir: clips/           # created if missing; clips are only written here
  pre: 5s               # kept before the trigger ("500ms", "5s", "2m" or seconds)
  post: 10s             # recorded after the last trigger
  max_bytes: 64MiB      # pre-event buffer cap per stream
  max_clip: 300s        # a clip that keeps being extended ends here
  max_clip_bytes: 512MiB
  max_metadata: 10000   # metadata messages copied into a sidecar
  triggers:
    motion: false       # clip when the motion gate turns active (gating: auto)
    classes: [person]   # clip when published metadata contains these classes
    min_score: 0.5
streams:
  - { id: door,  url: ..., outputs: [det], record: { pre: 10s, triggers: { motion: true } } }
  - { id: lobby, url: ..., outputs: [det], record: { enabled: false } }
```

Without a top-level `record:`, only streams with a `record:` block keep a
pre-event buffer (`dir` then defaults to `clips`). `record.enabled: false`
at the top level keeps the defaults but turns the buffers off unless a
stream asks for one. A stream without a buffer can still record: the clip
starts at the next keyframe.

`camtensor serve --record-dir clips --record-pre 5s --record-post 10s
[--record-on-motion] [--record-classes person,car]` sets the same options
from the command line.

## Triggers

| API | Call |
|---|---|
| Rust | `let clip = engine.record_clip("door", Some(pre), Some(post), "doorbell")?; clip.wait(None)?` |
| Python | `clip = eng.record_clip("door", pre=5, post=10, reason="doorbell"); info = clip.wait(60)` |
| C | `ct_engine_record_clip(e, "door", 5.0, 10.0, "doorbell", &clip); ct_clip_wait(clip, -1, &json); ct_clip_free(clip);` |
| REST | `POST /v1/streams/door/clips` with `{"pre": 5, "post": "10s", "reason": "doorbell"}` (every field optional) → `202 {"name", "file", "sidecar", "url", ...}` |
| Motion | `triggers.motion: true`: the gate's idle → active transition (`gating.mode: auto`) |
| Metadata | `triggers.classes`: an object of one of these classes (label, or class id as text) with `score ≥ min_score` in a published message (`Engine::publish`, data plane) |

`pre` and `post` default to the stream's settings; `pre` cannot exceed what
the buffer holds. The call returns at once with a handle; the files are
written when the clip ends.

**Overlapping triggers extend the same clip:** while a clip of the stream
is recording, any trigger (API, motion, metadata) moves its end to `post`
seconds after the new trigger and returns a handle to the same clip; the
sidecar lists every trigger. After a clip has ended, the next trigger starts
a new clip (whose pre-event part may overlap the previous one).

## Files

| File | Content |
|---|---|
| `<stream>-<UTC time>.mp4` | First (usually only) segment, e.g. `door-20261201T100000040Z.mp4` |
| `<stream>-<UTC time>-s2.mp4`, `-s3` ... | Further segments (reconnects, parameter changes) |
| `<stream>-<UTC time>.json` | Sidecar, written last (its presence means the clip is complete) |

Files are written to `<name>.part` and renamed, so a listed file is always
complete. Stream ids are made file-name safe (`site/cam 1` → `site_cam_1`)
and a numeric suffix avoids collisions.

The MP4 is a faststart file (`moov` before `mdat`) with one video track:

* H.264 as `avc1` + `avcC`, H.265 as `hvc1` + `hvcC`, built from the parameter
  sets of the first keyframe (they are taken out of the samples, which are
  length-prefixed), MJPEG as `mp4v` with object type 0x6C (plays in FFmpeg /
  VLC; browsers do not play Motion JPEG).
* 90 kHz media clock from the stream's `pts`. Packets arrive in decode order:
  decode timestamps are derived from the presentation timestamps, B-frames
  get composition offsets (`ctts`) and an edit list so that presentation
  starts at 0. Sync samples (`stss`) mark the keyframes. A pts jump of more
  than 10 s (either way) closes the segment; packets after a loss are
  skipped until the next keyframe, so a gap shows as a longer frame instead
  of artefacts.
* Capture time: `mvhd` / `tkhd` / `mdhd` `creation_time` (seconds) and
  QuickTime metadata keys `com.apple.quicktime.creationdate` (RFC 3339,
  milliseconds), `camtensor.start_time_ns`, `camtensor.start_time_source`
  (`capture` = RTCP sender reports, `receive` = when camtensor received the
  first packet), `camtensor.stream`, `camtensor.clip`, `camtensor.reason`.
  `ffprobe -show_format` prints them as format tags.

Sidecar (`<name>.json`):

```json
{
  "v": 1, "name": "door-20261201T100000040Z", "stream": "door",
  "reason": "doorbell",
  "triggers": [{ "reason": "doorbell", "time": "2026-12-01T10:00:00.040Z", "time_ns": 1796119200040000000 },
               { "reason": "metadata:person", "time": "...", "time_ns": 0 }],
  "start_time": "2026-12-01T09:59:54.880Z", "start_time_ns": 1796119194880000000,
  "start_time_source": "capture",
  "duration_s": 16.2, "frames": 405, "bytes": 2650112, "pre_s": 5.0, "post_s": 10.0,
  "end_reason": "completed",
  "segments": [{ "file": "door-20261201T100000040Z.mp4", "start_time": "...", "start_time_ns": 0,
                 "first_pts": 2923200, "duration_s": 16.2, "frames": 405, "bytes": 2650112,
                 "width": 1920, "height": 1080, "codec": "h264", "end": "end" }],
  "skipped_packets": 0,
  "metadata": [ { "v": 1, "type": "objects", "stream": "door", "pts": 2923200, "objects": [...] } ]
}
```

`metadata` holds the messages published for the stream during the clip,
including the pre-event part (see [metadata.md](metadata.md) for the
schema); their `pts` / `rtp_timestamp` match the frames of the file.
`end_reason`: `completed`, `max_duration`, `max_bytes`, `expired` (the
stream stopped delivering packets past the deadline), `shutdown` (stream
removed or engine stopped; the clip is written with what was received).

### Listing and downloading

| Rust | Python | REST |
|---|---|---|
| `engine.list_clips()` | `eng.list_clips()` | `GET /v1/clips` → `[{"name", "bytes", "modified_ns"}]`, newest first |
| `engine.clip_file(name)` | `os.path.join(eng.clips_dir, name)` | `GET /v1/clips/{name}` (`video/mp4` or `application/json`, single `Range` supported for seeking) |

The REST endpoints use the service token like every other endpoint. A file
name must be a plain clip name (`[A-Za-z0-9][A-Za-z0-9._-]*` ending in `.mp4`
or `.json`, no `..`); anything else (`../`, encoded separators, absolute
paths, other extensions, unfinished `.part` files) is refused, the resolved
path (symbolic links resolved) must stay inside the clips directory, and
links are not listed. A browser `<video>` cannot send the bearer header: fetch
the file with the header and play it from a blob URL.

## Reconnects and resolution changes

A clip **continues in a new segment** after a reconnect: when the stream
disconnects, the current file is closed (`"end": "disconnected"` in the
sidecar); when it comes back before the clip's deadline, the first keyframe
opens `<name>-s2.mp4`. The deadline follows the stream clock (`pts`
continue across reconnects, advanced by the time spent reconnecting), and a
clip whose stream never comes back ends `expired` a few seconds after its
deadline. The pre-event buffer is cleared on a disconnect.

New parameter sets (resolution, profile, any SPS/PPS/VPS change) on a
keyframe close the current file and open the next segment
(`"end": "parameters_changed"`), since an MP4 track has one decoder
configuration.

## Cost

The pre-event buffer holds references to the packets ingest already
allocated (refcounted `Bytes`, no copy): the only extra memory is the
payload kept alive for `pre` seconds (plus up to one GOP, since the buffer
starts at a keyframe) and about 80 bytes of bookkeeping per packet. Each
packet costs one uncontended lock and a few atomic increments on the
stream's decode thread; nothing is done when recording is off. Clips are
written by a separate thread per clip, from memory, when the clip ends.

Measured on the development machine (RTX 5070 Laptop, Windows 11), 16 ×
1080p25 H.264 `file:` sources paced in real time (1.17 Mbit/s, 2 s GOP),
10 s pre-event buffer, keyframe-only gating so that decoding does not hide
the difference, `camtensor bench ... --record-pre 10`, two runs each:

| 16 × 1080p25, 10 s buffer | Without buffer | With buffer |
|---|---|---|
| Process CPU (sysinfo, 100% = one core), run 1 / run 2 | 5.1% / 3.8% | 4.9% / 5.0% |
| Peak RSS, run 1 / run 2 | 490 / 484 MB | 558 / 565 MB |
| Held by the buffers | - | 41.8 MiB, 4546 packets (11.4 s per stream on average) |
| Throughput (keyframes decoded) | 7.97 img/s | 7.92 / 7.97 img/s |

The CPU difference is within the run-to-run noise (±1% of a core). In
isolation `Recorder::push` costs about 100 ns per packet (release build,
`cargo test --release -p camtensor --lib record::tests::push_cost --
--ignored`), i.e. about 40 µs per second for 16 × 25 fps. Memory grows by
the payload held (≈ 2.6 MiB per stream here: 10 s plus up to one 2 s GOP
at this bitrate) plus allocator overhead (RSS +70–80 MB for 42 MiB of
payload): budget roughly `streams × bitrate × (pre + GOP) × 1.8`, and use
`max_bytes` to cap high-bitrate cameras.

## Verification

* Unit tests of the muxer: box tree, `stts`/`ctts`/`stss`/`stsz`/`stco`
  (and `co64` beyond 4 GiB), edit list for B-frames, `avcC`/`hvcC` round trips
  through the parsers, timestamps with gaps and duplicates.
* `crates/camtensor/tests/record.rs` records from MediaMTX (H.264, H.264
  with two B-frames, H.265 with keyframe-only gating, MJPEG) and checks with
  `ffprobe -count_frames`: codec, size, duration within `pre + post + 1 GOP`,
  25 fps frame count equal to the recorder's, presentation order of
  B-frames, metadata tags; then decodes each file again through a `file:`
  source and compares the frame count. It also covers overlapping
  triggers, a reconnect at a new resolution (two segments, 1280x720 then
  640x360), motion and metadata triggers.
* Manually, with `camtensor serve --record-dir ...` and MediaMTX relaying the
  1080p demo cameras: clips downloaded from `GET /v1/clips/{name}` play and
  seek in Chromium (H.264 1080p, H.264 with B-frames, H.265 720p:
  `video.duration` 7.9 s, no decode errors, range requests used for
  seeking), and `ffmpeg -v error -i clip.mp4 -f null -` reports nothing.

## Limitations

* One video track; no audio.
* Raw capture devices (`device:` sources delivering decoded frames) cannot
  be recorded without encoding; MJPEG webcams can.
* Clips are assembled in memory and written when they end (bounded by
  `max_clip_bytes` and `max_clip`); a crash loses the clip being recorded.
* Browsers play H.264 everywhere and H.265 only where the platform has an
  HEVC decoder (Safari, Edge/Chrome with hardware support); MJPEG clips
  need a desktop player.
* Packets dropped by ingest backpressure (the decode thread far behind)
  are missing from clips too; they show as a frozen frame until the next
  keyframe.
