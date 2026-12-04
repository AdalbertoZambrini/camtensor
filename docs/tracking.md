# Tracking

`ct.Tracker` (Rust: `camtensor::track::Tracker`) gives the detections of
your model stable ids across frames: a ByteTrack-style tracker on the
frames' real timestamps, one state per stream, boxes in camera pixels. It
works with any detector and any class; camtensor runs no model itself.
Published objects carry the track ids ([metadata.md](metadata.md)).

```
batch ──► your detector ──► boxes, scores, classes
                                   │
                    ct.Tracker ────┤  ByteTrack-style tracking (CPU, per stream)
                                   ▼
             TrackResult: track ids, tracks (box, velocity, state), ended ids
```

```python
import camtensor as ct
from ultralytics import YOLO

model = YOLO("yolo11n.pt")
eng = ct.Engine(device="cuda:0")
eng.add_output("det", **ct.ultralytics.output_spec(640, 384), batch=4, max_wait_ms=20)
eng.add_stream("cam1", "rtsp://127.0.0.1:8554/cam1", ["det"])
tracker = ct.Tracker(eng, name="objects")

for batch in eng.batches("det"):
    for r in ct.ultralytics.predict_batch(model, batch):      # boxes in camera pixels
        b = r.result.boxes
        res = tracker.update(r.item, b.xyxy.cpu().numpy(), b.conf.cpu().numpy(),
                             classes=b.cls.cpu().numpy(), coords="source")
        eng.publish(r.item, res)                              # boxes with track ids
        for track_id in res.ended:
            forget(r.item.stream_id, track_id)
```

`ct.ultralytics.track` uses the Ultralytics trackers instead; `ct.Tracker`
also works without Ultralytics, from Rust, and on the timestamps of
motion-gated streams.

## Tracker

`Tracker` follows ByteTrack, with real time steps instead of frame counts:

1. **Prediction.** Every track has a constant-velocity Kalman filter on
   `[cx, cy, w, h]` with velocities in pixels per second. Tracks are
   predicted to the frame's presentation time, so irregular intervals
   (motion gating decoding only keyframes while a scene is static, dropped
   frames, `max_fps`) are handled: an object that moved 120 px in the second
   between two keyframes is still matched. The noise model is ByteTrack's
   (standard deviations proportional to the box size), scaled so that its
   per-frame values hold at `reference_fps` and the process noise grows
   linearly with the time step.
2. **First association.** Confirmed and lost tracks against detections with
   `score >= high_thresh`, cost `1 - IoU * score` (`fuse_score`), at most
   `match_thresh`.
3. **Second association.** The remaining tracks that were matched in the
   previous update against low-score detections (`low_thresh <= score <
   high_thresh`, typically partly occluded objects), cost `1 - IoU`, at most
   `second_match_thresh`. Low-score detections never start tracks.
4. **Tentative tracks** against the remaining high-score detections
   (`tentative_match_thresh`). A track is confirmed after `min_hits`
   matches; an unmatched tentative track is dropped.
5. **New tracks** from unmatched detections with `score >= new_track_thresh`.
6. Unmatched confirmed tracks become **lost**; they keep being predicted and
   can be re-acquired for `max_lost` seconds, then they are **removed** and
   reported once in `ended`.

Matching is optimal (Hungarian algorithm on each connected component of
the feasible pairs, so crowded scenes split into small problems) or greedy.
Classes are matched separately (`per_class`). Every stream has its own
tracks and clock; ids are unique across streams. A stream clock that goes
backwards or jumps by more than `max_time_gap` (reconnect, file loop) ends
the stream's tracks (`reset`).

Boxes are in source (camera) pixels. `update` takes detections in tensor
pixels by default and inverts the item's transform (letterbox, region of
interest, decode-time scaling), like `publish`.

| Parameter | Default | |
|---|---|---|
| `high_thresh` | 0.5 | First-stage detections; may start tracks |
| `low_thresh` | 0.1 | Lowest score used (second stage) |
| `new_track_thresh` | 0.6 | Minimum score of a new track |
| `match_thresh` | 0.8 | Maximum cost, first stage |
| `second_match_thresh` | 0.5 | Maximum cost, second stage |
| `tentative_match_thresh` | 0.7 | Maximum cost for tentative tracks |
| `fuse_score` | true | Cost `1 - IoU * score` in the first stage |
| `min_hits` | 2 | Matches before a track is confirmed |
| `max_lost` | 1.0 s | How long a lost track can be re-acquired |
| `max_time_gap` | 10 s | Larger clock jumps reset the stream |
| `per_class` | true | Never match different class ids |
| `matching` | `hungarian` | or `greedy` |
| `kalman` | `{std_position: 1/20, std_velocity: 1/160, reference_fps: 30}` | Noise model |

CPU cost (one laptop core, shared machine, `cargo run --release -p camtensor
--example tracker_bench`, synthetic scenes with 5% missed and 10% low-score
detections): 0.5–1.1 µs per detection with Hungarian matching, 0.5–0.8 µs
greedy, i.e. 50–180 µs per 100 detections from 10 to 300 objects per frame
(0.5 ms for a frame with 300 objects). With one or two objects per frame
the fixed cost per update dominates (5–7 µs per update, i.e. 250–620 µs
"per 100 detections").

## Rust

```rust
use camtensor::track::{Tracker, TrackerConfig};

let mut tracker = Tracker::new(TrackerConfig::default())?;
engine.register_tracker("objects", tracker.counters());     // stats + Prometheus
for batch in engine.subscribe("det")? {
    for item in batch.items().iter().filter(|i| i.valid) {
        let dets = camtensor::track::to_source(&item.meta, &detect(item), Coords::Tensor)?;
        let update = tracker.update_frame(&item.meta, &dets, Coords::Source)?;
        engine.publish_tracks(&item.meta, &update, Some(&dets))?;
    }
}
```

`TrackDetection::keypoints` may be empty; keypoints are passed through to
the published objects.

## Statistics

A tracker created with an engine (`ct.Tracker(eng, name="objects")`,
`Engine::register_tracker`) appears in `eng.stats()["trackers"]`, the
service's `/v1/stats` and the Prometheus metrics:

| Metric | |
|---|---|
| `camtensor_tracker_tracks_active{tracker}` | Live tracks (tentative, confirmed, lost) |
| `camtensor_tracker_tracks_total{tracker}` | Confirmed tracks |
| `camtensor_tracker_detections_total{tracker}` | Detections given to the tracker |
| `camtensor_tracker_update_us_per_100_detections{tracker}` | Average tracker CPU time |

`tracker.stats()` returns the same counters plus `updates_total` (calls
to `update`).

## Limitations

* Motion only: the tracker has no appearance model, so identities can
  switch when objects cross at the same size and speed or, in edited video,
  across cuts.
* No C API yet; Rust and Python only.
