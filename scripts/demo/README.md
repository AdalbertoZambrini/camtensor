# README demo

Scripts that produce `docs/assets/demo.gif` and `docs/assets/demo-terminal.gif`.

## Camera wall (`demo.gif`)

1. Download the source videos, all public domain or CC0, from Wikimedia Commons.
   `make_clips.py` lists the URLs.

   | File | Source | License |
   |---|---|---|
   | `parking.webm` | BLK-HDPTZ12 Security Camera Parking Lot Surveillance Video | Public domain |
   | `driveway.webm` | IProx CCTV Super HD IP Security Camera For Residential Installation | Public domain |
   | `roundabout.webm` | Roundabout 14 61 | CC0 |
   | `crossing.webm` | DiagonalCrosswalkYongeDundas | CC0 |

2. Cut 16 camera clips: 24 s each, 1080p25 H.264, GOP 2 s, no B-frames. The
   clips are encoded on NVENC with a constant QP, so a still scene produces
   tiny P-frames, as it would on an IP camera.

   ```bash
   python scripts/demo/make_clips.py --src media/ --out media/cams
   ```

3. Download [YOLOX-s](https://github.com/Megvii-BaseDetection/YOLOX) (`yolox_s.onnx`, Apache-2.0), then record:

   ```bash
   python scripts/demo/camera_wall.py --clips media/cams --model yolox_s.onnx --out wall.mp4
   ffmpeg -i wall.mp4 -vf "fps=10,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=200:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle" demo.gif
   ```

   camtensor delivers 640×640 BGR float batches, letterboxed at the top-left with
   pad 114 and no normalisation, which is YOLOX's input contract. Each image goes
   to ONNX Runtime (CUDA) through IOBinding, straight from camtensor's buffer.

   The panel shows live engine statistics. The CPU comparison bars are the
   measured benchmark from [docs/benchmarks.md](../../docs/benchmarks.md).

## Terminal (`demo-terminal.gif`)

Start MediaMTX and publish one clip as `rtsp://127.0.0.1:8554/cam01`, for
example with `ffmpeg -re -stream_loop -1 -i clip.mp4 -c copy -f rtsp rtsp://127.0.0.1:8554/cam01`.
The published GIF uses the clip from [docs/benchmarks.md](../../docs/benchmarks.md),
re-encoded without B-frames as an IP camera sends it (6 Mbit/s, GOP 2 s). Then:

```bash
python scripts/demo/terminal_cast.py --camtensor /path/to/camtensor --url rtsp://127.0.0.1:8554/cam01 --out demo-terminal.gif
# re-render a saved run without running it again
python scripts/demo/terminal_cast.py --cast demo-terminal.cast --out demo-terminal.gif
```

The commands run for real, and their output and timings are also saved as an
asciinema v2 cast. As with `asciinema rec --idle-time-limit`, pauses are
shortened in the animation.

Needs: camtensor, torch (CUDA), onnxruntime-gpu, pillow and FFmpeg.
