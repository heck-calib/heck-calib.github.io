# Active Configuration Selection video

The page shows `static/videos/online/active_pose14.mp4`, a 2×2 video of placement 14:
Checkerboard, Structured motion and HECK replayed by the former three.js viewer, plus a
chart of the measured ADD after each step. The browser no longer loads three.js.

`viewer.html` is that viewer on its own page. `capture.mjs` records it frame by frame in
headless Chrome under a virtual clock, so playback matches the viewer's 0.5× autoplay at
30 fps regardless of render speed. `compose.mjs` lines the methods up step by step (each
move ends on the same frame in all three panels; a shorter move holds its previous capture
longer first), draws the chart from the stream's `add_cm`, and encodes with FFmpeg.

Requirements: Node 22+, Google Chrome, FFmpeg with libx264.

```sh
# From the repository root:
python3 -m http.server 44391 --bind 127.0.0.1 &
CAP=/tmp/heck-active
for m in checkerboard structured heck; do
  node tools/active_video/capture.mjs http://127.0.0.1:44391/tools/active_video/viewer.html $m "$CAP" &
done; wait        # ~15 min with SwiftShader
node tools/active_video/compose.mjs static/scene/streams/real/pose_14.json "$CAP" \
  static/videos/online/active_pose14.mp4 static/videos/online/active_pose14.jpg --ffmpeg /path/to/ffmpeg
```

To show another placement, point `data-stream` in `viewer.html` at its stream (see
[`static/scene/STREAM_FORMAT.md`](../../static/scene/STREAM_FORMAT.md)), render, and update
the video paths in `index.html`.
