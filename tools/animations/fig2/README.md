# Animated Fig. 2 (`static/videos/pipeline.mp4`)

Builds the looping animation of the method overview from the static figure
`static/images/pipeline.png` (2720x684). No vector/layered source is needed: the
PNG is cut into ~85 rectangular or color-keyed regions, each gets an "absent"
image (flat panel background, or inpainted), and every frame blends region by
region between the absent state and the figure following an eased schedule
(fades, directional wipes, bar fills, one travelling sprite). All weights = 1
reproduces the PNG bit-exactly, the 2 s hold *is* the PNG, and the last second
cross-fades back to the opening state (empty panels with titles), so the loop
closes without a jump.

Brief: `tools/claude-prompts/animate-fig2.md`.

## Files

- `render_fig2.py` : the whole pipeline (schedule, compositor, encoder).
- `verify.py`      : checks the MP4 (duration, size, resolution, hold frame vs
                     PNG, first vs last frame).
- `keyframes/`     : five stills of the storyboard, written by `--keyframes`.

## Requirements

Python 3 with numpy, Pillow, scipy, opencv-python (`cv2`, for inpainting) and an
ffmpeg binary (`imageio_ffmpeg` is used if importable, otherwise `ffmpeg` on
PATH). On the lab cluster `~/.conda/envs/foundationpose/bin/python` has all of it.

## Run

```bash
PY=~/.conda/envs/foundationpose/bin/python
cd tools/animations/fig2
$PY render_fig2.py --video --keyframes --workers 8 --frames-dir /tmp/$USER/fig2_frames
$PY verify.py
```

`--video` renders 585 PNG frames (30 fps x 19.5 s, about 600 MB in
`--frames-dir`, default `./_frames`) with up to `--workers` processes (about a
minute with 8), then encodes H.264 / yuv420p / `+faststart` at `--crf 14`
(1.0 MB). Other switches: `--stills 2.1 9.5 ...` writes frames at given times
into `--frames-dir`; `--debug-rects` writes `debug_rects.png` (every element
rectangle, labelled) and `debug_plate.png` (the opening state) there.

## Timeline (seconds, 30 fps)

| time | panel | what happens |
| --- | --- | --- |
| 0.0-5.3 | left | candidate box and robot fade in; Refiner pill; correction arrow draws; a copy of the candidate slides (behind the Refiner pill and the ΔT text) into the refined box and cross-fades into the refined render; T_i arrow out; down arrow; score box, Geometric/Learned pills, their arrows and c_geom / c_learn, the bracket, "Score", the c_i,t line, the legend |
| 5.3-12.2 | middle | "Sample candidates" pill; the candidate cloud wipes in left to right; T_1 / T_2 labels; the time axis draws with q1,o1 -> q2,o2 -> ... -> qt,ot appearing as it passes; the two Total Score rows appear; per configuration the overlays fade in and the score bars fill (T_1 short/uneven, T_2 full) while the total bars grow; the blue selection frame sweeps around T_2's row; "Select the best" box; T^_t arrow |
| 12.2-16.5 | right | arm with the visited path; history / depth / estimate boxes; bracket and "state s_t" arrow; Policy pill; the green arrow draws up and left to "next configuration q_t+1"; the green ghost arm fades in and the segment from q_t to it draws; the green q_t+1 arrow goes back into the middle panel, where the axis extends to q_t+1,o_t+1 = ? and the green column (robot, camera, empty bar) appears |
| 16.5-18.5 | all | hold on the complete figure (identical to `pipeline.png`) |
| 18.5-19.5 | all | ease back to the opening state; the last frame equals the first |

Changing the schedule: edit `build_elements()` (times are in "natural" seconds
and rescaled so that the last element ends at `CONTENT_END`); element
rectangles are in pixel coordinates of the 2720x684 PNG. If the figure is
re-exported with a different layout, the rectangles must be re-measured
(`--debug-rects` helps).

## Verification (last render)

```
size 1.043 MB, 19.50 s, 585 frames, 2720x684, 30 fps, h264 yuv420p
hold frame (t=16.7/17.5/18.3 s) vs pipeline.png : mean abs diff 0.73 (max 59, chroma subsampling)
first vs last frame                              : mean abs diff 0.11
```
