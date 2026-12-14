# Animated teaser (Fig. 1)

Produces `static/videos/teaser.mp4`: a 13.8 s, 30 fps, 2000x1294 H.264 loop of
the paper's Fig. 1. The held frame is pixel-identical (before chroma
subsampling) to `static/images/teaser.png`, and the last frame equals the first
so the loop restarts without a jump.

## How it works

1. `build_layers.py FIG1_PDF WORKDIR` rasterizes the vector figure with
   Ghostscript at 294.1176 dpi (the dpi that reproduces `teaser.png` exactly),
   then cuts the page into layers: the empty panels + titles ("base") and one
   crop + mask per animatable element (URDF icon, depth-image stack, data
   cylinder, arrows, HECK pill, robot model, observed points, depth image,
   both cameras, the curved arrow, labels, legend, frames 1-3 and their
   arrows). Observed points are separated from the robot/photos by purple-hue
   masking; the "robot without points" is inpainted (OpenCV Telea) and is only
   seen while the points are still settling. Compositing every layer at full
   alpha reproduces the original page bit-exactly (the script asserts this).
2. `render_video.py WORKDIR --video OUT.mp4` composes each frame from the
   layers with eased fades, draw-on wipes and small translations (numpy/OpenCV,
   8 worker processes), writes PNG frames to `WORKDIR/frames/`, and encodes with
   ffmpeg (`libx264 -preset slow -crf 14 -pix_fmt yuv420p -movflags +faststart`).
   The storyboard and all timings live in `compose()`.

## Re-render

```bash
PY=/home/yz3669/.conda/envs/foundationpose/bin/python   # needs numpy, Pillow, opencv, imageio_ffmpeg
WORK=/tmp/$USER/anim_teaser            # scratch dir (~200 MB of PNG frames)
PDF=figures/heck_fig1.pdf              # vector original of Fig. 1 (Robotiq 2F-85 version)

$PY tools/animations/teaser/build_layers.py "$PDF" "$WORK"
$PY tools/animations/teaser/render_video.py "$WORK" --video static/videos/teaser.mp4
$PY tools/animations/teaser/render_video.py "$WORK" --check static/videos/teaser.mp4 --png static/images/teaser.png
```

`run.sh` does the three steps above. Useful extras:

* `render_video.py WORK --stills DIR --times 1.6,3.4,5.0,7.0,10.0` writes PNG
  stills (this is how `keyframes/` was made).
* `render_video.py WORK --video OUT --reuse-frames --crf 18` only re-encodes
  the frames already in `WORK/frames/`.
* `--check` prints duration, resolution, size, the mean absolute pixel
  difference of a hold frame against the PNG, and first-vs-last frame.

Ghostscript (`gs`) must be on `PATH`. If `imageio_ffmpeg` is missing, a system
`ffmpeg` is used instead.

## Storyboard (real seconds)

| time | what happens |
| --- | --- |
| 0.0-3.8 | Training Data Synthesis: URDF icon, arrow draws, depth-image stack fans out, arrow, Data cylinder, "Training" arrow draws along its path into the HECK pill. |
| 3.7-7.4 | Hand-eye panel: robot model fades in, purple points settle onto it, ground-truth camera, depth image + frustum, estimated camera slides in, the estimate -> ground-truth arrow draws on, legend. |
| 7.4-11.0 | Refinement: frame 1, 2, 3 appear in turn with their arrows; in each frame the points settle onto the robot. |
| 11.0-12.9 | Hold on the complete figure (= `teaser.png`). |
| 12.9-13.8 | Everything eases out to the empty panels; last frame == first frame. |

## Layer-splitting caveats

* The robot, point cloud, depth image, cameras and curved arrow of panel 1 are
  a single raster in the PDF, so sub-elements are separated by colour/region
  masks rather than true layers. The split is only visible mid-animation; the
  final composite is exact.
* The depth-image stack is one raster too; the fan-out uses three copies of the
  front sheet and cross-fades to the real crop at the end.
