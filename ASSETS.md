# Assets to fill in

The page shows a striped **ASSET PLACEHOLDER** box for every image or video below
until the file exists at its path. Drop the file in, push, and the box turns into
the asset; no HTML edits are needed. The description in each box comes from the
element's `data-asset` attribute in `index.html`, and `data-aspect` sets the box
shape (it only matters while the file is missing).

Videos: H.264 MP4, muted (except the summary), ideally under ~20 MB each
(`ffmpeg -i in.mov -c:v libx264 -crf 23 -preset slow -an -movflags +faststart out.mp4`).
Images: PNG or JPG about 2000 px wide; paper figures can be exported from their PDFs
(`pdftoppm -png -r 300 -singlefile fig.pdf out`).

Paper figures are already exported into `static/images/` (`teaser.png`, `pipeline.png`); re-export them if the figures change.

### To do: redraw Figs. 1 and 2 with the Robotiq 2F-85

The robots in Fig. 1 (`teaser.png`) and Fig. 2 (`pipeline.png`) have the Franka Hand. Our real robot
has a Robotiq 2F-85, and the animations and the Active Configuration Selection video on this page already show it, so please
re-render both figures to match:

1. Re-render every robot in both figures with the FR3 + Robotiq 2F-85. The page's own model,
   `static/scene/lab.glb` with joints in `static/scene/kinematics.json`, can be used for this
   (loading example: `tools/method_clips/scene_mesh.py`). Keep the poses, layout, labels and colors.
2. Leave the "Training Data Synthesis" panel of Fig. 1 as it is: the networks are trained on the
   Franka Hand.
3. Update the figures in the paper too (`figures/heck_fig1.pdf` and
   `figures/Pipeline v5 (double-column, 1360x342).pdf`), so the paper and the page stay the same.
4. Export both to `static/images/teaser.png` and `static/images/pipeline.png` with the command above.
   Do this before making the animated versions (`teaser.mp4`, `pipeline.mp4`) listed below.

The analysis charts (median ADD over steps, ablation, number of candidates) are drawn natively
from `static/data/charts.json`, with hover tooltips. Edit the numbers there. Two
open items for the collaborator are marked `COLLABORATOR TODO` in that file:

- the ablation bars need their error bars (`error`, plus what they are in `error_kind`);
- the RoboKeyGen curve of the candidates plot is derived (2 x mean - DROID-100), not measured;
  replace it with the measured values.

Still missing:

| Path | Section | What |
| --- | --- | --- |
| `static/videos/offline/droid.mp4` | Recorded data | DROID-100 episode with the robot mask under the HECK estimate drawn on **every frame** (purple `#995bc6` fill at ~45% opacity plus a solid outline). Full episode or a 10-20 s clip. |
| `static/videos/offline/robokeygen.mp4` | Recorded data | Same, a RoboKeyGen sequence. |
| `static/videos/offline/inhouse.mp4` | Recorded data | Same, an In-House sequence. |
| `static/videos/teaser.mp4` | Top | *Optional.* Animated Fig. 1: paste `tools/claude-prompts/animate-teaser.md` into Claude Code. Plays once, then shows `teaser.png`; without it the PNG shows directly. |
| `static/videos/pipeline.mp4` | Method | *Optional.* Animated Fig. 2: paste `tools/claude-prompts/animate-fig2.md` into Claude Code. Plays once, then shows `pipeline.png`; without it the PNG shows directly. |

## Method clips (included)

`static/videos/method/{motion,candidates,refine,score}.mp4` and their companion
`.jpg` posters show four steps from an instrumented replay of an in-house HECK
run. The H.264 loops play while visible and pause offscreen. See
[replay and rendering instructions](tools/method_clips/README.md).

## Random DROID episodes: stock calibration vs. HECK

The page builds one draggable before/after slider per entry in `static/data/droid_compare.json`
(left of the divider: DROID's shipped extrinsics; right: HECK). To fill it:

1. Draw episodes at random from DROID (no hand-picking, no filtering on how well HECK does) and write
   how in the manifest's `sampling` field, e.g. "6 episodes, uniform over DROID-100, numpy seed 0".
2. For each episode render the same frame (or clip) twice: robot mask from DROID's stock extrinsics
   in orange (`#e8bc95` fill, `#a87048` outline) and from the HECK estimate in purple (`#995bc6` fill,
   `#643c81` outline). Same size; images (`.jpg`/`.png`) or `.mp4` clips (the pair then plays in sync).
3. Save them as listed in the manifest (`static/images/droid_compare/epNN_stock.jpg`,
   `epNN_heck.jpg`, or change the paths) and set each `id` to the DROID episode id. Add or remove
   entries freely; `aspect` sets the slider shape.

Colors: match the paper's figures. HECK and observed points are purple (`#995bc6`), the robot
model is beige (`#e5dac6`), and in comparisons checkerboard is orange (`#e8bc95`) and structured
motion green (`#93bea6`).

Other things still open in `index.html` (search for `TODO`):

- the Code button is disabled ("coming soon") until the repository is public;
- the Acknowledgement section is commented out;
- optional: add `poster="static/posters/<name>.jpg"` to videos so a frame shows before they load.

## Active Configuration Selection video

The video replays the recorded runs of one camera placement (placement 14),
rendered from the former interactive scene. To show another, add its JSON, points
and photos under `static/scene/streams/` and re-render with
[`tools/active_video`](tools/active_video/README.md).
See [stream format and writer](static/scene/STREAM_FORMAT.md) and
[scene asset credits](static/scene/CREDITS.md).
