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

The analysis charts (median ADD over steps, ablation, number of candidates) are drawn natively
from `static/data/charts.json`, with hover tooltips and a table view. Edit the numbers there. Two
open items for the collaborator are marked `COLLABORATOR TODO` in that file:

- the ablation bars need their error bars (`error`, plus what they are in `error_kind`);
- the RoboKeyGen curve of the candidates plot is derived (2 x mean - DROID-100), not measured;
  replace it with the measured values.

Still missing:

| Path | Section | What |
| --- | --- | --- |
| `static/videos/compare/checkerboard.mp4` | Checkerboard vs. HECK | Checkerboard routine at one showcase camera placement, 8 steps, board in the gripper. 16:9, sped up. Use the same placement and framing for all three videos, synced if possible; pick one where HECK succeeds and the checkerboard struggles. |
| `static/videos/compare/structured.mp4` | Checkerboard vs. HECK | Same placement, scripted circular trajectory. |
| `static/videos/compare/ours.mp4` | Checkerboard vs. HECK | Same placement, configurations chosen by the learned policy; ideally an inset of the estimate converging on the depth points. |
| `static/images/compare/checkerboard.png` | Checkerboard vs. HECK | Robot model under the checkerboard's final estimate overlaid on the camera image or depth points at that placement, with its ADD. 16:9. |
| `static/images/compare/structured.png` | Checkerboard vs. HECK | Same, structured motion's final estimate. |
| `static/images/compare/ours.png` | Checkerboard vs. HECK | Same, HECK's final estimate. |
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

## Interactive calibration playback

The interactive scene is built and currently plays a clearly labeled synthetic
example when measured recordings are unavailable. Add placement JSON (and
optional points/RGB) under `static/scene/streams/`. Set `data-stream` on
`#calibration` to a single JSON, or set `data-index` to the placement index for
a selector and keep `data-stream` as fallback. No GLB, video, or viewer changes
are needed.
See [stream format and writer](static/scene/STREAM_FORMAT.md) and
[scene asset credits](static/scene/CREDITS.md).
