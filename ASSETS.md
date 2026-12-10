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

| Path | Section | What |
| --- | --- | --- |
| `static/videos/teaser.mp4` | Top | Teaser, 10-20 s, 16:9: the arm moves through ordinary configurations while the rendered robot under the current estimate snaps onto the observed depth points. Plays once, then the page shows `teaser.png`. |
| `static/images/teaser.png` | Top | Fig. 1 of the paper (`figures/heck_fig1.pdf`). Also used as the link-preview image. |
| `static/images/pipeline.png` | Method | Fig. 2 of the paper (`figures/Pipeline v5 (double-column, 1360×342).pdf`). |
| `static/videos/verification.mp4` | Method | Explainer animation: several candidate transforms fit the first view; wrong ones drift off the observed points as the arm moves, leaving one. |
| `static/videos/offline/droid.mp4` | Recorded data | DROID-100 episode: robot model under the running estimate (beige) over the observed points (purple), refining over frames. 4:3 or square. |
| `static/videos/offline/robokeygen.mp4` | Recorded data | Same, RoboKeyGen. |
| `static/videos/offline/inhouse.mp4` | Recorded data | Same, In-House. |
| `static/images/qualitative.png` | Recorded data | Qualitative results figure of the paper (`figures/Figure 3 qualitative 2 (single-column, 680×409).pdf`). |
| `static/videos/online/policy.mp4` | Real robot | Franka moving to the configurations the learned policy picks, with an inset of the estimate converging over the 8 steps. 16:9. |
| `static/videos/online/ours.mp4` | Real robot | One camera placement, learned policy, 8 steps. |
| `static/videos/online/structured.mp4` | Real robot | Same placement, scripted circular trajectory. |
| `static/videos/online/checkerboard.mp4` | Real robot | Same placement, ChArUco routine. |
| `static/images/online_steps.png` | Real robot | Median ADD over steps plot (`figures/Online calibration, real robot (0.55-column, 408×282).pdf`). |
| `static/images/ablation.png` | Analysis | Ablation and test-time scaling figure (`figures/Ablation and scaling (single-column, 680×291).pdf`). |
| `static/videos/summary.mp4` | Video Summary | Summary video, 2-4 min, 16:9, with audio. The "Video" button scrolls here and plays it. |

Other things still open in `index.html` (search for `TODO`):

- the Code button is disabled ("coming soon") until the repository is public;
- the Acknowledgement section is commented out;
- optional: add `poster="static/posters/<name>.jpg"` to videos so a frame shows before they load.
