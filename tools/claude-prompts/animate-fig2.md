Animate Fig. 2 (the method overview) of our paper for the project page, and save it as
`static/videos/pipeline.mp4` in this repository.

## Context
The paper is "Checkerboard No More: Camera Self-Calibration from Robot Kinematics". HECK estimates
the rigid transform between a fixed camera and the robot base from depth images, joint
configurations, and the robot model. The figure's caption in the paper:

> Overview of HECK. Left: the refiner f_theta corrects each candidate transform T_i and the scorer
> g_phi rates its agreement with the observation. Middle: candidates are verified across all visited
> configurations and the highest-scoring one becomes the estimate T_hat_t. Right: a learned policy
> pi selects the next configuration to resolve remaining ambiguity.

## Inputs
- `static/images/pipeline.png`: the static figure (2720x684). The page shows it when the video is missing.
- The vector original is `figures/Pipeline v5 (double-column, 1360×342).pdf` in the paper's Overleaf
  project. Ask me for it, or for the layered design source, if you need sharper layers.

Check the gripper first: the robots must have the Robotiq 2F-85 of our real robot, not the Franka Hand
(see "To do: redraw Figs. 1 and 2" in `ASSETS.md`). If the figure still shows the Franka Hand, stop and tell me.

## Storyboard (propose changes before rendering if something reads better)
1. (0-5 s) Left panel, "Pose Refinement and Scoring": a candidate T_i (robot model, beige, with
   purple points offset) passes through the Refiner f_theta; the correction delta-T moves it to the
   refined T_i, where the points line up. Then the Geometric and Learned scores c_geom and c_learn
   flow into "Score", which outputs c_i,t.
2. (5-12 s) Middle panel, "Cross-Configuration Verification": candidates are sampled ({T_i}); the
   timeline q1,o1 -> q2,o2 -> ... -> qt,ot advances. For each configuration, each candidate's
   score bar fills in. T_1's bars stay low or uneven while T_2's (the correct one) stay high, so
   T_2's total-score box gets the blue highlight: "select the best argmax sum_t c_i,t".
3. (12-17 s) Right panel, "Active Configuration Selection": the state s_t (history, depth,
   estimate T_hat_t) feeds the Policy pi, which proposes the next configuration q_t+1 (green). The
   arm moves to it and the green arrow loops back into the middle panel as the next column (q_t+1,
   o_t+1 = ?).
4. (17-19 s) Hold on the complete figure (about 2 s), then ease back to the opening state (about 1 s) so the loop restarts without a jump.

## Requirements
- The video **loops forever** on the page, so it must loop seamlessly: the last frame flows into the
  first with no jump or flash. Check it: extract the last and first frames with ffmpeg and compare
  them; report the difference.
- The **held complete figure must match `static/images/pipeline.png`** (same layout, size and colors).
  Check it: extract a frame from the hold and diff it against the PNG; report the difference.
- Keep the figure's content, symbols, text, colors and fonts unchanged. Animate what is there; add
  no new claims, labels or numbers. Palette: purple `#995bc6` for observed points, beige `#e5dac6`
  for the rendered robot model, blue `#5d99cf` for the selected estimate, green `#5aae7b` for the
  next configuration, light-gray panels `#f4f4f4`, dark pills `#393939`, Helvetica/Arial.
- 15-20 s, 30 fps, same aspect ratio as the PNG, 2720 px wide (even height), muted.
- H.264 MP4, `yuv420p`, `-movflags +faststart`, under 8 MB (for example `-crf 20 -preset slow`).
- Calm, clean motion: eases, fades and draw-ons; no bouncing or flashy transitions. The figure is
  wide and short, so keep motion legible at about 1000 px display width.

## Suggested approach
Rebuild the figure as layered SVG/HTML (from the layered source, or from the PDF with
`pdftocairo -svg` plus crops of the PNG for the raster renders), animate it with CSS or a small JS
timeline, capture frames with headless Chrome (Playwright or Puppeteer), and encode with ffmpeg.
Manim or Remotion are fine too. Before rendering the full video, show me 4-5 keyframe stills of the
storyboard and wait for my OK.

## Check
Serve the site (`python3 -m http.server 8000`) and open it: Fig. 2 should loop smoothly while on
screen. Keep the scripts you wrote under
`tools/animations/fig2/` so the video can be re-rendered.
