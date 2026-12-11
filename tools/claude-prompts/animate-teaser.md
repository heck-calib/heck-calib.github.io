Animate Fig. 1 (the teaser) of our paper for the project page, and save it as
`static/videos/teaser.mp4` in this repository.

## Context
The paper is "Checkerboard No More: Camera Self-Calibration from Robot Kinematics". The method,
HECK (Hand-Eye Calibration from Kinematics), estimates the rigid transform between a fixed camera
and the robot base using only depth images, joint configurations, and the robot model. It is trained
only on data synthesized from the robot model (URDF) and refines its estimate as the robot moves
through ordinary configurations. No calibration target or real training data is needed.

## Inputs
- `static/images/teaser.png`: the static figure (2000x1295). The page shows it when the video is missing.
- The vector original is `figures/heck_fig1.pdf` in the paper's Overleaf project. Ask me for it, or
  for the layered design source, if you need sharper layers than the PNG gives.

Check the gripper first: the robots must have the Robotiq 2F-85 of our real robot, not the Franka Hand
(see "To do: redraw Figs. 1 and 2" in `ASSETS.md`). If the figure still shows the Franka Hand, stop and tell me. The "Training Data Synthesis" panel keeps the Franka Hand, which the networks are trained on.

The figure has three panels:
1. "Hand-Eye Calibration from Kinematics": the robot model (beige) with the observed point cloud
   (purple), a depth image from the camera, and the HECK pill linking "Estimation" (purple camera)
   to "Ground truth" (beige camera).
2. "Training Data Synthesis": URDF -> rendered depth images -> data, with a "Training" arrow into
   the HECK pill.
3. "Refinement through Ordinary Robot Motion": frames 1 -> 2 -> 3, where the overlay of model and
   points tightens as the robot moves.

## Storyboard (propose changes before rendering if something reads better)
1. (0-3 s) Training Data Synthesis builds up: URDF icon, the depth-image stack fanning out, the data
   cylinder, then the "Training" arrow drawing into the HECK pill.
2. (3-7 s) Hand-eye panel: the robot model appears, the purple observed points fade in, the depth
   image appears; the estimated camera starts off the ground-truth camera and moves onto it.
3. (7-11 s) Refinement panel: frames 1, 2, 3 appear in turn with their arrows; within each frame the
   purple points settle onto the robot.
4. (11-12 s) Hold on the complete figure (about 2 s), then ease back to the opening state (about 1 s) so the loop restarts without a jump.

## Requirements
- The video **loops forever** on the page, so it must loop seamlessly: the last frame flows into the
  first with no jump or flash. Check it: extract the last and first frames with ffmpeg and compare
  them; report the difference.
- The **held complete figure must match `static/images/teaser.png`** (same layout, size and colors).
  Check it: extract a frame from the hold and diff it against the PNG; report the difference.
- Keep the figure's content, text, colors and fonts unchanged. Animate what is there; add no new
  claims, labels or numbers. Palette: purple `#995bc6` for HECK and observed points, beige `#e5dac6`
  for the robot model, light-gray panels `#f4f4f4`, dark pills `#393939`, Helvetica/Arial.
- 8-14 s, 30 fps, same aspect ratio as the PNG, 2000 px wide (even height), muted.
- H.264 MP4, `yuv420p`, `-movflags +faststart`, under 8 MB (for example `-crf 20 -preset slow`).
- Calm, clean motion: eases, fades and draw-ons; no bouncing or flashy transitions.

## Suggested approach
Rebuild the figure as layered SVG/HTML (from the layered source, or from the PDF with
`pdftocairo -svg` plus crops of the PNG for the raster renders), animate it with CSS or a small JS
timeline, capture frames with headless Chrome (Playwright or Puppeteer), and encode with ffmpeg.
Manim or Remotion are fine too. Before rendering the full video, show me 4-5 keyframe stills of the
storyboard and wait for my OK.

## Check
Serve the site (`python3 -m http.server 8000`) and open it: the teaser should loop smoothly while on
screen. Keep the scripts you wrote under
`tools/animations/teaser/` so the video can be re-rendered.
