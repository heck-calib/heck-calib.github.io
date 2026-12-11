# Reproduce the Method clips

The clips follow one recorded in-house HECK experiment (real ZED depth and
measured joint states). Replay uses the saved `*_depth.npy` and `*_meta.json`
files; intrinsics and reference extrinsics come from the experiment summary
and `metrics.json`. RGB and robot control are not used. The reference
extrinsics are **only** used for error reporting.

Reproduction requires the inference code (to be released), the recorded data,
and the original refiner and scorer checkpoints. Pass the checkpoint paths
explicitly; the dump records their checksums.

## Offline GPU replay and display passes

Use a scratch GPU environment with the inference repository's dependencies:
PyTorch, torchvision, nvdiffrast, PyTorch3D, MuJoCo, NumPy, SciPy, trimesh,
Kornia, OpenCV, Pillow, transformations and scikit-learn. Use versions of
nvdiffrast and PyTorch3D compiled against that environment's PyTorch and CUDA.
The replay is offline and does not connect to any robot or camera.

The rendered version used a Python 3.12 environment with PyTorch `2.14.1+cu130`, the CUDA 13.0 toolkit,
nvdiffrast `0.4.0`, and PyTorch3D `0.7.9`. With that newer Torch/CUDA, PyTorch3D's
extension needed `-std=c++20` in `setup.py` and the unused Pulsar sources and
bindings excluded for linking. Its actual sampling/neighbor kernels were
unmodified. Older CUDA/PyTorch installations should follow the inference
repository's supported environment. Small numerical differences in a replay
can rerank near-tied candidates; the renderer selects examples from the dump.

From the website repo, set paths to the scratch copies, then run:

```sh
export PYTHONPATH="/path/to/robot-depth-calib${PYTHONPATH:+:$PYTHONPATH}"
DUMP=/path/to/scratch/calibration-replay
EPISODE=/path/to/recorded-episode
REFINER=/path/to/refiner-checkpoint
SCORER=/path/to/scorer-checkpoint
RAW_GLB=/path/to/scene-build/lab-raw.glb

# In the scratch GPU environment:
python tools/method_clips/replay.py "$EPISODE" "$DUMP" --refiner "$REFINER" --scorer "$SCORER"
# In the Blender/bpy environment (uses the uncompressed output of tools/scene/build.py):
/path/to/bpy-python tools/method_clips/scene_mesh.py \
  "$RAW_GLB" static/scene/kinematics.json "$DUMP/motion.npz" "$DUMP/display_mesh.npz" \
  --episode "$EPISODE"
# Back in the scratch GPU environment:
python tools/method_clips/prepare.py "$DUMP" "$DUMP/display_mesh.npz"

# CPU only: Python with NumPy, SciPy, OpenCV, Pillow, and FFmpeg with libx264.
python tools/method_clips/render.py "$DUMP" "$DUMP/review" --ffmpeg /path/to/ffmpeg \
  --display-redactions tools/method_clips/display_redactions.json
```

Use Arial/Liberation Sans (`METHOD_FONT_PREFIX` overrides the path prefix,
without `-Regular.ttf` / `-Bold.ttf`). The renderer writes the MP4s and posters
under `static/videos/method/` by default. Use `--out` to preview in scratch.
It extracts hold and transition contact sheets from the encoded MP4s, checks the first/last frames
and the 6 MB size limit, and writes `clips.json` with sizes and durations.

## What is measured and what is diagrammed

- `motion.npz`: recorded depth and joints, HECK's first-three-frame motion
  mask, box and back-projected center, original view grid and all 648 initial
  transforms. The changing viewpoint and thinning/coloring of depth points are
  display choices, not an extra localization step.
- `iterations.npy` and `network_points.npy`: actual first-frame poses before
  each refiner call, the last corrected pose, and the actual sampled pairs fed
  to the refiner. `new_*.npz` contains the per-iteration poses for every birth.
  The clip shows selected iterations and kept/pruned candidates with the
  FR3 + Robotiq display geometry and measured depth, not the network input
  tensors.
- `observed_display.npz`: fixed robot and background depth samples. Each robot
  point comes from a different 1.6 cm 3D cell, with the same spacing on the arm
  and the wrist assembly. Robot samples must be near the visible reference
  render (2.8 cm for the arm, 5 cm for the gripper, bracket and wrist camera)
  and above the tabletop band. The reference render identifies components but
  supplies no points. The refiner clips the sample to each crop and layers
  small purple dots above the beige prediction and lighter background points.
  A beige side-view inset of the same recorded gripper opening shows the
  Robotiq linkages when the recording camera views them edge-on. The
  back-projection view and candidate clip reuse the observed robot sample.
  Depth holes are not filled.
- `pool_*.npz`: the fixed candidate transforms, birth, raw geometric/learned
  scores, per-frame median/MAD-normalized scores, across-frame medians,
  ranks, fused leaderboard and adopted estimate at each update. Results in the
  clip are from update 10; the two poses were scored on frames 7–10. The three
  residual examples are from frames 7, 8 and 10. They are computed from the
  FR3 + Robotiq depth and observed depth under the same poses and crop
  protocol, then reprojected into the camera plane for display. They are not
  the pixel residuals used to calculate the logged scores. The rank shown is
  a place in the full pool, not a ranking of just the two shown poses.
- `episode.json`: the final transform and ICP-polished transform, along with
  trace, settings provenance, and checkpoint hashes. The local replay's
  polished estimate had 0.86 cm ADD against the recording's reference using
  the paper replay's FR3 metric (archived replay: 0.88 cm). The scoring clip
  ends before ICP; it does not depict the active configuration policy.

The motion clip shows all three absolute depth differences: their thresholded
union is equivalent to testing the per-pixel range across valid frames, before
the method cleans the mask. Its 3D view samples the actual mask in 3D cells,
prioritizing measured wrist points only where the motion mask contains them;
it does not add static robot surfaces. `display_redactions.json` removes a small amount of
background from two motion frames and their derivative display passes. This is
a presentation-only mask; the estimator and its output are unchanged. Omit it
for a different reviewed episode, or provide recording-specific boxes.

The candidate-generation clip uses the website's FR3/Robotiq display rig
(without the calibration board). Six rotations illustrate the actual
centroid-seeding calculation; each highlighted viewing direction and roll is
read from the real rotation grid. The small multiples use persisted initial
transforms after swept-box alignment or translation perturbation. The camera
is pulled back for display without changing these transforms. Beige candidate
meshes and purple measured points match the palette of the overview figure.

**Display geometry vs. estimator geometry.** The clips render the FR3 and
Robotiq 2F-85 used in the experiment, with the same rig as the website viewer
and the gripper opening read from each recorded robot state (fully open in this
episode). This includes the predicted depth, back-projected comparison clouds,
retained-candidate thumbnails and illustrative residual heatmaps. In both this
replay and the paper's real-robot replay, the estimator actually rendered a
Panda arm **with its Franka hand included** for the refiner, learned scorer and
geometric depth scoring. Both checkpoints were trained on that Panda/Franka
geometry; the estimator only switched to FR3 + Robotiq for ICP. The clips show
unchanged candidate poses, scores, medians and ranks from the real replay, not
values recomputed on the display geometry.

This replay refines the first pool for ten iterations before scoring/pruning
and uses the incremental scoring window for later additions. It only shows
scores where the replay scored a candidate on that frame.

## Preview test

With the static website served (see the repository README), run:

```sh
node tools/method_clips/check-browser.mjs http://127.0.0.1:44329/ /path/to/review
```

This verifies HTTP loads, autoplay, muted inline playback, wrap and offscreen
pause, and saves screenshots and CDP logs at 1280 px and 390 px. It checks for
script errors and Method-video errors separately from the site's known missing
placeholder assets. Use `CHROME` to choose the browser binary or
`CHROME_NO_SANDBOX=1` only if required by your test container.
