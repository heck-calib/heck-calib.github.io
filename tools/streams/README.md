# HECK real-robot streams

These tools build and validate the paper’s 25 DROID/FR3 placements.
The website plays back Placement 14.
Use copies of the datasets and stage the result **outside** the website until RGB
review and validation are complete. None of these tools interact with hardware.

## Inputs and commands

- `DATA/experiments/` is the `real_robot_droid_20261123` snapshot's experiment
  tree. Only `results/runs.csv`, the selected runs’ `episode.npz`, `conditions.json`,
  `gt_extrinsics.json`, `metrics.json`, `policy_depthcalib_real_summary.json`,
  `frames/*_meta.json`, and the `pose.json` files are needed. Old absolute paths
  in the manifest are mapped to `DATA` by their pose/method/run suffix.
- `REPLAY` is `analysis/truncation/replay.json` from the paper analysis. It stores
  depthcalib `finish()` poses, not the live in-episode estimates. The replay
  used for release has SHA-256
  `9239360de0721b197fe44d619c32b90a3edc16d2dc855ced2a7e4d1b14c9f213`.
- `PAPER_MODEL` is `depthcalib/assets/fr3_robotiq_2f85/fr3_robotiq_2f85.xml`
  from `robot-depth-calib` (`33802dc6ed206c200b11a006bce409f264d2f78b`),
  with its original `../franka_fr3/assets/` and `../robotiq_assets/` meshes.
  These meshes are **not** interchangeable with the playback model for ADD.
- `MENAGERIE` is the locally available MuJoCo Menagerie directory with both
  `franka_fr3/` and `robotiq_2f85/`. Use the scene's `kinematics.json` for its
  gripper linkage lookup; this keeps the sampled finger geometry consistent.
- `ROBOTS` is the UniEnv robots asset library root, with
  `assembled/droid/package.toml`, `parts/mounts/droid_zed_mini_wrist_mount/`,
  and `parts/cameras/zed_mini/`. The wrist meshes are for depth segmentation,
  not collision QA.

From the website root, with these input variables set (use absolute input and
scratch paths):

```sh
WORK=$(realpath ../scene_build/real)
mkdir -p "$WORK/mamba-cache"
export XDG_CACHE_HOME="$WORK/mamba-cache"
export MUJOCO_GL=egl

# First gate: per-estimate check against recorded metrics and published medians.
micromamba run -n unienv-sim python -B tools/streams/build_real.py \
  --data "$DATA" --replay "$REPLAY" --paper-model "$PAPER_MODEL" --metrics-only

# Fit the visual board attachment separately; this does not change ADD.
micromamba run -n unienv-sim python -B tools/streams/fit_board.py \
  --data "$DATA" --kinematics static/scene/kinematics.json \
  --output "$WORK/board-poses.json" --qa-report "$WORK/board-qa.json"

# The full build always runs the first gate again.
micromamba run -n unienv-sim python -B tools/streams/build_real.py \
  --data "$DATA" --replay "$REPLAY" --paper-model "$PAPER_MODEL" \
  --menagerie "$MENAGERIE" --robots "$ROBOTS" --kinematics static/scene/kinematics.json \
  --privacy tools/streams/real_rgb_redactions.json --output "$WORK/staged-release" \
  --board-poses "$WORK/board-poses.json" --qa-report "$WORK/qa.json" --overlays "$WORK/qa-overlays"

micromamba run -n unienv-sim python -B tools/streams/validate_real.py \
  --streams "$WORK/staged-release" --data "$DATA" --paper-model "$PAPER_MODEL" \
  --arm-model "$MENAGERIE/franka_fr3/fr3.xml" --kinematics static/scene/kinematics.json \
  --robots "$ROBOTS" --board-poses "$WORK/board-poses.json"
node tools/scene/check.mjs
```

The isolated XDG cache avoids an existing micromamba user-cache issue. The
builder prints the MuJoCo, NumPy and Pillow versions and paths. Use the
existing `unienv-sim` environment without modifying it. QA reports/overlays are
work products, not public assets; only the validated stream directory is copied
into `static/scene/streams/real/`.

Use `--placements pose_14` with the builder or validator for the site's
single placement. A subset build does not write `index.json`; a subset
validation checks each included ADD score but does not compute cohort medians.
To refresh depth alone without rewriting JPEGs or JSON, stage the binaries with
`refresh_depth.py`:

```sh
micromamba run -n unienv-sim python -B tools/streams/refresh_depth.py \
  --data "$DATA" --streams static/scene/streams/real \
  --menagerie "$MENAGERIE" --robots "$ROBOTS" --kinematics static/scene/kinematics.json \
  --poses pose_14 --output "$WORK/new-clouds" --qa-report "$WORK/depth-qa.json" \
  --overlays "$WORK/depth-overlays"
```

Point the validator at the original stream JSON directory, and add
`--placements pose_14 --depth-bins "$WORK/new-clouds"` to validate staged bins
before copying them.

## What is recorded and what is reconstructed

- ADD compares the nominal start configuration’s 6,000 seeded FR3 + Robotiq
  mesh vertices after mapping them to the camera using the estimate and GT.
  The live checkerboard poses come from the summary’s step rows; `ours` and
  `neural_circular` use the corresponding offline replay. No-estimate records
  are JSON `null` and count as +∞ for medians; large finite errors from bad
  estimates remain finite. Pose fields store camera **in base**, the inverse of
  the transform used to compute ADD.
- Step keyframes are the exact `qpos_after` at each exposure. DROID’s blocking
  `update_joints` uses Polymetis `move_to_joint_positions`, a joint-space
  minimum-jerk target followed by an impedance hold. See `real_env.py`,
  `experiment.py::command_substeps`, DROID `droid/franka/robot.py`, and its bundled
  Polymetis `robot_interface.py` and `torchcontrol/planning/min_jerk.py`. Timing
  is `clip(max_i(8 * abs(dq_i) / v_limit_i), 1 s, 4 s)`, quantized to 30 Hz;
  the DROID config uses the Panda URDF timing velocities. The commands use a
  0.5 rad per-joint clamp and the checkerboard waypoints can use multiple
  commands. The reconstruction uses actual measured endpoints, subdivides
  checkerboard spans like the controller, joins exposure-to-command drift,
  and excludes unrecorded waits/resends. It does **not** invent high-rate
  hardware states or continue to a requested target the robot never reached.
- Collision QA samples the linearly played paths at 30 Hz and three extra
  fractions per frame interval. The model is Menagerie FR3 + Robotiq 2F-85 at
  the flange (+7 mm, +135° yaw), using the source model's mesh contact geoms
  and the mounted-pair exclusions. The tabletop is a laterally conservative
  plane at −37 mm in base (estimated from horizontal surfaces in the GT
  depth data; the centre of dark near-base surface samples was −39 mm).
  Results check the arm and gripper, not the held board, cable loop, or wrist
  camera. This is kinematic replay QA, not a real-robot safety certificate.
- Depth filtering uses the browser-matched robot geometry, including the DROID
  flange orientation, wrist bracket and wrist camera. A slightly expanded
  visible silhouette and a 3-D distance to the visible model surface (28 mm for
  the arm and 50 mm for wrist components) keep candidate pixels local to the
  robot. Near-table returns, points behind nearer robot surfaces and returns
  on or behind the held board are rejected. The 720p processing view uses the
  HECK intrinsics; native HD2K and intrinsics variations are mapped into that
  view by nearest-pixel lookup. XYZ is back-projected from the original recorded
  pixel ray; invalid returns are never filled. Deterministic 3-D voxel
  subsampling keeps up to 2,000 measured points with coverage reserved for wrist
  components. Output is float32 LE `(right, down, forward)` metres.
- The RGB frames use the same view and are 960×540, progressive Q80 JPEG. The
  out-of-coverage area is matte, not synthesized. An adaptive low-pass limited
  mainly to the background reduces JPEG size while preserving arm and board
  detail. The size target is soft rather than dropping data or reducing the
  JPEG dimensions. `real_rgb_redactions.json` specifies replacements in the
  registered 960×540 pixel grid: copy the empty background from another step
  of the same run, feathering only the outer three pixels. The build rejects
  patches that overlap the modeled robot in either frame. Review the target,
  donor and neighbouring frames at full size for people and unmodeled robot
  parts, and recheck if frame selection or warping changes. Never publish
  unreviewed raw frames or QA images.
