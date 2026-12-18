# HECK calibration stream · version 1

One static UTF-8 JSON file per camera placement. It contains playback frames
in capture order, for any subset of the three methods. “Stream” here means an
ordered sequence, not a network protocol; no Blender or JavaScript changes are
needed to publish a new placement.

```json
{
  "version": 1,
  "synthetic": true,
  "placement": "Example placement A",
  "path_hz": 30,
  "source": "Illustrative authoring data",
  "notes": ["These are not paper results."],
  "camera": {
    "model": "zed2i",
    "intrinsics": { "width": 1280, "height": 720, "fx": 620, "fy": 620, "cx": 639.5, "cy": 359.5 },
    "T_base_camera_true": [[0, 0, -1, 1.2], [-1, 0, 0, 0], [0, 1, 0, 0.5], [0, 0, 0, 1]]
  },
  "joint_names": ["fr3_joint1", "fr3_joint2", "fr3_joint3", "fr3_joint4", "fr3_joint5", "fr3_joint6", "fr3_joint7"],
  "methods": {
    "heck": { "steps": [
      { "q": [0, -0.628319, 0, -2.513274, 0, 1.884956, 0], "T_base_camera_est": null },
      { "q": [-0.29, -0.40, 0.15, -2.25, -0.25, 1.93, 0.55], "gripper": 0.9,
        "T_base_camera_est": [[0, 0, -1, 1.215], [-1, 0, 0, 0], [0, 1, 0, 0.5], [0, 0, 0, 1]] }
    ] }
  }
}
```

The JSON above gives the format only; the full nine-frame synthetic example is
[`streams/example.json`](streams/example.json).

## Frames, poses and calibration error

- The **base frame** is the FR3/MJCF base: right-handed, +X forward, +Z up,
  origin at the mounting surface. **Camera frame** is the rectified OpenCV
  optical frame (+X right, +Y down, +Z forward). Use the **same** optical frame
  for intrinsics, points and both transforms (normally the left ZED imager).
- All transforms are rigid, nested 4×4 arrays in row order, applied to column
  vectors: `p_base = T_base_camera @ [x_cam, y_cam, z_cam, 1]`. The last row is
  `[0,0,0,1]`; the 3×3 block is a proper rotation with determinant +1. Translation
  is in **metres**. Invert a camera-from-base transform before exporting. Do not
  change the data to Y-up or to the OpenGL camera frame; the viewer handles both
  conversions separately. The true pose and intrinsics are constant over all methods.
- Supply rectified pinhole intrinsics in pixels (integer width and height,
  positive `fx` and `fy`). OpenCV's integer pixel coordinates denote pixel
  centres. Distortion, skew, and rolling shutter are not modeled.
- Each `steps` array must be nonempty; methods need not have equal lengths.
  Omit any unavailable method (`checkerboard`, `structured`, `heck`). Entry 0 is
  **step 0** (initial state). Entry k is what the viewer shows after step k.
  For N calibration steps plus the start, supply N+1 entries. The viewer glides
  between recorded frames for playback; intermediate poses are illustrative,
  not estimates from the experiment. It does not interpolate across a null estimate.
  Playback autostarts when the viewer comes into view (unless reduced motion
  is requested), loops with a 3.5-second hold after the final step, and
  pauses when you use a control. Changing the method or placement restarts it
  from step 0.
- Optional top-level `path_hz` is a positive number in Hz (default: 30 if
  omitted); `source` is a provenance string; `notes` is an array of strings.
  The page does not display either.
- A step may include `path`: an array of intermediate 7-vectors, in the same
  `joint_names` order, sampled at `path_hz`. The path is from the previous
  step's `q` to this step's `q`. **Both endpoints are excluded**; step 0 has no
  path. For a path of M samples, the move takes `(M + 1) / path_hz` seconds at
  1× speed. At 0.5×, 2× or 4× the move time scales accordingly. The viewer
  keeps the previous frame's estimate, points, RGB and ADD visible during
  the recorded move, then switches when it reaches the next step. Moving the
  slider jumps directly to the chosen capture.
- `q` gives seven finite joint angles in **radians**, within the FR3 mechanical
  limits, in `joint_names` order. All seven names are required once; the viewer
  maps them by name. `gripper` is optional: 1 = fully open, 0 = fully closed, not
  an eighth arm joint or a metric jaw width. Missing values default to open.
  The checkerboard is always drawn with a closed grasp, even if the recording
  contains an opening value for the gripper.
- The `checkerboard` method can include `board_in_tcp`, a rigid row-major
  4×4 transform in metres from the OpenCV ChArUco board frame into the robot
  TCP in `kinematics.json` (`tcp_chain`, before conversion to Three.js axes).
  The board frame starts at the outer top-left corner of the **printed 14×9
  square pattern**, 10 mm inside the plate's white border, with +X right, +Y
  down and +Z into the plate. The browser converts to the centered plate mesh
  using the board-frame offset `[0.14, 0.09, 0.003]` m. A step-level
  `board_in_tcp` can override the method-level grasp if it changes during
  a run; if neither is present the viewer uses its schematic default grasp.
  These poses are for drawing the board, not inputs to the estimate or ADD.
- A Checkerboard step may also include `board_in_camera`, a rigid row-major
  4×4 transform in metres from that same OpenCV ChArUco board frame to the
  rectified OpenCV camera frame (`p_camera = board_in_camera @ p_board`). It
  is a pose recovered from that step’s own RGB image, supplied only when the
  real run recognised the board in that image. It is not inferred from the
  TCP grasp or carried forward when a new image has no detection. It shares
  the optical frame of the published JPEG; apply the JPEG-scaled intrinsics
  to draw the axes. The pose is independent of the cumulative calibration
  estimate, which can be missing or unchanged on this step.
- `T_base_camera_est` is required but may be `null` for **no estimate yet**.
  The viewer hides the estimated frustum, points and ADD for null estimates.
- `add_cm`, optional nonnegative number (or `null` to omit), is the ADD in
  **centimetres** for that frame. The viewer displays it unchanged apart from rounding to two decimals.
  When absent (or during a playback transition) it shows `ADD ≈`: a deterministic,
  area-weighted average over sampled surfaces of the current articulated robot
  (`100 × mean(||p_base − T_est @ inverse(T_true) @ p_base||)`). The room and the
  board are excluded. This approximates the metric, not necessarily the exact
  surface sampling used in the paper. For readability the UI switches to metres
  at 100 cm, and notes if the complete estimated cloud is outside the current
  view; it does not replace or clip the recorded estimate.
- `points`, optional URL string, points to a headerless **little-endian float32**
  binary file: interleaved `x,y,z` tuples in **metres in the OpenCV camera frame**,
  12 bytes per point. Include only segmented robot points, not the table, walls
  or board; do not pretransform to the base/estimated frame. The measured
  Placement 14 files have 2,000 depth samples per frame, including the visible
  gripper, wrist camera and bracket where the external camera returned depth.
  Missing sensor measurements are not filled. Relative URLs are resolved
  against the JSON file. Cross-origin URLs must allow CORS. For larger
  clouds the viewer strides to at most 60,000 points; nonfinite and nonpositive
  depth samples are ignored. When no file is provided, during glides, and if a
  file fails to load, points are rendered from the true camera using the visual
  model, including robot self-occlusion and the schematic table/board occluders.
  Only the final placement of these observations uses the estimate.
- `rgb`, optional URL of a rectified JPEG for this capture, uses the same
  projection as `camera.intrinsics`. It can be proportionally downscaled;
  preserve the aspect and corresponding pixel centres. If a source capture
  mode uses a different K, reproject it onto the stream K before encoding
  (use a matte outside the source's coverage). The viewer always
  looks through the fixed camera, with the JPEG as the backdrop; the schematic
  lab appears only for streams without any `rgb`. The measured
  Checkerboard JPEGs may have a dark coverage matte because their native HD2K
  field of view is narrower. When detected, the viewer makes the same centred
  crop of the photo and 3D projection; the underlying calibration is unchanged.
- `synthetic` is a **required** boolean, not inferred from the filename or from
  the presence of depth points. Set `true` for fabricated results (including a
  mixed or illustrative stream). Only use `false` for measured calibration
  inputs/results. Even for measured poses, the optional fallback depth and lab
  geometry are schematic. The badge refers to the calibration stream, not the
  choice of depth visualization.

## Publish a placement

1. Write the placement's JSON under `static/scene/streams/` and put any
   binary point and JPEG files at their relative URLs. Supply the true
   reference pose in addition to estimates.
2. Set `data-stream="../../static/scene/streams/<placement>.json"` on `#calibration`
   in `tools/active_video/viewer.html` and render the page video with
   [`tools/active_video`](../../tools/active_video/README.md). No Blender or JS
   changes are needed. The page shows one placement, currently `real/pose_14.json`,
   as a video; the project page no longer loads this viewer.

Preview `viewer.html` over HTTP(S).

[`tools/make_stream.py`](../../tools/make_stream.py) is an adaptable stdlib + NumPy
writer. You can import `write_stream` and `write_points`, or run:

```sh
python tools/make_stream.py placement_A.npz static/scene/streams/placement-A.json \
  --placement 'Placement A' --measured
```

The NPZ contains `true_pose` (4×4), `intrinsics` (width, height, fx, fy, cx, cy),
and for each listed method `<method>_q` (N×7) and `<method>_est` (N×4×4). Use an
all-NaN estimate matrix for a null; optional `<method>_gripper` and
`<method>_add_cm` are N-vectors with NaN used for omitted entries. The Python API
also takes optional `path_hz`, `source`, `notes`, and per-step `path`, `points` and `rgb`. The browser never reads NPZ files.
