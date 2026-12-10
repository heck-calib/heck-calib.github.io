# Calibration scene assets

- **Franka FR3** — visual OBJs and kinematics from [MuJoCo Menagerie][menagerie],
  `franka_fr3/fr3.xml`. [Apache 2.0](licenses/fr3-Apache-2.0.txt). Visual geoms
  assembled and re-exported with beige body panels; the individual darker
  panels, branding and button colours are kept separate from the shell.
- **Robotiq 2F-85** — ROS-Industrial, via [MuJoCo Menagerie][menagerie],
  `robotiq_2f85/2f85.xml`. [BSD 2-Clause](licenses/robotiq-BSD-2-Clause.txt).
  Visual geoms only, rescaled to metres and re-exported with a linked finger rig.
- **Wrist bracket** — original UniEnv geometry based on the
  [DROID assembly guide](https://droid-dataset.github.io/droid/hardware-setup/assembly#mounting-hand-camera-on-robot),
  not vendor CAD; [Apache 2.0](licenses/unienv-wrist-bracket-Apache-2.0.txt).
- **ZED Mini wrist camera** — original UniEnv geometry based on dimensions and
  photos, not vendor CAD; [Apache 2.0](licenses/unienv-zed-mini-Apache-2.0.txt).
  The assembly offsets and idle configuration are from UniEnv's DROID recipe.
- **Room, cart, table, exterior ZED 2i representation, stand and board mesh** —
  original schematic geometry authored for this page, dedicated to the public
  domain under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).
  The stereo-camera housing is dimensioned approximately, and the table and
  lab are not reconstructions of the experiment.
- **DROID ChArUco target** — OpenCV-generated `DICT_5X5_100`, 14 columns × 9
  rows, 20 mm squares and 16 mm markers, from DROID's pinned
  [parameters][board-params] and [calibration code][board-code]. The
  [DROID shopping list][hardware] links to the [Calib.io CCT300200C][product],
  300 × 200 × 6 mm aluminium/LDPE composite with 6 mm corner radius. The
  position relative to the closed gripper is approximated from checkerboard
  run RGB and kinematics. No vendor images or CAD are redistributed.
- **Worktop texture** — [White Oak Veneer](https://polyhaven.com/a/white_oak_veneer)
  from Poly Haven, [CC0](https://polyhaven.com/license), 1K diffuse image
  adjusted to match the lab’s light natural wood finish.
- **Viewer dependencies** — [three.js r180](https://github.com/mrdoob/three.js/tree/r180)
  and its matching addons, [MIT](vendor/LICENSE); vendored meshoptimizer 0.22
  decoder, [MIT](licenses/meshoptimizer-MIT.txt).

[menagerie]: https://github.com/google-deepmind/mujoco_menagerie/tree/526cc497b73413ecd990200b926be9357c6e6b26
[board-params]: https://github.com/droid-dataset/droid/blob/33ae6a67274f36d2e29525b86f23a56616ef43a7/droid/misc/parameters.py#L17-L22
[board-code]: https://github.com/droid-dataset/droid/blob/33ae6a67274f36d2e29525b86f23a56616ef43a7/droid/calibration/calibration_utils.py#L14-L20
[hardware]: https://droid-dataset.github.io/droid/hardware-setup/shopping-list
[product]: https://calib.io/products/charuco-targets?variant=9400454807599
