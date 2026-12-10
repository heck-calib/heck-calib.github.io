# Rebuilding the lab scene

Run from `website/`. The build requires the local Menagerie and UniEnv robot
assets (see `build.py --help`), Blender 5.3's `bpy`, NumPy, and OpenCV with
`cv2.aruco.CharucoBoard` (available in `cip-render`; tested with OpenCV 5.1.0).
It reads four
MJCFs plus the UniEnv frame/assembly TOMLs. It imports **group 2 visual geoms
only**, respects defaults, uses the actual FR3 flange frame (−45° relative to
link 7), attaches the gripper (+7 mm, +135°) and wrist bracket (−12 mm, −135°)
separately, and mounts the wrist camera on the bracket's own `camera_mount`
frame. The DROID recipe's exclusion pairs are contact exclusions, not mesh
omissions. The Robotiq STL scale is baked exactly once. The browser rig
converts the exported rest positions, hinge axes and pivots to the GLB basis;
its sidecar lookup preserves the driver equality and follower/coupler loop
closure approximately (no spring/contact/actuator simulation).

```sh
mkdir -p ../scene_build/{textures,blender-mamba-cache}
export XDG_CACHE_HOME="$(realpath ../scene_build/blender-mamba-cache)"
curl -fL https://dl.polyhaven.org/file/ph-assets/Textures/jpg/1k/white_oak_veneer/white_oak_veneer_diff_1k.jpg \
  -o ../scene_build/textures/white_oak_veneer_diff_1k.jpg
# Expected MD5: 4ac6f031704bdc243f71cc61d692f823
PYTHONDONTWRITEBYTECODE=1 micromamba run -n cip-render python tools/scene/build.py --render
PYTHONDONTWRITEBYTECODE=1 micromamba run -n cip-render python tools/scene/example.py
```

`--render` additionally saves the authoring `.blend` and check stills in
`../scene_build/`; omit it for just the GLB export and sidecar. The Menagerie
split FR3 visual OBJs reference a placeholder `material.mtl` that is not in the
asset folder (Blender logs this); the actual per-geom palette is assigned from
MJCF with an intentional beige shell treatment. The isolated `XDG_CACHE_HOME`
above also avoids an existing user-cache issue in `micromamba run`. The build prints
its `bpy`, NumPy and OpenCV versions and paths. The ChArUco texture is
procedurally regenerated and detection-checked before export.

Compress the raw export outside the repo, then copy in the compressed GLB.
The `bpy` wheel on this host does not ship native mesh compression bridges.
Use the pinned CLI below in a new scratch install directory:

```sh
scratch=$(mktemp -d "$(realpath ../scene_build)/gltf-transform.XXXXXX")
npm install --prefix "$scratch" --no-fund --no-audit @gltf-transform/cli@4.2.1
"$scratch/node_modules/.bin/gltf-transform" meshopt ../scene_build/lab-raw.glb \
    ../scene_build/lab-compressed.glb --level high
cp ../scene_build/lab-compressed.glb static/scene/lab.glb
```

The poster is a WebP conversion of the Blender room check. No raw OBJ, texture,
archive, `.blend`, uncompressed GLB, or screenshots need to be committed.
Use a local HTTP server to preview the viewer and avoid `file://` restrictions.
