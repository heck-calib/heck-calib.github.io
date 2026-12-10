#!/usr/bin/env python3
"""Validate the released HECK real streams against the experiment and paper."""

import argparse
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image

from real_common import (DEFAULT_PLACEMENT, JOINTS, METHODS, POSES, PRIVACY_NOTE, PUBLIC_SOURCE,
                         PaperSurface, add_cm, load, matrix, medians, require, runs)


def validate(out, data, paper_model, arm_model, robot=None, board_poses=None):
    model = mj.MjModel.from_xml_path(str(arm_model))
    limits = model.jnt_range[[model.joint(name).id for name in JOINTS]]
    surface = PaperSurface(paper_model)
    selection = runs(data)
    index = load(out / "index.json")
    require(index["version"] == 1 and index["default"] == DEFAULT_PLACEMENT and
            [entry["id"] for entry in index["placements"]] == POSES, "invalid index")
    sizes, counts = {}, []
    paths, worst_delta = 0, 0.
    errors = {m: [] for m in METHODS}
    expected_files = {out / "index.json"}
    min_limit_margin = np.inf
    rng = np.random.default_rng(0)
    ray_errors = []
    closest_geom = np.zeros(1, dtype=np.int32)

    for entry in index["placements"]:
        p = entry["id"]
        require(entry["stream"] == f"{p}.json" and entry["label"] == f"Placement {int(p[-2:])}", entry)
        sf = out / entry["stream"]
        expected_files.add(sf)
        sizes[p] = sf.stat().st_size
        stream = load(sf)
        require(stream["version"] == 1 and stream["synthetic"] is False and
                stream["path_hz"] == 30 and stream["joint_names"] == JOINTS and
                stream["placement"] == entry["label"], p)
        require(stream["source"] == PUBLIC_SOURCE and " ".join(stream["notes"]) == entry.get("note", ""), p)
        require((PRIVACY_NOTE in entry.get("note", "")) == (p in ("pose_21", "pose_23")), p)
        require(set(stream["methods"]) == set(entry["final_add_cm"]) == set(METHODS), p)
        require(stream["camera"]["model"] == "zed2i", p)
        kcam = stream["camera"]["intrinsics"]
        require((kcam["width"], kcam["height"]) == (1280, 720) and
                np.isfinite([kcam[x] for x in ("fx", "fy", "cx", "cy")]).all() and
                min(kcam["fx"], kcam["fy"]) > 0, p)
        t_bc = matrix(stream["camera"]["T_base_camera_true"])
        t_gt = np.linalg.inv(t_bc)
        camera_origin = t_bc[:3, 3].copy()
        for m, raw_method in METHODS.items():
            run_path = selection[p, raw_method]
            with np.load(run_path / "episode.npz", allow_pickle=False) as ep:
                qs = ep["qpos_after"][:9]
            pts = surface.points(load(run_path / "conditions.json")["start_joints"])
            require(np.allclose(t_gt, load(run_path / "gt_extrinsics.json")["T_base_to_cam"], atol=1e-12), p)
            block = stream["methods"][m]
            steps = block["steps"]
            overrides = {str(k): s["board_in_tcp"] for k, s in enumerate(steps) if "board_in_tcp" in s}
            if m == "checkerboard":
                matrix(block["board_in_tcp"])
                for grasp in overrides.values():
                    matrix(grasp)
                if board_poses is not None:
                    require(np.allclose(block["board_in_tcp"], board_poses[p]["board_in_tcp"], atol=1e-8)
                            and overrides == board_poses[p].get("step_board_in_tcp", {}), (p, "board fit"))
            else:
                require("board_in_tcp" not in block and not overrides, (p, m, "board without Checkerboard"))
            require(len(steps) == 9 and np.array_equal(qs, [s["q"] for s in steps]), (p,m,"keyframes"))
            adds = []
            for k, step in enumerate(steps):
                context = f"{p}/{m}_{k}"
                require((m == "checkerboard" and step["gripper"] == .12) or
                        (m != "checkerboard" and "gripper" not in step), context)
                require(("path" in step) == (k > 0), context)
                path = step.get("path", [])
                require(not k or len(path) > 0, context)
                paths += len(path)
                samples = np.asarray([step["q"], *path])
                require(samples.shape[1:] == (7,) and np.isfinite(samples).all() and
                        np.all((samples >= limits[:,0]) & (samples <= limits[:,1])), (context,"limits"))
                min_limit_margin = min(min_limit_margin, np.min(np.minimum(samples-limits[:,0], limits[:,1]-samples)))
                t = step["T_base_camera_est"]
                add = add_cm(None if t is None else np.linalg.inv(matrix(t)), t_gt, pts)
                if add is None:
                    require(step["add_cm"] is None, context)
                else:
                    delta = abs(add - step["add_cm"])
                    require(delta < 1e-8, (context, add, step["add_cm"]))
                    worst_delta = max(worst_delta, delta)
                adds.append(add)
                require(step["points"] == context+".bin" and step["rgb"] == context+".jpg", context)
                bin_path = out / step["points"]
                jpg_path = out / step["rgb"]
                expected_files.update((bin_path, jpg_path))
                size = bin_path.stat().st_size
                require(0 < size <= 12*3000 and size % 12 == 0, context)
                cloud = np.fromfile(bin_path, dtype="<f4").reshape(-1, 3)
                require(np.isfinite(cloud).all() and (cloud[:,2] > 0).all(), context)
                u = cloud[:,0] / cloud[:,2] * kcam["fx"] + kcam["cx"]
                v = cloud[:,1] / cloud[:,2] * kcam["fy"] + kcam["cy"]
                require(np.all((u > -1) & (u < 1280) & (v > -1) & (v < 720)), context)
                counts.append(len(cloud))
                if robot:
                    # Independently intersect exact native point rays (not the
                    # build's destination raster rays) with the visual meshes.
                    robot.set_q(step["q"], step.get("gripper", 1.))
                    subset = cloud[rng.choice(len(cloud), min(24, len(cloud)), replace=False)].astype(float)
                    vectors = (subset / subset[:, 2:]) @ t_bc[:3, :3].T
                    for point, vector in zip(subset, vectors):
                        hit = mj.mj_ray(robot.m, robot.d, camera_origin, vector,
                                        robot.opt.geomgroup, True, -1, closest_geom)
                        ray_errors.append(np.inf if hit < 0 else abs(point[2]-hit))
                with Image.open(jpg_path) as image:
                    require(image.size == (960, 540) and image.format == "JPEG" and image.mode == "RGB", context)
                    image.load()
                sizes[p] += size + jpg_path.stat().st_size
            require(entry["final_add_cm"][m] == steps[-1]["add_cm"], (p,m,"index final ADD"))
            errors[m].append(adds)
    require(expected_files == {f for f in out.rglob("*") if f.is_file()}, "extra/missing stream files")
    medians(errors)
    print(f"Max ADD recomputation difference after serializing: {worst_delta:.3g} cm")
    print(f"{len(counts)} RGB/point pairs, {min(counts)}–{max(counts)} xyz/frame")
    if ray_errors:
        # Raster/nearest-pixel differences around silhouette edges are expected.
        good = float(np.mean(np.array(ray_errors) <= .021))
        require(good >= .98, "exported depths do not line up with the GT robot")
        print(f"GT ray check: {100*good:.2f}% within 2.1 cm ({len(ray_errors):,} points); "
              f"median {100*np.median(ray_errors):.2f} cm")
    print(f"{paths:,} path samples and {len(counts)} keyframes in range; minimum FR3 limit margin {min_limit_margin:.6f} rad")
    print(f"Total {sum(sizes.values()) + (out/'index.json').stat().st_size:,} bytes; "
          f"per placement {min(sizes.values()):,}–{max(sizes.values()):,} bytes")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for opt in ("streams", "data", "paper-model", "arm-model"):
        cli.add_argument(f"--{opt}", required=True, type=Path)
    cli.add_argument("--kinematics", type=Path,
                     help="If set, also ray-check the data; --arm-model must be in the Menagerie tree")
    cli.add_argument("--board-poses", type=Path, help="If set, also compare the grasp estimates from fit_board.py")
    args = cli.parse_args()
    robot = None
    if args.kinematics:
        from build_real import Robot
        robot = Robot(args.arm_model.parent.parent, load(args.kinematics), -.037)
    validate(args.streams, args.data, args.paper_model, args.arm_model, robot,
             load(args.board_poses) if args.board_poses else None)
