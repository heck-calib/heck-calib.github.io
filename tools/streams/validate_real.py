#!/usr/bin/env python3
"""Validate the released HECK real streams against the experiment and paper."""

import argparse
from contextlib import nullcontext
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image

from real_common import (DEFAULT_PLACEMENT, JOINTS, METHODS, POSES, PRIVACY_NOTE, PUBLIC_SOURCE,
                         PaperSurface, add_cm, checkerboard_recognised, jpeg_camera_matrix, load,
                         matrix, medians, require, runs)


def check_board_pixels(out, stream, run_path, summary, rgb):
    """Check projected corners against the actual published JPEG, not synthetic geometry."""
    import cv2
    from build_real import rgb_prepare, warp_maps
    from fit_board import board_finder, camera_board_observations, charuco_detector

    k = stream["camera"]["intrinsics"]
    jpeg_k = jpeg_camera_matrix(k)
    dest_k = np.array([[k["fx"], 0, k["cx"]], [0, k["fy"], k["cy"]], [0, 0, 1.]])
    detector = charuco_detector(jpeg_k, board_finder())
    steps = stream["methods"]["checkerboard"]["steps"]
    tracks, detected = [], []
    for step, expected, obj, uv, ids, src_k in camera_board_observations(run_path, summary, rgb):
        pose = matrix(steps[step]["board_in_camera"])
        require(np.allclose(pose, expected, atol=1e-8, rtol=0), (run_path, step, "board pose differs from native fit"))
        jpeg = cv2.imread(str(out / steps[step]["rgb"]), cv2.IMREAD_GRAYSCALE)
        require(jpeg is not None and jpeg.shape == (540, 960), "cannot read Checkerboard JPEG")
        # Locate the same native corner patches on the JPEG. A small tracking
        # window with a forward/backward check rejects mismatches and matte edges.
        native_rays = (uv - [src_k[0,2], src_k[1,2]]) / [src_k[0,0], src_k[1,1]]
        on_jpeg = native_rays * [jpeg_k[0,0], jpeg_k[1,1]] + [jpeg_k[0,2], jpeg_k[1,2]]
        warp = warp_maps(src_k, dest_k, rgb[step].shape)[-1]
        src_grey = np.asarray(rgb_prepare(rgb[step], warp).convert("L"))
        initial = on_jpeg.astype(np.float32).reshape(-1,1,2)
        moved, ok, _ = cv2.calcOpticalFlowPyrLK(src_grey, jpeg, initial, None, winSize=(13,13), maxLevel=0)
        back, ok_back, _ = cv2.calcOpticalFlowPyrLK(jpeg, src_grey, moved, None, winSize=(13,13), maxLevel=0)
        good = (ok.ravel() > 0) & (ok_back.ravel() > 0) & (np.linalg.norm((back-initial)[:,0], axis=1)<.4)
        require(good.sum() >= max(8, len(obj)*.7), (run_path, step, "too few JPEG corner tracks"))
        projected = cv2.projectPoints(obj, cv2.Rodrigues(pose[:3,:3])[0], pose[:3,3], jpeg_k, None)[0][:,0]
        err = np.linalg.norm(projected[good]-moved[:,0][good], axis=1)
        require(np.max(err) <= 2., (run_path, step, "board projection misses JPEG corner", np.max(err)))
        tracks.extend(err.tolist())
        # Where the JPEG itself still resolves markers, independently redetect
        # corners by ID, without relying on the native-to-JPEG patch tracker.
        pix, jpeg_ids, _, _ = detector.detectBoard(jpeg)
        if jpeg_ids is not None:
            pred = dict(zip(ids, projected, strict=True))
            for c, i in zip(pix[:,0], jpeg_ids.ravel(), strict=True):
                if i in pred:
                    detected.append(float(np.linalg.norm(c-pred[i])))
    return tracks, detected


def pixel_report(errors):
    err = np.asarray(errors)
    return (f"{len(err)} corners, RMS {np.sqrt(np.mean(err**2)):.2f}px, "
            f"p95 {np.quantile(err, .95):.2f}px, max {err.max():.2f}px, {(err > 2).sum()} over 2px")


def validate(out, data, paper_model, arm_model, robot=None, board_poses=None, check_projection=False,
             placements=None, depth_bins=None, wrist_geometry=False):
    model = mj.MjModel.from_xml_path(str(arm_model))
    limits = model.jnt_range[[model.joint(name).id for name in JOINTS]]
    surface = PaperSurface(paper_model)
    selection = runs(data)
    if placements:
        entries = [{"id": p, "stream": f"{p}.json", "label": f"Placement {int(p[-2:])}"} for p in placements]
    else:
        index = load(out / "index.json")
        require(index["version"] == 1 and index["default"] == DEFAULT_PLACEMENT and
                [entry["id"] for entry in index["placements"]] == POSES, "invalid index")
        entries = index["placements"]
    if wrist_geometry:
        from build_real import H, W
        from real_depth import SURFACE_LIMIT_M, xyz_at
        from scipy.spatial import cKDTree
        rendering = mj.Renderer(robot.m, H, W)
    else:
        rendering = nullcontext(None)
    measured_points = 0
    sizes, counts = {}, []
    paths, worst_delta = 0, 0.
    errors = {m: [] for m in METHODS}
    expected_files = {out / "index.json"}
    min_limit_margin = np.inf
    board_frames = 0
    rng = np.random.default_rng(0)
    ray_errors = []
    closest_geom = np.zeros(1, dtype=np.int32)

    with rendering as renderer:
        for entry in entries:
            p = entry["id"]
            require(entry["stream"] == f"{p}.json" and entry["label"] == f"Placement {int(p[-2:])}", entry)
            sf = out / entry["stream"]
            expected_files.add(sf)
            sizes[p] = sf.stat().st_size
            stream = load(sf)
            require(stream["version"] == 1 and stream["synthetic"] is False and
                    stream["path_hz"] == 30 and stream["joint_names"] == JOINTS and
                    stream["placement"] == entry["label"], p)
            require(stream["source"] == PUBLIC_SOURCE, p)
            require((PRIVACY_NOTE in " ".join(stream["notes"])) == (p in ("pose_21", "pose_23")), p)
            require(set(stream["methods"]) == set(METHODS), p)
            if not placements:
                require(" ".join(stream["notes"]) == entry.get("note", "") and
                        set(entry["final_add_cm"]) == set(METHODS), p)
            require(stream["camera"]["model"] == "zed2i", p)
            kcam = stream["camera"]["intrinsics"]
            require((kcam["width"], kcam["height"]) == (1280, 720) and
                    np.isfinite([kcam[x] for x in ("fx", "fy", "cx", "cy")]).all() and
                    min(kcam["fx"], kcam["fy"]) > 0, p)
            t_bc = matrix(stream["camera"]["T_base_camera_true"])
            t_gt = np.linalg.inv(t_bc)
            camera_origin = t_bc[:3, 3].copy()
            K = np.array([[kcam["fx"], 0, kcam["cx"]], [0, kcam["fy"], kcam["cy"]], [0, 0, 1.]])
            if renderer:
                robot.set_camera(K, t_bc)
                sim_rays = ((np.arange(W)-K[0,2])/K[0,0], (np.arange(H)-K[1,2])/K[1,1])
            for m, raw_method in METHODS.items():
                run_path = selection[p, raw_method]
                with np.load(run_path / "episode.npz", allow_pickle=False) as ep:
                    qs = ep["qpos_after"][:9]
                    if wrist_geometry:
                        depth = ep["depth_m"][:9]
                    if m == "checkerboard" and check_projection:
                        rgb = ep["rgb"][:9]
                pts = surface.points(load(run_path / "conditions.json")["start_joints"])
                require(np.allclose(t_gt, load(run_path / "gt_extrinsics.json")["T_base_to_cam"], atol=1e-12), p)
                block = stream["methods"][m]
                steps = block["steps"]
                overrides = {str(k): s["board_in_tcp"] for k, s in enumerate(steps) if "board_in_tcp" in s}
                detected_steps = [k for k, s in enumerate(steps) if "board_in_camera" in s]
                require("board_in_camera" not in block, (p, m, "board_in_camera belongs on steps"))
                if m == "checkerboard":
                    summary = load(run_path / "policy_depthcalib_real_summary.json")
                    require(detected_steps == checkerboard_recognised(summary), (p, "recognition flags"))
                    board_frames += len(detected_steps)
                    for k in detected_steps:
                        pose = matrix(steps[k]["board_in_camera"])
                        require(pose[2,3] > 0, (p, k, "board behind the camera"))
                    if check_projection:
                        tracks, detections = check_board_pixels(out, stream, run_path, summary, rgb)
                        if tracks:
                            print(f"{p}: tracked JPEG {pixel_report(tracks)}; redetected "
                                  + (pixel_report(detections) if detections else "no IDs"), flush=True)
                    matrix(block["board_in_tcp"])
                    for grasp in overrides.values():
                        matrix(grasp)
                    if board_poses is not None:
                        require(np.allclose(block["board_in_tcp"], board_poses[p]["board_in_tcp"], atol=1e-8)
                                and overrides == board_poses[p].get("step_board_in_tcp", {}), (p, "board fit"))
                else:
                    require("board_in_tcp" not in block and not overrides and not detected_steps,
                            (p, m, "board without Checkerboard"))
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
                    bin_path = (depth_bins or out) / step["points"]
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
                    if wrist_geometry:
                        require(len(cloud) <= 2000, (context, "too many depth points"))
                        src = np.array(load(run_path / "frames" / f"{k:04d}_meta.json")["intrinsics"])
                        z = cloud[:,2]
                        xsrc = np.rint((cloud[:,0]/z)*src[0,0]+src[0,2]).astype(int)
                        ysrc = np.rint((cloud[:,1]/z)*src[1,1]+src[1,2]).astype(int)
                        h, w = depth[k].shape
                        require(np.all((xsrc >= 0) & (xsrc < w) & (ysrc >= 0) & (ysrc < h)) and
                                np.array_equal(depth[k,ysrc,xsrc], z), (context, "point not from the recorded depth"))
                        sim, label = robot.surfaces(renderer, step["q"], step.get("gripper", 1.))
                        yy, xx = np.nonzero(label)
                        dist, closest = cKDTree(xyz_at(sim, xx, yy, sim_rays)).query(cloud)
                        require(np.all(dist <= SURFACE_LIMIT_M[label[yy[closest],xx[closest]]] + 1e-6),
                                (context, "point outside model-surface gate"))
                        measured_points += len(cloud)
                    elif robot:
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
                if not placements:
                    require(entry["final_add_cm"][m] == steps[-1]["add_cm"], (p,m,"index final ADD"))
                errors[m].append(adds)
    if not placements:
        require(expected_files == {f for f in out.rglob("*") if f.is_file()}, "extra/missing stream files")
        medians(errors)
    else:
        print(f"Validated selected placements {', '.join(placements)}; cohort medians not applied to subset.")
    if measured_points:
        print(f"{measured_points:,} points independently traced to exact recorded depth and inside surface tolerance")
    print(f"Max ADD recomputation difference after serializing: {worst_delta:.3g} cm")
    print(f"{len(counts)} RGB/point pairs, {min(counts)}–{max(counts)} xyz/frame; {board_frames} recognised board poses")
    if ray_errors:
        # Raster/nearest-pixel differences around silhouette edges are expected.
        good = float(np.mean(np.array(ray_errors) <= .021))
        require(good >= .98, "exported depths do not line up with the GT robot")
        print(f"GT ray check: {100*good:.2f}% within 2.1 cm ({len(ray_errors):,} points); "
              f"median {100*np.median(ray_errors):.2f} cm")
    print(f"{paths:,} path samples and {len(counts)} keyframes in range; minimum FR3 limit margin {min_limit_margin:.6f} rad")
    total = sum(sizes.values()) + (0 if placements else (out/"index.json").stat().st_size)
    print(f"Total {total:,} bytes; "
          f"per placement {min(sizes.values()):,}–{max(sizes.values()):,} bytes")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for opt in ("streams", "data", "paper-model", "arm-model"):
        cli.add_argument(f"--{opt}", required=True, type=Path)
    cli.add_argument("--kinematics", type=Path,
                     help="If set, also ray-check the data; --arm-model must be in the Menagerie tree")
    cli.add_argument("--board-poses", type=Path, help="If set, also compare the grasp estimates from fit_board.py")
    cli.add_argument("--check-board-projection", action="store_true",
                     help="Re-detect recognised views and check reprojection against the released JPEGs")
    cli.add_argument("--placements", nargs="+", choices=POSES, help="Validate these streams without requiring an index")
    cli.add_argument("--depth-bins", type=Path, help="Validate staged point bins instead of the stream media directory")
    cli.add_argument("--robots", type=Path, help="DROID asset library for the current depth geometry and raw-pixel check")
    args = cli.parse_args()
    if args.robots and not args.kinematics:
        cli.error("--robots requires --kinematics")
    robot = None
    if args.kinematics:
        from build_real import Robot
        robot = Robot(args.arm_model.parent.parent, load(args.kinematics), -.037, args.robots)
    validate(args.streams, args.data, args.paper_model, args.arm_model, robot,
             load(args.board_poses) if args.board_poses else None, args.check_board_projection,
             args.placements, args.depth_bins, args.robots is not None)
