#!/usr/bin/env python3
"""Regenerate real depth bins without rewriting RGB frames, poses or paths."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from build_real import H, W, Robot, mj, warp_maps
from real_common import METHODS, POSES, encode, load, matrix, require, runs
from real_depth import COMPONENTS, POINT_COUNT, filter_robot_points


class Audit:
    """Aggregate absolute same-ray depth residuals (0.1 cm histogram bins)."""

    def __init__(self):
        self.totals = np.zeros((5, 4), dtype=np.int64)
        self.hist = np.zeros((5, 6001), dtype=np.int64)

    def add(self, labels, depth, sim, legacy_match, coverage, old_labels, old_sim):
        components = [(labels == label, sim) for label in range(1, 5)] + [(old_labels == 2, old_sim)]
        valid = np.isfinite(depth) & (depth > 0)
        for i, (mask, reference) in enumerate(components):
            component = mask & coverage
            selected = component & valid
            r = np.abs(depth[selected] - reference[selected])
            self.totals[i] += [component.sum(), r.size, (r > .02).sum(), (legacy_match & component).sum()]
            self.hist[i] += np.bincount(np.minimum(len(self.hist[0])-1, (r*1000).astype(int)),
                                        minlength=len(self.hist[0]))

    def report(self):
        result = {}
        for name, items, hist in zip((*COMPONENTS, "legacy_gripper"), self.totals, self.hist):
            n, valid, removed, old_accept = items.tolist()
            q = (.05 + np.searchsorted(np.cumsum(hist), [valid*.5, valid*.9, valid*.95])) * .1
            result[name] = {"pixels": n, "valid": valid, "over_2cm": removed, "old_gate_accepted": old_accept,
                            "residual_p50_p90_p95_cm": q.tolist() if valid else None}
        return result


def paint_overlay(image, pixels, label, old_cloud, k):
    original = np.array(image.convert("RGB"))
    panels = []
    xyz = old_cloud[old_cloud[:,2]>0]
    u = xyz[:, 0]/xyz[:, 2]*k[0,0]+k[0,2]
    v = xyz[:, 1]/xyz[:, 2]*k[1,1]+k[1,2]
    palette = np.array([[0,0,0], [20,255,35], [255,25,180], [255,190,25], [50,200,255]])
    for pos, col in ((np.column_stack((u,v)), np.ones(len(u), dtype=int)), (pixels, label)):
        x = np.rint((pos[:,0]+.5)*image.width/W-.5).astype(int)
        y = np.rint((pos[:,1]+.5)*image.height/H-.5).astype(int)
        keep = (x >= 1) & (x < image.width-1) & (y >= 1) & (y < image.height-1)
        frame = original.copy()
        for dx, dy in ((0,0),(0,-1),(0,1),(-1,0),(1,0)):
            xx, yy = x[keep]+dx, y[keep]+dy
            frame[yy,xx] = .15*original[yy,xx]+.85*palette[col[keep]]
        panels.append(frame)
    return Image.fromarray(np.concatenate(panels, axis=1))


def regenerate(args):
    selected = runs(args.data)
    kin = load(args.kinematics)
    old = Robot(args.menagerie, kin, args.table_z)
    new = Robot(args.menagerie, kin, args.table_z, args.robots)
    require(args.streams.resolve() != args.output.resolve(), "stage new bins outside the website")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.overlays:
        args.overlays.mkdir(parents=True, exist_ok=True)
    poses = args.poses or POSES
    report = {"frames": {}}
    audit = {m: Audit() for m in (*METHODS, "all")}
    with mj.Renderer(old.m, H, W) as old_render, mj.Renderer(new.m, H, W) as new_render:
        for p in poses:
            stream = load(args.streams / f"{p}.json")
            i = stream["camera"]["intrinsics"]
            k = np.array([[i["fx"], 0, i["cx"]], [0, i["fy"], i["cy"]], [0,0,1.]])
            true_pose = matrix(stream["camera"]["T_base_camera_true"])
            old.set_camera(k, true_pose)
            new.set_camera(k, true_pose)
            (args.output / p).mkdir(exist_ok=True)
            for m, raw in METHODS.items():
                run = selected[p, raw]
                with np.load(run / "episode.npz", allow_pickle=False) as episode:
                    depths = episode["depth_m"][:9]
                for step, s in enumerate(stream["methods"][m]["steps"]):
                    ks = np.array(load(run / "frames" / f"{step:04d}_meta.json")["intrinsics"])
                    q, grip = s["q"], s.get("gripper", 1.)
                    x, y, coverage, rays, _ = warp_maps(ks, k, depths[step].shape)
                    depth = np.where(coverage, depths[step][np.ix_(y, x)], np.nan)
                    old_d, old_label = old.surfaces(old_render, q, grip)
                    new_d, new_label = new.surfaces(new_render, q, grip)
                    old_match = (old_label > 0) & (np.abs(depth - old_d) <= .02)
                    for scope in (m, "all"):
                        audit[scope].add(new_label, depth, new_d, old_match, coverage, old_label, old_d)
                    rng = np.random.default_rng(int(p[-2:])*100 + list(METHODS).index(m)*10 + step)
                    board = matrix(s["board_in_camera"]) if "board_in_camera" in s else None
                    xyz, labels, pixels, available = filter_robot_points(depth, rays, new_d, new_label,
                                                                          k, true_pose, args.table_z, rng, board)
                    f = args.output / s["points"]
                    xyz.tofile(f)
                    n = np.bincount(labels, minlength=5)[1:]
                    old_cloud = np.fromfile(args.streams / s["points"], dtype='<f4').reshape(-1,3)
                    oz = old_cloud[:,2]
                    ou = np.rint(old_cloud[:,0]/oz*k[0,0]+k[0,2]).astype(int).clip(0, W-1)
                    ov = np.rint(old_cloud[:,1]/oz*k[1,1]+k[1,2]).astype(int).clip(0, H-1)
                    old_counts = np.bincount(new_label[ov,ou], minlength=5)
                    report["frames"][f"{p}/{m}_{step}"] = {
                        "available": available.tolist(), "sampled": n.tolist(), "legacy_relabelled": old_counts.tolist(),
                    }
                    if args.overlays and p in ("pose_01", "pose_11", "pose_14", "pose_17", "pose_25") and step in (0,2,6,8):
                        with Image.open(args.streams / s["rgb"]) as img:
                            paint_overlay(img, pixels, labels, old_cloud, k).save(args.overlays / f"{p}_{m}_{step}.jpg", quality=90)
            print(p, "depth refreshed", flush=True)
    report["coverage"] = {m: a.report() for m, a in audit.items()}
    args.qa_report.write_text(encode(report), encoding="utf-8")
    print(f"Depth assets: {sum(f.stat().st_size for f in args.output.glob('pose_*/*.bin')):,} bytes; "
          f"sample cap {POINT_COUNT}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for opt in ("data", "streams", "menagerie", "robots", "kinematics", "output", "qa-report"):
        cli.add_argument(f"--{opt}", required=True, type=Path)
    cli.add_argument("--overlays", type=Path)
    cli.add_argument("--poses", nargs="+", choices=POSES)
    cli.add_argument("--table-z", type=float, default=-.037)
    regenerate(cli.parse_args())
