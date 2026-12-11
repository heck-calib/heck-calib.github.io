"""Shared provenance, metric and schema helpers for the HECK real streams."""

import csv
import json
from pathlib import Path

import mujoco
import numpy as np

METHODS = {"checkerboard": "checkerboard", "structured": "neural_circular", "heck": "ours"}
JOINTS = [f"fr3_joint{i}" for i in range(1, 8)]
POSES = [f"pose_{i:02d}" for i in range(1, 26)]
DEFAULT_PLACEMENT = "pose_14"
PUBLIC_SOURCE = ("Recorded on a real Franka FR3 with a ZED 2i camera. Motion between recorded steps is reconstructed; "
                 "Checkerboard images were reprojected to the common camera view.")
PRIVACY_NOTE = "People in the background were replaced with the empty background from another frame of the same run."
EXPECTED = {
    "checkerboard": [None, 4.39, 3.49, 2.97, 2.97, 2.43, 2.36, 2.34],
    "structured": [None, 1.79, 1.65, 1.51, 1.55, 1.77, 1.78, 1.79],
    "heck": [None, 1.67, 1.56, 1.54, 1.51, 1.51, 1.48, 1.49],
}


def load(path):
    return json.loads(path.read_text())


def encode(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def runs(data):
    """Resolve results_8steps.py's manifest relative to a read-only snapshot."""
    with (data / "experiments/results/runs.csv").open(newline="") as file:
        rows = {(r["pose"], r["method"]): r for r in csv.DictReader(file)}
    require(set(rows) == {(p, m) for p in POSES for m in METHODS.values()}, "incomplete run manifest")
    selected = {}
    for (pose, method), row in rows.items():
        parts = Path(row["run_dir"]).parts[-3:]
        require(parts == (pose, method, row["run"]) and row["run"].startswith("run_"), row)
        selected[pose, method] = data / "experiments" / Path(*parts)
    return selected


def checkerboard_recognised(summary):
    """The real run's accepted per-image detections, not the cumulative hand-eye estimates."""
    rows = summary["rows"]
    require(len(rows) >= 9, "missing Checkerboard frames")
    accepted = []
    for k, row in enumerate(rows):
        detected = row["board_detected"]
        require(row["step"] == k and isinstance(detected, bool) and
                detected == (row["charuco_corners"] >= summary["board"]["min_corners"]),
                (k, "Checkerboard detection/threshold mismatch"))
        if detected:
            accepted.append(k)
        require(row["views_so_far"] == len(accepted), (k, "Checkerboard view count mismatch"))
    require(summary["views_detected"] == len(accepted), "Checkerboard final view count mismatch")
    return [k for k in accepted if k <= 8]


def jpeg_camera_matrix(intrinsics):
    """Pixel-centre-aware intrinsics for the released 960 x 540 photograph."""
    sx, sy = 960 / intrinsics["width"], 540 / intrinsics["height"]
    return np.array([[sx*intrinsics["fx"], 0, (intrinsics["cx"]+.5)*sx-.5],
                     [0, sy*intrinsics["fy"], (intrinsics["cy"]+.5)*sy-.5], [0, 0, 1.]])


def matrix(value):
    m = np.asarray(value, dtype=np.float64)
    require(m.shape == (4, 4) and np.isfinite(m).all(), "non-finite/invalid transform")
    require(np.allclose(m[3], [0, 0, 0, 1], atol=1e-10), "invalid homogeneous row")
    r = m[:3, :3]
    require(np.allclose(r.T @ r, np.eye(3), atol=3e-4) and abs(np.linalg.det(r) - 1) < 3e-4,
            "invalid rotation")
    return m


def apply(t, pts):
    return pts @ t[:3, :3].T + t[:3, 3]


def add_cm(t_est, t_gt, pts):
    """Paper ADD: compare the same base-frame samples in the two camera frames."""
    if t_est is None:
        return None
    return float(100 * np.linalg.norm(apply(t_est, pts) - apply(t_gt, pts), axis=1).mean())


class PaperSurface:
    """FR3Kinematics.surface_points from the experiment (distinct from playback MJCF).

    All mesh geoms including collision meshes, fingers all at q=0, sampled by
    vertex index, not area. The input is the run's *nominal* start_joints.
    """

    def __init__(self, path):
        self.model = mujoco.MjModel.from_xml_path(str(path))
        self.data = mujoco.MjData(self.model)
        self.base = self.model.body("fr3_link0").id
        self.geoms = []
        for g in range(self.model.ngeom):
            if self.model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                mesh = self.model.geom_dataid[g]
                a, n = self.model.mesh_vertadr[mesh], self.model.mesh_vertnum[mesh]
                self.geoms.append((g, self.model.mesh_vert[a:a+n]))

    def points(self, q):
        d = self.data
        d.qpos[:] = 0
        d.qpos[:7] = q
        mujoco.mj_forward(self.model, d)
        vertices = np.concatenate([v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
                                   for g, v in self.geoms]).astype(np.float64)
        pts = (vertices - d.xpos[self.base]) @ d.xmat[self.base].reshape(3, 3)
        if len(pts) > 6000:
            pts = pts[np.random.default_rng(0).choice(len(pts), 6000, replace=False)]
        return pts


def medians(errors):
    rounded = {}
    for method in METHODS:
        require(len(errors[method]) == 25, f"incomplete {method} errors")
        a = np.median([[np.inf if v is None else v for v in run] for run in errors[method]], axis=0)
        require(len(a) == 9 and not np.isfinite(a[0]), "step 0 expected missing")
        rounded[method] = [None if not np.isfinite(v) else round(float(v), 2) for v in a[1:]]
    print("Median ADD [cm], steps 1 to 8:", flush=True)
    for name, values in rounded.items():
        print(name, " ".join("null" if v is None else f"{v:.2f}" for v in values), flush=True)
    require(rounded == EXPECTED, f"published medians do not match: {rounded}")


def paper_inputs(data, replay_path, paper_model):
    """Recompute all ADDs and check results_8steps.py before allowing export."""
    replay = load(replay_path)
    surface = PaperSurface(paper_model)
    selection = runs(data)
    require(set(replay) == {f"{p}/{m}" for p, m in selection if m != "checkerboard"}, "incomplete replay")
    errors = {m: [] for m in METHODS}
    inputs = {}
    max_delta = 0.
    for p in POSES:
        gt = []
        for method, raw_method in METHODS.items():
            d = selection[p, raw_method]
            summary = load(d / "policy_depthcalib_real_summary.json")
            metrics = load(d / "metrics.json")
            extrinsics = load(d / "gt_extrinsics.json")
            conditions = load(d / "conditions.json")
            require(not summary.get("flip_camera_180"), d)
            t_cb = matrix(extrinsics["T_base_to_cam"])
            t_bc = matrix(extrinsics["T_cam_in_base"])
            require(np.allclose(t_cb @ t_bc, np.eye(4), atol=1e-10) and
                    np.allclose(t_cb, metrics["gt_base_to_cam"], atol=1e-12), d)
            gt.append(t_bc)
            pts = surface.points(conditions["start_joints"])
            rep = replay.get(f"{p}/{raw_method}")
            if rep:
                require(Path(rep["run_dir"]).parts[-3:] == d.parts[-3:], f"replay run mismatch {d}")
                r10, live = rep["per_k"]["10"]["add_cm"], rep["live_final_add_cm"]
                require(abs(r10 - live) < .05 * max(1., live), f"full replay sanity failed {d}")
            e, poses = [], []
            for k in range(9):
                row = summary["rows"][k]
                require(row.get("step") in (k, None) and metrics["per_step"][k]["step"] == k, (d, k))
                ref = rep["per_k"].get(str(k)) if rep else metrics["per_step"][k]
                ref_add = ref.get("add_cm") if ref else None
                est = (ref["T"] if ref else None) if rep else row["pose"]
                t_est = matrix(est) if est is not None else None
                add = add_cm(t_est, t_cb, pts)
                if ref_add is None or not np.isfinite(ref_add):
                    require(add is None, (d, k, add, ref_add))
                else:
                    require(add is not None and abs(add-ref_add) < 1e-6, (d, k, add, ref_add))
                    max_delta = max(max_delta, abs(add-ref_add))
                e.append(add)
                poses.append(None if t_est is None else np.linalg.inv(t_est).tolist())
            errors[method].append(e)
            inputs[p, method] = (d, summary, conditions, t_bc, poses, e)
        require(np.allclose(gt, gt[0], atol=1e-12), f"different GT within {p}")
    print(f"Max per-estimate difference versus stored ADD: {max_delta:.3g} cm", flush=True)
    medians(errors)
    return inputs
