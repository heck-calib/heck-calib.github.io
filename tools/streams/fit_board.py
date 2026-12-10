#!/usr/bin/env python3
"""Fit the gripped ChArUco target in the website rig's TCP frame from native HD2K RGB."""

import argparse
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from real_common import JOINTS, POSES, encode, load, matrix, require, runs

BOARD_CENTER = np.array([.14, .09, 0.])  # center of printed pattern, at the recorded front face


def transform(rotation, translation):
    result = np.eye(4)
    result[:3, :3] = rotation
    result[:3, 3] = translation
    return result


def joint_rest(spec):
    w, x, y, z = spec["rest_quat_wxyz"]
    return transform(Rotation.from_quat([x, y, z, w]).as_matrix(), spec["rest_pos"])


def tcp_fk(kin, q):
    """Base-from-TCP from the exact arm joint and fixed node chain used in the viewer."""
    result = np.eye(4)
    for name, angle in zip(JOINTS, q, strict=True):
        joint = kin["joints"][name]
        rot = Rotation.from_rotvec(np.asarray(joint["axis"]) * (angle - joint["ref"])).as_matrix()
        pivot = np.array(joint["origin"])
        result = result @ joint_rest(joint) @ transform(rot, pivot - rot @ pivot)
    for node in kin["tcp_chain"]:
        result = result @ joint_rest(node)
    return result


def board_finder():
    aruco = cv2.aruco
    board = aruco.CharucoBoard((14, 9), .020, .016, aruco.getPredefinedDictionary(aruco.DICT_5X5_100))
    board.setLegacyPattern(True)
    return board


def cam_board(rgb, k, board):
    aruco = cv2.aruco
    params = aruco.CharucoParameters()
    params.cameraMatrix = k
    params.distCoeffs = np.zeros((5, 1), dtype=np.float64)
    params.tryRefineMarkers = True
    detector_params = aruco.DetectorParameters()
    detector_params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
    detector = aruco.CharucoDetector(board, params, detector_params)
    pix, ids, _, _ = detector.detectBoard(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
    if ids is None or len(ids) < 10:
        return None
    obj, img = board.matchImagePoints(pix, ids)
    ok, rv, t, inliers = cv2.solvePnPRansac(obj, img, k, None, iterationsCount=300,
                                            reprojectionError=1.5, confidence=.999)
    if not ok or len(inliers) < 10 or len(inliers) < .8 * len(ids):
        return None
    obj, img = obj[inliers[:, 0]], img[inliers[:, 0]]
    rv, t = cv2.solvePnPRefineLM(obj, img, k, None, rv, t)
    p = cv2.projectPoints(obj, rv, t, k, None)[0]
    rms = float(np.sqrt(np.square(p-img).sum(axis=2).mean()))
    rot = cv2.Rodrigues(rv)[0]
    center = rot @ BOARD_CENTER + t.ravel()
    if rms > .9 or center[2] <= 0. or rot[:, 2] @ center <= 0.:
        return None
    return transform(rot, t.ravel()), rms, len(inliers)


def centered(pose):
    return pose[:3, :3] @ BOARD_CENTER + pose[:3, 3]


def distances(a, b):
    return (float(np.linalg.norm(centered(a)-centered(b))*1000),
            float(np.rad2deg(Rotation.from_matrix(a[:3,:3].T @ b[:3,:3]).magnitude())))


def robust_average(poses):
    """Select a robust centre in translation/rotation, then fit the inlier mean."""
    d = np.array([[distances(a, b) for a in poses] for b in poses])
    ref = np.argmin(np.median(d[..., 0]/8 + d[..., 1]/4, axis=1))
    residuals = d[ref]
    median = np.median(residuals, axis=0)
    mad = np.median(abs(residuals-median), axis=0)
    keep = np.all(residuals <= np.maximum([8., 4.], median+3*1.4826*mad), axis=1)
    selected = [pose for pose, ok in zip(poses, keep, strict=True) if ok]
    rot = Rotation.from_matrix([a[:3,:3] for a in selected]).mean().as_matrix()
    center = np.mean([centered(a) for a in selected], axis=0)
    return transform(rot, center - rot @ BOARD_CENTER), keep


def fit(data, kinematics):
    cv2.setNumThreads(2)
    cv2.setRNGSeed(0)
    selected = runs(data)
    board = board_finder()
    result, qa = {}, {}
    for p in POSES:
        d = selected[p, "checkerboard"]
        t_bc = matrix(load(d/"gt_extrinsics.json")["T_cam_in_base"])
        measurements = {}
        with np.load(d/"episode.npz", allow_pickle=False) as episode:
            qpos = episode["qpos_after"][:9]
            rgb = episode["rgb"][:9]
        require(rgb.shape[1:] == (1242, 2208, 3), f"expected native HD2K checkerboard RGB for {p}")
        for k, frame in enumerate(rgb):
            meta = load(d/"frames"/f"{k:04d}_meta.json")
            found = cam_board(frame, np.asarray(meta["intrinsics"]), board)
            if found:
                t_cam_board, rms, corners = found
                grasp = np.linalg.inv(tcp_fk(kinematics, qpos[k])) @ t_bc @ t_cam_board
                measurements[k] = (grasp, rms, corners)
        print(p, len(measurements), "views", flush=True)
        qa[p] = {"measurements": {str(k): {"board_in_tcp": t.tolist(), "rms_px": rms, "corners": n}
                                   for k, (t, rms, n) in measurements.items()}}
        if measurements:
            poses = [v[0] for v in measurements.values()]
            avg, keep = robust_average(poses)
            r = np.array([distances(avg, a) for a in poses])
            qa[p].update(residual_mm_deg=r.tolist(), median_mm_deg=np.median(r, axis=0).tolist(),
                         max_mm_deg=r.max(axis=0).tolist(), mean_inlier_steps=[k for k, ok in zip(measurements,keep) if ok])
            result[p] = {"board_in_tcp": avg.tolist()}
    observed = tuple(result)
    require(observed, "board was not detected in any placement")
    for p in POSES:
        if p not in result:
            donor = min(observed, key=lambda candidate: (abs(int(candidate[-2:]) - int(p[-2:])), candidate))
            result[p] = result[donor]
            qa[p]["fallback_from"] = donor
    return result, qa


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "kinematics", "output", "qa-report"):
        cli.add_argument(f"--{key}", required=True, type=Path)
    args = cli.parse_args()
    print(f"OpenCV {cv2.__version__} {cv2.__file__}", flush=True)
    result, qa = fit(args.data, load(args.kinematics))
    args.output.write_text(encode(result), encoding="utf-8")
    args.qa_report.write_text(encode(qa), encoding="utf-8")
