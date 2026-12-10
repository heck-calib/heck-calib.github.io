#!/usr/bin/env python3
"""Write HECK v1 placement JSON from NumPy arrays; see static/scene/STREAM_FORMAT.md."""
import argparse
import json
from pathlib import Path

import numpy as np


JOINT_NAMES = [f'fr3_joint{i}' for i in range(1, 8)]
METHODS = ('checkerboard', 'structured', 'heck')


def transform(value):
    m = np.asarray(value, dtype=float)
    if (m.shape != (4, 4) or not np.isfinite(m).all()
            or not np.allclose(m[3], [0, 0, 0, 1], atol=1e-6)
            or not np.allclose(m[:3, :3].T @ m[:3, :3], np.eye(3), atol=1e-4)
            or not np.isclose(np.linalg.det(m[:3, :3]), 1, atol=1e-4)):
        raise ValueError('Expected a finite rigid 4×4 transform (for a camera, pass T_base_camera, not its inverse)')
    return m.round(9).tolist()


def write_stream(path, *, placement, intrinsics, true_pose, methods, synthetic, path_hz=None, source=None, notes=None):
    """methods maps a method ID to q[N,7], est[N] (4×4 matrices or None), and
    optional sequences gripper[N], add_cm[N], points[N], rgb[N], path[N].
    Individual optional entries can be None; points and rgb entries are URLs.
    For checkerboard only, board_in_tcp is a single 4×4 method grasp and
    step_board_in_tcp[N] is an optional sequence of per-step grasp overrides.
    Both map the printed OpenCV board frame to the robot TCP (metres).
    """
    if not isinstance(synthetic, bool) or not isinstance(placement, str) or not placement.strip():
        raise ValueError('Pass an explicit synthetic bool and nonempty placement label')
    if not methods or set(methods) - set(METHODS):
        raise ValueError(f'Provide at least one method from {METHODS}')
    k = {key: float(intrinsics[key]) for key in ('width', 'height', 'fx', 'fy', 'cx', 'cy')}
    if not np.isfinite(list(k.values())).all() or min(k['fx'], k['fy']) <= 0:
        raise ValueError('Invalid pinhole intrinsics')
    for key in ('width', 'height'):
        if k[key] < 1 or not k[key].is_integer():
            raise ValueError(f'{key} must be a positive integer')
        k[key] = int(k[key])
    payload = dict(version=1, synthetic=synthetic, placement=placement,
                   camera=dict(model='zed2i', intrinsics=k, T_base_camera_true=transform(true_pose)),
                   joint_names=JOINT_NAMES, methods={})
    if path_hz is not None:
        rate = float(path_hz)
        if not np.isfinite(rate) or rate <= 0:
            raise ValueError('path_hz must be positive')
        payload['path_hz'] = rate
    if source is not None:
        if not isinstance(source, str):
            raise ValueError('source must be a string')
        payload['source'] = source
    if notes is not None:
        if not isinstance(notes, (list, tuple)) or not all(isinstance(x, str) for x in notes):
            raise ValueError('notes must be a sequence of strings')
        payload['notes'] = list(notes)
    for name, arrays in methods.items():
        q = np.asarray(arrays['q'], dtype=float)
        if q.ndim != 2 or q.shape[1] != 7 or not len(q) or not np.isfinite(q).all():
            raise ValueError(f'{name}: q must be a finite nonempty N×7 array')
        if any(len(v) != len(q) for key, v in arrays.items() if key != 'board_in_tcp'):
            raise ValueError(f'{name}: inconsistent step counts')
        if name != 'checkerboard' and ('board_in_tcp' in arrays or 'step_board_in_tcp' in arrays):
            raise ValueError('board_in_tcp is for the checkerboard method only')
        steps = []
        for i, (joints, est) in enumerate(zip(q, arrays['est'])):
            step = dict(q=joints.round(8).tolist(), T_base_camera_est=None if est is None else transform(est))
            for key in ('gripper', 'add_cm', 'points', 'rgb', 'path'):
                val = arrays[key][i] if key in arrays else None
                if val is None:
                    continue
                if key == 'path':
                    if i == 0:
                        raise ValueError('Step 0 cannot have a path')
                    path_rows = np.asarray(val, dtype=float)
                    if path_rows.shape == (0,):
                        path_rows = path_rows.reshape(0, 7)
                    if path_rows.ndim != 2 or path_rows.shape[1] != 7 or not np.isfinite(path_rows).all():
                        raise ValueError('path must have finite N×7 intermediate joint configurations')
                    val = path_rows.round(8).tolist()
                elif key in ('points', 'rgb'):
                    if not isinstance(val, str) or not val:
                        raise ValueError(f'{key} must be a URL')
                else:
                    val = float(val)
                    if not np.isfinite(val) or val < 0 or (key == 'gripper' and val > 1):
                        raise ValueError(f'Invalid {key}: {val}')
                step[key] = val
            if 'step_board_in_tcp' in arrays and arrays['step_board_in_tcp'][i] is not None:
                step['board_in_tcp'] = transform(arrays['step_board_in_tcp'][i])
            steps.append(step)
        block = dict(steps=steps)
        if arrays.get('board_in_tcp') is not None:
            block['board_in_tcp'] = transform(arrays['board_in_tcp'])
        payload['methods'][name] = block
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def write_points(path, xyz):
    """Write optional robot-only camera-frame OpenCV xyz in metres, N×3."""
    xyz = np.asarray(xyz, dtype='<f4')
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all() or np.any(xyz[:, 2] <= 0):
        raise ValueError('Expected finite N×3 xyz with positive optical depth')
    xyz.tofile(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('arrays', help='NPZ with true_pose[4,4], intrinsics[6] (width,height,fx,fy,cx,cy), '
                                  'METHOD_q[N,7] and METHOD_est[N,4,4] (all-NaN matrix = null); '
                                  'optional METHOD_gripper[N], METHOD_add_cm[N] (NaN = omitted)')
    p.add_argument('output', type=Path)
    p.add_argument('--placement', required=True)
    provenance = p.add_mutually_exclusive_group(required=True)
    provenance.add_argument('--synthetic', dest='synthetic', action='store_true')
    provenance.add_argument('--measured', dest='synthetic', action='store_false')
    args = p.parse_args()
    with np.load(args.arrays, allow_pickle=False) as data:
        intrinsics = dict(zip(('width', 'height', 'fx', 'fy', 'cx', 'cy'), data['intrinsics'], strict=True))
        methods = {}
        for method in METHODS:
            prefix = method + '_'
            if prefix + 'q' not in data:
                continue
            methods[method] = dict(q=data[prefix + 'q'],
                                   est=[None if np.isnan(m).all() else m for m in data[prefix + 'est']])
            for name in ('gripper', 'add_cm'):
                if prefix + name in data:
                    methods[method][name] = [None if np.isnan(x) else x for x in data[prefix + name]]
        write_stream(args.output, placement=args.placement, intrinsics=intrinsics,
                     true_pose=data['true_pose'], methods=methods, synthetic=args.synthetic)


if __name__ == '__main__':
    main()
