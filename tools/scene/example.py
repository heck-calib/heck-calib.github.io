"""Generate illustrative trajectories and camera estimates, not experimental data."""
import json
from pathlib import Path
import sys

import numpy as np

WEB = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WEB / 'tools'))
from make_stream import write_stream  # noqa: E402


def normalize(v):
    return v / np.linalg.norm(v)


def rotation(axis, angle):
    x, y, z = normalize(np.asarray(axis))
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * (skew @ skew)


def quaternion_matrix(q):
    w, x, y, z = normalize(np.asarray(q))
    return np.array([[1 - 2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1 - 2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1 - 2*(x*x+y*y)]])


def pose(p, r):
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = r, p
    return m


def tcp_fk(meta):
    chain = []
    for name in meta['arm_joint_names']:
        j = meta['joints'][name]
        chain.append((pose(j['rest_pos'], quaternion_matrix(j['rest_quat_wxyz'])), j))
    fixed = np.eye(4)
    for node in meta['tcp_chain']:
        fixed = fixed @ pose(node['rest_pos'], quaternion_matrix(node['rest_quat_wxyz']))

    def fk(q):
        m = np.eye(4)
        for (rest, j), angle in zip(chain, q):
            pivot = np.asarray(j['origin'])
            r = rotation(j['axis'], angle - j['ref'])
            m = m @ rest @ pose(pivot - r @ pivot, r)
        return m @ fixed
    return fk


def ik(fk, limits, q0, xyz, r):
    # Damped least squares for authoring poses only. No robot control.
    def residual(q):
        m = fk(q)
        return np.r_[m[:3, 3] - xyz, .23 * (m[:3, :3] - r).ravel()]
    q = np.array(q0)
    delta = np.eye(7) * 1e-5
    for _ in range(100):
        e = residual(q)
        if np.linalg.norm(e) < 2e-5:
            break
        jac = np.column_stack([(residual(q + d) - e) / 1e-5 for d in delta])
        dq = np.linalg.solve(jac.T @ jac + np.eye(7) * .0004, jac.T @ e)
        q = np.clip(q - np.clip(dq, -.16, .16), limits[:, 0] + .015, limits[:, 1] - .015)
    assert np.linalg.norm(residual(q)) < .0008, (xyz, q, residual(q))
    return q


def target_rotation(up_or_down, face_direction):
    x = normalize(face_direction)
    z = normalize(up_or_down - x * np.dot(up_or_down, x))
    return np.column_stack((x, np.cross(z, x), z))


def main():
    meta = json.loads((WEB / 'static/scene/kinematics.json').read_text())
    fk = tcp_fk(meta)
    names = meta['arm_joint_names']
    home = np.array([meta['home'][name] for name in names])
    limits = np.array([meta['joints'][name]['limits'] for name in names])
    t = np.array([1.05, .78, .64])
    forward = normalize(np.array([.24, 0, .42]) - t)
    right = normalize(np.cross(forward, [0, 0, 1]))
    true = pose(t, np.column_stack((right, np.cross(forward, right), forward)))
    S = fk(home)
    print('Home TCP', S[:3, 3].round(3), 'axes', S[:3, :3].round(3).T)
    # All board faces are directed toward the fixed camera with small viewpoint
    # changes. The real board normal is approximately TCP +X; +Z points down the pattern.
    checks = [home]
    q = home
    for i, (x, y, z) in enumerate([(.48, -.13, .57), (.54, -.06, .56),
                                   (.58, .02, .50), (.54, .09, .47), (.46, .07, .48),
                                   (.44, -.05, .54), (.49, -.14, .60), (.56, -.10, .56)]):
        p = np.array([x, y, z])
        normal = t - p + np.array([.12*np.sin(i), -.09*np.cos(i*.9), .12*np.sin(i*.7)])
        orientation = target_rotation(np.array([.30, .05*np.cos(i), -1]), normal)
        q = ik(fk, limits, q, p, orientation)
        checks.append(q)
    structured = [home]
    q = home
    # One circular pass (eight equispaced gripper targets) with fixed tool rotation.
    for theta in np.arange(8) * np.pi/4:
        p = np.array([.45, .095 * np.cos(theta), .48 + .095 * np.sin(theta)])
        q = ik(fk, limits, q, p, S[:3, :3])
        structured.append(q)
    heck = np.array([
        home, [-.29, -.40, .15, -2.25, -.25, 1.93, .55],
        [-.02, -.32, -.38, -2.10, .45, 2.09, .10],
        [.42, -.50, .21, -2.37, -.44, 1.58, -.42],
        [.04, -.66, .46, -2.62, .21, 2.33, .34],
        [-.30, -.57, -.27, -2.31, -.32, 2.23, .74],
        [.28, -.12, -.51, -2.43, .23, 1.83, -.18],
        [.10, -.60, .22, -2.23, .41, 2.42, .22],
        [-.14, -.36, .14, -2.26, -.13, 1.95, .20],
    ])
    assert np.all((heck >= limits[:, 0]) & (heck <= limits[:, 1]))

    # Pose errors (rough-scale curve). Early estimates rotate about the workspace
    # and shift in base XYZ; the finale is a pure translation, so its residual is
    # exactly the intended rough ADD across any surface sample, not a supplied score.
    def estimates(translations_cm, axis):
        seq = []
        for i, cm in enumerate(translations_cm):
            if cm is None:
                seq.append(None)
                continue
            direction = normalize(np.array([.35 + .11*np.sin(i), -.84, .43]))
            r = rotation(axis, max(0, cm - translations_cm[-1]) * .007)
            pivot = np.array([.30, 0, .37])
            shift = pivot - r @ pivot + direction * (cm / 100)
            seq.append(pose(shift, r) @ true)
        return seq
    for label, trajectory in [('checkerboard', checks), ('structured', structured), ('heck', heck)]:
        print(label, [fk(q)[:3, 3].round(2).tolist() for q in trajectory])
    write_stream(WEB / 'static/scene/streams/example.json', placement='Illustrative lab placement',
                 intrinsics=dict(width=1280, height=720, fx=620, fy=620, cx=639.5, cy=359.5),
                 true_pose=true, synthetic=True, methods={
                     'checkerboard': dict(q=checks, gripper=[0]*9,
                                          est=estimates([None, None, None, 16, 11, 8.3, 4.6, 3.5, 2.3], [.4, -.8, .6])),
                     'structured': dict(q=structured,
                                        est=estimates([None, None, 16, 10.5, 7.4, 5.6, 4.0, 2.6, 1.8], [-.6, .5, .6])),
                     'heck': dict(q=heck, gripper=[1, 1, .83, .60, .72, .84, .88, 1, 1],
                                  est=estimates([None, None, 12.5, 6.6, 3.9, 2.85, 2.2, 1.7, 1.5], [.6, .4, -.65])),
                 })


if __name__ == '__main__':
    main()
