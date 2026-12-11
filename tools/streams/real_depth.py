"""Filter and sample measured ZED points near the visible DROID mesh."""

import cv2
import numpy as np
from scipy.spatial import cKDTree

POINT_COUNT = 2000
COMPONENTS = ("arm", "gripper", "bracket", "wrist_camera")
# Millimetre-scale edge protection for the arm; wider allowances on the
# compact black/silver wrist assembly, where model mismatch is much larger.
SURFACE_LIMIT_M = np.array([0., .028, .050, .050, .050])
DILATE = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))


def xyz_at(depth, x, y, rays):
    z = depth[y, x]
    return np.column_stack((rays[0][x]*z, rays[1][y]*z, z))


def sample_surface(xyz, component, distance, rng):
    """Uniform-ish 3D coverage with a small quota for measured distal surfaces."""
    n = len(xyz)
    if n <= POINT_COUNT:
        return np.arange(n)
    # Keep the closest match in each spatial cell. Refine the resolution only
    # if the far/small object does not occupy enough cells for the budget.
    order = np.argsort(distance, kind="stable")
    for pitch in (.005, .0035, .0025, .0015, .00075):
        keys = np.floor(xyz[order] / pitch).astype(np.int32)
        unique = order[np.unique(keys, axis=0, return_index=True)[1]]
        if len(unique) >= POINT_COUNT:
            break
    if len(unique) < POINT_COUNT:
        supplement = np.setdiff1d(order, unique, assume_unique=True)
        unique = np.concatenate((unique, rng.choice(supplement, POINT_COUNT-len(unique), replace=False)))
    quota = {2: 120, 3: 25, 4: 50}
    must_keep = [rng.choice(group, min(len(group), count), replace=False)
                 for label, count in quota.items() if len(group := unique[component[unique] == label])]
    fixed = np.concatenate(must_keep) if must_keep else np.empty(0, dtype=int)
    rest = np.setdiff1d(unique, fixed, assume_unique=True)
    return np.concatenate((fixed, rng.choice(rest, POINT_COUNT-len(fixed), replace=False)))


def filter_robot_points(depth, rays, sim, labels, k, true_pose, table_z, rng, board=None):
    """Near-silhouette + visible-mesh distance gate; all output xyz is measured.

    `rays` uses the native sensor pixel chosen by nearest lookup; simulated
    depths use the 720p raster's own rays. This matters near HD2K boundaries.
    `board`, if known, is the board pose in the OpenCV camera.
    """
    mask = labels > 0
    # One 720p pixel on the arm, three near the wrist assembly. In
    # particular, a close 3D background plane outside the silhouette can't
    # fill the region behind the gripper or between the two fingers.
    arm_support = cv2.dilate((labels == 1).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    wrist_support = cv2.dilate((labels >= 2).astype(np.uint8), DILATE) > 0
    candidate = (arm_support | wrist_support) & np.isfinite(depth) & (depth > 0)
    iy, ix = np.nonzero(candidate)
    my, mx = np.nonzero(mask)
    sim_rays = ((np.arange(depth.shape[1])-k[0,2])/k[0,0],
                (np.arange(depth.shape[0])-k[1,2])/k[1,1])
    xyz = xyz_at(depth, ix, iy, rays)
    surface = xyz_at(sim, mx, my, sim_rays)
    distance, closest = cKDTree(surface).query(xyz, k=1, distance_upper_bound=.051)
    labels_near = np.zeros(len(xyz), dtype=np.uint8)
    near = np.isfinite(distance)
    labels_near[near] = labels[my[closest[near]], mx[closest[near]]]
    on_ray = labels[iy,ix] > 0
    back = depth[iy,ix] - sim[iy,ix]
    # Never match a far background point through a visibly nearer link.
    threshold = SURFACE_LIMIT_M[labels_near]
    keep = near & (distance <= threshold) & (~on_ray | (back <= .048))
    keep &= np.where(labels_near == 1, arm_support[iy,ix], wrist_support[iy,ix])
    # The robot base lies above this band. Exclude near-coplanar table
    # measurements, even if a dilated silhouette reaches the bench.
    zb = xyz @ true_pose[2, :3] + true_pose[2,3]
    keep &= np.abs(zb-table_z) > .020
    if board is not None:
        # Ray-test the measured board plane, including a small border around
        # the print. ZED disparity at edges can land behind the plate, so
        # reject those rays unless the measurement is clearly in front of it.
        n = board[:3,2]
        denom = xyz @ n
        along = np.divide(board[:3,3] @ n, denom, out=np.full_like(denom, np.nan), where=abs(denom)>1e-6)
        pb = (xyz*along[:,None] - board[:3,3]) @ board[:3,:3]
        covered = ((along > 0) & (pb[:,0] >= -.012) & (pb[:,0] <= .292) &
                   (pb[:,1] >= -.012) & (pb[:,1] <= .192))
        keep &= ~covered | (xyz[:,2]*(along-1) > .025)
    valid_idx = np.flatnonzero(keep)
    chosen = valid_idx[sample_surface(xyz[keep], labels_near[keep], distance[keep], rng)]
    return (xyz[chosen].astype('<f4'), labels_near[chosen], np.stack((ix[chosen], iy[chosen]), axis=1),
            np.bincount(labels_near[keep], minlength=5)[1:])
