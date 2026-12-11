"""Measured-depth display samples; never used to refine or score a pose."""
import cv2
import numpy as np
from scipy.spatial import cKDTree

COMPONENTS = ('arm', 'gripper', 'bracket', 'wrist_camera')
SURFACE_LIMIT = np.array([0., .028, .050, .050, .050])
WRIST_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))


def backproject(k, xy, depth):
    rays = np.c_[xy, np.ones(len(xy))] @ np.linalg.inv(k).T
    return (rays * depth[:, None]).astype(np.float32)


def classify(depth, sim, part, k, base_to_camera, table_z):
    """Tag valid measured pixels near the visible reference mesh, not the table.

    Use a one-pixel arm margin and a three-pixel wrist margin, a 3D surface
    gate, and a ray-depth gate so the table and far background cannot pass
    through a nearer modeled link or flood the space between the fingers.
    """
    arm = cv2.dilate((part == 1).astype('uint8'), np.ones((3, 3), 'uint8')) > 0
    wrist = cv2.dilate((part >= 2).astype('uint8'), WRIST_KERNEL) > 0
    y, x = np.where((arm | wrist) & np.isfinite(depth) & (depth > 0))
    sy, sx = np.where(part != 0)
    xyz = backproject(k, np.c_[x, y], depth[y, x])
    surface = backproject(k, np.c_[sx, sy], sim[sy, sx])
    dist, closest = cKDTree(surface).query(xyz, distance_upper_bound=.051)
    near = np.isfinite(dist)
    matched = np.zeros(len(xyz), dtype=np.uint8)
    matched[near] = part[sy[closest[near]], sx[closest[near]]]
    keep = near & (dist <= SURFACE_LIMIT[matched])
    keep &= np.where(matched == 1, arm[y, x], wrist[y, x])
    keep &= (part[y, x] == 0) | (depth[y, x] - sim[y, x] <= .048)
    z = (xyz - base_to_camera[:3, 3]) @ base_to_camera[:3, 2]
    keep &= z > table_z + .020
    labels = np.zeros(depth.shape, dtype='uint8')
    distance = np.full(depth.shape, np.inf, dtype=np.float32)
    labels[y[keep], x[keep]] = matched[keep]
    distance[y[keep], x[keep]] = dist[keep]
    return labels, distance


def voxel_sample(xyz, pitch, order):
    cells = np.floor(xyz[order] / pitch).astype(np.int32)
    return order[np.unique(cells, axis=0, return_index=True)[1]]


def sample_spatial(xyz, count, pitches, rng):
    """Even 3D coverage, capped at count; only return indices of input samples."""
    if len(xyz) <= count:
        return np.arange(len(xyz))
    order = rng.permutation(len(xyz))
    for pitch in pitches:
        chosen = voxel_sample(xyz, pitch, order)
        if len(chosen) >= count:
            return rng.choice(chosen, count, replace=False)
    return chosen


def sample_robot(xyz, parts, distance, rng):
    """Same pitch for every part, at most one observed point in each cell."""
    # Keep the closest match in each cell. If a small component would drop out,
    # promote a few of its existing cells (no extra points in any cell).
    order = np.argsort(distance, kind='stable')
    pitch = .016
    site = np.floor(xyz / pitch).astype(np.int32)
    best = voxel_sample(xyz, pitch, order)
    cell = {tuple(site[i]): i for i in best}
    for part in (2, 3, 4):
        needed = 4 - np.count_nonzero(parts[best] == part)
        if needed > 0:
            for i in order[parts[order] == part]:
                key = tuple(site[i])
                if parts[cell[key]] == 1:
                    cell[key] = i
                    needed -= 1
                    if needed == 0:
                        break
    chosen = np.fromiter(cell.values(), dtype=np.intp)
    if len(chosen) > 1850:
        # Coarsen an unusually large scene without changing the wrist spacing
        # relative to any other part: thin from the same pool of spatial cells.
        chosen = rng.choice(chosen, 1850, replace=False)
    return chosen

def sample_measured(depth, k, labels, distance, region):
    """One consistent observed sample: robot first, then sparse surroundings."""
    rng = np.random.default_rng(19)
    y, x = np.where(labels != 0)
    robot = backproject(k, np.c_[x, y], depth[y, x])
    components = labels[y, x]
    chosen = sample_robot(robot, components, distance[y, x], rng)
    x0, y0, x1, y1 = region
    z = depth[y0:y1, x0:x1]
    close = cv2.dilate((labels != 0).astype('uint8'), WRIST_KERNEL)
    y, x = np.where(np.isfinite(z) & (z > 0) & (close[y0:y1, x0:x1] == 0))
    background = backproject(k, np.c_[x+x0, y+y0], z[y, x])
    other = sample_spatial(background, 730, (.055, .04, .028, .018, .01), rng)
    return robot[chosen], components[chosen], background[other]
