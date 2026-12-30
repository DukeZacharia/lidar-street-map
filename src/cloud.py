"""Clean up a point cloud before matching."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

TILT = np.radians(0.205)    # the KITTI laser points this much too low, other projects correct it by the same amount


def thin(points, size):
    """Keep one point, the average, in every cube of `size` metres."""
    cube = np.floor(points / size).astype(np.int64)
    _, which, count = np.unique(cube, axis=0, return_inverse=True, return_counts=True)
    which = which.ravel()
    return np.stack([np.bincount(which, points[:, k]) for k in range(3)], 1) / count[:, None]


def normals(points, tree=None, k=12):
    """The direction each small piece of surface faces, and how flat it is (0 is perfectly flat)."""
    near = points[(tree or cKDTree(points)).query(points, k)[1]]
    near = near - near.mean(1, keepdims=True)
    size, axes = np.linalg.eigh(np.einsum("nki,nkj->nij", near, near))
    return axes[:, :, 0], size[:, 0] / np.maximum(size.sum(1), 1e-12)


def lift(points, angle=TILT):
    """Turn every beam up a little, to correct the laser's own error."""
    flat, up = np.linalg.norm(points[:, :2], axis=1), points[:, 2]
    longer = (flat * np.cos(angle) - up * np.sin(angle)) / flat
    return np.c_[points[:, :2] * longer[:, None], flat * np.sin(angle) + up * np.cos(angle)]


def unbend(points, move):
    """The car moves while the laser spins, which bends the scan. Put every point where it was at half time.

    move: 4 x 4, how far the car moves during one scan.
    """
    # half a turn to the left is the start of the scan, half a turn to the right the end
    when = -np.arctan2(points[:, 1], points[:, 0]) / (2 * np.pi)
    turn = Rotation.from_matrix(move[:3, :3]).as_rotvec()
    return points + when[:, None] * (np.cross(turn, points) + move[:3, 3])
