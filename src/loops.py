"""Loop closure: recognise a place we have been before, and correct the whole path with it.

python src/loops.py DRIVE CALIB PATH.txt      PATH.txt comes from odometry.py, writes PATH_loops.txt
"""
import sys

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation

from cloud import thin, unbend
from icp import Target, match
from load import read_scan, scans, true_path
from odometry import COARSE, FINE, clean, drift, put

RINGS, SLICES, REACH = 20, 60, 60.0    # a round grid around the car, REACH in metres
EVERY = 2.0         # metres between the places we remember
APART = 60.0        # metres we must have driven before a place can count as an old one
TRY = 5             # how many look-alikes we check for each place
ALIKE = 0.35        # 0 is the same picture, 1 is nothing in common
FIT = 0.85          # share of points that must lie on the old surfaces
TOUCH = 0.2         # metres, closer than this counts as lying on it
BELIEVE = 0.05      # a loop may not correct more than 5 % of the way between the two visits

STEP = np.array([0.03] * 3 + [0.0015] * 3)    # how far off one step of the odometry can be: metres, then radians
LOOP = np.array([0.10] * 3 + [0.003] * 3)     # and one loop


# 1. recognise

def picture(points):
    """What the place looks like: the highest point in each cell of a round grid. Rows are rings, columns are directions."""
    far = np.linalg.norm(points[:, :2], axis=1)
    points, far = points[far < REACH], far[far < REACH]
    ring = (far / REACH * RINGS).astype(int)
    way = ((np.arctan2(points[:, 1], points[:, 0]) / (2 * np.pi) % 1) * SLICES).astype(int) % SLICES
    out = np.zeros((RINGS, SLICES))
    np.maximum.at(out, (ring, way), np.clip(points[:, 2] + 2, 0, 10))    # 2 m: the laser sits about that high
    return out


def compare(a, b):
    """How different two pictures are, and by how many columns b must be turned to look like a."""
    a, b = [p / np.maximum(np.linalg.norm(p, axis=0), 1e-9) for p in (a, b)]
    every = a.T @ b    # how alike column i of a and column j of b are
    i = np.arange(SLICES)
    alike = np.array([every[i, (i - k) % SLICES].mean() for k in range(SLICES)])
    k = int(alike.argmax())
    return 1 - alike[k], k


# 2. check

def check(points, target, guess):
    """Match the scan to the old place. Returns the 4 x 4 move and the share of points that fit."""
    T = match(points, target, guess, reach=6.0, rounds=60)
    p = put(T, points)
    far, i = target.tree.query(p)
    near = far < 3    # further away is something the old scans never saw
    off = np.abs(((target.points[i] - p) * target.normals[i]).sum(1))
    good = near & target.flat[i]
    return T, float((off[good] < TOUCH).mean()) if good.sum() > 200 else 0.0


# 3. spread the correction

def small(T):
    """A 4 x 4 move as 6 numbers: shift and turn. T can be a whole list."""
    return np.concatenate([T[..., :3, 3], Rotation.from_matrix(T[..., :3, :3]).as_rotvec()], -1)


def cross(v):
    out = np.zeros((len(v), 3, 3))
    out[:, 0, 1], out[:, 0, 2], out[:, 1, 2] = -v[:, 2], v[:, 1], -v[:, 0]
    return out - out.transpose(0, 2, 1)


def spread(poses, loops, rounds=15):
    """Move all poses a little, so that every step and every loop fits as well as possible (pose graph).

    loops: list of (i, j, Z), where Z is pose j seen from pose i.
    """
    X, n = poses.copy(), len(poses)
    i = np.r_[np.arange(n - 1), [a for a, _, _ in loops]].astype(int)
    j = np.r_[np.arange(1, n), [b for _, b, _ in loops]].astype(int)
    Z = np.concatenate([np.linalg.inv(poses[:-1]) @ poses[1:], [z for *_, z in loops]])
    weight = 1 / np.concatenate([np.tile(STEP, (n - 1, 1)), np.tile(LOOP, (len(loops), 1))])
    back = np.linalg.inv(Z)
    for _ in range(rounds):
        wrong = small(back @ np.linalg.inv(X[i]) @ X[j])    # 6 numbers for every link
        # what a small move of pose i or j does to them
        see = np.linalg.inv(X[j]) @ X[i]
        Ji = np.zeros((len(i), 6, 6))
        Ji[:, :3, :3] = Ji[:, 3:, 3:] = -see[:, :3, :3]
        Ji[:, :3, 3:] = -cross(see[:, :3, 3]) @ see[:, :3, :3]
        Jj = np.tile(np.eye(6), (len(i), 1, 1))
        row = np.arange(len(i) * 6).reshape(-1, 6, 1)
        r = np.broadcast_to(row, Ji.shape)
        ci, cj = [np.broadcast_to((k * 6)[:, None, None] + np.arange(6), Ji.shape) for k in (i, j)]
        w = weight[:, :, None]
        J = coo_matrix((np.r_[(Ji * w).ravel(), (Jj * w).ravel()], (np.r_[r.ravel(), r.ravel()], np.r_[ci.ravel(), cj.ravel()])),
                       shape=(len(i) * 6, n * 6)).tocsc()[:, 6:]    # the first pose stays where it is
        step = np.r_[np.zeros(6), spsolve((J.T @ J).tocsc(), -J.T @ (wrong * weight).ravel())].reshape(-1, 6)
        move = np.tile(np.eye(4), (n, 1, 1))
        move[:, :3, 3], move[:, :3, :3] = step[:, :3], Rotation.from_rotvec(step[:, 3:]).as_matrix()
        X = X @ move
        if np.abs(step).max() < 1e-6:
            break
    return X


def find(files, poses, tell=None):
    """All loops we believe: list of (i, j, Z)."""
    way = np.r_[0, np.cumsum(np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1))]
    keep = np.unique(np.searchsorted(way, np.arange(0, way[-1], EVERY)))
    frame = [int(f.stem) for f in files]

    def scan(i):
        a = max(1, i)
        move = np.linalg.inv(poses[a - 1]) @ poses[a] if frame[a] - frame[a - 1] == 1 else np.eye(4)
        return unbend(clean(read_scan(files[i])), move)

    pictures = [picture(scan(i)) for i in keep]
    rings = np.array([p.mean(1) for p in pictures])    # does not change when the car faces another way, so it is quick to compare
    loops = []
    for b in range(len(keep)):
        old = np.flatnonzero(way[keep] < way[keep[b]] - APART)
        near = old[np.argsort(np.linalg.norm(rings[old] - rings[b], axis=1))[:TRY * 4]]
        found = sorted((*compare(pictures[a], pictures[b]), a) for a in near)[:TRY]
        best = None
        for unlike, turned, a in found:
            if unlike > ALIKE:
                break
            i, j = keep[a], keep[b]
            guess = np.eye(4)
            guess[:3, :3] = Rotation.from_euler("z", turned * 360 / SLICES, degrees=True).as_matrix()
            # the old place, from a few scans around it
            around = [keep[k] for k in range(max(0, a - 3), min(len(keep), a + 4))]
            place = np.concatenate([put(np.linalg.inv(poses[i]) @ poses[k], thin(scan(k), FINE)) for k in around])
            Z, fit = check(thin(scan(j), COARSE), Target(thin(place, FINE)), guess)
            jump = np.linalg.norm((np.linalg.inv(poses[i]) @ poses[j])[:3, 3] - Z[:3, 3])
            ok = fit > FIT and jump < BELIEVE * (way[j] - way[i])
            if tell:
                tell(i, j, unlike, fit, jump, ok, Z)
            if ok and (best is None or fit > best[0]):
                best = fit, (i, j, Z)
        if best:
            loops.append(best[1])
    return loops


if __name__ == "__main__":
    drive, calib, path = sys.argv[1:]
    files, true = scans(drive), true_path(drive, calib)
    poses = np.tile(np.eye(4), (len(files), 1, 1))
    poses[:, :3] = np.loadtxt(path).reshape(-1, 3, 4)
    loops = find(files, poses)
    print(len(loops), "loops found")
    new = spread(poses, loops) if loops else poses
    for name, p in (("before", poses), ("after", new)):
        off, turned = drift(p, true)
        miss = np.linalg.norm(p[:, :3, 3] - true[:, :3, 3], axis=1)
        print(f"{name}: drift {off.mean():.2f} % (worst {off.max():.2f} %), turn {turned.mean():.2f} degrees, "
              f"at the end {miss[-1]:.2f} m off, on average {miss.mean():.2f} m off")
    np.savetxt(path.replace(".txt", "_loops.txt"), new[:, :3].reshape(len(new), 12), fmt="%.5f")
