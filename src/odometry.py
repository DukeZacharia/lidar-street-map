"""Follow the car through a drive using only the laser, and score it.

python src/odometry.py DRIVE CALIB scan      match each scan to the one before
python src/odometry.py DRIVE CALIB map       match each scan to the map so far
"""
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from cloud import cubes, lift, normals, thin, unbend
from icp import Target, match
from load import read_scan, scans, true_path

FINE, COARSE = 0.4, 1.0    # metres, cube size for the map and for the scan we match
NEAR, FAR = 3.0, 70.0      # metres, closer is our own car, further has too few points
KEEP = 80.0                # metres of map around the car we match against
WIDE = 5.0                 # metres, a normal made from points further away than this is never remembered


def clean(points):
    away = np.linalg.norm(points[:, :2], axis=1)
    return lift(points[(away > NEAR) & (away < FAR)])


def put(T, points):
    return points @ T[:3, :3].T + T[:3, 3]


def speed_guess(poses, frames, now):
    """Assume the car keeps moving as before. After a gap in the recording it moved further."""
    if len(poses) < 2:
        return poses[-1]
    last = np.linalg.inv(poses[-2]) @ poses[-1]
    guess = poses[-1]
    for _ in range(max(1, round((now - frames[-1]) / (frames[-1] - frames[-2])))):
        guess = guess @ last
    return guess


class Map:
    """All scans so far, one point per cube. Remembers the normals, and only works out those that can have changed."""
    def __init__(self, points):
        self.points, self.normals = np.empty((0, 3)), np.empty((0, 3))
        self.bent, self.reach = np.empty(0), np.empty(0)    # reach: distance to the furthest point used for the normal
        self.taken = np.empty(0, np.int64)                  # the cubes that have a point, sorted
        self.new = np.empty((0, 3))                         # points added since the last look
        self.add(points)

    def add(self, points):
        cube, first = np.unique(cubes(points, FINE), return_index=True)
        at = np.searchsorted(self.taken, cube)
        free = np.ones(len(cube), bool)
        inside = at < len(self.taken)
        free[inside] = self.taken[at[inside]] != cube[inside]    # old points stay
        self.taken = np.insert(self.taken, at[free], cube[free])
        points = points[np.sort(first[free])]
        n = len(points)
        self.points = np.concatenate([self.points, points])
        self.normals = np.concatenate([self.normals, np.zeros((n, 3))])
        self.bent = np.r_[self.bent, np.ones(n)]
        self.reach = np.r_[self.reach, np.full(n, np.inf)]    # not known yet
        self.new = np.concatenate([self.new, points])

    def around(self, place):
        away = np.linalg.norm(self.points - place, axis=1)
        here = np.flatnonzero(away < KEEP)
        points = self.points[here]
        tree = cKDTree(points)
        # a normal changes only if a new point is closer than the furthest one it was made from
        old = np.isinf(self.reach[here])
        if len(self.new):
            old |= cKDTree(self.new).query(points, distance_upper_bound=WIDE)[0] < self.reach[here]
        i = here[old]
        self.normals[i], self.bent[i], self.reach[i] = normals(points, tree, which=old)
        # at the edge, some neighbours were left out: look again next time
        self.reach[i[(away[i] + self.reach[i] > KEEP) | (self.reach[i] > WIDE)]] = np.inf
        # new points there can also change normals we did not look at now, so keep them for later
        self.new = self.new[np.linalg.norm(self.new - place, axis=1) > KEEP - WIDE]
        return Target(points, tree, self.normals[here], self.bent[here])


def first_move(first, second):
    """How far the car moves during one scan at the start. The recording often begins while it is already driving."""
    move = np.eye(4)
    for _ in range(4):    # straighter scans give a better move, and the other way round
        move = match(thin(unbend(second, move), COARSE), Target(thin(unbend(first, move), FINE)), move)
    return move


def follow(files, use_map, on_scan=None):
    """N x 4 x 4, where the laser was in each scan."""
    poses, frames = [np.eye(4)], [int(files[0].stem)]
    first = clean(read_scan(files[0]))
    move = first_move(first, clean(read_scan(files[1])))    # during one scan
    first = unbend(first, move)
    world = Map(first)
    target = world.around(np.zeros(3))
    for f in files[1:]:
        full = unbend(clean(read_scan(f)), move)
        now = int(f.stem)
        guess = speed_guess(poses, frames, now) if len(poses) > 1 else move
        T = match(thin(full, COARSE), target, guess)
        if now - frames[-1] == 1:
            move = np.linalg.inv(poses[-1]) @ T
        poses.append(T)
        frames.append(now)
        if use_map:
            world.add(put(T, thin(full, FINE)))
            target = world.around(T[:3, 3])
        else:
            target = Target(put(T, thin(full, FINE)))
        if on_scan:
            on_scan(len(poses) - 1, T, full)
    return np.array(poses)


def drift(poses, true, length=100.0):
    """For every start: after `length` metres, how far off are we (percent) and how much did we turn wrong (degrees per 100 m)?"""
    way = np.r_[0, np.cumsum(np.linalg.norm(np.diff(true[:, :3, 3], axis=0), axis=1))]
    off, turned = [], []
    for i in range(len(way)):
        j = np.searchsorted(way, way[i] + length)
        if j == len(way):
            break
        ours, real = np.linalg.inv(poses[i]) @ poses[j], np.linalg.inv(true[i]) @ true[j]
        wrong = np.linalg.inv(real) @ ours
        off.append(np.linalg.norm(wrong[:3, 3]) / length * 100)
        turned.append(np.degrees(Rotation.from_matrix(wrong[:3, :3]).magnitude()) / length * 100)
    return np.array(off), np.array(turned)


if __name__ == "__main__":
    drive, calib, how = sys.argv[1:]
    files = scans(drive)
    start = time.time()
    poses = follow(files, how == "map")
    took = (time.time() - start) / len(files)
    true = true_path(drive, calib)
    off, turned = drift(poses, true)
    metres = np.linalg.norm(np.diff(true[:, :3, 3], axis=0), axis=1).sum()
    print(f"{how}: {len(files)} scans, {metres:.0f} m, {took:.2f} s per scan")
    print(f"drift per 100 m: {off.mean():.2f} % (worst {off.max():.2f} %), turn {turned.mean():.2f} degrees")
    print(f"at the end: {np.linalg.norm(poses[-1][:3, 3] - true[-1][:3, 3]):.2f} m off")
    Path("results").mkdir(exist_ok=True)
    name = Path(drive).name.replace("_sync", "")
    np.savetxt(f"results/{name}_{how}.txt", poses[:, :3].reshape(len(poses), 12), fmt="%.5f")
