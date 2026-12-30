"""Follow the car through a drive using only the laser, and score it.

python src/odometry.py DRIVE CALIB scan      match each scan to the one before
python src/odometry.py DRIVE CALIB map       match each scan to the map so far
"""
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from cloud import lift, thin, unbend
from icp import Target, match
from load import read_scan, scans, true_path

FINE, COARSE = 0.4, 1.0    # metres, cube size for the map and for the scan we match
NEAR, FAR = 3.0, 70.0      # metres, closer is our own car, further has too few points
KEEP = 80.0                # metres of map around the car we match against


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
    """All scans so far, one point per cube."""
    def __init__(self, points):
        self.points = np.empty((0, 3))
        self.add(points)

    def add(self, points):
        every = np.concatenate([self.points, points])    # old points come first, so they stay
        _, first = np.unique(np.floor(every / FINE).astype(np.int64), axis=0, return_index=True)
        self.points = every[np.sort(first)]

    def around(self, place):
        return Target(self.points[np.linalg.norm(self.points - place, axis=1) < KEEP])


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
