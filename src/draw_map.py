"""Draw the finished map from above, with our path (red) and the GPS (white).

python src/draw_map.py DRIVE CALIB PATH.txt out/map.png      PATH.txt comes from odometry.py
"""
import sys

import cv2
import numpy as np
from scipy.spatial import cKDTree

from cloud import thin, unbend
from load import read_scan, scans, true_path
from odometry import clean, put
from show import from_above

if __name__ == "__main__":
    drive, calib, path, out = sys.argv[1:]
    files, true = scans(drive), true_path(drive, calib)
    poses = np.tile(np.eye(4), (len(files), 1, 1))
    poses[:, :3] = np.loadtxt(path).reshape(-1, 3, 4)
    parts = []
    for i in range(1, len(files), 3):
        move = np.linalg.inv(poses[i - 1]) @ poses[i] if int(files[i].stem) - int(files[i - 1].stem) == 1 else np.eye(4)
        near = clean(read_scan(files[i]))
        near = near[np.linalg.norm(near[:, :2], axis=1) < 45]
        parts.append(put(poses[i], thin(unbend(near, move), 0.2)))
    world = thin(np.concatenate(parts), 0.15)
    # colour by the height above the car's own path, because streets go up and down
    world[:, 2] -= poses[cKDTree(poses[:, :2, 3]).query(world[:, :2])[1], 2, 3]
    both = np.concatenate([poses[:, :2, 3], true[:, :2, 3]])
    middle, metres, size = (both.max(0) + both.min(0)) / 2, np.ptp(both, axis=0).max() + 100, 1600
    img = from_above(world, middle, metres, size)
    for line, colour in ((true, (255, 255, 255)), (poses, (80, 80, 255))):
        xy = size / 2 - (line[:, :2, 3] - middle)[:, ::-1] * size / metres
        cv2.polylines(img, [xy.astype(np.int32)], False, colour, 2, cv2.LINE_AA)
        cv2.circle(img, xy[0].astype(int).tolist(), 7, (0, 255, 255), -1, cv2.LINE_AA)
    cv2.imwrite(out, img)
    a = size / 2 - (poses[0, :2, 3] - middle)[::-1] * size / metres
    print("start is at pixel", a.round(), " end error x y z", (poses[-1, :3, 3] - true[-1, :3, 3]).round(2))
