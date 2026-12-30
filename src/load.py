"""Read a KITTI raw drive: the laser scans, and the true path for the score."""
from pathlib import Path

import numpy as np

EARTH = 6378137.0    # metres


def scans(drive):
    """The scan files in order."""
    return sorted(Path(drive).glob("velodyne_points/data/*.bin"))


def read_scan(path):
    """N x 3 points in metres: x ahead, y to the left, z up, seen from the laser."""
    return np.fromfile(path, np.float32).reshape(-1, 4)[:, :3].astype(float)


def turn(roll, pitch, yaw):
    """Rotation matrix from three angles."""
    (cx, cy, cz), (sx, sy, sz) = np.cos([roll, pitch, yaw]), np.sin([roll, pitch, yaw])
    return (np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
            @ np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]))


def true_path(drive, calib):
    """N x 4 x 4, where the laser was in each scan, starting at zero. From GPS and motion sensors, only for the score."""
    # a few scans are missing in some drives, so go by the scan files
    rows = np.array([np.loadtxt(Path(drive, "oxts/data", f.stem + ".txt"))[:6] for f in scans(drive)])
    lat, lon, up = np.radians(rows[:, 0]), np.radians(rows[:, 1]), rows[:, 2]
    scale = EARTH * np.cos(lat[0])    # flat map of the area
    poses = np.tile(np.eye(4), (len(rows), 1, 1))
    poses[:, :3, 3] = np.stack([scale * lon, scale * np.log(np.tan(np.pi / 4 + lat / 2)), up], 1)
    poses[:, :3, :3] = [turn(*r) for r in rows[:, 3:6]]
    # the sensor box and the laser are in different places on the car
    text = dict(line.split(":", 1) for line in Path(calib, "calib_imu_to_velo.txt").read_text().splitlines() if ":" in line)
    to_laser = np.eye(4)
    to_laser[:3, :3] = np.array(text["R"].split(), float).reshape(3, 3)
    to_laser[:3, 3] = np.array(text["T"].split(), float)
    poses = poses @ np.linalg.inv(to_laser)
    return np.linalg.inv(poses[0]) @ poses
