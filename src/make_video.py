"""Film the street growing scan by scan.

python src/make_video.py DRIVE CALIB PATH.txt out/video.mp4      PATH.txt comes from odometry.py
"""
import subprocess
import sys

import cv2
import numpy as np

from cloud import thin, unbend
from load import read_scan, scans, true_path
from odometry import clean, put

W, H, SIDE = 1280, 720, 400    # the picture, and the small one from above
CUBE = 0.12                    # metres, one point per cube
VIEW = 90.0                    # metres we can see
BACK, UP, DOWN = 14.0, 9.0, np.radians(22)    # the camera flies behind the car and looks down
LOW, HIGH = -2.0, 5.0          # metres from the laser, for the colours


def colours(height):
    shade = np.clip((height - LOW) / (HIGH - LOW), 0, 1) * 235 + 20
    return cv2.applyColorMap(shade.astype(np.uint8)[:, None], cv2.COLORMAP_TURBO)[:, 0]


def paint(img, x, y, far, colour, big=0):
    """Draw points, near ones on top. big: near points this close get 2 x 2 pixels."""
    order = np.argsort(-far)
    x, y, far, colour = x[order].astype(int), y[order].astype(int), far[order], colour[order]
    h, w = img.shape[:2]
    for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)) if big else ((0, 0),):
        ok = (x + dx >= 0) & (x + dx < w) & (y + dy >= 0) & (y + dy < h) & ((far < big) | (dx + dy == 0))
        img[y[ok] + dy, x[ok] + dx] = colour[ok]


def behind(points, colour, place, heading):
    """The view of a camera that flies behind the car."""
    c, s = np.cos(heading), np.sin(heading)
    d = points - place
    ahead, left, up = d[:, 0] * c + d[:, 1] * s + BACK, d[:, 1] * c - d[:, 0] * s, d[:, 2] - UP
    depth = ahead * np.cos(DOWN) - up * np.sin(DOWN)
    high = ahead * np.sin(DOWN) + up * np.cos(DOWN)
    ok = depth > 2
    f = W * 0.62
    img = np.full((H, W, 3), 12, np.uint8)
    fade = np.clip(1.25 - depth[ok] / VIEW, 0.25, 1)[:, None]
    paint(img, W / 2 - f * left[ok] / depth[ok], H / 2 - f * high[ok] / depth[ok], depth[ok], (colour[ok] * fade).astype(np.uint8), big=30)
    return img


def text(img, words, x, y, colour=(235, 235, 235), size=0.55):
    (w, h), _ = cv2.getTextSize(words, cv2.FONT_HERSHEY_SIMPLEX, size, 1)
    img[max(0, y - h - 7):y + 8, max(0, x - 7):x + w + 7] //= 5    # a dark strip, so it can be read on top of points
    cv2.putText(img, words, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, colour, 1, cv2.LINE_AA)


if __name__ == "__main__":
    drive, calib, path, out = sys.argv[1:]
    files, true = scans(drive), true_path(drive, calib)
    poses = np.tile(np.eye(4), (len(files), 1, 1))
    poses[:, :3] = np.loadtxt(path).reshape(-1, 3, 4)
    both = np.concatenate([poses[:, :2, 3], true[:, :2, 3]])
    middle, scale = (both.max(0) + both.min(0)) / 2, SIDE / (np.ptp(both, axis=0).max() + 90)
    top = np.zeros((SIDE, SIDE, 3), np.uint8)
    # OpenCV draws in this order: x to the right is minus y of the street
    dots = lambda p: np.stack([SIDE / 2 - (p[:, 1] - middle[1]) * scale, SIDE / 2 - (p[:, 0] - middle[0]) * scale], 1)

    film = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", "25", "-i", "-",
                             "-c:v", "libx264", "-crf", "31", "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    points, tint, metres = np.empty((0, 3)), np.empty((0, 3), np.uint8), 0.0
    heading = 0.0
    for i, f in enumerate(files):
        move = np.linalg.inv(poses[i - 1]) @ poses[i] if i and int(f.stem) - int(files[i - 1].stem) == 1 else np.eye(4)
        scan = thin(unbend(clean(read_scan(f)), move), CUBE)
        new, T = put(poses[i], scan), poses[i]
        metres += np.linalg.norm(T[:3, 3] - poses[max(0, i - 1)][:3, 3])
        points, tint = np.concatenate([points, new]), np.concatenate([tint, colours(scan[:, 2])])
        _, first = np.unique(np.floor(points / CUBE).astype(np.int64), axis=0, return_index=True)
        near = first[np.linalg.norm(points[first, :2] - T[:2, 3], axis=1) < VIEW]    # what is behind us is only kept in the small picture
        points, tint = points[near], tint[near]

        now = np.arctan2(T[1, 0], T[0, 0])
        heading += 0.15 * np.arctan2(np.sin(now - heading), np.cos(now - heading))    # turn the camera gently
        img = behind(points, tint, T[:3, 3], heading)
        xy = dots(new)
        paint(top, xy[:, 0], xy[:, 1], -scan[:, 2], colours(scan[:, 2]))
        small = top.copy()
        for line, colour in ((true, (255, 255, 255)), (poses, (80, 80, 255))):
            cv2.polylines(small, [(dots(line[:i + 1, :2, 3]) * 16).astype(np.int32)], False, colour, 2, cv2.LINE_AA, 4)
        img[-SIDE - 12:-12, -SIDE - 12:-12] = small
        cv2.rectangle(img, (W - SIDE - 13, H - SIDE - 13), (W - 12, H - 12), (90, 90, 90), 1)
        text(img, "from above   red: laser only   white: GPS", W - SIDE - 2, H - SIDE + 6, size=0.45)
        text(img, f"{metres:4.0f} m   scan {i + 1} of {len(files)}", 20, 34, size=0.7)
        text(img, "Data: KITTI Vision Benchmark Suite, CC BY-NC-SA 3.0", 20, H - 18, (215, 215, 215), 0.5)
        film.stdin.write(img.tobytes())
        if i in (150, 330):
            cv2.imwrite(out.replace(".mp4", f"_{i}.png"), img)
    film.stdin.close()
    film.wait()
