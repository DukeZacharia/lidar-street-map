"""Draw point clouds from above.

python src/show.py SCAN.bin out/picture.png
"""
import sys

import cv2
import numpy as np

from load import read_scan


def from_above(points, middle=(0, 0), metres=100.0, size=1000, low=-2.0, high=4.0):
    """Points from above, ahead is up. Blue is low, red is high."""
    scale = size / metres
    x = (size / 2 - (points[:, 1] - middle[1]) * scale).astype(int)
    y = (size / 2 - (points[:, 0] - middle[0]) * scale).astype(int)
    keep = (x >= 0) & (x < size) & (y >= 0) & (y < size)
    keep[keep] = points[keep, 2] < high + 3
    order = np.argsort(points[keep, 2])    # high points are drawn last, on top
    shade = np.clip((points[keep, 2][order] - low) / (high - low), 0, 1)
    colour = cv2.applyColorMap((shade * 255).astype(np.uint8)[:, None], cv2.COLORMAP_TURBO)[:, 0]
    img = np.zeros((size, size, 3), np.uint8)
    img[y[keep][order], x[keep][order]] = colour
    return img


if __name__ == "__main__":
    img = from_above(read_scan(sys.argv[1]))
    cv2.circle(img, (500, 500), 6, (255, 255, 255), -1)
    cv2.imwrite(sys.argv[2], img)
