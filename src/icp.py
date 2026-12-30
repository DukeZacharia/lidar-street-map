"""Match two point clouds: how did the car move between them?"""
from functools import cached_property

import numpy as np
from scipy.spatial import cKDTree

from cloud import fast, normals, sort


def small_turn(v):
    """Rotation matrix for a turn around the axis v, by |v| radians."""
    angle = np.linalg.norm(v)
    if angle < 1e-12:
        return np.eye(3)
    x, y, z = v / angle
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def step(p, q, n):
    """One step of ICP: the small move that brings the points p onto the surfaces at q.

    p, q: N x 3, point i of p belongs to point i of q.  n: N x 3, the way the surface at q faces.
    Returns a 4 x 4 matrix.
    """
    A = np.hstack([np.cross(p, n), n])    # what a small turn and a small shift do to each distance
    b = ((q - p) * n).sum(axis=1)         # how far each point is from its surface
    x = np.linalg.lstsq(A, b, rcond=None)[0]    # the turn (3 numbers) and shift (3 numbers) that fit best
    T = np.eye(4)
    T[:3, :3] = small_turn(x[:3])
    T[:3, 3] = x[3:]
    return T


class Target:
    """The cloud we match against. What is known already can be given: the sorted points and the normals."""
    def __init__(self, points, near=None, facing=None, bent=None):
        self.points, self.near = points, near or sort(points)
        if facing is None:
            facing, bent, _ = normals(points, self.near)
        self.normals = facing
        self.flat = bent < 0.02    # corners and bushes have no clear direction

    @cached_property
    def tree(self):
        return cKDTree(self.points)


def match(points, target, guess=np.eye(4), reach=2.0, rounds=40):
    """The 4 x 4 move that puts `points` onto the target. guess: where to start."""
    if fast:
        return fast.match(points, target.near, target.points, target.normals, target.flat, guess, reach, rounds)
    T = guess.copy()
    for _ in range(rounds):
        p = points @ T[:3, :3].T + T[:3, 3]
        far, i = target.tree.query(p, distance_upper_bound=reach)
        ok = np.isfinite(far)
        ok[ok] = target.flat[i[ok]]
        move = step(p[ok], target.points[i[ok]], target.normals[i[ok]])
        T = move @ T
        reach = max(0.5, reach * 0.8)    # start generous, then get strict
        if np.linalg.norm(move - np.eye(4)) < 1e-5:
            break
    return T
