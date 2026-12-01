"""Synthetic calibration data with exact ground truth: a planar board seen by a known camera."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..geometry import look_at, project


def board_points(cols: int = 9, rows: int = 6, square: float = 25.0) -> np.ndarray:
    """Inner-corner grid on the Z = 0 plane, (rows*cols, 3), in the unit of `square` (e.g. mm)."""
    xs, ys = np.meshgrid(np.arange(cols), np.arange(rows))
    return np.stack([xs.ravel() * square, ys.ravel() * square, np.zeros(xs.size)], axis=1)


@dataclass
class SyntheticCamera:
    K: np.ndarray
    dist: np.ndarray
    width: int
    height: int


def default_camera() -> SyntheticCamera:
    K = np.array([[1200.0, 0.0, 652.0], [0.0, 1195.0, 478.0], [0.0, 0.0, 1.0]])
    dist = np.array([-0.21, 0.09, 0.0008, -0.0005, 0.0])
    return SyntheticCamera(K=K, dist=dist, width=1280, height=960)


def random_views(
    cam: SyntheticCamera,
    obj: np.ndarray,
    n_views: int,
    noise_px: float,
    rng: np.random.Generator,
    max_tilt_deg: float = 40.0,
    distance: tuple[float, float] = (350.0, 650.0),
) -> tuple[list[np.ndarray], list[np.ndarray], list[tuple[np.ndarray, np.ndarray]]]:
    """Random board poses that keep every corner inside the image. Returns obj, img, poses."""
    center = obj.mean(axis=0)
    objs, imgs, poses = [], [], []
    tries = 0
    while len(imgs) < n_views:
        tries += 1
        if tries > 10000:
            raise RuntimeError("could not place the board inside the image")
        tilt = np.deg2rad(rng.uniform(5.0, max_tilt_deg))
        azim = rng.uniform(0, 2 * np.pi)
        dist = rng.uniform(*distance)
        eye = center + dist * np.array(
            [np.sin(tilt) * np.cos(azim), np.sin(tilt) * np.sin(azim), -np.cos(tilt)]
        )
        target = center + rng.normal(0, 20.0, size=3) * np.array([1, 1, 0])
        R, t = look_at(eye, target, up=np.array([0.0, -1.0, 0.0]))
        # random in-plane roll
        roll = rng.uniform(-np.pi / 6, np.pi / 6)
        c, s = np.cos(roll), np.sin(roll)
        Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        R, t = Rz @ R, Rz @ t
        uv = project(cam.K, R, t, obj, cam.dist)
        margin = 10
        if (uv[:, 0].min() < margin or uv[:, 1].min() < margin or uv[:, 0].max() > cam.width - margin
                or uv[:, 1].max() > cam.height - margin):
            continue
        objs.append(obj.copy())
        imgs.append(uv + rng.normal(0.0, noise_px, size=uv.shape))
        poses.append((R, t))
    return objs, imgs, poses
