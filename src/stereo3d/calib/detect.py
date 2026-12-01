"""Chessboard corner detection (OpenCV detector + sub-pixel refinement).

Detection is not the subject of this project, so the standard OpenCV detector is used; everything after
the corner list (homographies, intrinsics, distortion, poses, stereo extrinsics) is implemented here.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .synthetic import board_points


def find_corners(gray: np.ndarray, pattern: tuple[int, int]) -> np.ndarray | None:
    """Return (N, 2) sub-pixel corners in row-major board order, or None."""
    ok, corners = cv2.findChessboardCorners(
        gray, pattern, flags=cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    )
    if not ok:
        return None
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-4)
    corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), crit)
    return corners.reshape(-1, 2).astype(float)


def detect_folder(
    paths: list[Path], pattern: tuple[int, int], square: float = 1.0
) -> tuple[list[np.ndarray], list[np.ndarray], list[Path], tuple[int, int]]:
    """Detect corners in every image; returns obj points, img points, used paths, image size (w, h)."""
    obj = board_points(pattern[0], pattern[1], square)
    objs, imgs, used = [], [], []
    size = None
    for p in paths:
        gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        size = (gray.shape[1], gray.shape[0])
        c = find_corners(gray, pattern)
        if c is None:
            continue
        objs.append(obj.copy())
        imgs.append(c)
        used.append(p)
    if size is None:
        raise FileNotFoundError("no readable images")
    return objs, imgs, used, size
