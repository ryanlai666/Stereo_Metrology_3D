"""Projective-geometry building blocks shared by calibration, epipolar geometry and bundle adjustment.

Conventions
-----------
* Points are row-major arrays of shape (N, 2) or (N, 3).
* A camera maps a world point X to x = K [R | t] X, i.e. X_cam = R X + t.
* Lens distortion follows the Brown-Conrady model used by OpenCV: dist = (k1, k2, p1, p2[, k3]).
"""

from __future__ import annotations

import numpy as np


def to_h(x: np.ndarray) -> np.ndarray:
    """Append a homogeneous coordinate of 1."""
    x = np.asarray(x, dtype=float)
    return np.hstack([x, np.ones((x.shape[0], 1))])


def from_h(x: np.ndarray) -> np.ndarray:
    """Divide by the last coordinate."""
    x = np.asarray(x, dtype=float)
    return x[:, :-1] / x[:, -1:]


def hartley_normalize(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Similarity transform T so that T*pts has zero mean and mean distance sqrt(dim) from the origin.

    Hartley, "In defense of the eight-point algorithm", PAMI 1997.
    Returns (normalized points (N, d), T (d+1, d+1)).
    """
    pts = np.asarray(pts, dtype=float)
    d = pts.shape[1]
    mean = pts.mean(axis=0)
    dist = np.linalg.norm(pts - mean, axis=1).mean()
    s = np.sqrt(d) / max(dist, 1e-12)
    T = np.eye(d + 1)
    T[:d, :d] *= s
    T[:d, d] = -s * mean
    return (pts - mean) * s, T


def skew(v: np.ndarray) -> np.ndarray:
    """Cross-product matrix [v]_x so that [v]_x @ w == np.cross(v, w)."""
    x, y, z = np.asarray(v, dtype=float).ravel()
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def rodrigues(rvec: np.ndarray) -> np.ndarray:
    """Axis-angle vector -> rotation matrix (exponential map on SO(3))."""
    r = np.asarray(rvec, dtype=float).ravel()
    theta = np.linalg.norm(r)
    if theta < 1e-12:
        return np.eye(3) + skew(r)
    k = r / theta
    K = skew(k)
    return np.eye(3) + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)


def rot_to_rvec(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> axis-angle vector (logarithm map), stable near 0 and pi."""
    R = np.asarray(R, dtype=float)
    cos_t = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    theta = np.arccos(cos_t)
    if theta < 1e-8:
        return np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2.0
    if np.pi - theta < 1e-5:
        # axis from the dominant column of (R + I) / 2 = k k^T
        M = (R + np.eye(3)) / 2.0
        i = int(np.argmax(np.diag(M)))
        k = M[:, i] / np.sqrt(M[i, i])
        return k * theta
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return w * theta / (2.0 * np.sin(theta))


def nearest_rotation(M: np.ndarray) -> np.ndarray:
    """Closest rotation matrix in Frobenius norm (polar decomposition via SVD)."""
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return R


def distort_normalized(xn: np.ndarray, dist: np.ndarray | None) -> np.ndarray:
    """Apply Brown-Conrady distortion to normalized image coordinates (N, 2)."""
    if dist is None or not np.any(dist):
        return xn
    d = np.zeros(5)
    d[: len(dist)] = dist
    k1, k2, p1, p2, k3 = d
    x, y = xn[:, 0], xn[:, 1]
    r2 = x * x + y * y
    radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
    xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
    return np.stack([xd, yd], axis=1)


def undistort_normalized(xd: np.ndarray, dist: np.ndarray | None, iters: int = 20) -> np.ndarray:
    """Invert the distortion model by fixed-point iteration (same scheme as OpenCV)."""
    if dist is None or not np.any(dist):
        return xd
    d = np.zeros(5)
    d[: len(dist)] = dist
    k1, k2, p1, p2, k3 = d
    x = xd.copy()
    for _ in range(iters):
        xx, yy = x[:, 0], x[:, 1]
        r2 = xx * xx + yy * yy
        radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
        dx = 2.0 * p1 * xx * yy + p2 * (r2 + 2.0 * xx * xx)
        dy = p1 * (r2 + 2.0 * yy * yy) + 2.0 * p2 * xx * yy
        x = np.stack([(xd[:, 0] - dx) / radial, (xd[:, 1] - dy) / radial], axis=1)
    return x


def project(
    K: np.ndarray, R: np.ndarray, t: np.ndarray, X: np.ndarray, dist: np.ndarray | None = None
) -> np.ndarray:
    """Project world points X (N, 3) to pixels (N, 2)."""
    Xc = X @ R.T + np.asarray(t, dtype=float).ravel()
    xn = Xc[:, :2] / Xc[:, 2:3]
    xd = distort_normalized(xn, dist)
    return xd @ K[:2, :2].T + K[:2, 2]


def pixels_to_normalized(K: np.ndarray, uv: np.ndarray, dist: np.ndarray | None = None) -> np.ndarray:
    """Pixels -> undistorted normalized coordinates."""
    xd = from_h(to_h(uv) @ np.linalg.inv(K).T)
    return undistort_normalized(xd, dist)


def look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray | None = None):
    """World->camera (R, t) for a camera at `eye` looking at `target` (y axis points down in image).

    `up` defaults to (0, -1, 0).
    """
    up = np.array([0.0, -1.0, 0.0]) if up is None else np.asarray(up, dtype=float)
    eye = np.asarray(eye, dtype=float)
    z = np.asarray(target, dtype=float) - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)  # camera y points opposite to `up`, so x = y_cam x z = z x up
    if np.linalg.norm(x) < 1e-9:
        x = np.cross(z, np.array([0.0, 0.0, 1.0]))
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    t = -R @ eye
    return R, t
