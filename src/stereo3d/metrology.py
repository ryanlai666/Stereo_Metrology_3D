"""Depth metrology from a rectified stereo pair, with uncertainty propagation.

* Depth from disparity:  Z = f B / (d + doffs)
* First-order propagation of disparity noise:  sigma_Z = |dZ/dd| sigma_d = Z^2 sigma_d / (f B)
* Monte Carlo propagation of the calibration covariance (intrinsics of both cameras + relative pose).
"""

from __future__ import annotations

import numpy as np

from .epipolar import triangulate_dlt
from .geometry import pixels_to_normalized, project, rodrigues, rot_to_rvec


def depth_from_disparity(d: np.ndarray, f: float, B: float, doffs: float = 0.0) -> np.ndarray:
    return f * B / (np.asarray(d, dtype=float) + doffs)


def depth_sensitivity(Z: np.ndarray, f: float, B: float) -> np.ndarray:
    """|dZ/dd| = Z^2 / (f B): depth change per pixel of disparity (same unit as Z)."""
    return np.asarray(Z, dtype=float) ** 2 / (f * B)


def robust_std(x: np.ndarray) -> float:
    """1.4826 * MAD: a Gaussian-consistent scale estimate that ignores gross mismatches."""
    x = np.asarray(x, dtype=float)
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def triangulate_normalized(xn1: np.ndarray, xn2: np.ndarray, R: np.ndarray, T: np.ndarray) -> np.ndarray:
    P1 = np.hstack([np.eye(3), np.zeros((3, 1))])
    P2 = np.hstack([R, T.reshape(3, 1)])
    return triangulate_dlt(P1, P2, xn1, xn2)


def mc_calibration_depth(
    K1: np.ndarray, d1: np.ndarray, cov1: np.ndarray,
    K2: np.ndarray, d2: np.ndarray, cov2: np.ndarray,
    R: np.ndarray, T: np.ndarray, cov_RT: np.ndarray,
    X: np.ndarray, n_samples: int = 2000, rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Depths of points X (N, 3, camera-1 frame) re-triangulated with calibrations drawn from their covariances.

    The image measurements are the exact projections under the nominal calibration, so the spread of the
    returned depths (n_samples, N) is the calibration-induced depth uncertainty alone.
    cov1/cov2: 8x8 covariance of (fx, fy, cx, cy, k1, k2, p1, p2); cov_RT: 6x6 of (rvec, T).
    """
    rng = np.random.default_rng(0) if rng is None else rng
    u1 = project(K1, np.eye(3), np.zeros(3), X, d1)
    u2 = project(K2, R, T, X, d2)
    m1 = np.array([K1[0, 0], K1[1, 1], K1[0, 2], K1[1, 2], *d1[:4]])
    m2 = np.array([K2[0, 0], K2[1, 1], K2[0, 2], K2[1, 2], *d2[:4]])
    mRT = np.concatenate([rot_to_rvec(R), T])
    s1 = rng.multivariate_normal(m1, cov1, size=n_samples)
    s2 = rng.multivariate_normal(m2, cov2, size=n_samples)
    sRT = rng.multivariate_normal(mRT, cov_RT, size=n_samples)
    out = np.empty((n_samples, X.shape[0]))

    def unpack(v):
        K = np.array([[v[0], 0, v[2]], [0, v[1], v[3]], [0, 0, 1.0]])
        return K, np.array([v[4], v[5], v[6], v[7], 0.0])

    for i in range(n_samples):
        Ka, da = unpack(s1[i])
        Kb, db = unpack(s2[i])
        xn1 = pixels_to_normalized(Ka, u1, da)
        xn2 = pixels_to_normalized(Kb, u2, db)
        P = triangulate_normalized(xn1, xn2, rodrigues(sRT[i, :3]), sRT[i, 3:])
        out[i] = P[:, 2]
    return out
