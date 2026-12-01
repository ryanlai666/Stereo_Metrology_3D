"""Stereo extrinsic calibration: relative pose (R, T) of camera 2 w.r.t. camera 1 from shared board views.

Intrinsics of both cameras are held fixed (the usual two-stage procedure, equivalent to OpenCV's
CALIB_FIX_INTRINSIC). Unknowns are the relative pose plus one board pose per view in camera 1; residuals are
the reprojection errors in BOTH images, minimised jointly by Levenberg-Marquardt.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..geometry import pixels_to_normalized, project, rodrigues, rot_to_rvec, skew
from ..lm import covariance_from_jacobian, grouped_jacobian, levenberg_marquardt
from .zhang import extrinsics_from_homography, homography_dlt


@dataclass
class StereoResult:
    R: np.ndarray
    T: np.ndarray
    E: np.ndarray
    F: np.ndarray
    rms: float  # per-point RMS over both cameras (OpenCV convention)
    rvec_std: np.ndarray
    T_std: np.ndarray
    cov_RT: np.ndarray  # 6x6 covariance of (rvec, T)
    n_iter: int
    history: list[float]

    @property
    def baseline(self) -> float:
        return float(np.linalg.norm(self.T))


def board_pose(K: np.ndarray, dist: np.ndarray, obj: np.ndarray, uv: np.ndarray):
    """Initial board pose from a homography on undistorted normalized coordinates."""
    xn = pixels_to_normalized(K, uv, dist)
    H = homography_dlt(obj[:, :2], xn)
    return extrinsics_from_homography(np.eye(3), H)


def _mean_rotation(Rs: list[np.ndarray]) -> np.ndarray:
    # chordal L2 mean: project the arithmetic mean onto SO(3)
    from ..geometry import nearest_rotation

    return nearest_rotation(np.mean(Rs, axis=0))


def stereo_calibrate(
    obj_points: list[np.ndarray],
    img1: list[np.ndarray],
    img2: list[np.ndarray],
    K1: np.ndarray,
    d1: np.ndarray,
    K2: np.ndarray,
    d2: np.ndarray,
    max_iter: int = 100,
) -> StereoResult:
    n_views = len(obj_points)
    obj = [np.asarray(o, dtype=float) for o in obj_points]
    if obj[0].shape[1] == 2:
        obj = [np.hstack([o, np.zeros((o.shape[0], 1))]) for o in obj]
    u1 = [np.asarray(u, dtype=float).reshape(-1, 2) for u in img1]
    u2 = [np.asarray(u, dtype=float).reshape(-1, 2) for u in img2]

    poses1 = [board_pose(K1, d1, o, u) for o, u in zip(obj, u1)]
    poses2 = [board_pose(K2, d2, o, u) for o, u in zip(obj, u2)]
    Rrel = [R2 @ R1.T for (R1, _), (R2, _) in zip(poses1, poses2)]
    trel = [t2 - R2 @ R1.T @ t1 for (R1, t1), (R2, t2) in zip(poses1, poses2)]
    R0 = _mean_rotation(Rrel)
    T0 = np.median(np.asarray(trel), axis=0)

    p0 = list(rot_to_rvec(R0)) + list(T0)
    for R, t in poses1:
        p0 += list(rot_to_rvec(R)) + list(t)
    p0 = np.asarray(p0)
    sizes = [o.shape[0] for o in obj]
    offs = np.concatenate([[0], np.cumsum(sizes)])

    def residual(p):
        Rr, Tr = rodrigues(p[:3]), p[3:6]
        out = []
        for v in range(n_views):
            q = p[6 + 6 * v : 12 + 6 * v]
            R1, t1 = rodrigues(q[:3]), q[3:]
            out.append((project(K1, R1, t1, obj[v], d1) - u1[v]).ravel())
            out.append((project(K2, Rr @ R1, Rr @ t1 + Tr, obj[v], d2) - u2[v]).ravel())
        return np.concatenate(out)

    m = 4 * offs[-1]
    view_owner = np.empty(m, dtype=int)
    row = 0
    for v in range(n_views):
        view_owner[row : row + 4 * sizes[v]] = v
        row += 4 * sizes[v]
    groups = [np.array([j]) for j in range(6)]
    owners = [np.zeros(m, dtype=int) for _ in range(6)]
    for k in range(6):
        groups.append(np.array([6 + 6 * v + k for v in range(n_views)]))
        owners.append(view_owner)

    res = levenberg_marquardt(
        residual, p0, jac=lambda p: grouped_jacobian(residual, p, groups, owners), max_iter=max_iter
    )
    R, T = rodrigues(res.x[:3]), res.x[3:6]
    cov = covariance_from_jacobian(res.jac, res.residual)
    E = skew(T) @ R
    F = np.linalg.inv(K2).T @ E @ np.linalg.inv(K1)
    r = res.residual.reshape(-1, 2)
    return StereoResult(
        R=R,
        T=T,
        E=E,
        F=F / F[2, 2],
        rms=float(np.sqrt(np.mean((r**2).sum(axis=1)))),
        rvec_std=np.sqrt(np.diag(cov)[:3]),
        T_std=np.sqrt(np.diag(cov)[3:6]),
        cov_RT=cov[:6, :6],
        n_iter=res.n_iter,
        history=res.history,
    )
