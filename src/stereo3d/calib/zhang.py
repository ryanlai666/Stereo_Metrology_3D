"""Planar camera calibration (Zhang, "A flexible new technique for camera calibration", PAMI 2000).

Pipeline
--------
1. One homography per view by the normalized DLT, refined on geometric (pixel) error.
2. Closed-form intrinsics from the image of the absolute conic B = K^-T K^-1 (zero-skew constraint).
3. Closed-form extrinsics per view.
4. Linear least-squares initial guess for the radial distortion (k1, k2).
5. Joint Levenberg-Marquardt refinement of intrinsics, Brown-Conrady distortion and all poses,
   followed by a Gauss-Newton covariance estimate of every parameter.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..geometry import from_h, hartley_normalize, nearest_rotation, project, rodrigues, rot_to_rvec, to_h
from ..lm import covariance_from_jacobian, grouped_jacobian, levenberg_marquardt

# --------------------------------------------------------------------------------------------------
# homographies
# --------------------------------------------------------------------------------------------------


def homography_dlt(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Normalized DLT for H with dst ~ H src. src, dst: (N, 2), N >= 4."""
    src = np.asarray(src, dtype=float)
    dst = np.asarray(dst, dtype=float)
    s_n, Ts = hartley_normalize(src)
    d_n, Td = hartley_normalize(dst)
    n = src.shape[0]
    A = np.zeros((2 * n, 9))
    X, Y = s_n[:, 0], s_n[:, 1]
    u, v = d_n[:, 0], d_n[:, 1]
    A[0::2, 0:3] = np.stack([-X, -Y, -np.ones(n)], axis=1)
    A[0::2, 6:9] = np.stack([u * X, u * Y, u], axis=1)
    A[1::2, 3:6] = np.stack([-X, -Y, -np.ones(n)], axis=1)
    A[1::2, 6:9] = np.stack([v * X, v * Y, v], axis=1)
    _, _, Vt = np.linalg.svd(A)
    Hn = Vt[-1].reshape(3, 3)
    H = np.linalg.inv(Td) @ Hn @ Ts
    return H / H[2, 2]


def apply_homography(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return from_h(to_h(pts) @ H.T)


def refine_homography(H: np.ndarray, src: np.ndarray, dst: np.ndarray, iters: int = 20) -> np.ndarray:
    """Minimise the transfer error sum ||dst - H(src)||^2 over the 8 free entries of H."""
    h0 = (H / H[2, 2]).ravel()[:8]

    def res(h):
        Hh = np.append(h, 1.0).reshape(3, 3)
        return (apply_homography(Hh, src) - dst).ravel()

    out = levenberg_marquardt(res, h0, max_iter=iters)
    return np.append(out.x, 1.0).reshape(3, 3)


# --------------------------------------------------------------------------------------------------
# closed-form initialisation
# --------------------------------------------------------------------------------------------------


def _v(H: np.ndarray, i: int, j: int) -> np.ndarray:
    h = H.T  # rows of h are the columns of H
    return np.array(
        [
            h[i, 0] * h[j, 0],
            h[i, 0] * h[j, 1] + h[i, 1] * h[j, 0],
            h[i, 1] * h[j, 1],
            h[i, 2] * h[j, 0] + h[i, 0] * h[j, 2],
            h[i, 2] * h[j, 1] + h[i, 1] * h[j, 2],
            h[i, 2] * h[j, 2],
        ]
    )


def intrinsics_from_homographies(Hs: list[np.ndarray], zero_skew: bool = True) -> np.ndarray:
    """Closed-form K from >= 2 (zero skew) or >= 3 homographies. Zhang 2000, Sec. 3.1 / Appendix B."""
    rows = []
    for H in Hs:
        rows.append(_v(H, 0, 1))
        rows.append(_v(H, 0, 0) - _v(H, 1, 1))
    if zero_skew:
        rows.append(np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0]) * 1e3)  # B12 = 0, weighted as a hard-ish constraint
    V = np.asarray(rows)
    # scale columns for conditioning, then undo
    scale = np.linalg.norm(V, axis=0)
    scale[scale == 0] = 1.0
    _, _, Vt = np.linalg.svd(V / scale)
    b = Vt[-1] / scale
    if b[0] < 0:
        b = -b
    B11, B12, B22, B13, B23, B33 = b
    v0 = (B12 * B13 - B11 * B23) / (B11 * B22 - B12**2)
    lam = B33 - (B13**2 + v0 * (B12 * B13 - B11 * B23)) / B11
    alpha = np.sqrt(lam / B11)
    beta = np.sqrt(lam * B11 / (B11 * B22 - B12**2))
    gamma = -B12 * alpha**2 * beta / lam
    u0 = gamma * v0 / beta - B13 * alpha**2 / lam
    return np.array([[alpha, gamma, u0], [0.0, beta, v0], [0.0, 0.0, 1.0]])


def extrinsics_from_homography(K: np.ndarray, H: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """R, t of the board (Z = 0 plane) in the camera frame. Zhang 2000, Sec. 3.1."""
    Kinv = np.linalg.inv(K)
    h1, h2, h3 = H[:, 0], H[:, 1], H[:, 2]
    lam = 1.0 / np.linalg.norm(Kinv @ h1)
    t = lam * Kinv @ h3
    if t[2] < 0:  # board must be in front of the camera
        lam = -lam
        t = -t
    r1 = lam * Kinv @ h1
    r2 = lam * Kinv @ h2
    R = nearest_rotation(np.stack([r1, r2, np.cross(r1, r2)], axis=1))
    return R, t


def radial_distortion_linear(
    K: np.ndarray, Rs: list, ts: list, obj: list[np.ndarray], img: list[np.ndarray]
) -> np.ndarray:
    """Linear LS estimate of (k1, k2) from ideal vs observed pixels. Zhang 2000, Sec. 3.3."""
    D, d = [], []
    u0, v0 = K[0, 2], K[1, 2]
    for R, t, X, uv in zip(Rs, ts, obj, img):
        Xc = X @ R.T + t
        xn = Xc[:, :2] / Xc[:, 2:3]
        r2 = (xn**2).sum(axis=1)
        ideal = xn @ K[:2, :2].T + K[:2, 2]
        du = ideal[:, 0] - u0
        dv = ideal[:, 1] - v0
        D.append(np.stack([du * r2, du * r2**2], axis=1))
        D.append(np.stack([dv * r2, dv * r2**2], axis=1))
        d.append(uv[:, 0] - ideal[:, 0])
        d.append(uv[:, 1] - ideal[:, 1])
    k, *_ = np.linalg.lstsq(np.vstack(D), np.concatenate(d), rcond=None)
    return k


# --------------------------------------------------------------------------------------------------
# full calibration
# --------------------------------------------------------------------------------------------------

INTRINSIC_NAMES = ["fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2", "k3"]


@dataclass
class CalibrationResult:
    K: np.ndarray
    dist: np.ndarray  # (k1, k2, p1, p2, k3)
    rvecs: list[np.ndarray]
    tvecs: list[np.ndarray]
    rms: float  # RMS reprojection error in pixels, sqrt(mean ||e||^2) per point (OpenCV convention)
    per_view_rms: np.ndarray
    intrinsic_std: np.ndarray  # 1-sigma of (fx, fy, cx, cy, k1, k2, p1, p2, k3) (k3 = 0 if fixed)
    cov: np.ndarray  # full parameter covariance
    n_iter: int
    history: list[float]
    K_init: np.ndarray

    def summary(self) -> dict:
        out = {"rms_px": self.rms}
        vals = [self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2], *self.dist]
        for name, v, s in zip(INTRINSIC_NAMES, vals, self.intrinsic_std):
            out[name] = float(v)
            out[name + "_std"] = float(s)
        return out


def _unpack(p: np.ndarray, n_views: int, fix_k3: bool):
    fx, fy, cx, cy = p[:4]
    nd = 4 if fix_k3 else 5
    dist = np.zeros(5)
    dist[:nd] = p[4 : 4 + nd]
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
    poses = p[4 + nd :].reshape(n_views, 6)
    return K, dist, poses


def calibrate_camera(
    obj_points: list[np.ndarray],
    img_points: list[np.ndarray],
    fix_k3: bool = True,
    max_iter: int = 100,
) -> CalibrationResult:
    """Calibrate one camera from >= 3 views of a planar target (object points with Z = 0)."""
    n_views = len(obj_points)
    obj2 = [np.asarray(o, dtype=float)[:, :2] for o in obj_points]
    img = [np.asarray(i, dtype=float).reshape(-1, 2) for i in img_points]

    Hs = [refine_homography(homography_dlt(o, i), o, i) for o, i in zip(obj2, img)]
    K0 = intrinsics_from_homographies(Hs)
    K0[0, 1] = 0.0  # zero-skew model
    Rs, ts = zip(*[extrinsics_from_homography(K0, H) for H in Hs])
    obj3 = [np.hstack([o, np.zeros((o.shape[0], 1))]) for o in obj2]
    k12 = radial_distortion_linear(K0, list(Rs), list(ts), obj3, img)

    nd = 4 if fix_k3 else 5
    p0 = [K0[0, 0], K0[1, 1], K0[0, 2], K0[1, 2], k12[0], k12[1], 0.0, 0.0] + ([] if fix_k3 else [0.0])
    for R, t in zip(Rs, ts):
        p0 += list(rot_to_rvec(R)) + list(t)
    p0 = np.asarray(p0)
    sizes = [o.shape[0] for o in obj3]
    offsets = np.concatenate([[0], np.cumsum(sizes)])

    def residual(p):
        K, dist, poses = _unpack(p, n_views, fix_k3)
        out = []
        for v in range(n_views):
            R = rodrigues(poses[v, :3])
            out.append((project(K, R, poses[v, 3:], obj3[v], dist) - img[v]).ravel())
        return np.concatenate(out)

    # Jacobian: intrinsics one at a time, then the 6 pose parameters of ALL views together
    # (each view's pose only touches that view's residual rows -> 6 evaluations instead of 6*n_views).
    m = 2 * offsets[-1]
    n_intr = 4 + nd
    groups, owners = [], []
    for j in range(n_intr):
        groups.append(np.array([j]))
        owners.append(np.zeros(m, dtype=int))
    for k in range(6):
        idx = np.array([n_intr + 6 * v + k for v in range(n_views)])
        owner = np.empty(m, dtype=int)
        for v in range(n_views):
            owner[2 * offsets[v] : 2 * offsets[v + 1]] = v
        groups.append(idx)
        owners.append(owner)

    def jac(p):
        return grouped_jacobian(residual, p, groups, owners)

    res = levenberg_marquardt(residual, p0, jac=jac, max_iter=max_iter)
    K, dist, poses = _unpack(res.x, n_views, fix_k3)
    r = res.residual.reshape(-1, 2)
    per_view = np.array(
        [np.sqrt(np.mean((r[offsets[v] : offsets[v + 1]] ** 2).sum(axis=1))) for v in range(n_views)]
    )
    cov = covariance_from_jacobian(res.jac, res.residual)
    std = np.zeros(9)
    std[:n_intr] = np.sqrt(np.clip(np.diag(cov)[:n_intr], 0, None))
    return CalibrationResult(
        K=K,
        dist=dist,
        rvecs=[poses[v, :3].copy() for v in range(n_views)],
        tvecs=[poses[v, 3:].copy() for v in range(n_views)],
        rms=float(np.sqrt(np.mean((r**2).sum(axis=1)))),
        per_view_rms=per_view,
        intrinsic_std=std,
        cov=cov,
        n_iter=res.n_iter,
        history=res.history,
        K_init=K0,
    )
