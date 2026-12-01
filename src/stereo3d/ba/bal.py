"""Sparse bundle adjustment on "Bundle Adjustment in the Large" (BAL) problems.

Agarwal, Snavely, Seitz & Szeliski, "Bundle Adjustment in the Large", ECCV 2010.
https://grail.cs.washington.edu/projects/bal/

Camera model (BAL): X_c = R(w) X + t,  p = -X_c[:2] / X_c[2],  u = f * (1 + k1 |p|^2 + k2 |p|^4) * p.
Each camera has 9 parameters (w, t, f, k1, k2); each point 3.

Solver: Levenberg-Marquardt on the normal equations with the Schur complement on the point blocks
(Triggs et al., "Bundle adjustment - a modern synthesis", 1999; Lourakis & Argyros, SBA, 2009):

    [U  W ] [dc]   [ec]          S dc = ec - W V^-1 ep,   S = U - W V^-1 W^T   (9 n_c x 9 n_c, dense)
    [W' V ] [dp] = [ep]   --->   dp  = V^-1 (ep - W^T dc)

V is block diagonal (3x3 per point), so V^-1 is cheap; S is solved by Cholesky. Rotations are updated on the
manifold, R <- exp([dw]_x) R, with analytic Jacobians for every block.
"""

from __future__ import annotations

import bz2
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve

from ..geometry import rodrigues, rot_to_rvec


@dataclass
class BALProblem:
    cameras: np.ndarray  # (n_c, 9)
    points: np.ndarray  # (n_p, 3)
    cam_idx: np.ndarray  # (m,)
    pt_idx: np.ndarray  # (m,)
    obs: np.ndarray  # (m, 2)
    name: str = ""

    @property
    def n_cameras(self) -> int:
        return self.cameras.shape[0]

    @property
    def n_points(self) -> int:
        return self.points.shape[0]

    @property
    def n_obs(self) -> int:
        return self.obs.shape[0]


def load_bal(path: str | Path) -> BALProblem:
    path = Path(path)
    opener = bz2.open if path.suffix == ".bz2" else open
    with opener(path, "rt") as f:
        n_c, n_p, m = map(int, f.readline().split())
        obs_block = np.loadtxt(f, max_rows=m)
        params = np.loadtxt(f, max_rows=9 * n_c + 3 * n_p).ravel()
    return BALProblem(
        cameras=params[: 9 * n_c].reshape(n_c, 9).copy(),
        points=params[9 * n_c :].reshape(n_p, 3).copy(),
        cam_idx=obs_block[:, 0].astype(np.int64),
        pt_idx=obs_block[:, 1].astype(np.int64),
        obs=obs_block[:, 2:4].copy(),
        name=path.name.split(".")[0],
    )


def rotate(rvecs: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Rodrigues rotation of many points, each by its own axis-angle vector (vectorised)."""
    theta = np.linalg.norm(rvecs, axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        k = np.where(theta > 1e-12, rvecs / theta, 0.0)
    cos, sin = np.cos(theta), np.sin(theta)
    dot = np.sum(k * X, axis=1, keepdims=True)
    return cos * X + sin * np.cross(k, X) + dot * (1 - cos) * k


def project(cameras: np.ndarray, points: np.ndarray, cam_idx: np.ndarray, pt_idx: np.ndarray) -> np.ndarray:
    c = cameras[cam_idx]
    Xc = rotate(c[:, :3], points[pt_idx]) + c[:, 3:6]
    p = -Xc[:, :2] / Xc[:, 2:3]
    n = np.sum(p * p, axis=1, keepdims=True)
    r = 1.0 + c[:, 7:8] * n + c[:, 8:9] * n * n
    return c[:, 6:7] * r * p


def residuals(prob: BALProblem, cameras: np.ndarray, points: np.ndarray) -> np.ndarray:
    return (project(cameras, points, prob.cam_idx, prob.pt_idx) - prob.obs).ravel()


def jacobian_blocks(cameras, points, cam_idx, pt_idx):
    """Analytic per-observation blocks Jc (m, 2, 9) and Jp (m, 2, 3).

    The first 3 camera columns are derivatives w.r.t. a LEFT rotation increment dw (R <- exp(dw) R),
    not w.r.t. the axis-angle parameters themselves.
    """
    c = cameras[cam_idx]
    RX = rotate(c[:, :3], points[pt_idx])
    Xc = RX + c[:, 3:6]
    x, y, z = Xc[:, 0], Xc[:, 1], Xc[:, 2]
    p = -Xc[:, :2] / z[:, None]
    n = np.sum(p * p, axis=1)
    f, k1, k2 = c[:, 6], c[:, 7], c[:, 8]
    r = 1.0 + k1 * n + k2 * n * n
    m = len(x)
    # dp/dXc (2x3)
    dp_dX = np.zeros((m, 2, 3))
    dp_dX[:, 0, 0] = -1.0 / z
    dp_dX[:, 0, 2] = x / z**2
    dp_dX[:, 1, 1] = -1.0 / z
    dp_dX[:, 1, 2] = y / z**2
    # du/dp = f (r I + 2 (k1 + 2 k2 n) p p^T)
    a = 2.0 * (k1 + 2.0 * k2 * n)
    du_dp = (f * r)[:, None, None] * np.eye(2)[None] + (f * a)[:, None, None] * np.einsum("mi,mj->mij", p, p)
    du_dX = du_dp @ dp_dX  # (m, 2, 3)
    Jc = np.zeros((m, 2, 9))
    # dXc/d(dw) = -[R X]_x
    skewRX = np.zeros((m, 3, 3))
    skewRX[:, 0, 1], skewRX[:, 0, 2] = -RX[:, 2], RX[:, 1]
    skewRX[:, 1, 0], skewRX[:, 1, 2] = RX[:, 2], -RX[:, 0]
    skewRX[:, 2, 0], skewRX[:, 2, 1] = -RX[:, 1], RX[:, 0]
    Jc[:, :, 0:3] = -du_dX @ skewRX
    Jc[:, :, 3:6] = du_dX
    Jc[:, :, 6] = r[:, None] * p
    Jc[:, :, 7] = (f * n)[:, None] * p
    Jc[:, :, 8] = (f * n * n)[:, None] * p
    Rm = np.stack([rodrigues(w) for w in cameras[:, :3]])[cam_idx]
    Jp = du_dX @ Rm
    return Jc, Jp


def apply_update(cameras: np.ndarray, points: np.ndarray, dc: np.ndarray, dp: np.ndarray):
    newc = cameras.copy()
    dc = dc.reshape(-1, 9)
    for i in range(cameras.shape[0]):
        newc[i, :3] = rot_to_rvec(rodrigues(dc[i, :3]) @ rodrigues(cameras[i, :3]))
    newc[:, 3:] += dc[:, 3:]
    return newc, points + dp.reshape(-1, 3)


@dataclass
class BAResult:
    cameras: np.ndarray
    points: np.ndarray
    cost_history: list[float] = field(default_factory=list)  # 0.5*||r||^2 after each accepted step
    time_history: list[float] = field(default_factory=list)
    n_iter: int = 0
    n_rejected: int = 0
    wall_time: float = 0.0

    def rms(self, prob: BALProblem) -> float:
        r = residuals(prob, self.cameras, self.points).reshape(-1, 2)
        return float(np.sqrt(np.mean(np.sum(r * r, axis=1))))


def _block_sparse(blocks: np.ndarray, rows: np.ndarray, cols: np.ndarray, shape) -> sparse.csr_matrix:
    """Sparse matrix from dense blocks (m, br, bc) placed at block coordinates (rows[m], cols[m])."""
    m, br, bc = blocks.shape
    r = (rows[:, None, None] * br + np.arange(br)[None, :, None]).repeat(bc, axis=2)
    c = (cols[:, None, None] * bc + np.arange(bc)[None, None, :]).repeat(br, axis=1)
    return sparse.csr_matrix((blocks.ravel(), (r.ravel(), c.ravel())), shape=shape)


def bundle_adjust(prob: BALProblem, max_iter: int = 100, ftol: float = 1e-6, lam0: float = 1e-4,
                  verbose: bool = False) -> BAResult:
    t_start = time.perf_counter()
    n_c, n_p = prob.n_cameras, prob.n_points
    ci, pi = prob.cam_idx, prob.pt_idx
    cams, pts = prob.cameras.copy(), prob.points.copy()
    r = residuals(prob, cams, pts)
    cost = 0.5 * float(r @ r)
    res = BAResult(cams, pts, [cost], [0.0])
    lam = lam0
    eye9, eye3 = np.eye(9)[None], np.eye(3)[None]
    pidx = np.arange(n_p)
    nu = 2.0
    for it in range(1, max_iter + 1):
        Jc, Jp = jacobian_blocks(cams, pts, ci, pi)
        rr = r.reshape(-1, 2)
        U = np.zeros((n_c, 9, 9))
        np.add.at(U, ci, np.einsum("mki,mkj->mij", Jc, Jc))
        V = np.zeros((n_p, 3, 3))
        np.add.at(V, pi, np.einsum("mki,mkj->mij", Jp, Jp))
        Wb = np.einsum("mki,mkj->mij", Jc, Jp)  # (m, 9, 3) blocks of W
        W = _block_sparse(Wb, ci, pi, (9 * n_c, 3 * n_p))
        ec = np.zeros((n_c, 9))
        np.add.at(ec, ci, -np.einsum("mki,mk->mi", Jc, rr))
        ep = np.zeros((n_p, 3))
        np.add.at(ep, pi, -np.einsum("mki,mk->mi", Jp, rr))
        accepted = False
        while not accepted:
            Ud = U + lam * U * eye9  # Marquardt: scale the diagonal
            Vd = V + lam * V * eye3 + 1e-12 * eye3
            Vinv = np.linalg.inv(Vd)
            Y = W @ _block_sparse(Vinv, pidx, pidx, (3 * n_p, 3 * n_p))  # W V^-1 (V is block diagonal)
            S = -(Y @ W.T).toarray()  # reduced camera system S = U - W V^-1 W^T
            for i in range(n_c):
                S[9 * i : 9 * i + 9, 9 * i : 9 * i + 9] += Ud[i]
            rhs = ec.ravel() - Y @ ep.ravel()
            try:
                dc = cho_solve(cho_factor(S, lower=True, check_finite=False), rhs, check_finite=False)
            except np.linalg.LinAlgError:
                lam *= 10.0
                res.n_rejected += 1
                continue
            dp = np.einsum("pij,pj->pi", Vinv, ep - (W.T @ dc).reshape(n_p, 3))
            new_c, new_p = apply_update(cams, pts, dc, dp.ravel())
            r_new = residuals(prob, new_c, new_p)
            cost_new = 0.5 * float(r_new @ r_new)
            # predicted decrease of the quadratic model: 0.5 * d^T (lam * diag(A) d + e)
            dcv = dc.reshape(n_c, 9)
            pred = 0.5 * (np.sum(dcv * (lam * np.diagonal(U, axis1=1, axis2=2) * dcv + ec))
                          + np.sum(dp * (lam * np.diagonal(V, axis1=1, axis2=2) * dp + ep)))
            rho = (cost - cost_new) / pred if pred > 0 else -1.0
            if np.isfinite(cost_new) and cost_new < cost and rho > 0:
                accepted = True
                rel = (cost - cost_new) / cost
                cams, pts, r, cost = new_c, new_p, r_new, cost_new
                lam = max(lam * max(1.0 / 3.0, 1.0 - (2.0 * rho - 1.0) ** 3), 1e-12)  # Nielsen (1999)
                nu = 2.0
            else:
                lam *= nu
                nu *= 2.0
                res.n_rejected += 1
                if lam > 1e12:
                    break
        if not accepted:
            break
        res.cost_history.append(cost)
        res.time_history.append(time.perf_counter() - t_start)
        res.n_iter = it
        if verbose:
            print(f"iter {it:3d} cost {cost:.6e} lam {lam:.1e}")
        if rel < ftol:
            break
    res.cameras, res.points = cams, pts
    res.wall_time = time.perf_counter() - t_start
    return res


def scipy_bundle_adjust(prob: BALProblem, ftol: float = 1e-6, max_nfev: int = 200):
    """Reference: scipy.optimize.least_squares (TRF) with a sparse finite-difference Jacobian."""
    from scipy.optimize import least_squares
    from scipy.sparse import lil_matrix

    n_c, n_p, m = prob.n_cameras, prob.n_points, prob.n_obs
    A = lil_matrix((2 * m, 9 * n_c + 3 * n_p), dtype=int)
    i = np.arange(m)
    for s in range(9):
        A[2 * i, prob.cam_idx * 9 + s] = 1
        A[2 * i + 1, prob.cam_idx * 9 + s] = 1
    for s in range(3):
        A[2 * i, n_c * 9 + prob.pt_idx * 3 + s] = 1
        A[2 * i + 1, n_c * 9 + prob.pt_idx * 3 + s] = 1

    def fun(x):
        return residuals(prob, x[: 9 * n_c].reshape(n_c, 9), x[9 * n_c :].reshape(n_p, 3))

    x0 = np.hstack([prob.cameras.ravel(), prob.points.ravel()])
    t0 = time.perf_counter()
    out = least_squares(fun, x0, jac_sparsity=A, x_scale="jac", ftol=ftol, method="trf", max_nfev=max_nfev)
    wall = time.perf_counter() - t0
    cams = out.x[: 9 * n_c].reshape(n_c, 9)
    pts = out.x[9 * n_c :].reshape(n_p, 3)
    return cams, pts, out, wall
