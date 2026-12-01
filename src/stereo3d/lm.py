"""A small dense Levenberg-Marquardt solver with Marquardt (diagonal) scaling.

Used for homography refinement, camera calibration and stereo extrinsics. The sparse bundle adjuster in
:mod:`stereo3d.ba.bal` uses the same damping logic with a Schur complement instead of a dense solve.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np


@dataclass
class LMResult:
    x: np.ndarray
    cost: float  # 0.5 * ||r||^2 at the solution
    jac: np.ndarray  # Jacobian at the solution (for covariance)
    residual: np.ndarray
    n_iter: int
    converged: bool
    history: list[float] = field(default_factory=list)


def numeric_jacobian(
    fun: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    r0: np.ndarray | None = None,
    eps: float = 1e-6,
) -> np.ndarray:
    """Dense central-difference Jacobian, one parameter at a time."""
    x = np.asarray(x, dtype=float)
    if r0 is None:
        r0 = fun(x)
    J = np.zeros((r0.size, x.size))
    for j in range(x.size):
        h = eps * max(1.0, abs(x[j]))
        xp = x.copy()
        xm = x.copy()
        xp[j] += h
        xm[j] -= h
        J[:, j] = (fun(xp) - fun(xm)) / (2.0 * h)
    return J


def grouped_jacobian(
    fun: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    groups: list[np.ndarray],
    row_owner: list[np.ndarray],
    eps: float = 1e-6,
) -> np.ndarray:
    """Central differences where every group perturbs several parameters at once.

    ``groups[g]`` is an index array of parameters, ``row_owner[g]`` an int array (len = #residuals) that
    gives, for every residual row, the position inside ``groups[g]`` of the parameter that affects it, or
    -1 if no parameter of the group affects that row. Parameters inside a group must have disjoint
    residual supports (e.g. the pose parameters of different calibration views).
    """
    x = np.asarray(x, dtype=float)
    m = fun(x).size
    J = np.zeros((m, x.size))
    for idx, owner in zip(groups, row_owner):
        idx = np.asarray(idx)
        h = eps * np.maximum(1.0, np.abs(x[idx]))
        xp = x.copy()
        xm = x.copy()
        xp[idx] += h
        xm[idx] -= h
        d = fun(xp) - fun(xm)
        rows = np.nonzero(owner >= 0)[0]
        cols = idx[owner[rows]]
        J[rows, cols] = d[rows] / (2.0 * h[owner[rows]])
    return J


def levenberg_marquardt(
    fun: Callable[[np.ndarray], np.ndarray],
    x0: np.ndarray,
    jac: Callable[[np.ndarray], np.ndarray] | None = None,
    max_iter: int = 100,
    ftol: float = 1e-12,
    xtol: float = 1e-12,
    gtol: float = 1e-12,
    lam0: float = 1e-3,
) -> LMResult:
    """Minimise 0.5*||fun(x)||^2.

    Damped normal equations (J^T J + lam * diag(J^T J)) dx = -J^T r (Marquardt 1963). lam is decreased
    by 10x after a successful step and increased by 10x after a rejected one.
    """
    x = np.asarray(x0, dtype=float).copy()
    r = fun(x)
    cost = 0.5 * float(r @ r)
    history = [cost]
    lam = lam0
    converged = False
    J = jac(x) if jac is not None else numeric_jacobian(fun, x, r)
    it = 0
    for it in range(1, max_iter + 1):  # noqa: B007 - `it` is reported as n_iter after the loop
        g = J.T @ r
        if np.max(np.abs(g)) < gtol:
            converged = True
            break
        A = J.T @ J
        diag = np.maximum(np.diag(A), 1e-12)
        accepted = False
        for _ in range(20):
            try:
                dx = np.linalg.solve(A + lam * np.diag(diag), -g)
            except np.linalg.LinAlgError:
                lam *= 10.0
                continue
            x_new = x + dx
            r_new = fun(x_new)
            cost_new = 0.5 * float(r_new @ r_new)
            if np.isfinite(cost_new) and cost_new < cost:
                accepted = True
                break
            lam *= 10.0
        if not accepted:
            converged = True  # cannot decrease further
            break
        rel_drop = (cost - cost_new) / max(cost, 1e-300)
        small_step = np.linalg.norm(dx) <= xtol * (np.linalg.norm(x) + xtol)
        x, r, cost = x_new, r_new, cost_new
        history.append(cost)
        lam = max(lam / 10.0, 1e-12)
        J = jac(x) if jac is not None else numeric_jacobian(fun, x, r)
        if rel_drop < ftol or small_step:
            converged = True
            break
    return LMResult(x=x, cost=cost, jac=J, residual=r, n_iter=it, converged=converged, history=history)


def covariance_from_jacobian(J: np.ndarray, residual: np.ndarray, n_params: int | None = None) -> np.ndarray:
    """Gauss-Newton parameter covariance sigma^2 (J^T J)^-1 with sigma^2 = SSR / (m - n)."""
    m, n = J.shape
    n_params = n if n_params is None else n_params
    dof = max(m - n_params, 1)
    sigma2 = float(residual @ residual) / dof
    return sigma2 * np.linalg.pinv(J.T @ J)
