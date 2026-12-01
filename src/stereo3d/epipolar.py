"""Two-view geometry: fundamental / essential matrices, robust estimation, relative pose, triangulation.

References: Hartley & Zisserman, "Multiple View Geometry", 2nd ed. (MVG) Ch. 9-12;
Hartley, "In defense of the eight-point algorithm", PAMI 1997.
"""

from __future__ import annotations

import numpy as np

from .geometry import hartley_normalize, to_h


def eight_point(x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    """Normalized 8-point F with x2^T F x1 = 0 and rank 2 enforced. x1, x2: (N, 2), N >= 8."""
    n1, T1 = hartley_normalize(x1)
    n2, T2 = hartley_normalize(x2)
    u1, v1 = n1[:, 0], n1[:, 1]
    u2, v2 = n2[:, 0], n2[:, 1]
    A = np.stack([u2 * u1, u2 * v1, u2, v2 * u1, v2 * v1, v2, u1, v1, np.ones_like(u1)], axis=1)
    _, _, Vt = np.linalg.svd(A)
    F = Vt[-1].reshape(3, 3)
    U, S, Vt = np.linalg.svd(F)
    F = U @ np.diag([S[0], S[1], 0.0]) @ Vt
    F = T2.T @ F @ T1
    return F / np.linalg.norm(F)


def sampson_distance(F: np.ndarray, x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    """First-order geometric error (squared, in px^2) of each correspondence. MVG eq. 11.9."""
    h1, h2 = to_h(x1), to_h(x2)
    Fx1 = h1 @ F.T
    Ftx2 = h2 @ F
    num = np.sum(h2 * Fx1, axis=1) ** 2
    den = Fx1[:, 0] ** 2 + Fx1[:, 1] ** 2 + Ftx2[:, 0] ** 2 + Ftx2[:, 1] ** 2
    return num / np.maximum(den, 1e-300)


def symmetric_epipolar_distance(F: np.ndarray, x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    """Mean of point-to-epipolar-line distances in both images (px)."""
    h1, h2 = to_h(x1), to_h(x2)
    l2 = h1 @ F.T  # lines in image 2
    l1 = h2 @ F  # lines in image 1
    d2 = np.abs(np.sum(h2 * l2, axis=1)) / np.hypot(l2[:, 0], l2[:, 1])
    d1 = np.abs(np.sum(h1 * l1, axis=1)) / np.hypot(l1[:, 0], l1[:, 1])
    return 0.5 * (d1 + d2)


def ransac_fundamental(
    x1: np.ndarray,
    x2: np.ndarray,
    thresh_px: float = 1.0,
    confidence: float = 0.999,
    max_iter: int = 20000,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """RANSAC with the 8-point minimal-ish sample and the Sampson error; adaptive iteration count.

    Returns (F refit on all inliers, inlier mask).
    """
    rng = np.random.default_rng(0) if rng is None else rng
    n = x1.shape[0]
    if n < 8:
        raise ValueError("need >= 8 correspondences")
    best_mask = np.zeros(n, dtype=bool)
    best_count = 0
    thr2 = thresh_px**2
    needed = max_iter
    it = 0
    while it < min(needed, max_iter):
        it += 1
        idx = rng.choice(n, 8, replace=False)
        try:
            F = eight_point(x1[idx], x2[idx])
        except np.linalg.LinAlgError:
            continue
        mask = sampson_distance(F, x1, x2) < thr2
        c = int(mask.sum())
        if c > best_count:
            best_count, best_mask = c, mask
            w = c / n
            denom = np.log(max(1.0 - w**8, 1e-12))
            needed = int(np.ceil(np.log(1.0 - confidence) / denom)) if denom < 0 else 0
    # local optimisation: refit on inliers, re-score, refit again
    F = eight_point(x1[best_mask], x2[best_mask])
    for _ in range(3):
        mask = sampson_distance(F, x1, x2) < thr2
        F = eight_point(x1[mask], x2[mask])
    return F, mask


def essential_from_fundamental(F: np.ndarray, K1: np.ndarray, K2: np.ndarray) -> np.ndarray:
    """E = K2^T F K1, projected onto the essential manifold (two equal singular values, one zero)."""
    E = K2.T @ F @ K1
    U, S, Vt = np.linalg.svd(E)
    s = (S[0] + S[1]) / 2.0
    return U @ np.diag([s, s, 0.0]) @ Vt


def decompose_essential(E: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """The four (R, t) candidates of E = [t]_x R, |t| = 1. MVG Result 9.19."""
    U, _, Vt = np.linalg.svd(E)
    if np.linalg.det(U) < 0:
        U = -U
    if np.linalg.det(Vt) < 0:
        Vt = -Vt
    W = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    t = U[:, 2]
    return [(U @ W @ Vt, t), (U @ W @ Vt, -t), (U @ W.T @ Vt, t), (U @ W.T @ Vt, -t)]


def triangulate_dlt(P1: np.ndarray, P2: np.ndarray, x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    """Linear (homogeneous DLT) triangulation of N points. MVG Sec. 12.2. Returns (N, 3)."""
    n = x1.shape[0]
    A = np.empty((n, 4, 4))
    A[:, 0] = x1[:, 0:1] * P1[2] - P1[0]
    A[:, 1] = x1[:, 1:2] * P1[2] - P1[1]
    A[:, 2] = x2[:, 0:1] * P2[2] - P2[0]
    A[:, 3] = x2[:, 1:2] * P2[2] - P2[1]
    # normalise rows for conditioning
    A /= np.linalg.norm(A, axis=2, keepdims=True)
    _, _, Vt = np.linalg.svd(A)
    X = Vt[:, -1, :]
    return X[:, :3] / X[:, 3:4]


def pose_from_essential(
    E: np.ndarray, xn1: np.ndarray, xn2: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pick the (R, t) candidate that puts most points in front of both cameras (cheirality).

    xn1, xn2 are normalized (K^-1 applied, undistorted) coordinates. Returns R, t (unit), points (N, 3).
    """
    P1 = np.hstack([np.eye(3), np.zeros((3, 1))])
    best = None
    for R, t in decompose_essential(E):
        P2 = np.hstack([R, t[:, None]])
        X = triangulate_dlt(P1, P2, xn1, xn2)
        z1 = X[:, 2]
        z2 = (X @ R.T + t)[:, 2]
        score = int(np.sum((z1 > 0) & (z2 > 0)))
        if best is None or score > best[0]:
            best = (score, R, t, X)
    _, R, t, X = best
    return R, t, X
