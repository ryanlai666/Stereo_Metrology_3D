"""Semi-global matching, NumPy reference implementation.

Hirschmueller, "Stereo processing by semiglobal matching and mutual information", PAMI 30 (2008).

* Matching cost: Hamming distance between census transforms (window ``census_w x census_h``,
  centre excluded -> up to 63 bits in one uint64).
* Aggregation along ``n_paths`` (4 or 8) directions r:
      L_r(p, d) = C(p, d) + min(L_r(p-r, d), L_r(p-r, d+-1) + P1, min_k L_r(p-r, k) + P2) - min_k L_r(p-r, k)
  and S(p, d) = sum_r L_r(p, d).
* Winner-takes-all on S, sub-pixel parabola fit, left-right consistency check.

The C++ module ``stereo3d_cpp`` implements the same algorithm with identical integer arithmetic, so the
two outputs can be compared bit-for-bit in the tests.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import median_filter, uniform_filter

INVALID = -1.0


@dataclass
class SGMParams:
    max_disp: int = 64  # disparities 0 .. max_disp-1
    census_w: int = 9
    census_h: int = 7
    p1: int = 7
    p2: int = 86
    n_paths: int = 8
    lr_check: float = 1.0  # max |dL - dR|; <= 0 disables
    subpixel: bool = True
    median: int = 3  # median filter size on the final map (0/1 disables)


def census(img: np.ndarray, w: int = 9, h: int = 7) -> np.ndarray:
    """Census transform: bit k is set when neighbour k is darker than the centre. Borders use edge padding."""
    img = np.asarray(img, dtype=np.int16)
    H, W = img.shape
    rw, rh = w // 2, h // 2
    pad = np.pad(img, ((rh, rh), (rw, rw)), mode="edge")
    out = np.zeros((H, W), dtype=np.uint64)
    bit = 0
    for dy in range(-rh, rh + 1):
        for dx in range(-rw, rw + 1):
            if dx == 0 and dy == 0:
                continue
            nb = pad[rh + dy : rh + dy + H, rw + dx : rw + dx + W]
            out |= (nb < img).astype(np.uint64) << np.uint64(bit)
            bit += 1
    return out


def census_cost_volume(left: np.ndarray, right: np.ndarray, p: SGMParams) -> np.ndarray:
    """C[y, x, d] = popcount(census_L(y, x) ^ census_R(y, x - d)); out-of-image -> number of bits."""
    cl = census(left, p.census_w, p.census_h)
    cr = census(right, p.census_w, p.census_h)
    H, W = cl.shape
    nbits = p.census_w * p.census_h - 1
    C = np.full((H, W, p.max_disp), nbits, dtype=np.uint8)
    for d in range(p.max_disp):
        if d >= W:
            break
        C[:, d:, d] = np.bitwise_count(cl[:, d:] ^ cr[:, : W - d]).astype(np.uint8)
    return C


def _aggregate_step(prev: np.ndarray, cost: np.ndarray, p1: int, p2: int) -> np.ndarray:
    """One recursion step for a batch of pixels. prev, cost: (N, D) int32."""
    mn = prev.min(axis=1, keepdims=True)
    up = np.empty_like(prev)
    dn = np.empty_like(prev)
    big = np.iinfo(np.int32).max // 4
    up[:, :-1] = prev[:, 1:]
    up[:, -1] = big
    dn[:, 1:] = prev[:, :-1]
    dn[:, 0] = big
    best = np.minimum(np.minimum(prev, np.minimum(up, dn) + p1), mn + p2)
    return cost + best - mn


def _directions(n_paths: int) -> list[tuple[int, int]]:
    four = [(0, 1), (0, -1), (1, 0), (-1, 0)]
    diag = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
    return four if n_paths == 4 else four + diag


def aggregate(C: np.ndarray, p: SGMParams) -> np.ndarray:
    """S = sum over paths of L_r. C: (H, W, D) uint8 -> S: (H, W, D) int32."""
    H, W, D = C.shape
    Ci = C.astype(np.int32)
    S = np.zeros((H, W, D), dtype=np.int32)
    for dy, dx in _directions(p.n_paths):
        if dy == 0:  # horizontal: sweep columns, all rows at once
            xs = range(W) if dx > 0 else range(W - 1, -1, -1)
            prev = None
            for x in xs:
                cur = Ci[:, x, :] if prev is None else _aggregate_step(prev, Ci[:, x, :], p.p1, p.p2)
                S[:, x, :] += cur
                prev = cur
        else:  # vertical or diagonal: sweep rows, all columns at once
            ys = range(H) if dy > 0 else range(H - 1, -1, -1)
            prev = None
            for y in ys:
                if prev is None:
                    cur = Ci[y].copy()
                else:
                    if dx == 0:
                        src = prev
                        cur = _aggregate_step(src, Ci[y], p.p1, p.p2)
                    else:
                        # predecessor of (y, x) is (y - dy, x - dx): shift the previous row by dx
                        cur = Ci[y].copy()
                        if dx > 0:
                            cur[1:] = _aggregate_step(prev[:-1], Ci[y, 1:], p.p1, p.p2)
                        else:
                            cur[:-1] = _aggregate_step(prev[1:], Ci[y, :-1], p.p1, p.p2)
                S[y] += cur
                prev = cur
    return S


def wta_subpixel(S: np.ndarray, subpixel: bool = True) -> np.ndarray:
    """Winner-takes-all with an optional parabola fit through (d-1, d, d+1)."""
    d = np.argmin(S, axis=2)
    disp = d.astype(np.float32)
    if subpixel:
        D = S.shape[2]
        inner = (d > 0) & (d < D - 1)
        yy, xx = np.nonzero(inner)
        dd = d[inner]
        c0 = S[yy, xx, dd - 1].astype(np.float64)
        c1 = S[yy, xx, dd].astype(np.float64)
        c2 = S[yy, xx, dd + 1].astype(np.float64)
        den = c0 - 2 * c1 + c2
        off = np.where(den > 0, (c0 - c2) / (2 * np.maximum(den, 1e-12)), 0.0)
        disp[yy, xx] = dd + off.astype(np.float32)
    return disp


def right_disparity_from_S(S: np.ndarray) -> np.ndarray:
    """dR(x) = argmin_d S(x + d, d): the right-image disparity map read from the left cost volume."""
    H, W, D = S.shape
    big = np.iinfo(np.int32).max
    SR = np.full((H, W, D), big, dtype=np.int64)
    for d in range(D):
        if d >= W:
            break
        SR[:, : W - d, d] = S[:, d:, d]
    return np.argmin(SR, axis=2).astype(np.float32)


def lr_check(dl: np.ndarray, dr: np.ndarray, tol: float) -> np.ndarray:
    H, W = dl.shape
    xs = np.arange(W)[None, :].repeat(H, axis=0)
    xr = np.rint(xs - dl).astype(int)
    ok = (xr >= 0) & (xr < W)
    out = dl.copy()
    rows = np.arange(H)[:, None].repeat(W, axis=1)
    diff = np.full_like(dl, np.inf)
    diff[ok] = np.abs(dl[ok] - dr[rows[ok], xr[ok]])
    out[~(diff <= tol)] = INVALID
    return out


def sgm(left: np.ndarray, right: np.ndarray, p: SGMParams | None = None) -> np.ndarray:
    """Full SGM. Returns a float32 left disparity map; invalid pixels are INVALID (-1)."""
    p = SGMParams() if p is None else p
    C = census_cost_volume(left, right, p)
    S = aggregate(C, p)
    disp = wta_subpixel(S, p.subpixel)
    if p.median and p.median > 1:
        disp = median_filter(disp, size=p.median, mode="nearest")
    if p.lr_check > 0:
        dr = right_disparity_from_S(S)
        disp = lr_check(disp, dr, p.lr_check)
    return disp


def block_matching(left: np.ndarray, right: np.ndarray, p: SGMParams | None = None, win: int = 9
                   ) -> np.ndarray:
    """Local baseline: census cost box-filtered over a win x win window, winner-takes-all."""
    p = SGMParams() if p is None else p
    C = census_cost_volume(left, right, p).astype(np.float32)
    A = uniform_filter(C, size=(win, win, 1), mode="nearest")
    disp = wta_subpixel(A, p.subpixel)
    if p.lr_check > 0:
        disp = lr_check(disp, right_disparity_from_S(A), p.lr_check)
    return disp
