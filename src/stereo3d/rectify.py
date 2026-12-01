"""Stereo rectification.

* Calibrated: Fusiello, Trucco & Verri, "A compact algorithm for rectification of stereo pairs",
  Machine Vision and Applications 12 (2000). Both cameras are rotated about their centres so that the
  new x axis is the baseline; distortion is removed in the same resampling pass.
* Uncalibrated: Hartley, "Theory and practice of projective rectification", IJCV 35 (1999): only the
  fundamental matrix is needed. The second image's epipole is sent to infinity along x by H2, and H1 is
  the matching homography that minimises the horizontal disparity of the correspondences.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import distort_normalized, from_h, skew, to_h

# --------------------------------------------------------------------------------------------------
# calibrated (Fusiello)
# --------------------------------------------------------------------------------------------------


@dataclass
class CalibratedRectification:
    R1: np.ndarray  # rotation old-cam1 -> rectified frame
    R2: np.ndarray
    K1: np.ndarray  # new intrinsics (same f and cy; cx may differ -> doffs = cx2 - cx1)
    K2: np.ndarray
    baseline: float
    size: tuple[int, int]

    @property
    def focal(self) -> float:
        return float(self.K1[0, 0])

    @property
    def doffs(self) -> float:
        return float(self.K2[0, 2] - self.K1[0, 2])


def rectify_calibrated(
    K1: np.ndarray, d1: np.ndarray, K2: np.ndarray, d2: np.ndarray, R: np.ndarray, T: np.ndarray,
    size: tuple[int, int],
) -> CalibratedRectification:
    """Camera 1 is the world frame; camera 2 has X2 = R X1 + T. size = (w, h)."""
    c1 = np.zeros(3)
    c2 = -R.T @ T  # centre of camera 2 in camera-1 coordinates
    v1 = (c2 - c1) / np.linalg.norm(c2 - c1)  # new x axis = baseline
    old_z = R.T[:, 2] + np.array([0.0, 0.0, 1.0])  # mean optical axis of both cameras
    v2 = np.cross(old_z, v1)
    v2 /= np.linalg.norm(v2)
    v3 = np.cross(v1, v2)
    Rn = np.stack([v1, v2, v3])  # camera-1 frame -> rectified frame
    R1 = Rn
    R2 = Rn @ R.T  # camera-2 frame -> camera-1 frame -> rectified
    f = float(min(K1[0, 0], K1[1, 1], K2[0, 0], K2[1, 1]))
    w, h = size
    Kn = []
    for K, Rr in ((K1, R1), (K2, R2)):
        # keep the original principal point visible: map it through the rotation and centre it
        ray = Rr @ np.linalg.inv(K) @ np.array([K[0, 2], K[1, 2], 1.0])
        Kn.append(np.array([[f, 0, w / 2.0 - f * ray[0] / ray[2]], [0, f, h / 2.0 - f * ray[1] / ray[2]],
                            [0, 0, 1.0]]))
    cy = 0.5 * (Kn[0][1, 2] + Kn[1][1, 2])  # rows must line up -> common cy
    for Kk in Kn:
        Kk[1, 2] = cy
    return CalibratedRectification(R1=R1, R2=R2, K1=Kn[0], K2=Kn[1], baseline=float(np.linalg.norm(T)),
                                   size=size)


def rectify_maps(K: np.ndarray, dist: np.ndarray, Rr: np.ndarray, Knew: np.ndarray,
                 size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """For each rectified pixel, the (distorted) source pixel: backward mapping for cv2.remap."""
    w, h = size
    u, v = np.meshgrid(np.arange(w, dtype=float), np.arange(h, dtype=float))
    pix = np.stack([u.ravel(), v.ravel(), np.ones(u.size)], axis=1)
    rays = pix @ np.linalg.inv(Knew).T  # rectified-frame rays
    rays = rays @ Rr  # = (Rr^T ray) -> back into the original camera frame
    xn = rays[:, :2] / rays[:, 2:3]
    xd = distort_normalized(xn, dist)
    src = xd @ K[:2, :2].T + K[:2, 2]
    return src[:, 0].reshape(h, w).astype(np.float32), src[:, 1].reshape(h, w).astype(np.float32)


def remap(img: np.ndarray, maps: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    return cv2.remap(img, maps[0], maps[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def rectify_points_calibrated(K: np.ndarray, dist: np.ndarray, Rr: np.ndarray, Knew: np.ndarray,
                              uv: np.ndarray) -> np.ndarray:
    """Forward-map pixel coordinates into the rectified image."""
    from .geometry import pixels_to_normalized

    xn = pixels_to_normalized(K, uv, dist)
    rays = to_h(xn) @ Rr.T
    return from_h(rays @ Knew.T)


# --------------------------------------------------------------------------------------------------
# uncalibrated (Hartley)
# --------------------------------------------------------------------------------------------------


def epipoles(F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """e1 (right null vector, F e1 = 0) and e2 (left null vector, F^T e2 = 0)."""
    _, _, Vt = np.linalg.svd(F)
    e1 = Vt[-1]
    _, _, Vt = np.linalg.svd(F.T)
    e2 = Vt[-1]
    return e1, e2


def _h_to_infinity(e: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """H = G R T that sends epipole e to (f, 0, 0) (Hartley 1999, Sec. 5)."""
    w, h = size
    T = np.array([[1.0, 0, -w / 2.0], [0, 1.0, -h / 2.0], [0, 0, 1.0]])
    et = T @ e
    if abs(et[2]) > 1e-12 * np.linalg.norm(et):
        ex, ey = et[0] / et[2], et[1] / et[2]
        ang = -np.arctan2(ey, ex)
        c, s = np.cos(ang), np.sin(ang)
        Rm = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
        f = (Rm @ np.array([ex, ey, 1.0]))[0]
        G = np.array([[1.0, 0, 0], [0, 1.0, 0], [-1.0 / f, 0, 1.0]])
    else:  # epipole already at infinity: only rotate its direction onto x
        ang = -np.arctan2(et[1], et[0])
        c, s = np.cos(ang), np.sin(ang)
        Rm = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
        G = np.eye(3)
    return G @ Rm @ T


@dataclass
class UncalibratedRectification:
    H1: np.ndarray
    H2: np.ndarray
    size: tuple[int, int]  # output size (w, h)


def rectify_uncalibrated(F: np.ndarray, x1: np.ndarray, x2: np.ndarray, size: tuple[int, int]
                         ) -> UncalibratedRectification:
    """Hartley rectification. F satisfies x2^T F x1 = 0; x1, x2 are inlier correspondences (N, 2)."""
    _, e2 = epipoles(F)
    H2 = _h_to_infinity(e2, size)
    M = skew(e2) @ F + np.outer(e2, np.ones(3))  # F = [e2]_x M up to scale; e2 v^T keeps M regular
    H0 = H2 @ M
    p1 = from_h(to_h(x1) @ H0.T)
    p2 = from_h(to_h(x2) @ H2.T)
    # H_A = [[a, b, c], [0, 1, 0], [0, 0, 1]] minimising sum (a x1 + b y1 + c - x2)^2
    A = np.stack([p1[:, 0], p1[:, 1], np.ones(len(p1))], axis=1)
    abc, *_ = np.linalg.lstsq(A, p2[:, 0], rcond=None)
    HA = np.array([[abc[0], abc[1], abc[2]], [0, 1.0, 0], [0, 0, 1.0]])
    H1 = HA @ H0
    H1, H2, out_size = _fit_to_canvas(H1, H2, size)
    return UncalibratedRectification(H1=H1, H2=H2, size=out_size)


def _corners(size):
    w, h = size
    return np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=float)


def _fit_to_canvas(H1, H2, size):
    """Common similarity so both rectified images are upright and fit an image of the input width.

    The same vertical scale/offset is applied to both images (keeps rows aligned); horizontal offsets can
    differ by a constant, which only shifts all disparities.
    """
    c = _corners(size)
    q1 = from_h(to_h(c) @ H1.T)
    q2 = from_h(to_h(c) @ H2.T)
    flip = np.eye(3)
    if q1[1, 0] < q1[0, 0]:  # x axis reversed
        flip[0, 0] = -1
    if q1[3, 1] < q1[0, 1]:  # y axis reversed
        flip[1, 1] = -1
    H1, H2 = flip @ H1, flip @ H2
    q1 = from_h(to_h(c) @ H1.T)
    q2 = from_h(to_h(c) @ H2.T)
    allq = np.vstack([q1, q2])
    w, h = size
    span_x = max(np.ptp(q1[:, 0]), np.ptp(q2[:, 0]))
    span_y = np.ptp(allq[:, 1])
    s = min(w / span_x, h / span_y)
    S = np.diag([s, s, 1.0])
    H1, H2 = S @ H1, S @ H2
    q1 = from_h(to_h(c) @ H1.T)
    q2 = from_h(to_h(c) @ H2.T)
    ty = -min(q1[:, 1].min(), q2[:, 1].min())
    tx = -min(q1[:, 0].min(), q2[:, 0].min())
    T = np.array([[1.0, 0, tx], [0, 1.0, ty], [0, 0, 1.0]])
    return T @ H1, T @ H2, size


def vertical_disparity(H1: np.ndarray, H2: np.ndarray, x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    """|y1' - y2'| of correspondences after applying the rectifying homographies (px)."""
    p1 = from_h(to_h(x1) @ H1.T)
    p2 = from_h(to_h(x2) @ H2.T)
    return np.abs(p1[:, 1] - p2[:, 1])


def rectification_distortion(H: np.ndarray, size: tuple[int, int]) -> dict:
    """Shape distortion of the rectified image (Loop & Zhang style): orthogonality and aspect of the
    transformed image mid-lines. Ideal: 90 deg and aspect equal to the input aspect."""
    w, h = size
    a = np.array([[(w - 1) / 2, 0], [w - 1, (h - 1) / 2], [(w - 1) / 2, h - 1], [0, (h - 1) / 2]], float)
    q = from_h(to_h(a) @ H.T)
    x = q[1] - q[3]
    y = q[2] - q[0]
    ang = np.degrees(np.arccos(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y))))
    return {"orthogonality_deg": float(ang), "aspect": float(np.linalg.norm(x) / np.linalg.norm(y)),
            "aspect_input": w / h}
