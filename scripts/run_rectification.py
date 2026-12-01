"""Uncalibrated rectification of Middlebury 2014 'imperfect' pairs.

The imperfect pairs carry residual vertical disparities (GT in disp0y.pfm, matching pixel = (x - dx, y + dy)).
Pipeline: SIFT + ratio test -> our normalized 8-point RANSAC F -> Hartley rectification. Baseline: OpenCV
findFundamentalMat(RANSAC) + stereoRectifyUncalibrated on the same matches.

Evaluation uses DENSE ground-truth correspondences (not the matches used for fitting): the residual vertical
disparity |y1' - y2'| after rectification, converted back to input-pixel units with the local scale of H1.
"""

from __future__ import annotations

import time

import cv2
import matplotlib.pyplot as plt
import numpy as np
from _common import C1, C2, FIG, INK2, RAW, machine, save_json, style
from matplotlib.colors import TwoSlopeNorm

from stereo3d.epipolar import ransac_fundamental, sampson_distance
from stereo3d.geometry import from_h, to_h
from stereo3d.rectify import rectification_distortion, rectify_uncalibrated
from stereo3d.stereo.middlebury import read_pfm

SCENES = ["Adirondack", "Motorcycle", "Piano"]
N_EVAL = 300_000


def sift_matches(a, b):
    sift = cv2.SIFT_create(nfeatures=10000)
    k1, d1 = sift.detectAndCompute(a, None)
    k2, d2 = sift.detectAndCompute(b, None)
    m = cv2.BFMatcher().knnMatch(d1, d2, k=2)
    good = [x for x, y in m if x.distance < 0.75 * y.distance]
    p1 = np.array([k1[g.queryIdx].pt for g in good])
    p2 = np.array([k2[g.trainIdx].pt for g in good])
    return p1, p2


def local_scale(H, pts, eps=0.5):
    """Linear magnification of H around each point: sqrt(|det J|)."""
    p = from_h(to_h(pts) @ H.T)
    px = from_h(to_h(pts + [eps, 0]) @ H.T)
    py = from_h(to_h(pts + [0, eps]) @ H.T)
    J = np.stack([(px - p) / eps, (py - p) / eps], axis=2)
    return np.sqrt(np.abs(np.linalg.det(J)))


def residual_dy(H1, H2, x1, x2):
    p1 = from_h(to_h(x1) @ H1.T)
    p2 = from_h(to_h(x2) @ H2.T)
    return (p1[:, 1] - p2[:, 1]) / local_scale(H1, x1)


def stats(v):
    a = np.abs(v)
    return {"median": float(np.median(a)), "p95": float(np.percentile(a, 95)), "rms": float(np.sqrt(np.mean(a**2))),
            "max": float(a.max())}


def run_scene(name, rng):
    d = RAW / "middlebury" / f"{name}-imperfect"
    a = cv2.imread(str(d / "im0.png"), cv2.IMREAD_GRAYSCALE)
    b = cv2.imread(str(d / "im1.png"), cv2.IMREAD_GRAYSCALE)
    size = (a.shape[1], a.shape[0])
    gx, gy = read_pfm(d / "disp0.pfm"), read_pfm(d / "disp0y.pfm")
    yy, xx = np.nonzero(np.isfinite(gx) & np.isfinite(gy))
    sel = rng.choice(len(yy), size=min(N_EVAL, len(yy)), replace=False)
    x1 = np.stack([xx[sel], yy[sel]], axis=1).astype(float)
    x2 = np.stack([x1[:, 0] - gx[yy[sel], xx[sel]], x1[:, 1] + gy[yy[sel], xx[sel]]], axis=1)

    t0 = time.perf_counter()
    p1, p2 = sift_matches(a, b)
    t_sift = time.perf_counter() - t0

    t0 = time.perf_counter()
    F, mask = ransac_fundamental(p1, p2, thresh_px=1.0, rng=np.random.default_rng(0))
    rect = rectify_uncalibrated(F, p1[mask], p2[mask], size)
    t_ours = time.perf_counter() - t0

    t0 = time.perf_counter()
    Fcv, mcv = cv2.findFundamentalMat(p1, p2, cv2.FM_RANSAC, 1.0, 0.999, 100000)
    mcv = mcv.ravel().astype(bool)
    ok, H1cv, H2cv = cv2.stereoRectifyUncalibrated(p1[mcv], p2[mcv], Fcv, size)
    t_cv = time.perf_counter() - t0

    res = {
        "scene": name, "size": size, "n_matches": int(len(p1)), "sift_s": t_sift,
        "before": stats(x1[:, 1] - x2[:, 1]),
        "ours": {**stats(residual_dy(rect.H1, rect.H2, x1, x2)), "inliers": int(mask.sum()), "time_s": t_ours,
                 "sampson_rms_gt_px": float(np.sqrt(np.mean(sampson_distance(F, x1, x2)))),
                 "distortion_H1": rectification_distortion(rect.H1, size),
                 "distortion_H2": rectification_distortion(rect.H2, size)},
        "opencv": {**stats(residual_dy(H1cv, H2cv, x1, x2)), "inliers": int(mcv.sum()), "time_s": t_cv,
                   "sampson_rms_gt_px": float(np.sqrt(np.mean(sampson_distance(Fcv, x1, x2)))),
                   "distortion_H1": rectification_distortion(H1cv, size),
                   "distortion_H2": rectification_distortion(H2cv, size)},
    }
    maps = {"x1": x1, "before": x1[:, 1] - x2[:, 1], "ours": residual_dy(rect.H1, rect.H2, x1, x2), "size": size,
            "im0": a, "im1": b, "H1": rect.H1, "H2": rect.H2}
    return res, maps


def figures(results, maps):
    style()
    # (1) bar chart of median and p95 |dy| per scene
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    names = [r["scene"] for r in results]
    x = np.arange(len(names))
    w = 0.26
    for i, (key, col, lab) in enumerate((("before", "#a3a3a3", "input (imperfect)"), ("opencv", C2, "OpenCV uncalibrated"),
                                         ("ours", C1, "ours: 8-pt RANSAC + Hartley"))):
        v = [r[key]["median"] for r in results]
        bars = ax.bar(x + (i - 1) * w, v, w * 0.92, color=col, label=lab)
        for bb, val in zip(bars, v):
            ax.text(bb.get_x() + bb.get_width() / 2, val, f"{val:.2f}", ha="center", va="bottom", fontsize=8,
                    color=INK2)
    ax.set_xticks(x, names)
    ax.set_ylabel("median |vertical disparity| (px)")
    ax.set_title("Residual row misalignment on 300k ground-truth correspondences per scene")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "rectification_bars.png")
    plt.close(fig)

    # (2) spatial maps of dy before / after for the first scene
    m = maps[0]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    lim = float(np.percentile(np.abs(m["before"]), 99))
    norm = TwoSlopeNorm(vmin=-lim, vcenter=0.0, vmax=lim)
    for ax, key, title in ((axes[0], "before", "before: vertical disparity (px)"),
                           (axes[1], "ours", "after our rectification (px)")):
        sc = ax.scatter(m["x1"][::30, 0], m["x1"][::30, 1], c=m[key][::30], s=1.2, cmap="RdBu_r", norm=norm,
                        rasterized=True)
        ax.set_xlim(0, m["size"][0])
        ax.set_ylim(m["size"][1], 0)
        ax.set_aspect("equal")
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
    fig.colorbar(sc, ax=axes, shrink=0.85, label="y₁ − y₂ (px)")
    fig.suptitle(f"{results[0]['scene']} (2872×1984): ground-truth row misalignment before / after", color="#191919")
    fig.savefig(FIG / "rectification_dy_map.png")
    plt.close(fig)


def main():
    rng = np.random.default_rng(0)
    results, maps = [], []
    for s in SCENES:
        r, m = run_scene(s, rng)
        results.append(r)
        maps.append(m)
        print(s, "before", round(r["before"]["median"], 3), "ours", round(r["ours"]["median"], 3),
              round(r["ours"]["p95"], 3), "cv", round(r["opencv"]["median"], 3), round(r["opencv"]["p95"], 3),
              "inl", r["ours"]["inliers"], r["opencv"]["inliers"], "/", r["n_matches"],
              "dist", r["ours"]["distortion_H1"], r["opencv"]["distortion_H1"])
    figures(results, maps)
    save_json("rectification", {"scenes": results, "n_eval_per_scene": N_EVAL, "machine": machine()})


if __name__ == "__main__":
    main()
