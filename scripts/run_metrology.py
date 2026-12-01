"""Depth metrology and its uncertainty budget.

A. Middlebury (metric calibration, mm): depth error of our C++ SGM against ground-truth depth on the 15
   half-resolution MiddEval3 training pairs. The robust spread of the depth error should follow the first-order
   law sigma_Z = sigma_d * Z^2 / (f B), i.e. be linear in the sensitivity Z^2/(fB) with slope sigma_d.
B. Our calibrated rig (OpenCV sample stereo set): Monte Carlo propagation of the calibration covariance to depth,
   compared with the matching-noise term, as a relative uncertainty budget vs depth/baseline.
"""

from __future__ import annotations

import time

import matplotlib.pyplot as plt
import numpy as np
from _common import C1, C2, C3, FIG, INK2, N_THREADS, RAW, machine, save_json, style

from stereo3d import stereo3d_cpp as cpp
from stereo3d.calib.detect import detect_folder
from stereo3d.calib.stereo import stereo_calibrate
from stereo3d.calib.zhang import calibrate_camera
from stereo3d.metrology import depth_from_disparity, depth_sensitivity, mc_calibration_depth, robust_std
from stereo3d.stereo.middlebury import load_scene

INLIER_PX = 3.0  # disparity errors above this are counted as mismatches, not noise


def middlebury_depth():
    root = RAW / "middlebury" / "MiddEval3" / "trainingH"
    per_scene, pooled_s, pooled_dz, pooled_ed = [], [], [], []
    example = None
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        s = load_scene(folder)
        D = int(np.ceil(s.calib.ndisp / 16) * 16)
        d, _ = cpp.match(s.left, s.right, max_disp=D, n_threads=N_THREADS)
        f, B, doffs = s.calib.focal, s.calib.baseline, s.calib.doffs
        valid = s.nocc & (d >= 0)
        ed = d[valid] - s.gt[valid]
        inl = np.abs(ed) < INLIER_PX
        Zgt = depth_from_disparity(s.gt[valid], f, B, doffs)
        Zest = depth_from_disparity(d[valid], f, B, doffs)
        dz = (Zest - Zgt)[inl]
        sens = depth_sensitivity(Zgt, f, B)[inl]
        sig_d = robust_std(ed[inl])
        per_scene.append({"scene": folder.name, "f_px": f, "baseline_mm": B, "Z_range_mm": [float(Zgt.min()),
                          float(Zgt.max())], "sigma_d_px": sig_d, "inlier_pct": float(100 * inl.mean()),
                          "density_pct": float(100 * valid.sum() / s.nocc.sum()),
                          "depth_err_median_abs_mm": float(np.median(np.abs(dz))),
                          "depth_err_rel_median_pct": float(100 * np.median(np.abs(dz) / Zgt[inl]))})
        pooled_s.append(sens)
        pooled_dz.append(dz)
        pooled_ed.append(ed[inl])
        if folder.name == "Playtable":
            example = {"Z": Zgt[inl], "dz": dz, "f": f, "B": B, "sigma_d": sig_d}
    s_all, dz_all, ed_all = map(np.concatenate, (pooled_s, pooled_dz, pooled_ed))
    sig_d_all = robust_std(ed_all)
    edges = np.quantile(s_all, np.linspace(0, 1, 13))
    bins = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (s_all >= lo) & (s_all < hi)
        bins.append({"sens_mid": float(np.median(s_all[m])), "sigma_z_mm": robust_std(dz_all[m]), "n": int(m.sum())})
    x = np.array([b["sens_mid"] for b in bins])
    y = np.array([b["sigma_z_mm"] for b in bins])
    slope = float(np.sum(x * y) / np.sum(x * x))  # least-squares line through the origin
    r2 = float(1 - np.sum((y - slope * x) ** 2) / np.sum((y - y.mean()) ** 2))
    return {"per_scene": per_scene, "pooled_sigma_d_px": sig_d_all, "bins": bins, "fitted_slope_px": slope,
            "fit_r2": r2, "inlier_threshold_px": INLIER_PX}, example


def rig_budget(sigma_d_px: float):
    folder = RAW / "opencv_stereo"
    ids = sorted({p.stem[-2:] for p in folder.glob("left*.jpg")})
    objL, imgL, usedL, size = detect_folder([folder / f"left{i}.jpg" for i in ids], (9, 6))
    objR, imgR, usedR, _ = detect_folder([folder / f"right{i}.jpg" for i in ids], (9, 6))
    lk = {p.stem[-2:]: i for i, p in enumerate(usedL)}
    rk = {p.stem[-2:]: i for i, p in enumerate(usedR)}
    common = sorted(set(lk) & set(rk))
    L = calibrate_camera(objL, imgL)
    R = calibrate_camera(objR, imgR)
    st = stereo_calibrate([objL[lk[k]] for k in common], [imgL[lk[k]] for k in common],
                          [imgR[rk[k]] for k in common], L.K, L.dist, R.K, R.dist)
    B = st.baseline
    f = 0.5 * (L.K[0, 0] + R.K[0, 0])
    gx, gy = np.meshgrid(np.linspace(-0.25, 0.25, 5), np.linspace(-0.2, 0.2, 5))
    ratios = np.array([2, 3, 4, 6, 8, 10, 15, 20, 30, 40], dtype=float)
    rows = []
    rng = np.random.default_rng(0)
    for zr in ratios:
        Z = zr * B
        X = np.stack([gx.ravel() * Z, gy.ravel() * Z, np.full(gx.size, Z)], axis=1)  # grid in camera 1's view
        Zs = mc_calibration_depth(L.K, L.dist, L.cov[:8, :8], R.K, R.dist, R.cov[:8, :8], st.R, st.T, st.cov_RT,
                                  X, n_samples=1500, rng=rng)
        rel = (Zs - Z) / Z
        rows.append({"Z_over_B": float(zr), "calib_rel_std_pct": float(100 * rel.std(axis=0).mean()),
                     "calib_rel_bias_pct": float(100 * rel.mean()),
                     "matching_rel_std_pct": float(100 * zr * sigma_d_px / f)})
    for r in rows:
        r["total_rel_std_pct"] = float(np.hypot(r["calib_rel_std_pct"], r["matching_rel_std_pct"]))
    return {"baseline_squares": B, "focal_px": f, "sigma_d_px": sigma_d_px, "rows": rows,
            "note": "relative pose covariance is conditional on fixed intrinsics (two-stage calibration)"}


def figures(mid, example, rig):
    style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    ax = axes[0]
    x = np.array([b["sens_mid"] for b in mid["bins"]])
    y = np.array([b["sigma_z_mm"] for b in mid["bins"]])
    ax.plot(x, y, "o", color=C1, label="robust σ of depth error, 12 quantile bins")
    xx = np.linspace(0, x.max() * 1.05, 50)
    ax.plot(xx, mid["fitted_slope_px"] * xx, "-", color=C2,
            label=f"σ_Z = σ_d·Z²/(fB), fitted σ_d = {mid['fitted_slope_px']:.3f} px (R² {mid['fit_r2']:.3f})")
    ax.plot(xx, mid["pooled_sigma_d_px"] * xx, "--", color=INK2, lw=1.2,
            label=f"same law with σ_d measured on disparities = {mid['pooled_sigma_d_px']:.3f} px")
    ax.set_xlabel("depth sensitivity Z²/(fB)  (mm per px of disparity)")
    ax.set_ylabel("depth error σ (mm)")
    ax.set_title("15 Middlebury scenes: depth noise follows the stereo error law")
    ax.legend(loc="upper left", fontsize=8)
    ax = axes[1]
    r = rig["rows"]
    zr = [v["Z_over_B"] for v in r]
    ax.plot(zr, [v["calib_rel_std_pct"] for v in r], "-o", color=C1, label="calibration covariance (Monte Carlo)")
    ax.plot(zr, [v["matching_rel_std_pct"] for v in r], "-s", color=C2,
            label=f"matching noise σ_d = {rig['sigma_d_px']:.2f} px")
    ax.plot(zr, [v["total_rel_std_pct"] for v in r], "-^", color=C3, label="combined (root-sum-square)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("depth / baseline  (Z / B)")
    ax.set_ylabel("1σ relative depth error (%)")
    ax.set_title("Uncertainty budget of our calibrated rig")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "metrology_depth_law_budget.png")
    plt.close(fig)


def main():
    t0 = time.perf_counter()
    mid, example = middlebury_depth()
    print({k: v for k, v in mid.items() if k not in ("per_scene", "bins")})
    for s in mid["per_scene"]:
        print(s)
    rig = rig_budget(mid["pooled_sigma_d_px"])
    for r in rig["rows"]:
        print(r)
    figures(mid, example, rig)
    save_json("metrology", {"middlebury": mid, "rig_budget": rig, "machine": machine(),
                            "wall_time_s": time.perf_counter() - t0})


if __name__ == "__main__":
    main()
