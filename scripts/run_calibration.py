"""Calibration experiments.

A. Synthetic ground-truth sweep: error of the recovered intrinsics vs number of views and corner noise, and a
   check that the Gauss-Newton covariance predicts the observed scatter (z-scores ~ N(0, 1)).
B. Real images (OpenCV sample stereo chessboard set): per-camera calibration and stereo extrinsics, compared with
   cv2.calibrateCamera / cv2.stereoCalibrate on the same corners.
C. Leave-one-pair-out metrology: calibrate on 12 pairs, rectify + triangulate the board in the held-out pair,
   and measure the known square pitch (1 square) and the board flatness.
"""

from __future__ import annotations

import time

import cv2
import matplotlib.pyplot as plt
import numpy as np
from _common import C1, C2, C3, FIG, INK2, RAW, machine, save_json, style

from stereo3d.calib.detect import detect_folder
from stereo3d.calib.stereo import stereo_calibrate
from stereo3d.calib.synthetic import board_points, default_camera, random_views
from stereo3d.calib.zhang import calibrate_camera
from stereo3d.rectify import rectify_calibrated, rectify_maps, rectify_points_calibrated, remap

PATTERN = (9, 6)


def synthetic_sweep(trials: int = 40, seed: int = 0) -> dict:
    cam = default_camera()
    obj = board_points()
    rng = np.random.default_rng(seed)
    gt = np.array([cam.K[0, 0], cam.K[1, 1], cam.K[0, 2], cam.K[1, 2], cam.dist[0], cam.dist[1]])
    rows = []
    for n_views in (3, 4, 5, 7, 10, 15, 20):
        for noise in (0.1, 0.25, 0.5, 1.0):
            for _ in range(trials):
                objs, imgs, _ = random_views(cam, obj, n_views, noise, rng)
                r = calibrate_camera(objs, imgs)
                est = np.array([r.K[0, 0], r.K[1, 1], r.K[0, 2], r.K[1, 2], r.dist[0], r.dist[1]])
                rows.append({"n_views": n_views, "noise": noise, "err": (est - gt).tolist(),
                             "std": r.intrinsic_std[:6].tolist(), "rms": r.rms, "iters": r.n_iter})
    # summary per cell
    summary = []
    for n_views in sorted({r["n_views"] for r in rows}):
        for noise in sorted({r["noise"] for r in rows}):
            cell = [r for r in rows if r["n_views"] == n_views and r["noise"] == noise]
            err = np.array([c["err"] for c in cell])
            std = np.array([c["std"] for c in cell])
            z = err / std
            summary.append({
                "n_views": n_views, "noise": noise,
                "fx_rel_err_median_pct": float(100 * np.median(np.abs(err[:, 0])) / gt[0]),
                "cx_abs_err_median_px": float(np.median(np.abs(err[:, 2]))),
                "fx_empirical_std": float(err[:, 0].std(ddof=1)),
                "fx_predicted_std_mean": float(std[:, 0].mean()),
                "z_std_fx": float(z[:, 0].std(ddof=1)),
                "coverage_2sigma_all_pct": float(100 * np.mean(np.abs(z[:, :4]) < 2)),
            })
    allz = np.array([np.array(r["err"]) / np.array(r["std"]) for r in rows])
    return {"rows": rows, "summary": summary,
            "pooled": {"z_std_per_param": allz.std(axis=0, ddof=1).tolist(),
                       "coverage_2sigma_pct": float(100 * np.mean(np.abs(allz[:, :4]) < 2)),
                       "n_calibrations": len(rows), "params": ["fx", "fy", "cx", "cy", "k1", "k2"]}}


def opencv_calib(objs, imgs, size):
    flags = cv2.CALIB_FIX_K3
    t0 = time.perf_counter()
    rms, K, d, _, _ = cv2.calibrateCamera([o.astype(np.float32) for o in objs],
                                          [i.astype(np.float32).reshape(-1, 1, 2) for i in imgs], size, None, None,
                                          flags=flags)
    return rms, K, d.ravel(), time.perf_counter() - t0


def real_images() -> dict:
    folder = RAW / "opencv_stereo"
    ids = sorted({p.stem[-2:] for p in folder.glob("left*.jpg")})
    objL, imgL, usedL, size = detect_folder([folder / f"left{i}.jpg" for i in ids], PATTERN)
    objR, imgR, usedR, _ = detect_folder([folder / f"right{i}.jpg" for i in ids], PATTERN)
    out = {"image_size": size, "pattern": PATTERN, "n_left": len(usedL), "n_right": len(usedR)}
    cams = {}
    for name, objs, imgs in (("left", objL, imgL), ("right", objR, imgR)):
        t0 = time.perf_counter()
        r = calibrate_camera(objs, imgs)
        t_ours = time.perf_counter() - t0
        rms_cv, K_cv, d_cv, t_cv = opencv_calib(objs, imgs, size)
        cams[name] = r
        out[name] = {"ours": {**r.summary(), "iters": r.n_iter, "time_s": t_ours,
                              "K_init": r.K_init.tolist()},
                     "opencv": {"rms_px": rms_cv, "fx": K_cv[0, 0], "fy": K_cv[1, 1], "cx": K_cv[0, 2],
                                "cy": K_cv[1, 2], "k1": d_cv[0], "k2": d_cv[1], "p1": d_cv[2], "p2": d_cv[3],
                                "time_s": t_cv}}
    # stereo: pairs where both sides were detected
    lk = {p.stem[-2:]: i for i, p in enumerate(usedL)}
    rk = {p.stem[-2:]: i for i, p in enumerate(usedR)}
    common = sorted(set(lk) & set(rk))
    obj = [objL[lk[k]] for k in common]
    uL = [imgL[lk[k]] for k in common]
    uR = [imgR[rk[k]] for k in common]
    L, R = cams["left"], cams["right"]
    st = stereo_calibrate(obj, uL, uR, L.K, L.dist, R.K, R.dist)
    rms_cv, *_rest, R_cv, T_cv, E_cv, F_cv = cv2.stereoCalibrate(
        [o.astype(np.float32) for o in obj], [u.astype(np.float32).reshape(-1, 1, 2) for u in uL],
        [u.astype(np.float32).reshape(-1, 1, 2) for u in uR], L.K, L.dist, R.K, R.dist, size,
        flags=cv2.CALIB_FIX_INTRINSIC)
    ang = np.degrees(np.arccos(np.clip((np.trace(st.R.T @ R_cv) - 1) / 2, -1, 1)))
    out["stereo"] = {"pairs": common, "ours": {"rms_px": st.rms, "T": st.T, "T_std": st.T_std,
                                                "rvec_std_deg": np.degrees(st.rvec_std), "baseline": st.baseline,
                                                "iters": st.n_iter},
                     "opencv": {"rms_px": rms_cv, "T": T_cv.ravel(), "baseline": float(np.linalg.norm(T_cv))},
                     "rotation_diff_deg": float(ang), "T_diff": float(np.linalg.norm(st.T - T_cv.ravel()))}
    return out, (obj, uL, uR, common, size, cams, st)


def leave_one_out(obj, uL, uR, common, size) -> dict:
    folds = []
    for k in range(len(common)):
        tr = [i for i in range(len(common)) if i != k]
        L = calibrate_camera([obj[i] for i in tr], [uL[i] for i in tr])
        R = calibrate_camera([obj[i] for i in tr], [uR[i] for i in tr])
        st = stereo_calibrate([obj[i] for i in tr], [uL[i] for i in tr], [uR[i] for i in tr],
                              L.K, L.dist, R.K, R.dist)
        rect = rectify_calibrated(L.K, L.dist, R.K, R.dist, st.R, st.T, size)
        pl = rectify_points_calibrated(L.K, L.dist, rect.R1, rect.K1, uL[k])
        pr = rectify_points_calibrated(R.K, R.dist, rect.R2, rect.K2, uR[k])
        dy = pl[:, 1] - pr[:, 1]
        d = pl[:, 0] - pr[:, 0]
        f, B = rect.focal, rect.baseline
        Z = f * B / (d + rect.doffs)
        X = (pl[:, 0] - rect.K1[0, 2]) * Z / f
        Y = (0.5 * (pl[:, 1] + pr[:, 1]) - rect.K1[1, 2]) * Z / f
        P = np.stack([X, Y, Z], axis=1).reshape(PATTERN[1], PATTERN[0], 3)
        sx = np.linalg.norm(np.diff(P, axis=1), axis=2).ravel()
        sy = np.linalg.norm(np.diff(P, axis=0), axis=2).ravel()
        spacing = np.concatenate([sx, sy])
        Q = P.reshape(-1, 3)
        c = Q.mean(axis=0)
        _, _, Vt = np.linalg.svd(Q - c)
        flat = np.abs((Q - c) @ Vt[-1])
        folds.append({"pair": common[k], "mean_depth_sq": float(Z.mean()), "depth_over_baseline": float(Z.mean() / B),
                      "spacing_mean_sq": float(spacing.mean()), "spacing_std_sq": float(spacing.std(ddof=1)),
                      "spacing_err_pct": float(100 * (spacing.mean() - 1.0)),
                      "flatness_rms_sq": float(np.sqrt(np.mean(flat**2))),
                      "dy_rms_px": float(np.sqrt(np.mean(dy**2))), "baseline_sq": B})
    errs = np.array([f["spacing_err_pct"] for f in folds])
    return {"folds": folds, "spacing_err_pct_mean": float(errs.mean()), "spacing_err_pct_abs_max": float(np.abs(errs).max()),
            "spacing_cv_pct_mean": float(np.mean([100 * f["spacing_std_sq"] / f["spacing_mean_sq"] for f in folds])),
            "dy_rms_px_mean": float(np.mean([f["dy_rms_px"] for f in folds])),
            "flatness_rms_sq_mean": float(np.mean([f["flatness_rms_sq"] for f in folds]))}


def figures(syn: dict, real: dict, loo: dict, ctx):
    style()
    # --- synthetic sweep -------------------------------------------------------------------------------------
    s = syn["summary"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    ax = axes[0]
    for noise, col, mk in ((0.1, C1, "o"), (0.5, C2, "s"), (1.0, C3, "^")):
        pts = sorted((r["n_views"], r["fx_rel_err_median_pct"]) for r in s if r["noise"] == noise)
        x, y = zip(*pts)
        ax.plot(x, y, marker=mk, color=col, label=f"{noise:g} px corner noise")
    ax.set_yscale("log")
    ax.set_xlabel("number of board views")
    ax.set_ylabel("median |fx error| (% of fx)")
    ax.set_title("Zhang calibration on synthetic ground truth")
    ax.legend()
    ax = axes[1]
    emp = np.array([r["fx_empirical_std"] for r in s])
    pred = np.array([r["fx_predicted_std_mean"] for r in s])
    ax.loglog(pred, emp, "o", color=C1, alpha=0.85, label="one (views, noise) cell")
    lim = [min(pred.min(), emp.min()) * 0.7, max(pred.max(), emp.max()) * 1.4]
    ax.plot(lim, lim, "--", color=INK2, lw=1.2, label="y = x")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("predicted 1σ of fx from (JᵀJ)⁻¹σ² (px)")
    ax.set_ylabel("observed std of fx error (px)")
    cov = syn["pooled"]["coverage_2sigma_pct"]
    ax.set_title(f"Covariance is calibrated: ±2σ covers {cov:.1f}% (ideal 95.4%)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "calib_synthetic_sweep.png")
    plt.close(fig)

    # --- rectified OpenCV sample pair -----------------------------------------------------------------------
    obj, uL, uR, common, size, cams, st = ctx
    L, R = cams["left"], cams["right"]
    rect = rectify_calibrated(L.K, L.dist, R.K, R.dist, st.R, st.T, size)
    k = common[min(3, len(common) - 1)]
    il = cv2.imread(str(RAW / "opencv_stereo" / f"left{k}.jpg"), cv2.IMREAD_GRAYSCALE)
    ir = cv2.imread(str(RAW / "opencv_stereo" / f"right{k}.jpg"), cv2.IMREAD_GRAYSCALE)
    rl = remap(il, rectify_maps(L.K, L.dist, rect.R1, rect.K1, size))
    rr = remap(ir, rectify_maps(R.K, R.dist, rect.R2, rect.K2, size))
    fig, axes = plt.subplots(2, 1, figsize=(8, 6.2))
    for ax, a, b, title in ((axes[0], il, ir, "input pair (left | right)"),
                            (axes[1], rl, rr, "after our calibration + rectification: rows line up")):
        ax.imshow(np.hstack([a, b]), cmap="gray")
        for yy in np.linspace(40, size[1] - 40, 9):
            ax.axhline(yy, color=C2, lw=0.8)
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(FIG / "calib_rectified_pair.png")
    plt.close(fig)

    # --- leave-one-out metrology ------------------------------------------------------------------------------
    f = loo["folds"]
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    x = [r["depth_over_baseline"] for r in f]
    y = [r["spacing_err_pct"] for r in f]
    e = [100 * r["spacing_std_sq"] / r["spacing_mean_sq"] / np.sqrt(2 * PATTERN[0] * PATTERN[1]) for r in f]
    ax.errorbar(x, y, yerr=e, fmt="o", color=C1, capsize=3)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xlabel("board depth / baseline (Z / B)")
    ax.set_ylabel("measured square pitch error (%)")
    ax.set_title("Held-out stereo pairs: measuring a known length (1 square)")
    fig.tight_layout()
    fig.savefig(FIG / "calib_loo_pitch.png")
    plt.close(fig)


def main():
    t0 = time.perf_counter()
    syn = synthetic_sweep()
    real, ctx = real_images()
    loo = leave_one_out(*ctx[:5])
    figures(syn, real, loo, ctx)
    save_json("calibration", {"synthetic_summary": syn["summary"], "synthetic_pooled": syn["pooled"],
                              "real": real, "leave_one_out": loo, "machine": machine(),
                              "wall_time_s": time.perf_counter() - t0})
    print("pooled:", syn["pooled"])
    for cam in ("left", "right"):
        print(cam, {k: round(v, 4) for k, v in real[cam]["ours"].items() if isinstance(v, float)})
        print("   cv", {k: round(float(v), 4) for k, v in real[cam]["opencv"].items()})
    print("stereo", real["stereo"]["ours"]["rms_px"], real["stereo"]["opencv"]["rms_px"],
          real["stereo"]["rotation_diff_deg"], real["stereo"]["T_diff"])
    print("loo", {k: v for k, v in loo.items() if k != "folds"})
    print("time", time.perf_counter() - t0)


if __name__ == "__main__":
    main()
