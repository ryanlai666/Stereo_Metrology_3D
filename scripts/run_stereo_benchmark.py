"""Disparity benchmark on the 15 Middlebury MiddEval3 training pairs.

Methods (identical census window and penalties where applicable, parameters fixed a priori, not tuned):
  * BM       : census cost, 9x9 box aggregation, winner-takes-all, L-R check (NumPy)
  * SGM-py   : NumPy reference SGM (8 paths)
  * SGM-cpp  : C++/OpenMP/AVX2 SGM, bit-identical to SGM-py
  * OpenCV   : cv2.StereoSGBM (8-path HH mode, block 5, P1 = 8*25, P2 = 32*25, L-R check 1)
Errors are measured on non-occluded pixels at the evaluated resolution after background hole filling.
"""

from __future__ import annotations

import time

import cv2
import matplotlib.pyplot as plt
import numpy as np
from _common import C1, C2, C3, FIG, INK2, N_THREADS, RAW, machine, save_json, style

from stereo3d.stereo.middlebury import disparity_metrics, fill_invalid, load_scene
from stereo3d.stereo.sgm import SGMParams, block_matching, sgm

try:
    from stereo3d import stereo3d_cpp as cpp
except ImportError as e:  # pragma: no cover
    raise SystemExit("build the C++ module first: cpp\\build.bat") from e

ROOTS = {"Q": RAW / "middlebury" / "MiddEval3" / "trainingQ", "H": RAW / "middlebury" / "MiddEval3" / "trainingH"}


def n_disp(scene) -> int:
    return int(np.ceil(scene.calib.ndisp / 16) * 16)


def run_cpp(s, D, threads, repeats=3):
    best, out = 1e9, None
    for _ in range(repeats):
        t0 = time.perf_counter()
        d, tim = cpp.match(s.left, s.right, max_disp=D, n_threads=threads)
        dt = time.perf_counter() - t0
        if dt < best:
            best, out, best_tim = dt, d, tim
    return out, best, best_tim


def run_opencv(s, D, threads, repeats=3):
    cv2.setNumThreads(threads)
    sg = cv2.StereoSGBM_create(minDisparity=0, numDisparities=D, blockSize=5, P1=8 * 25, P2=32 * 25,
                               disp12MaxDiff=1, uniquenessRatio=10, speckleWindowSize=0,
                               mode=cv2.STEREO_SGBM_MODE_HH)
    best, out = 1e9, None
    for _ in range(repeats):
        t0 = time.perf_counter()
        d = sg.compute(s.left, s.right)
        dt = time.perf_counter() - t0
        if dt < best:
            best, out = dt, d
    d = out.astype(np.float32) / 16.0
    d[out < 0] = -1.0
    return d, best


def main():
    rows = []
    for res in ("Q", "H"):
        scenes = sorted(p.name for p in ROOTS[res].iterdir() if p.is_dir())
        for name in scenes:
            s = load_scene(ROOTS[res] / name)
            D = n_disp(s)
            p = SGMParams(max_disp=D)
            entry = {"res": res, "scene": name, "size": list(s.left.shape), "D": D}
            d_cpp, t1, tim1 = run_cpp(s, D, 1)
            _, t4, tim4 = run_cpp(s, D, N_THREADS)
            entry["sgm_cpp"] = {**disparity_metrics(d_cpp, s.gt, s.nocc), "time_1t": t1, "time_mt": t4,
                                "stages_1t_ms": tim1, "stages_mt_ms": tim4}
            d_cv, c1 = run_opencv(s, D, 1)
            _, c4 = run_opencv(s, D, N_THREADS)
            entry["opencv_sgbm"] = {**disparity_metrics(d_cv, s.gt, s.nocc), "time_1t": c1, "time_mt": c4}
            if res == "Q":
                t0 = time.perf_counter()
                d_py = sgm(s.left, s.right, p)
                entry["sgm_py"] = {**disparity_metrics(d_py, s.gt, s.nocc), "time_1t": time.perf_counter() - t0,
                                   "identical_to_cpp": bool(np.array_equal(d_py, d_cpp))}
                t0 = time.perf_counter()
                d_bm = block_matching(s.left, s.right, p)
                entry["bm"] = {**disparity_metrics(d_bm, s.gt, s.nocc), "time_1t": time.perf_counter() - t0}
            rows.append(entry)
            msg = f"{res} {name:12s} D={D:3d} cpp bad2={entry['sgm_cpp']['bad2']:.2f} t1={t1:.3f} t{N_THREADS}={t4:.3f}"
            msg += f" | cv bad2={entry['opencv_sgbm']['bad2']:.2f} t1={c1:.3f}"
            if res == "Q":
                msg += f" | py t={entry['sgm_py']['time_1t']:.2f} same={entry['sgm_py']['identical_to_cpp']}"
                msg += f" | bm bad2={entry['bm']['bad2']:.2f}"
            print(msg, flush=True)

    summary = {}
    for res in ("Q", "H"):
        rr = [r for r in rows if r["res"] == res]
        methods = ["bm", "sgm_py", "sgm_cpp", "opencv_sgbm"] if res == "Q" else ["sgm_cpp", "opencv_sgbm"]
        summary[res] = {}
        for m in methods:
            agg = {k: float(np.mean([r[m][k] for r in rr])) for k in ("bad0.5", "bad1", "bad2", "bad4", "avgerr",
                                                                     "rms", "density")}
            agg["time_1t_total"] = float(np.sum([r[m]["time_1t"] for r in rr]))
            if "time_mt" in rr[0][m]:
                agg["time_mt_total"] = float(np.sum([r[m]["time_mt"] for r in rr]))
            summary[res][m] = agg
        mp = float(np.sum([np.prod(r["size"]) * r["D"] for r in rr]) / 1e6)
        summary[res]["mega_pixel_disparities"] = mp
        if res == "Q":
            summary[res]["speedup_cpp_vs_py_1t"] = summary[res]["sgm_py"]["time_1t_total"] / summary[res]["sgm_cpp"][
                "time_1t_total"]
            summary[res]["speedup_cpp_vs_py_mt"] = summary[res]["sgm_py"]["time_1t_total"] / summary[res]["sgm_cpp"][
                "time_mt_total"]
            summary[res]["all_identical"] = all(r["sgm_py"]["identical_to_cpp"] for r in rr)
    save_json("stereo_benchmark", {"rows": rows, "summary": summary, "machine": machine(),
                                   "params": vars(SGMParams()), "threads": N_THREADS})
    print(summary)
    figures(rows, summary)


def qualitative(name="Adirondack"):
    s = load_scene(ROOTS["Q"] / name)
    d, _ = cpp.match(s.left, s.right, max_disp=n_disp(s), n_threads=N_THREADS)
    return {"rgb": s.left_rgb, "gt": s.gt, "nocc": s.nocc, "ours": d}


def figures(rows, summary):
    style()
    # (1) qualitative panel
    k = qualitative("Adirondack")
    vmax = float(np.nanmax(np.where(np.isfinite(k["gt"]), k["gt"], np.nan)))
    fig, axes = plt.subplots(1, 4, figsize=(13, 2.9))
    panels = [(k["rgb"], "left image", None), (np.where(np.isfinite(k["gt"]), k["gt"], 0), "ground truth", "magma"),
              (fill_invalid(k["ours"]), "ours: census SGM (C++)", "magma"),
              (np.where(k["nocc"], np.abs(fill_invalid(k["ours"]) - k["gt"]) > 2, 0), "ours: error > 2 px (non-occl.)",
               "Greys")]
    for ax, (img, title, cmap) in zip(axes, panels):
        if cmap is None:
            ax.imshow(img)
        elif cmap == "Greys":
            ax.imshow(img, cmap=cmap, vmin=0, vmax=1)
        else:
            ax.imshow(img, cmap=cmap, vmin=0, vmax=vmax)
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(FIG / "stereo_qualitative.png")
    plt.close(fig)

    # (2) accuracy per scene at Q: bad-2 for the three distinct methods (SGM py == cpp)
    rq = [r for r in rows if r["res"] == "Q"]
    names = [r["scene"] for r in rq]
    x = np.arange(len(names))
    w = 0.27
    fig, ax = plt.subplots(figsize=(11, 3.8))
    for i, (m, col, lab) in enumerate((("bm", C3, "census block matching"), ("opencv_sgbm", C2, "OpenCV StereoSGBM"),
                                       ("sgm_cpp", C1, "ours: census SGM"))):
        ax.bar(x + (i - 1) * w, [r[m]["bad2"] for r in rq], w * 0.92, color=col,
               label=f"{lab} (mean {summary['Q'][m]['bad2']:.1f}%)")
    ax.set_xticks(x, names, rotation=35, ha="right")
    ax.set_ylabel("bad-2.0 (% non-occluded px)")
    ax.set_title("MiddEval3 training set, quarter resolution: pixels with |error| > 2 px")
    ax.legend(ncols=3, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "stereo_bad2_per_scene.png")
    plt.close(fig)

    # (3) runtime
    sq = summary["Q"]
    labels = ["NumPy SGM\n(1 thread)", "C++ SGM\n(1 thread)", f"C++ SGM\n({N_THREADS} threads)",
              "OpenCV SGBM\n(1 thread)", f"OpenCV SGBM\n({N_THREADS} threads)"]
    vals = [sq["sgm_py"]["time_1t_total"], sq["sgm_cpp"]["time_1t_total"], sq["sgm_cpp"]["time_mt_total"],
            sq["opencv_sgbm"]["time_1t_total"], sq["opencv_sgbm"]["time_mt_total"]]
    cols = ["#84b9f3", C1, C1, C2, C2]
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    bars = ax.barh(labels[::-1], vals[::-1], color=cols[::-1], height=0.6)
    for b, v in zip(bars, vals[::-1]):
        ax.text(v, b.get_y() + b.get_height() / 2, f"  {v:.2f} s", va="center", fontsize=9, color=INK2)
    ax.set_xlabel("total time for 15 quarter-resolution pairs (s)")
    ax.set_title(f"C++ SGM is {sq['speedup_cpp_vs_py_1t']:.1f}x faster than NumPy on 1 thread "
                 f"(identical output)")
    ax.set_xlim(0, max(vals) * 1.18)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(FIG / "stereo_runtime.png")
    plt.close(fig)


if __name__ == "__main__":
    import json
    import sys

    from _common import RES

    if "--figures-only" in sys.argv:
        data = json.loads((RES / "stereo_benchmark.json").read_text())
        figures(data["rows"], data["summary"])
    else:
        main()
