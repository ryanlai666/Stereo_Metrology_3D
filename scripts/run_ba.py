"""Bundle adjustment on three BAL problems: our Schur-complement LM vs scipy.optimize.least_squares (TRF with a
sparse finite-difference Jacobian). Same objective (plain squared reprojection error) and the same relative
cost-change tolerance (1e-6)."""

from __future__ import annotations

import time

import matplotlib.pyplot as plt
import numpy as np
from _common import C1, C2, FIG, RAW, machine, save_json, style

from stereo3d.ba.bal import bundle_adjust, load_bal, residuals

PROBLEMS = ["problem-49-7776-pre", "problem-21-11315-pre", "problem-16-22106-pre"]
LABELS = {"problem-49-7776-pre": "Ladybug-49", "problem-21-11315-pre": "Trafalgar-21",
          "problem-16-22106-pre": "Dubrovnik-16"}


def rms_from_cost(cost, m):
    return float(np.sqrt(2 * cost / m))


def scipy_with_trace(prob, ftol=1e-6, max_nfev=200):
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
    trace = []
    t0 = time.perf_counter()

    def fun(x):
        r = residuals(prob, x[: 9 * n_c].reshape(n_c, 9), x[9 * n_c :].reshape(n_p, 3))
        trace.append((time.perf_counter() - t0, 0.5 * float(r @ r)))
        return r

    x0 = np.hstack([prob.cameras.ravel(), prob.points.ravel()])
    out = least_squares(fun, x0, jac_sparsity=A, x_scale="jac", ftol=ftol, method="trf", max_nfev=max_nfev)
    wall = time.perf_counter() - t0
    return out, wall, trace


def main():
    rows, traces = [], {}
    for name in PROBLEMS:
        prob = load_bal(RAW / "bal" / f"{name}.txt.bz2")
        m = prob.n_obs
        ours = bundle_adjust(prob)
        out, wall, trace = scipy_with_trace(prob)
        row = {
            "problem": LABELS[name], "file": name, "cameras": prob.n_cameras, "points": prob.n_points,
            "observations": m, "parameters": 9 * prob.n_cameras + 3 * prob.n_points,
            "initial_rms_px": rms_from_cost(ours.cost_history[0], m),
            "ours": {"final_rms_px": ours.rms(prob), "final_cost": ours.cost_history[-1], "iterations": ours.n_iter,
                     "rejected_steps": ours.n_rejected, "time_s": ours.wall_time},
            "scipy_trf": {"final_rms_px": rms_from_cost(out.cost, m), "final_cost": float(out.cost),
                          "nfev": int(out.nfev), "njev": int(out.njev) if out.njev is not None else None,
                          "time_s": wall, "status": int(out.status)},
        }
        row["speedup"] = wall / ours.wall_time
        rows.append(row)
        traces[name] = {"ours": (ours.time_history, ours.cost_history), "scipy": trace, "m": m}
        print(row, flush=True)
    save_json("bundle_adjustment", {"rows": rows, "machine": machine(), "ftol": 1e-6})

    style()
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, name in zip(axes, PROBLEMS):
        tr = traces[name]
        m = tr["m"]
        t, c = tr["ours"]
        ax.plot(t, [rms_from_cost(v, m) for v in c], "-o", color=C1, ms=3.5, label="ours: LM + Schur, analytic J")
        st = np.array(tr["scipy"])
        best = np.minimum.accumulate(st[:, 1])
        ax.plot(st[:, 0], [rms_from_cost(v, m) for v in best], "-", color=C2, label="scipy TRF, sparse FD J")
        ax.set_yscale("log")
        ax.set_xscale("symlog", linthresh=0.5)
        ax.set_xlabel("wall time (s)")
        ax.set_ylabel("RMS reprojection error (px)")
        r = next(r for r in rows if r["file"] == name)
        ax.set_title(f"{LABELS[name]}: {r['cameras']} cams, {r['points']:,} pts")
        ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "ba_convergence.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
