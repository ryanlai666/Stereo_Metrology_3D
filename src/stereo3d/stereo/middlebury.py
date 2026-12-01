"""Middlebury stereo data I/O (PFM, calib.txt, masks) and the standard error metrics."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


def read_pfm(path: str | Path) -> np.ndarray:
    """Read a single-channel PFM. Unknown values (inf) are kept as inf."""
    with open(path, "rb") as f:
        header = f.readline().decode().strip()
        if header not in ("Pf", "PF"):
            raise ValueError(f"not a PFM file: {path}")
        w, h = map(int, f.readline().decode().split())
        scale = float(f.readline().decode().strip())
        endian = "<" if scale < 0 else ">"
        ch = 3 if header == "PF" else 1
        data = np.frombuffer(f.read(), dtype=endian + "f4", count=w * h * ch)
    img = data.reshape(h, w, ch) if ch == 3 else data.reshape(h, w)
    return np.flipud(img).astype(np.float32)  # PFM rows are stored bottom-to-top


def write_pfm(path: str | Path, img: np.ndarray) -> None:
    img = np.asarray(img, dtype="<f4")
    h, w = img.shape[:2]
    with open(path, "wb") as f:
        f.write(f"Pf\n{w} {h}\n-1\n".encode())
        f.write(np.flipud(img).tobytes())


@dataclass
class Calib:
    K0: np.ndarray
    K1: np.ndarray
    doffs: float
    baseline: float  # mm
    width: int
    height: int
    ndisp: int
    vmin: float | None = None
    vmax: float | None = None

    @property
    def focal(self) -> float:
        return float(self.K0[0, 0])


def _mat(s: str) -> np.ndarray:
    nums = [float(v) for v in re.split(r"[\s;\[\]]+", s.strip()) if v]
    return np.array(nums).reshape(3, 3)


def read_calib(path: str | Path) -> Calib:
    kv = {}
    for line in Path(path).read_text().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            kv[k.strip()] = v.strip()
    return Calib(
        K0=_mat(kv["cam0"]),
        K1=_mat(kv["cam1"]),
        doffs=float(kv["doffs"]),
        baseline=float(kv["baseline"]),
        width=int(kv["width"]),
        height=int(kv["height"]),
        ndisp=int(kv["ndisp"]),
        vmin=float(kv["vmin"]) if "vmin" in kv else None,
        vmax=float(kv["vmax"]) if "vmax" in kv else None,
    )


@dataclass
class Scene:
    name: str
    left: np.ndarray  # uint8 gray
    right: np.ndarray
    gt: np.ndarray  # float32, inf = unknown
    nocc: np.ndarray  # bool, non-occluded and GT known
    calib: Calib
    left_rgb: np.ndarray | None = None


def load_scene(folder: str | Path) -> Scene:
    folder = Path(folder)
    left_rgb = cv2.imread(str(folder / "im0.png"), cv2.IMREAD_COLOR)
    left = cv2.cvtColor(left_rgb, cv2.COLOR_BGR2GRAY)
    right = cv2.imread(str(folder / "im1.png"), cv2.IMREAD_GRAYSCALE)
    gt_path = folder / "disp0GT.pfm"
    if not gt_path.exists():
        gt_path = folder / "disp0.pfm"
    gt = read_pfm(gt_path)
    mask_path = folder / "mask0nocc.png"
    known = np.isfinite(gt)
    if mask_path.exists():
        nocc = (cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) == 255) & known
    else:
        nocc = known
    return Scene(folder.name, left, right, gt, nocc, read_calib(folder / "calib.txt"), left_rgb[:, :, ::-1])


def fill_invalid(disp: np.ndarray, invalid_value: float = -1.0) -> np.ndarray:
    """Background-favouring hole filling: min of the nearest valid value to the left and to the right."""
    d = disp.astype(np.float32).copy()
    bad = d <= invalid_value + 1e-6
    if not bad.any():
        return d
    H, W = d.shape
    idx = np.where(~bad, np.arange(W)[None, :], -1)
    left_idx = np.maximum.accumulate(idx, axis=1)
    idx_r = np.where(~bad, np.arange(W)[None, :], W)
    right_idx = np.minimum.accumulate(idx_r[:, ::-1], axis=1)[:, ::-1]
    rows = np.arange(H)[:, None].repeat(W, axis=1)
    lv = np.where(left_idx >= 0, d[rows, np.clip(left_idx, 0, W - 1)], np.inf)
    rv = np.where(right_idx < W, d[rows, np.clip(right_idx, 0, W - 1)], np.inf)
    fill = np.minimum(lv, rv)
    fill[~np.isfinite(fill)] = 0.0
    d[bad] = fill[bad]
    return d


def disparity_metrics(disp: np.ndarray, gt: np.ndarray, mask: np.ndarray, invalid_value: float = -1.0,
                      thresholds=(0.5, 1.0, 2.0, 4.0)) -> dict:
    """Errors on `mask` after background hole filling (Middlebury convention). Also reports density."""
    valid = disp > invalid_value + 1e-6
    filled = fill_invalid(disp, invalid_value)
    err = np.abs(filled[mask] - gt[mask])
    out = {f"bad{t:g}": float(100.0 * np.mean(err > t)) for t in thresholds}
    out["avgerr"] = float(err.mean())
    out["rms"] = float(np.sqrt(np.mean(err**2)))
    out["density"] = float(100.0 * valid[mask].mean())
    return out
