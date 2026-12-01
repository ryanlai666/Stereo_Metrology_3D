# stereo3d

Camera calibration, stereo rectification, semi-global matching, bundle adjustment and depth metrology,
implemented from first principles in NumPy/SciPy, with a C++ core for semi-global matching. Each part is
benchmarked against OpenCV or SciPy on public datasets.

OpenCV is used only for chessboard corner detection, for SIFT matches in the rectification experiment, and as a
baseline. Everything after that (homographies, intrinsics, distortion, extrinsics, fundamental matrices,
rectifying transforms, matching costs, aggregation, bundle adjustment) is implemented in this repository.

![SGM disparity maps on Middlebury](figures/stereo_qualitative.png)

## What is implemented

| Module | Contents | Reference |
|---|---|---|
| `calib/zhang.py` | Planar calibration: normalized-DLT homographies, closed-form intrinsics, linear radial distortion, Levenberg-Marquardt refinement, parameter covariance | Zhang, PAMI 2000 |
| `calib/stereo.py` | Stereo extrinsics (R, T), minimizing reprojection error in both images with the intrinsics fixed | |
| `epipolar.py` | Normalized 8-point, RANSAC fundamental matrix, Sampson distance, essential-matrix decomposition, DLT triangulation | Hartley & Zisserman, *MVG* |
| `rectify.py` | Calibrated rectification and uncalibrated (projective) rectification | Fusiello et al., MVA 2000; Hartley, IJCV 1999 |
| `stereo/sgm.py`, `cpp/` | Census cost, 8-path semi-global aggregation, left-right check, sub-pixel disparity. A NumPy reference plus a C++ / OpenMP / AVX2 version (pybind11) whose output is bit-identical to it | Hirschmüller, PAMI 2008 |
| `ba/bal.py` | Sparse bundle adjustment: Levenberg-Marquardt with a Schur complement on the camera block | Agarwal et al., ECCV 2010 |
| `metrology.py` | Depth from disparity, first-order depth error σ_Z = Z² σ_d / (f B), Monte Carlo propagation of the calibration covariance to depth | |
| `lm.py`, `geometry.py` | Dense Levenberg-Marquardt with Marquardt scaling; projective geometry and Brown-Conrady distortion | |

## Results

The numbers below are taken from `results/*.json`. They were produced by the scripts in `scripts/` on Windows 11
with Python 3.12 and 4 threads on an Intel CPU.

### Calibration

On the OpenCV sample stereo set (13 chessboard pairs, 640×480):

- **Agreement with OpenCV.** On the same detected corners, the RMS reprojection error is 0.409 px (left),
  0.459 px (right) and 0.448 px (stereo), equal to `cv2.calibrateCamera` / `cv2.stereoCalibrate` to more than
  10 significant digits. The relative rotation differs from OpenCV's by 9 × 10⁻⁶ degrees.
- **Leave-one-pair-out metrology.** Calibrate on 12 pairs, then rectify and triangulate the board in the
  held-out pair and measure its known square pitch. The mean pitch error over the 13 folds is 0.12 %, the worst
  fold is 1.0 %, and the board's RMS deviation from a plane is 0.017 squares. The boards are 3.3 to 4.9
  baselines from the cameras. The board's square size is not published, so lengths are in board squares.
- **Uncertainty is calibrated.** Across 1,120 synthetic calibrations with known ground truth, the z-scores
  of fx, fy, cx, cy, k1 and k2 have standard deviations of 0.99 to 1.06, and 95.5 % of the estimates fall
  within the predicted 2σ interval.

![Leave-one-out square pitch](figures/calib_loo_pitch.png)

### Uncalibrated rectification

The three Middlebury 2014 "imperfect" scenes. Both methods start from the same SIFT matches. Scoring uses
300,000 dense ground-truth correspondences per scene, not the matches used for fitting. The table gives the
RMS residual vertical disparity in pixels (lower is better):

| Scene | Before rectification | Ours (8-point RANSAC + Hartley) | OpenCV (`findFundamentalMat` + `stereoRectifyUncalibrated`) |
|---|---:|---:|---:|
| Adirondack | 0.86 | **0.34** | 1.30 |
| Motorcycle | 0.94 | **0.34** | 0.88 |
| Piano | 0.54 | **0.22** | 1.07 |

![Residual vertical disparity maps](figures/rectification_dy_map.png)

### Stereo matching

The 15 Middlebury MiddEval3 training pairs at quarter (Q) and half (H) resolution. Errors are measured on
non-occluded pixels and averaged over the 15 pairs. Parameters were fixed in advance, not tuned on these pairs.
Times are totals for all 15 pairs on one thread, with 4-thread times in parentheses.

| Method | bad 2px, Q | avg err, Q | time, Q | bad 2px, H | avg err, H | time, H |
|---|---:|---:|---:|---:|---:|---:|
| SGM, C++ (ours) | **11.9 %** | **1.68 px** | 3.15 s (1.66 s) | **17.5 %** | **3.24 px** | 21.3 s (12.2 s) |
| SGM, NumPy (ours) | 11.9 % | 1.68 px | 35.4 s | | | |
| Block matching, NumPy (ours) | 16.4 % | 2.62 px | 21.8 s | | | |
| OpenCV `StereoSGBM` | 17.4 % | 3.01 px | 1.54 s (1.54 s) | 22.9 % | 6.47 px | 13.3 s (13.1 s) |

The C++ and NumPy SGM give identical disparities on every pair. The C++ version is 11× faster on one thread and
21× faster on 4 threads. On 4 threads it runs at about the speed of OpenCV's SGBM.

![bad-2px error per scene](figures/stereo_bad2_per_scene.png)

### Bundle adjustment

Three problems from Bundle Adjustment in the Large (BAL), compared with `scipy.optimize.least_squares` (TRF
with a sparse finite-difference Jacobian). Both minimize the same squared reprojection error with the same
relative tolerance (1e-6).

| Problem | Cameras | Points | Observations | Initial RMS | Ours: RMS, time | SciPy: RMS, time | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ladybug-49 | 49 | 7,776 | 31,843 | 7.31 px | 0.915 px, 7.1 s | 0.917 px, 135 s* | 19× |
| Trafalgar-21 | 21 | 11,315 | 36,455 | 15.56 px | 1.291 px, 1.9 s | 1.291 px, 21.2 s | 11× |
| Dubrovnik-16 | 16 | 22,106 | 83,718 | 10.00 px | 0.656 px, 4.4 s | 0.656 px, 22.0 s | 5× |

\* SciPy stopped at its 200-evaluation limit on Ladybug-49.

![Bundle adjustment convergence](figures/ba_convergence.png)

### Depth metrology

`scripts/run_metrology.py` checks that SGM depth errors on Middlebury follow σ_Z = σ_d Z² / (f B). It also
builds a depth-uncertainty budget for the calibrated rig, comparing the calibration term (by Monte Carlo) with
the matching-noise term. Its results are not yet included in this repository.

## Getting started

You need Python 3.11 or newer. To build the C++ extension, you also need a C++20 compiler and CMake 3.24 or newer.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev,build]"
```

Build the C++ SGM module and run its GoogleTest suite. The build copies `stereo3d_cpp` into `src/stereo3d/`,
so it imports as `from stereo3d import stereo3d_cpp`.

```bash
# Linux / macOS
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE=$(which python)
cmake --build cpp/build --parallel
ctest --test-dir cpp/build --output-on-failure
```

```bat
:: Windows: Visual Studio 2022 and the project's .venv
:: (set STEREO3D_VCVARS if vcvars64.bat is not in the default location)
cpp\build.bat
```

Download the public datasets (about 0.45 GB, unpacked to about 1 GB in `data/raw/`). See [DATA.md](DATA.md)
for sources, checksums, licenses and citations.

```bash
bash scripts/download_data.sh
```

## Reproducing the results

| Script | Data | Writes |
|---|---|---|
| `python scripts/run_calibration.py` | OpenCV stereo set | `results/calibration.json`, `figures/calib_*.png` |
| `python scripts/run_rectification.py` | Middlebury 2014 imperfect scenes | `results/rectification.json`, `figures/rectification_*.png` |
| `python scripts/run_stereo_benchmark.py` | MiddEval3 + C++ module | `results/stereo_benchmark.json`, `figures/stereo_*.png` |
| `python scripts/run_ba.py` | BAL problems | `results/bundle_adjustment.json`, `figures/ba_convergence.png` |
| `python scripts/run_metrology.py` | MiddEval3, OpenCV stereo set + C++ module | `results/metrology.json`, `figures/metrology_depth_law_budget.png` |

Scripts use 4 threads by default; set `STEREO3D_THREADS` to change that.

## Tests

```bash
pytest
ruff check src tests scripts
```

Tests marked `ext` need the compiled C++ module, and tests marked `data` need the downloaded datasets. Each
skips itself when what it needs is missing. CI (`.github/workflows/ci.yml`) runs ruff, the C++ build with
GoogleTest, and pytest on Ubuntu.

## Layout

```
src/stereo3d/    Python package (calib/, stereo/, ba/, epipolar, rectify, metrology, lm, geometry)
cpp/             C++ SGM core, pybind11 bindings, GoogleTest suite
scripts/         experiment scripts and the data downloader
results/         benchmark outputs (JSON and logs)
figures/         plots generated by the scripts
tests/           pytest suite
```

## License

The code is under the MIT license, as declared in `pyproject.toml`. The datasets have their own terms; see
[DATA.md](DATA.md).
