import numpy as np

from stereo3d.calib.synthetic import default_camera
from stereo3d.geometry import rodrigues
from stereo3d.rectify import rectify_calibrated, rectify_points_calibrated
from stereo3d.stereo.middlebury import disparity_metrics, fill_invalid, read_pfm, write_pfm
from stereo3d.stereo.sgm import SGMParams, census, sgm


def _textured(h, w, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 256, size=(h // 2 + 1, w // 2 + 1)).astype(np.float32)
    import cv2

    img = cv2.resize(base, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(img, 0, 255).astype(np.uint8)


def test_census_bits():
    img = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], np.uint8)
    c = census(img, 3, 3)
    # centre 5: neighbours 1,2,3,4 are darker -> bits 0..3 set; 6..9 are brighter
    assert int(c[1, 1]) == 0b00001111


def test_sgm_fronto_parallel_plane():
    h, w, d_true = 60, 120, 7
    base = _textured(h, w + d_true)
    left = base[:, :w].copy()  # left(x) = base(x)
    right = base[:, d_true : d_true + w].copy()  # right(x - d) = base(x) = left(x)
    disp = sgm(left, right, SGMParams(max_disp=16, median=0))
    core = disp[5:-5, d_true + 10 : -10]
    # integer winner is exact; the parabola refinement adds the usual small pixel-locking bias
    assert np.mean(np.rint(core) == d_true) > 0.99
    assert np.mean(np.abs(core - d_true)) < 0.15


def test_pfm_roundtrip(tmp_path):
    a = np.random.default_rng(0).random((7, 5)).astype(np.float32)
    a[2, 3] = np.inf
    write_pfm(tmp_path / "a.pfm", a)
    b = read_pfm(tmp_path / "a.pfm")
    assert np.array_equal(a, b)


def test_fill_and_metrics():
    d = np.array([[5.0, -1.0, 7.0, -1.0]], np.float32)
    f = fill_invalid(d)
    assert f.tolist() == [[5.0, 5.0, 7.0, 7.0]]
    gt = np.array([[5.0, 5.0, 7.0, 8.0]], np.float32)
    m = disparity_metrics(d, gt, np.ones_like(gt, bool))
    assert m["bad0.5"] == 25.0 and m["density"] == 50.0


def test_calibrated_rectification_rows_align():
    cam = default_camera()
    R = rodrigues(np.array([0.02, -0.06, 0.01]))
    T = np.array([-100.0, 2.0, 4.0])
    rect = rectify_calibrated(cam.K, cam.dist, cam.K, cam.dist, R, T, (cam.width, cam.height))
    rng = np.random.default_rng(0)
    X = np.column_stack([rng.uniform(-200, 200, 100), rng.uniform(-150, 150, 100), rng.uniform(800, 2000, 100)])
    from stereo3d.geometry import project

    u1 = project(cam.K, np.eye(3), np.zeros(3), X, cam.dist)
    u2 = project(cam.K, R, T, X, cam.dist)
    r1 = rectify_points_calibrated(cam.K, cam.dist, rect.R1, rect.K1, u1)
    r2 = rectify_points_calibrated(cam.K, cam.dist, rect.R2, rect.K2, u2)
    assert np.max(np.abs(r1[:, 1] - r2[:, 1])) < 0.05
    # depth from rectified disparity: Z = f B / (d + doffs) with d = x1 - x2 - doffs convention
    Z_rect = X @ rect.R1.T  # depth in the rectified frame of camera 1
    d = r1[:, 0] - r2[:, 0]
    Z_est = rect.focal * rect.baseline / (d + rect.doffs)
    assert np.allclose(Z_est, Z_rect[:, 2], rtol=1e-4)
