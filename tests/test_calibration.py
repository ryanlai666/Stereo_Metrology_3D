import numpy as np
import pytest

from stereo3d.calib.stereo import stereo_calibrate
from stereo3d.calib.synthetic import board_points, default_camera, random_views
from stereo3d.calib.zhang import (
    apply_homography,
    calibrate_camera,
    extrinsics_from_homography,
    homography_dlt,
    intrinsics_from_homographies,
)
from stereo3d.geometry import project, rodrigues, rot_to_rvec


def test_rodrigues_roundtrip():
    rng = np.random.default_rng(1)
    for _ in range(50):
        r = rng.normal(size=3)
        r *= rng.uniform(0, np.pi - 1e-3) / np.linalg.norm(r)
        assert np.allclose(rot_to_rvec(rodrigues(r)), r, atol=1e-8)
    # near pi
    r = np.array([0.0, 0.0, np.pi - 1e-7])
    R = rodrigues(r)
    assert np.allclose(rodrigues(rot_to_rvec(R)), R, atol=1e-6)


def test_homography_exact_on_noiseless_data():
    rng = np.random.default_rng(2)
    H = np.array([[1.2, 0.1, 30.0], [-0.05, 0.9, 12.0], [1e-4, 2e-4, 1.0]])
    src = rng.uniform(0, 200, size=(30, 2))
    dst = apply_homography(H, src)
    Hest = homography_dlt(src, dst)
    assert np.allclose(Hest / Hest[2, 2], H, atol=1e-8, rtol=1e-8)


def test_closed_form_intrinsics_and_pose_noiseless():
    cam = default_camera()
    cam.dist[:] = 0.0
    obj = board_points()
    objs, imgs, poses = random_views(cam, obj, 6, 0.0, np.random.default_rng(3))
    Hs = [homography_dlt(o[:, :2], i) for o, i in zip(objs, imgs)]
    K = intrinsics_from_homographies(Hs)
    assert np.allclose(K, cam.K, rtol=1e-6, atol=1e-4)
    R, t = extrinsics_from_homography(K, Hs[0])
    assert np.allclose(R, poses[0][0], atol=1e-6)
    assert np.allclose(t, poses[0][1], rtol=1e-6)


def test_zhang_recovers_intrinsics_with_noise():
    cam = default_camera()
    objs, imgs, _ = random_views(cam, board_points(), 15, 0.2, np.random.default_rng(4))
    res = calibrate_camera(objs, imgs)
    gt = np.array([cam.K[0, 0], cam.K[1, 1], cam.K[0, 2], cam.K[1, 2]])
    est = np.array([res.K[0, 0], res.K[1, 1], res.K[0, 2], res.K[1, 2]])
    assert np.all(np.abs(est - gt) / gt < 0.005)
    # estimates are consistent with their own 1-sigma error bars (4 sigma bound)
    assert np.all(np.abs(est - gt) < 4 * res.intrinsic_std[:4])
    assert abs(res.dist[0] - cam.dist[0]) < 0.02
    # RMS close to the injected noise: E||e||^2 = 2 sigma^2
    assert 0.2 < res.rms < 0.32


def test_zhang_matches_opencv():
    cv2 = pytest.importorskip("cv2")
    cam = default_camera()
    objs, imgs, _ = random_views(cam, board_points(), 12, 0.3, np.random.default_rng(5))
    res = calibrate_camera(objs, imgs)
    flags = cv2.CALIB_FIX_K3
    rms, K, d, _, _ = cv2.calibrateCamera(
        [o.astype(np.float32) for o in objs],
        [i.astype(np.float32).reshape(-1, 1, 2) for i in imgs],
        (cam.width, cam.height), None, None, flags=flags,
    )
    assert abs(res.rms - rms) < 1e-3
    assert np.allclose(res.K, K, rtol=2e-4)
    assert np.allclose(res.dist[:4], d.ravel()[:4], atol=2e-3)


def test_stereo_extrinsics():
    cam = default_camera()
    obj = board_points()
    rng = np.random.default_rng(6)
    objs, imgs1, poses = random_views(cam, obj, 10, 0.0, rng, distance=(500, 700))
    R_rel = rodrigues(np.array([0.01, -0.08, 0.005]))
    T_rel = np.array([-120.0, 1.5, 3.0])
    imgs2 = []
    for R1, t1 in poses:
        uv = project(cam.K, R_rel @ R1, R_rel @ t1 + T_rel, obj, cam.dist)
        imgs2.append(uv + rng.normal(0, 0.1, uv.shape))
    imgs1 = [i + rng.normal(0, 0.1, i.shape) for i in imgs1]
    res = stereo_calibrate(objs, imgs1, imgs2, cam.K, cam.dist, cam.K, cam.dist)
    assert np.allclose(res.R, R_rel, atol=1e-3)
    assert np.allclose(res.T, T_rel, atol=0.5)
    assert res.rms < 0.2
