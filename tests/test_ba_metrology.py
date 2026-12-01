import numpy as np
import pytest

from stereo3d.ba.bal import BALProblem, bundle_adjust, jacobian_blocks, project, residuals
from stereo3d.geometry import rodrigues, rot_to_rvec
from stereo3d.metrology import depth_from_disparity, depth_sensitivity, mc_calibration_depth, robust_std


def _synthetic_bal(rng, n_c=6, n_p=150):
    pts = rng.normal(0, 1.0, (n_p, 3))
    cams = np.zeros((n_c, 9))
    for i in range(n_c):
        ang = 2 * np.pi * i / n_c * 0.25
        # camera looks down -z in the BAL model: place the scene at negative camera z
        R = rodrigues(np.array([0.0, ang, 0.0]))
        cams[i, :3] = rot_to_rvec(R)
        cams[i, 3:6] = np.array([0.1 * i, 0.0, -8.0])
        cams[i, 6:9] = [500.0, -0.05, 0.01]
    ci, pi = np.meshgrid(np.arange(n_c), np.arange(n_p), indexing="ij")
    ci, pi = ci.ravel(), pi.ravel()
    obs = project(cams, pts, ci, pi)
    return BALProblem(cams, pts, ci, pi, obs)


def test_ba_jacobian_matches_finite_differences():
    rng = np.random.default_rng(0)
    p = _synthetic_bal(rng)
    Jc, Jp = jacobian_blocks(p.cameras, p.points, p.cam_idx, p.pt_idx)
    eps = 1e-6
    for j in range(3, 9):  # translation + intrinsics are plain additive parameters
        cp, cm = p.cameras.copy(), p.cameras.copy()
        cp[:, j] += eps
        cm[:, j] -= eps
        num = (project(cp, p.points, p.cam_idx, p.pt_idx) - project(cm, p.points, p.cam_idx, p.pt_idx)) / (2 * eps)
        assert np.allclose(num, Jc[:, :, j], rtol=1e-5, atol=1e-6)
    for j in range(3):  # left rotation increment
        d = np.zeros(3)
        d[j] = eps
        cp, cm = p.cameras.copy(), p.cameras.copy()
        for i in range(p.n_cameras):
            R = rodrigues(p.cameras[i, :3])
            cp[i, :3] = rot_to_rvec(rodrigues(d) @ R)
            cm[i, :3] = rot_to_rvec(rodrigues(-d) @ R)
        num = (project(cp, p.points, p.cam_idx, p.pt_idx) - project(cm, p.points, p.cam_idx, p.pt_idx)) / (2 * eps)
        assert np.allclose(num, Jc[:, :, j], rtol=1e-5, atol=1e-5)
    for j in range(3):
        pp, pm = p.points.copy(), p.points.copy()
        pp[:, j] += eps
        pm[:, j] -= eps
        num = (project(p.cameras, pp, p.cam_idx, p.pt_idx) - project(p.cameras, pm, p.cam_idx, p.pt_idx)) / (2 * eps)
        assert np.allclose(num, Jp[:, :, j], rtol=1e-5, atol=1e-6)


def test_ba_converges_from_perturbed_start():
    rng = np.random.default_rng(1)
    gt = _synthetic_bal(rng)
    noisy = BALProblem(gt.cameras.copy(), gt.points.copy(), gt.cam_idx, gt.pt_idx, gt.obs)
    noisy.points += rng.normal(0, 0.05, noisy.points.shape)
    noisy.cameras[:, 3:6] += rng.normal(0, 0.05, (gt.n_cameras, 3))
    r0 = residuals(noisy, noisy.cameras, noisy.points)
    res = bundle_adjust(noisy, max_iter=50, ftol=1e-12)
    assert np.sqrt(np.mean(r0**2)) > 1.0
    assert res.rms(noisy) < 1e-4  # noiseless observations -> zero residual at the optimum


def test_depth_law():
    f, B = 1000.0, 100.0
    Z = depth_from_disparity(np.array([50.0, 100.0]), f, B)
    assert np.allclose(Z, [2000.0, 1000.0])
    assert np.allclose(depth_sensitivity(Z, f, B), Z**2 / (f * B))
    x = np.random.default_rng(0).normal(0, 2.0, 200000)
    assert abs(robust_std(x) - 2.0) < 0.03


def test_mc_calibration_depth_zero_cov_is_exact():
    K = np.array([[800.0, 0, 320], [0, 800.0, 240], [0, 0, 1]])
    d = np.zeros(5)
    R = rodrigues(np.array([0.0, -0.02, 0.0]))
    T = np.array([-10.0, 0.0, 0.0])
    X = np.array([[0.0, 0.0, 100.0], [5.0, -3.0, 200.0]])
    Zs = mc_calibration_depth(K, d, np.zeros((8, 8)), K, d, np.zeros((8, 8)), R, T, np.zeros((6, 6)), X,
                              n_samples=5)
    assert np.allclose(Zs, X[:, 2], rtol=1e-9)


@pytest.mark.ext
def test_cpp_sgm_is_bit_identical_to_python():
    cpp = pytest.importorskip("stereo3d.stereo3d_cpp")
    import cv2

    from stereo3d.stereo.sgm import SGMParams, aggregate, census, census_cost_volume, sgm

    rng = np.random.default_rng(3)
    base = cv2.resize(rng.integers(0, 256, (40, 70)).astype(np.float32), (150, 80)).astype(np.uint8)
    left = base[:, :130].copy()
    right = base[:, 9:139].copy()
    p = SGMParams(max_disp=24)
    assert np.array_equal(census(left), cpp.census(left))
    C = census_cost_volume(left, right, p)
    assert np.array_equal(aggregate(C, p), cpp.aggregate(C, p.p1, p.p2, 8, 2).astype(np.int32))
    d_py = sgm(left, right, p)
    d_cpp, _ = cpp.match(left, right, max_disp=24, n_threads=2)
    assert np.array_equal(d_py, d_cpp)
