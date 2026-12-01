import numpy as np

from stereo3d.epipolar import (
    eight_point,
    essential_from_fundamental,
    pose_from_essential,
    ransac_fundamental,
    sampson_distance,
    triangulate_dlt,
)
from stereo3d.geometry import from_h, rodrigues, skew, to_h
from stereo3d.rectify import rectify_uncalibrated, vertical_disparity


def _scene(rng, n=200):
    K = np.array([[800.0, 0, 320], [0, 800.0, 240], [0, 0, 1]])
    R = rodrigues(np.array([0.02, 0.15, -0.01]))
    t = np.array([-1.0, 0.05, 0.1])
    X = np.column_stack([rng.uniform(-2, 2, n), rng.uniform(-1.5, 1.5, n), rng.uniform(5, 10, n)])
    x1 = from_h(X @ K.T)
    x2 = from_h((X @ R.T + t) @ K.T)
    return K, R, t, X, x1, x2


def test_eight_point_noiseless():
    rng = np.random.default_rng(0)
    K, R, t, X, x1, x2 = _scene(rng)
    F = eight_point(x1, x2)
    assert np.max(np.abs(np.sum(to_h(x2) * (to_h(x1) @ F.T), axis=1))) < 1e-8
    Fgt = np.linalg.inv(K).T @ skew(t) @ R @ np.linalg.inv(K)
    Fgt /= np.linalg.norm(Fgt)
    assert min(np.linalg.norm(F - Fgt), np.linalg.norm(F + Fgt)) < 1e-6


def test_pose_and_triangulation():
    rng = np.random.default_rng(1)
    K, R, t, X, x1, x2 = _scene(rng)
    F = eight_point(x1, x2)
    E = essential_from_fundamental(F, K, K)
    xn1 = from_h(to_h(x1) @ np.linalg.inv(K).T)
    xn2 = from_h(to_h(x2) @ np.linalg.inv(K).T)
    Rest, test, Xest = pose_from_essential(E, xn1, xn2)
    assert np.allclose(Rest, R, atol=1e-6)
    assert np.allclose(test, t / np.linalg.norm(t), atol=1e-6)
    # structure is recovered up to the baseline scale
    assert np.allclose(Xest * np.linalg.norm(t), X, rtol=1e-5, atol=1e-5)


def test_triangulation_roundtrip_metric():
    rng = np.random.default_rng(2)
    K, R, t, X, x1, x2 = _scene(rng)
    P1 = K @ np.hstack([np.eye(3), np.zeros((3, 1))])
    P2 = K @ np.hstack([R, t[:, None]])
    assert np.allclose(triangulate_dlt(P1, P2, x1, x2), X, atol=1e-8)


def test_ransac_rejects_outliers():
    rng = np.random.default_rng(3)
    K, R, t, X, x1, x2 = _scene(rng, n=300)
    x1n = x1 + rng.normal(0, 0.3, x1.shape)
    x2n = x2 + rng.normal(0, 0.3, x2.shape)
    out = rng.choice(300, 90, replace=False)
    x2n[out] = rng.uniform(0, 640, (90, 2))
    F, mask = ransac_fundamental(x1n, x2n, thresh_px=1.5, rng=rng)
    truth = np.ones(300, bool)
    truth[out] = False
    assert (mask & ~truth).sum() <= 3  # almost no outliers accepted
    assert (mask & truth).sum() >= 0.9 * truth.sum()
    assert np.sqrt(np.median(sampson_distance(F, x1n[truth], x2n[truth]))) < 0.5


def test_uncalibrated_rectification_aligns_rows():
    rng = np.random.default_rng(4)
    K, R, t, X, x1, x2 = _scene(rng)
    F = eight_point(x1, x2)
    rect = rectify_uncalibrated(F, x1, x2, (640, 480))
    dy = vertical_disparity(rect.H1, rect.H2, x1, x2)
    assert np.max(dy) < 0.05
