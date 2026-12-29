"""Checks the filter's slopes against small numerical nudges.  Run:  python3 -m pytest tests"""
import copy
import os
import sys
import numpy as np
import pytest
import yaml

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from msckf.filter import CORE, MSCKF  # noqa: E402
from msckf.geometry import body_to_world, exp_so3, skew  # noqa: E402

CFG = yaml.safe_load(open(os.path.join(ROOT, "config.yaml")))["filter"]


@pytest.fixture
def flt():
    f = MSCKF(CFG, 700.0, np.radians(174), body_to_world(0.1, 0.05, 1.0), [120.0, -340.0, 200.0])
    f.w[:] = 2.0, -1.0, 0.3
    f.bg[:] = 0.002, -0.001, 0.003
    for k in range(4):
        f.add_clone(k)
        f.propagate(exp_so3(np.array([0.01, 0.02, 0.05])), 11.0, 0.2)
    f.add_clone(4)
    f.P = np.eye(len(f.P)) * 1e-4
    return f


def error_between(a, b):
    """Error state of truth a relative to estimate b."""
    E = a.R @ b.R.T
    th = np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]]) / 2
    s = np.log(a.scale / b.scale)
    return np.r_[th, a.p - b.p - skew(th) @ b.p - s * b.p, a.w - b.w - skew(th) @ b.w - s * b.w, a.bg - b.bg, s,
                 a.baro_offset - b.baro_offset, a.shift - b.shift, a.mount - b.mount]


def test_prediction_slopes(flt):
    dR, eps = exp_so3(np.array([0.01, -0.02, 0.06])), 1e-6
    flt.bg[:] = 0      # a non-zero bias only adds second-order terms
    base = copy.deepcopy(flt)
    base.propagate(dR, 11.0, 0.2)
    num = np.zeros((CORE, CORE))
    for i in range(CORE):
        f = copy.deepcopy(flt)
        d = np.zeros(len(f.P))
        d[i] = eps
        f.inject(d)
        f.propagate(dR, 11.0, 0.2)
        num[:, i] = error_between(f, base) / eps
    # recover F from how the covariance changes, column by column
    F = np.zeros((CORE, CORE))
    for i in range(CORE):
        f = copy.deepcopy(flt)
        f.P = np.zeros_like(f.P)
        n = len(f.P)
        f.P[i, n-1] = f.P[n-1, i] = 1.0
        f.propagate(dR, 11.0, 0.2)
        F[:, i] = f.P[:CORE, n-1]
    assert (np.abs(F - num) / np.maximum(1, np.abs(num))).max() < 2e-3


def test_camera_slopes(flt):
    X, eps = np.array([150.0, -300.0, 2.0]), 1e-6
    z, JX, jm = flt._project(flt.R, flt.p, X)
    for i in range(3):
        d = np.zeros(3)
        d[i] = eps
        E = exp_so3(d)
        got = (flt._project(E @ flt.R, E @ flt.p, X)[0] - z) / eps
        assert np.allclose(got, JX @ skew(X)[:, i], atol=1e-5)
        assert np.allclose((flt._project(flt.R, flt.p + d, X)[0] - z) / eps, -JX[:, i], atol=1e-7)
    flt.mount += eps
    assert np.allclose((flt._project(flt.R, flt.p, X)[0] - z) / eps, jm, atol=1e-5)


def test_tracks_say_nothing_about_heading_position_or_scale(flt):
    """VIO alone cannot see these, and the filter must know that."""
    X = np.array([140.0, -330.0, 0.0])
    H, _ = flt.track_system([(c.frame, flt._project(c.R, c.p, X)[0]) for c in flt.clones])
    turn, move = np.zeros(H.shape[1]), np.zeros(H.shape[1])
    for i in range(len(flt.clones)):
        turn[CORE + 6*i + 2] = 1
        move[CORE + 6*i + 3] = 1
    size = np.abs(H).max()
    assert np.abs(H @ turn).max() < 1e-8 * size and np.abs(H @ move).max() < 1e-8 * size
    assert np.abs(H[:, 12]).max() < 1e-4 * size


def test_satellite_match_pulls_position_to_truth(flt):
    rng = np.random.default_rng(0)
    truth = copy.deepcopy(flt)
    flt.P = np.zeros_like(flt.P)
    flt.P[3, 3] = flt.P[4, 4] = 100.0
    flt.p = truth.p + [6.0, -4.0, 0]
    m = rng.uniform([60, -390], [180, -290], (40, 2))
    rays = np.array([truth._project(truth.R, truth.p, np.r_[q, 0.0])[0] for q in m])
    assert flt.update_satellite(rays, m, np.full(40, 0.8), 0.8, 2 / 470)
    assert np.hypot(*(flt.p - truth.p)[:2]) < 0.5


def test_loftr_code_path():
    """Untrained network: checks shapes and units only, needs no download."""
    pytest.importorskip("kornia")
    from msckf.matcher import LoftrMatcher
    a, b, c = LoftrMatcher("cpu", min_conf=0.0, pretrained=None)(*np.random.default_rng(0).integers(0, 255, (2, 360, 640), np.uint8))
    assert a.shape == b.shape and a.shape[1] == 2 and len(c) == len(a)


def test_height_and_satellite_slopes(flt):
    """Whole-state nudges: heights and map points, including the scale direction."""
    eps, n = 1e-6, len(flt.P)
    X = np.array([150.0, -300.0, 0.0])
    z0, JX, jm = flt._project(flt.R, flt.p, X)
    want_z, want_h = np.zeros((2, CORE)), np.zeros(CORE)
    want_z[:, :3], want_z[:, 3:6], want_z[:, 12], want_z[:, 16] = JX @ skew(X), -JX, -JX @ flt.p, jm
    want_h[:3], want_h[5], want_h[12], want_h[13] = -skew(flt.p)[2], 1, flt.p[2], 1
    for i in range(CORE):
        f = copy.deepcopy(flt)
        d = np.zeros(n)
        d[i] = eps
        f.inject(d)
        assert np.allclose((f._project(f.R, f.p, X)[0] - z0) / eps, want_z[:, i], atol=2e-5)
        assert np.isclose((f.p[2] + f.baro_offset - flt.p[2] - flt.baro_offset) / eps, want_h[i], atol=2e-3)
