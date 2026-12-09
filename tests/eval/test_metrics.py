import numpy as np
import pytest
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

from keystroke.eval import metrics as M

GEN = [0.9, 0.8, 0.4]
IMP = [0.7, 0.3, 0.2, 0.1]


def test_operating_curve_hand_example():
    c = M.operating_curve(GEN, IMP)
    np.testing.assert_allclose(c.fmr, [0, 0, 0, 0.25, 0.25, 0.5, 0.75, 1])
    np.testing.assert_allclose(c.fnmr, [1, 2 / 3, 1 / 3, 1 / 3, 0, 0, 0, 0])
    assert np.isinf(c.thresholds[0])


def test_eer_hand_example():
    # FNMR falls from 1/3 to 0 while FMR stays at 1/4: they cross at 0.25
    assert M.eer(GEN, IMP) == pytest.approx(0.25)


def test_eer_extremes():
    assert M.eer([1, 2, 3], [-1, 0]) == 0.0
    assert M.eer([0.5] * 10, [0.5] * 10) == pytest.approx(0.5)
    assert M.eer([0, 0.1], [1, 2]) == pytest.approx(1.0)


def test_eer_gaussian_matches_theory():
    rng = np.random.default_rng(0)
    d = 2.0
    g = rng.normal(d, 1, 200_000)
    i = rng.normal(0, 1, 400_000)
    assert M.eer(g, i) == pytest.approx(norm.cdf(-d / 2), abs=0.003)
    expected = norm.cdf(norm.ppf(0.99) - d)  # FNMR at FMR = 1%
    assert M.fnmr_at_fmr(g, i, 0.01) == pytest.approx(expected, abs=0.005)
    assert M.d_prime(g, i) == pytest.approx(d, abs=0.02)


def test_fnmr_at_fmr_is_conservative():
    rng = np.random.default_rng(1)
    g, i = rng.normal(1, 1, 500), rng.normal(0, 1, 777)
    for target in (0.001, 0.01, 0.1, 0.3):
        f, t = M.fnmr_at_fmr(g, i, target, return_threshold=True)
        r = M.rates_at_threshold(g, i, t)
        assert r["fmr"] <= target + 1e-12
        assert r["fnmr"] == pytest.approx(f)
        # moving to the next lower threshold would break the FMR constraint
        lower = np.max(np.r_[g, i][np.r_[g, i] < t]) if np.any(np.r_[g, i] < t) else None
        if lower is not None:
            assert M.rates_at_threshold(g, i, lower)["fmr"] > target or M.rates_at_threshold(g, i, lower)["fnmr"] == f


def test_fmr_at_fnmr():
    assert M.fmr_at_fnmr(GEN, IMP, 0.0) == 0.25
    assert M.fmr_at_fnmr(GEN, IMP, 0.34) == 0.0


def test_auc_matches_sklearn_with_ties():
    rng = np.random.default_rng(2)
    g = np.round(rng.normal(0.6, 0.2, 300), 1)
    i = np.round(rng.normal(0.4, 0.2, 500), 1)
    y = np.r_[np.ones(300), np.zeros(500)]
    assert M.auc(g, i) == pytest.approx(roc_auc_score(y, np.r_[g, i]))


def test_det_points_thinning_keeps_endpoints_and_order():
    rng = np.random.default_rng(3)
    det = M.det_points(rng.normal(1, 1, 20000), rng.normal(0, 1, 20000), max_points=300)
    assert len(det["fmr"]) <= 300
    assert np.all(np.diff(det["fmr"]) >= 0) and np.all(np.diff(det["fnmr"]) <= 0)
    assert det["fmr"][-1] == 1.0


def test_summary_flags_unresolvable_targets():
    s = M.verification_summary(GEN, IMP)
    assert s["fnmr@fmr=0.001_resolvable"] is False
    assert s["n_genuine"] == 3 and s["n_impostor"] == 4


def test_bootstrap_ci_brackets_point():
    rng = np.random.default_rng(4)
    gg = np.repeat(np.arange(50), 10)
    ig = np.repeat(np.arange(50), 40)
    g = rng.normal(2, 1, gg.size)
    i = rng.normal(0, 1, ig.size)
    ci = M.bootstrap_ci(g, gg, i, ig, M.eer, n_boot=100, seed=0)
    assert ci["lo"] <= ci["point"] <= ci["hi"]
    assert 0 < ci["std"] < 0.05


def test_rejects_nan():
    with pytest.raises(ValueError):
        M.eer([np.nan, 1], [0])
