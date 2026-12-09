import numpy as np
import pytest

from keystroke.eval.normalization import cohort_stats, normalize
from keystroke.eval.protocol import EvalConfig, evaluate_embeddings
from keystroke.eval.synthetic import synthetic_embeddings


def run(E, users, cohort=None, **kw):
    kw.setdefault("det_points", 0)
    return evaluate_embeddings(E, users, EvalConfig(**kw), cohort)


def test_perfect_and_random_embeddings():
    E, users, _ = synthetic_embeddings(30, 12, 32, noise=0.01, seed=0)
    r = run(E, users)["results"]["k=1"]["none"]
    assert r["verification"]["eer"] == 0.0
    assert r["identification"]["rank1"] == 1.0
    assert r["per_user"]["mean_eer"] == 0.0

    rng = np.random.default_rng(0)
    R = rng.standard_normal(E.shape)
    R /= np.linalg.norm(R, axis=1, keepdims=True)
    r = run(R, users)["results"]["k=1"]["none"]
    assert 0.4 < r["verification"]["eer"] < 0.6
    assert r["identification"]["rank1"] < 0.15


def test_more_enrolment_helps_and_probes_are_shared():
    E, users, _ = synthetic_embeddings(60, 15, 32, noise=1.2, seed=1)
    res = run(E, users, ks=(1, 5))["results"]
    a, b = res["k=1"]["none"], res["k=5"]["none"]
    assert b["verification"]["eer"] < a["verification"]["eer"]
    assert b["identification"]["rank1"] > a["identification"]["rank1"]
    assert a["counts"]["probes"] == b["counts"]["probes"] == 60 * 10
    assert a["verification"]["n_impostor"] == 600 * 59


def test_users_with_too_few_sessions_are_skipped():
    E, users, _ = synthetic_embeddings(10, 12, 16, noise=0.5, seed=2)
    E = np.r_[E, E[:3]]
    users = users + ["short"] * 3
    out = run(E, users, ks=(1, 5))
    assert out["skipped_users"] == ["short"]
    assert out["results"]["k=5"]["none"]["counts"]["users"] == 10


def test_impostor_subsampling_is_close_to_exhaustive():
    E, users, _ = synthetic_embeddings(80, 12, 32, noise=1.0, seed=3)
    full = run(E, users, ks=(1,))["results"]["k=1"]["none"]["verification"]
    sub = run(E, users, ks=(1,), max_impostor_scores=10_000)["results"]["k=1"]["none"]["verification"]
    assert sub["impostors_subsampled"] and not full["impostors_subsampled"]
    assert sub["n_impostor"] <= 10_000
    assert sub["eer"] == pytest.approx(full["eer"], abs=0.03)


def test_ties_count_against_identification():
    rng = np.random.default_rng(4)
    v = rng.standard_normal((2, 8))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    E = np.r_[np.repeat(v[:1], 3, 0), np.repeat(v[:1], 3, 0), np.repeat(v[1:], 3, 0)]
    users = ["a"] * 3 + ["b"] * 3 + ["c"] * 3
    r = run(E, users, ks=(1,), ranks=(1, 2))["results"]["k=1"]["none"]["identification"]
    # a and b are indistinguishable, so their probes must not count as rank-1 hits
    assert r["rank1"] == pytest.approx(1 / 3)
    assert r["rank2"] == pytest.approx(1.0)


def test_normalisation_needs_cohort_and_runs():
    E, users, _ = synthetic_embeddings(40, 12, 32, noise=1.0, seed=5)
    with pytest.raises(ValueError):
        run(E, users, norms=("snorm",))
    C, _, _ = synthetic_embeddings(50, 4, 32, noise=1.0, seed=6)
    res = run(E, users, C, norms=("none", "znorm", "tnorm", "snorm", "asnorm"), asnorm_top_k=20)
    for nm, r in res["results"]["k=5"].items():
        assert 0 <= r["verification"]["eer"] < 0.5, nm


def test_normalise_matrix_matches_definition():
    rng = np.random.default_rng(7)
    S = rng.normal(size=(4, 3))
    tc = rng.normal(size=(3, 50))
    pc = rng.normal(size=(4, 50))
    z = normalize(S, "znorm", tc, pc)
    np.testing.assert_allclose(z, (S - tc.mean(1)) / tc.std(1))
    t = normalize(S, "tnorm", tc, pc)
    np.testing.assert_allclose(t, (S - pc.mean(1)[:, None]) / pc.std(1)[:, None])
    np.testing.assert_allclose(normalize(S, "snorm", tc, pc), 0.5 * (z + t))
    top = cohort_stats(tc, 5)
    np.testing.assert_allclose(top.mean, np.sort(tc, 1)[:, -5:].mean(1))


def test_mean_score_template_and_repeats():
    E, users, _ = synthetic_embeddings(30, 15, 32, noise=1.0, seed=8)
    a = run(E, users, template="mean_score", enroll_strategy="random", n_repeats=3)
    r = a["results"]["k=5"]["none"]
    assert r["n_repeats"] == 3 and "eer_std" in r["verification"]
    assert 0 <= r["verification"]["eer"] < 0.5


def test_bootstrap_in_protocol():
    E, users, _ = synthetic_embeddings(30, 12, 32, noise=1.0, seed=9)
    r = run(E, users, ks=(1,), n_boot=50)["results"]["k=1"]["none"]
    assert r["eer_ci"]["lo"] <= r["verification"]["eer"] <= r["eer_ci"]["hi"]
