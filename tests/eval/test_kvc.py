import numpy as np
import pytest

from keystroke.eval import kvc
from keystroke.eval.synthetic import synthetic_embeddings, synthetic_user_meta


def test_compute_eer_and_fnmr_hand_example():
    labels = np.array([1, 1, 1, 0, 0, 0, 0])
    scores = np.array([0.9, 0.8, 0.4, 0.7, 0.3, 0.2, 0.1])
    e, t = kvc.compute_eer(labels, scores)
    # nearest ROC point to FMR == FNMR is (FMR 0.25, FNMR 1/3) -> mean
    assert e == pytest.approx((0.25 + 1 / 3) / 2)
    assert t == pytest.approx(0.7)
    # strict ">" as in KVC: the impostor at exactly 0.7 is rejected
    assert kvc.compute_acc(labels, scores, t) == pytest.approx(6 / 7)
    # KVC takes the *first* ROC point nearest the target FMR, which for 0 is
    # the accept-nothing point (FNMR 1); the ISO rule in keystroke.eval.metrics gives 1/3
    f, _ = kvc.compute_fnmr(labels, scores, 0.0)
    assert f == 1.0
    from keystroke.eval.metrics import fnmr_at_fmr
    assert fnmr_at_fmr(scores[labels == 1], scores[labels == 0], 0.0) == pytest.approx(1 / 3)
    assert kvc.compute_auc(labels, scores) == pytest.approx(11 / 12)


def test_compute_rank():
    labels = np.array([1, 1, 0, 0])
    scores = np.array([0.9, 0.3, 0.5, 0.1])
    assert kvc.compute_rank(labels, scores, 1) == 0.5
    assert kvc.compute_rank(labels, scores, 2) == 1.0


def test_build_comparisons_counts_and_demographics():
    by_user = {f"u{u}": [f"u{u}-s{s}" for s in range(16)] for u in range(40)}
    meta = synthetic_user_meta(by_user, seed=0)
    # make sure every group has peers
    subjects, skipped = kvc.build_comparisons(by_user, meta, seed=1)
    assert not skipped and len(subjects) == 40
    s = subjects[0]
    assert len(s.enroll) == 5 and len(s.genuine) == 10 and len(s.impostor) == 20
    assert set(s.enroll).isdisjoint(s.genuine)
    assert all(o != s.subject for o in s.impostor_owner)
    for sub in subjects:
        g = (meta[sub.subject]["gender"], meta[sub.subject]["age_group"])
        for o, sim in zip(sub.impostor_owner, sub.impostor_similar):
            og = (meta[o]["gender"], meta[o]["age_group"])
            if sim:
                assert og == g or not any(
                    (meta[x]["gender"], meta[x]["age_group"]) == g for x in by_user if x != sub.subject
                )
    assert len(kvc.pair_list(subjects)) == 40 * 150


def test_short_users_skipped():
    by_user = {"a": [f"a{i}" for i in range(15)], "b": [f"b{i}" for i in range(14)], "c": [f"c{i}" for i in range(20)]}
    subjects, skipped = kvc.build_comparisons(by_user)
    assert skipped == ["b"] and [s.subject for s in subjects] == ["a", "c"]
    subjects, skipped = kvc.build_comparisons(by_user, allow_fewer_genuine=True)
    assert not skipped and len(subjects[1].genuine) == 9


def test_evaluate_kvc_perfect_and_hard():
    E, users, sids = synthetic_embeddings(30, 15, 32, noise=0.01, seed=0)
    rep = kvc.evaluate_kvc(sids, users, E)
    assert rep["global"]["eer"] == 0 and rep["mean_per_subject"]["rank1"] == 100
    assert rep["protocol"]["genuine_scores"] == 300 and rep["protocol"]["impostor_scores"] == 600

    E, users, sids = synthetic_embeddings(60, 15, 32, noise=1.5, seed=1)
    meta = synthetic_user_meta(sorted(set(users)), seed=2)
    rep = kvc.evaluate_kvc(sids, users, E, meta)
    g, p = rep["global"], rep["mean_per_subject"]
    assert 0 < g["eer"] < 50 and 0 <= p["eer"] < 50
    assert p["eer"] <= g["eer"] + 5  # subject-specific thresholds help
    assert {"std", "ser", "fdr", "ir", "garbe"} <= set(rep["fairness"])
    rows = kvc.compare_to_leaderboard(rep, "mobile")
    assert rows[0]["team"].startswith("LSIA") and rows[0]["beats_global"] is False


def test_sir():
    rng = np.random.default_rng(0)
    ct = rng.integers(0, 3, (3000, 2))
    scores = rng.random(3000) * 0.5 + 0.3 * (ct[:, 0] == ct[:, 1])
    sir, mat = kvc.compute_sir(scores, ct)
    assert mat.shape == (3, 3) and sir > 0


def test_file_roundtrip(tmp_path):
    p = tmp_path / "desktop_comparisons.txt"
    p.write_text(str([["s1", "s2"], ["s3", "s4"]]))
    assert kvc.read_comparisons(p) == [("s1", "s2"), ("s3", "s4")]
    out = tmp_path / "desktop_predictions.txt"
    kvc.write_predictions([0.1, 0.9], out)
    assert eval(out.read_text()) == [0.1, 0.9]
    with pytest.raises(ValueError):
        kvc.write_predictions([-0.1], out)


def test_kvc_array_conversion():
    arr = np.array([[1000.0, 1080.0, 72], [1150.0, 1210.0, 73], [1200.0, 1300.0, 16]])
    s = kvc.kvc_array_to_session(arr, "x", "u", "desktop")
    assert [e.type for e in s.events] == ["down", "up", "down", "down", "up", "up"]
    assert s.events[0].code == "KeyH" and s.events[0].key == "h"
    assert s.events[3].code == "ShiftLeft"
    sess = kvc.kvc_dataset_to_sessions({"7": {"a": arr}}, "mobile")
    assert sess[0].session_id == "7/a" and sess[0].device == "mobile" and sess[0].user_id == "7"


def test_impostors_are_never_enrolment_sessions():
    by_user = {f"u{u}": [f"u{u}-s{s}" for s in range(15)] for u in range(25)}
    subjects, _ = kvc.build_comparisons(by_user, seed=3)
    enrol = {sid for ss in by_user.values() for sid in ss[:5]}
    for s in subjects:
        assert not enrol & set(s.impostor)
        assert len(set(s.impostor_owner)) == 20  # one session from each of 20 other users


def test_templates_differ_but_both_work():
    E, users, sids = synthetic_embeddings(40, 15, 32, noise=1.2, seed=5)
    a = kvc.evaluate_kvc(sids, users, E, template="mean_score")
    b = kvc.evaluate_kvc(sids, users, E, template="mean_embedding")
    assert a["protocol"]["template"] == "mean_score" and b["protocol"]["template"] == "mean_embedding"
    assert a["global"]["eer"] != b["global"]["eer"]
