"""KVC-onGoing compatible scorer.

Reproduces the evaluation of the Keystroke Verification Challenge
(KVC-onGoing; Stragapede et al., arXiv:2412.20530; IEEE BigData 2023,
arXiv:2401.16559) so our numbers can be put next to its leaderboard.

Protocol, per evaluation subject (from the papers):

* 5 enrolment sessions and 10 genuine verification sessions; each verification
  session is compared with each enrolment session (50 one-to-one comparisons)
  and the 5 scores are averaged, giving 10 genuine scores.
* 20 impostor verification sessions from other subjects (10 "similar": same
  gender and age group; 10 "dissimilar": different gender and age group),
  averaged the same way, giving 20 impostor scores.
* Scores lie in [0, 1], 1 meaning same identity.

Metrics. The metric functions below mirror ``utils/metrics.py`` of the official
code (github.com/gstrag/Keystroke-Verification-Challenge, linked from
github.com/BiDAlab/Keystroke_Verification_Challenge) operation for operation,
including its use of ``sklearn.metrics.roc_curve`` with default settings, its
nearest-point EER/FNMR rules and its ``scores > threshold`` accuracy rule.

* Global: one threshold for all scores. EER, FNMR @ 0.1/1/10 % FMR, AUC,
  accuracy at the EER threshold. The leaderboard is ranked by global EER.
* Mean per-subject: each subject's 30 scores evaluated on their own
  (subject-specific threshold), then averaged over subjects: EER, AUC,
  accuracy at the subject's EER threshold, Rank-1.
* Fairness (optional, needs demographics): STD, SER, FDR, IR, GARBE, SIR.

Two KVC conventions differ from the ISO-style ones in :mod:`keystroke.eval.metrics`:
its EER is the mean of FMR and FNMR at the ROC point *nearest* the crossing
(no interpolation), and its FNMR@X%FMR takes the ROC point whose FMR is
*nearest* X (it can sit slightly above X). With KVC-sized score sets the
difference is small, but use this module when comparing with the leaderboard.

What is *not* public: the exact grouping the CodaLab scorer uses for the
fairness metrics. We compute them over the groups you pass in; treat them as
indicative, not leaderboard-exact. All rates are returned as percentages, like
the leaderboard.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, auc as _sk_auc, roc_curve

from ..schema import Session

__all__ = [
    "LEADERBOARD",
    "compute_eer",
    "compute_auc",
    "compute_acc",
    "compute_fnmr",
    "compute_rank",
    "compute_std",
    "compute_ser",
    "compute_fdr",
    "compute_ir",
    "compute_garbe",
    "compute_sir",
    "KVCSubject",
    "build_comparisons",
    "pair_list",
    "score_comparisons",
    "kvc_report",
    "evaluate_kvc",
    "read_comparisons",
    "write_predictions",
    "kvc_array_to_session",
    "kvc_dataset_to_sessions",
    "compare_to_leaderboard",
]

# Leaderboard of the KVC-onGoing paper (arXiv:2412.20530v1, Tables III/IV), in %.
# "Challenger" used a model pre-trained on data that may include evaluation
# subjects (separate "unrestricted" track) and is left out here.
LEADERBOARD = {
    "desktop": {
        "global": [
            # team, EER, FNMR@0.1%, FNMR@1%, FNMR@10%, AUC, Acc
            ("LSIA (Type2Branch)", 3.33, 44.17, 11.96, 0.51, 99.48, 96.68),
            ("VeriKVC", 4.03, 59.05, 18.79, 1.05, 99.07, 95.97),
            ("Keystroke Wizards", 5.22, 67.86, 27.98, 1.62, 98.79, 94.78),
            ("U-CRISPER", 6.19, 74.77, 35.24, 2.68, 98.37, 93.81),
            ("YYama", 6.41, 74.16, 36.96, 2.88, 98.28, 93.59),
            ("BiDA Lab", 6.76, 77.40, 39.57, 3.45, 98.08, 93.24),
            ("BioSense", 10.85, 84.94, 54.59, 12.00, 95.86, 89.15),
        ],
        "per_subject": [
            # team, EER, AUC, Acc, Rank-1
            ("LSIA (Type2Branch)", 0.77, 99.87, 96.43, 98.04),
            ("VeriKVC", 1.32, 99.71, 96.14, 95.67),
            ("Keystroke Wizards", 1.78, 99.59, 95.90, 94.04),
            ("U-CRISPER", 2.44, 99.38, 95.54, 91.43),
            ("YYama", 2.54, 99.27, 95.38, 89.61),
            ("BiDA Lab", 2.71, 99.26, 95.31, 89.81),
            ("BioSense", 5.17, 98.23, 93.51, 81.16),
        ],
    },
    "mobile": {
        "global": [
            ("LSIA (Type2Branch)", 3.61, 63.62, 17.44, 0.60, 99.28, 96.39),
            ("VeriKVC", 3.78, 65.88, 18.39, 0.95, 99.04, 96.22),
            ("YYama", 4.16, 69.62, 24.41, 0.72, 99.09, 95.84),
            ("Keystroke Wizards", 5.83, 84.14, 41.58, 1.93, 98.34, 94.17),
            ("U-CRISPER", 8.76, 94.79, 67.15, 6.68, 96.54, 91.24),
            ("BiDA Lab", 9.45, 94.77, 67.67, 8.53, 96.22, 90.55),
        ],
        "per_subject": [
            ("LSIA (Type2Branch)", 1.03, 99.76, 96.24, 96.11),
            ("VeriKVC", 1.35, 99.64, 96.09, 94.64),
            ("YYama", 1.66, 99.53, 95.88, 92.50),
            ("Keystroke Wizards", 2.66, 99.15, 95.23, 88.05),
            ("U-CRISPER", 5.07, 97.86, 93.37, 73.94),
            ("BiDA Lab", 5.25, 97.89, 93.28, 75.92),
            ("BioSense", 5.75, 97.78, 92.95, 78.53),
        ],
    },
}


# --------------------------------------------------------------------------
# Metric functions, identical in behaviour to the official utils/metrics.py.
# labels: 1 = genuine, 0 = impostor. Return fractions (like the original).
# --------------------------------------------------------------------------


def compute_eer(labels, scores) -> Tuple[float, float]:
    fmr, tmr, thresholds = roc_curve(labels, scores, pos_label=1)
    fnmr = 1 - tmr
    i = np.nanargmin(np.abs(fnmr - fmr))
    return float(np.mean((fmr[i], fnmr[i]))), float(thresholds[i])


def compute_auc(labels, scores) -> float:
    fmr, tmr, _ = roc_curve(labels, scores, pos_label=1)
    return float(_sk_auc(fmr, tmr))


def compute_acc(labels, scores, threshold) -> float:
    return float(accuracy_score(labels, np.where(np.asarray(scores) > threshold, 1, 0)))


def compute_fnmr(labels, scores, fmr_t) -> Tuple[float, float]:
    fmr, tmr, thresholds = roc_curve(labels, scores, pos_label=1)
    fnmr = 1 - tmr
    i = np.nanargmin(np.abs(fmr_t - fmr))
    return float(fnmr[i]), float(thresholds[i])


def compute_rank(labels, scores, N: int = 1) -> float:
    """Fraction of genuine scores that land in the top-N when ranked against
    all of the subject's impostor scores (same sorting as the official code,
    including its tie behaviour)."""
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=np.float64)
    gen = scores[labels.astype(bool)]
    imp = scores[~labels.astype(bool)]
    hits = []
    for g in gen:
        rank_scores = np.insert(imp, 0, g)
        rank_labels = np.insert(np.zeros(len(imp)), 0, 1)
        r = np.stack((rank_scores, rank_labels)).T
        r = r[np.argsort(r[:, 0])[::-1]]
        hits.append(np.sum(r[:, 1][:N]))
    return float(np.mean(hits))


def _acc_by_group(labels, scores, attrs, threshold):
    labels, scores, attrs = map(np.asarray, (labels, scores, attrs))
    return np.array(
        [compute_acc(labels[attrs == a], scores[attrs == a], threshold) for a in sorted(set(attrs.tolist()))]
    )


def compute_std(labels, scores, attrs, threshold):
    r = _acc_by_group(labels, scores, attrs, threshold)
    return float(np.std(r, ddof=1)), r


def compute_ser(labels, scores, attrs, threshold):
    r = _acc_by_group(labels, scores, attrs, threshold)
    return float(np.max(r) / np.min(r)), r


def _rates_by_group(labels, scores, attrs, threshold):
    labels, scores, attrs = map(np.asarray, (labels, scores, attrs))
    fnmr, fmr = [], []
    for a in set(attrs.tolist()):
        s, l = scores[attrs == a], labels[attrs == a].astype(bool)
        g, i = s[l], s[~l]
        fnmr.append(len(g[g <= threshold]) / len(g))
        fmr.append(len(i[i > threshold]) / len(i))
    return np.array(fnmr), np.array(fmr)


def _gini(values):
    values = np.asarray(values, dtype=np.float64)
    n = len(values)
    mean = values.sum() / n
    num = np.abs(values[:, None] - values[None, :]).sum()
    return (n / (n - 1)) * (num / (2 * n * n * mean))


def compute_garbe(labels, scores, attrs, threshold, alpha=0.5) -> float:
    fnmr, fmr = _rates_by_group(labels, scores, attrs, threshold)
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(alpha * _gini(fnmr) + (1 - alpha) * _gini(fmr))


def compute_fdr(labels, scores, attrs, threshold, alpha=0.5) -> float:
    fnmr, fmr = _rates_by_group(labels, scores, attrs, threshold)
    a = abs(fnmr.max() - fnmr.min())
    b = abs(fmr.max() - fmr.min())
    return float(1 - (alpha * a + (1 - alpha) * b))


def compute_ir(labels, scores, attrs, threshold, alpha=0.5) -> float:
    fnmr, fmr = _rates_by_group(labels, scores, attrs, threshold)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = fnmr.max() / fnmr.min()
        b = fmr.max() / fmr.min()
        return float((a**alpha) * (b ** (1 - alpha)))


def compute_sir(scores, comp_type):
    """Skewed Impostor Rate over impostor scores. ``comp_type`` is (n, 2):
    (group of the enrolled subject, group of the impostor). Every ordered pair
    of groups must occur. Returns (SIR in %, mean score matrix)."""
    scores = np.asarray(scores, dtype=np.float64)
    comp_type = np.asarray(comp_type)
    groups = np.unique(comp_type[:, 0])
    n = len(groups)
    pos = {g: k for k, g in enumerate(groups)}
    mat = np.zeros((n, n))
    for a in groups:
        for b in groups:
            sel = ((comp_type[:, 0] == a) & (comp_type[:, 1] == b)) | (
                (comp_type[:, 0] == b) & (comp_type[:, 1] == a)
            )
            if not np.any(sel):
                raise ValueError(f"no impostor comparisons between groups {a!r} and {b!r}")
            mat[pos[a], pos[b]] = scores[sel].mean()
    low = np.tril(mat)
    np.fill_diagonal(low, 0)
    diff = low.flatten()
    diff = diff[diff != 0]
    same = np.diag(mat)
    return float(100 * (np.mean(same) / np.mean(diff) - 1)), mat


# --------------------------------------------------------------------------
# Building the protocol on our own data
# --------------------------------------------------------------------------


@dataclass
class KVCSubject:
    subject: str
    enroll: List[str]
    genuine: List[str]
    impostor: List[str]
    impostor_owner: List[str]
    impostor_similar: List[Optional[bool]] = field(default_factory=list)


def _group_of(meta: Optional[Mapping], u: str):
    if not meta or u not in meta:
        return None
    m = meta[u]
    return (m.get("gender"), m.get("age_group"))


def build_comparisons(
    sessions_by_user: Mapping[str, Sequence[str]],
    user_meta: Optional[Mapping[str, Mapping]] = None,
    n_enroll: int = 5,
    n_genuine: int = 10,
    n_impostor: int = 20,
    seed: int = 0,
    allow_fewer_genuine: bool = False,
) -> Tuple[List[KVCSubject], List[str]]:
    """Build KVC-style comparisons from ``{user_id: [session_id, ...]}``.

    The first ``n_enroll`` sessions of each user (input order) enrol, the next
    ``n_genuine`` verify. Impostor sessions are drawn from other users' sessions;
    with ``user_meta`` ({user: {"gender", "age_group"}}) half are "similar"
    (same gender and age group) and half "dissimilar" (different gender *and*
    age group), as in KVC. Without metadata all are drawn at random.
    Returns (subjects, skipped_user_ids).

    Impostor sessions come from all users in ``sessions_by_user`` (also those
    skipped as subjects), excluding their first ``n_enroll`` sessions.
    """
    rng = np.random.default_rng(seed)
    users = [u for u in sessions_by_user]
    need = n_enroll + (1 if allow_fewer_genuine else n_genuine)
    eligible = [u for u in users if len(sessions_by_user[u]) >= need]
    skipped = [u for u in users if u not in set(eligible)]
    pool_users = np.array(users)
    groups = {u: _group_of(user_meta, u) for u in users}

    def draw(owner_choices: np.ndarray, count: int) -> Tuple[List[str], List[str]]:
        """One session from each of ``count`` other users (with replacement only
        when there are fewer users than ``count``). Impostor sessions are never
        another user's enrolment sessions (spec 3), unless that user has no others."""
        sids, owners = [], []
        if len(owner_choices) == 0:
            return sids, owners
        for o in rng.choice(owner_choices, size=count, replace=len(owner_choices) < count):
            ss = sessions_by_user[o]
            pool = ss[n_enroll:] if len(ss) > n_enroll else ss
            sids.append(pool[rng.integers(len(pool))])
            owners.append(str(o))
        return sids, owners

    subjects = []
    for u in eligible:
        ss = list(sessions_by_user[u])
        others = pool_users[pool_users != u]
        if user_meta is not None and groups[u] is not None:
            gu = groups[u]
            sim = np.array([o for o in others if groups[o] == gu])
            dis = np.array(
                [o for o in others if groups[o] is not None and groups[o][0] != gu[0] and groups[o][1] != gu[1]]
            )
            h = n_impostor // 2
            s1, o1 = draw(sim if len(sim) else others, h)
            s2, o2 = draw(dis if len(dis) else others, n_impostor - h)
            imp, own, flag = s1 + s2, o1 + o2, [True] * len(s1) + [False] * len(s2)
        else:
            imp, own = draw(others, n_impostor)
            flag = [None] * len(imp)
        subjects.append(
            KVCSubject(u, ss[:n_enroll], ss[n_enroll : n_enroll + n_genuine], imp, own, flag)
        )
    return subjects, skipped


def pair_list(subjects: Sequence[KVCSubject]) -> List[Tuple[str, str]]:
    """Flatten to one-to-one (enrolment, verification) comparisons, like the
    KVC comparison files."""
    out = []
    for s in subjects:
        for v in s.genuine + s.impostor:
            for e in s.enroll:
                out.append((e, v))
    return out


def score_comparisons(
    subjects: Sequence[KVCSubject],
    embeddings: Mapping[str, np.ndarray],
    to_unit_interval: bool = True,
    template: str = "mean_score",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Score every verification session against its subject's enrolment set.

    ``template="mean_score"`` (KVC): mean of the cosines with each enrolment
    session. ``template="mean_embedding"`` (spec 2): cosine with the normalised
    mean enrolment embedding. Returns (labels, scores, subject_index,
    impostor_owner) with one row per verification session (30 per subject in
    the full protocol). Cosine is mapped to [0, 1] with (c + 1) / 2 (KVC's score
    range; the mapping is monotone so it changes no metric except the fairness
    ratios and SIR)."""
    if template not in ("mean_score", "mean_embedding"):
        raise ValueError("template must be 'mean_score' or 'mean_embedding'")
    labels, scores, subj, owner = [], [], [], []
    for n, s in enumerate(subjects):
        E = np.stack([embeddings[e] for e in s.enroll])
        V = np.stack([embeddings[v] for v in s.genuine + s.impostor])
        if template == "mean_score":
            sc = (V @ E.T).mean(axis=1)
        else:
            t = E.mean(axis=0)
            sc = V @ (t / max(np.linalg.norm(t), 1e-12))
        if to_unit_interval:
            sc = (sc + 1) / 2
        scores.append(sc)
        labels.append(np.r_[np.ones(len(s.genuine)), np.zeros(len(s.impostor))])
        subj.append(np.full(len(sc), n))
        owner.append(np.array([s.subject] * len(s.genuine) + list(s.impostor_owner)))
    return np.concatenate(labels), np.concatenate(scores), np.concatenate(subj), np.concatenate(owner)


def kvc_report(
    labels,
    scores,
    subject_index,
    attrs=None,
    sir_comp_type=None,
) -> Dict:
    """Global and mean per-subject KVC metrics (percent), plus optional fairness.

    ``attrs``: per-score demographic group (e.g. of the enrolled subject) for
    STD/SER/FDR/IR/GARBE. ``sir_comp_type``: (n_impostor, 2) group pairs for
    the impostor scores, for SIR.
    """
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=np.float64)
    subject_index = np.asarray(subject_index)
    e, t = compute_eer(labels, scores)
    glob = {
        "eer": 100 * e,
        "fnmr@0.1%fmr": 100 * compute_fnmr(labels, scores, 0.001)[0],
        "fnmr@1%fmr": 100 * compute_fnmr(labels, scores, 0.01)[0],
        "fnmr@10%fmr": 100 * compute_fnmr(labels, scores, 0.1)[0],
        "auc": 100 * compute_auc(labels, scores),
        "accuracy": 100 * compute_acc(labels, scores, t),
        "eer_threshold": t,
        "n_scores": int(len(scores)),
    }
    order = np.argsort(subject_index, kind="stable")
    bounds = np.r_[0, np.cumsum(np.bincount(subject_index[order]))]
    per = {"eer": [], "auc": [], "accuracy": [], "rank1": []}
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b == a:
            continue
        idx = order[a:b]
        l, s = labels[idx], scores[idx]
        if l.min() == l.max():
            continue
        se, st = compute_eer(l, s)
        per["eer"].append(se)
        per["auc"].append(compute_auc(l, s))
        per["accuracy"].append(compute_acc(l, s, st))
        per["rank1"].append(compute_rank(l, s, 1))
    mean = {k: 100 * float(np.mean(v)) for k, v in per.items()}
    mean["n_subjects"] = len(per["eer"])
    out = {"global": glob, "mean_per_subject": mean}
    if attrs is not None:
        attrs = np.asarray(attrs)
        try:
            out["fairness"] = {
                "std": 100 * compute_std(labels, scores, attrs, t)[0],
                "ser": compute_ser(labels, scores, attrs, t)[0],
                "fdr": 100 * compute_fdr(labels, scores, attrs, t),
                "ir": compute_ir(labels, scores, attrs, t),
                "garbe": 100 * compute_garbe(labels, scores, attrs, t),
            }
        except (ValueError, ZeroDivisionError) as err:  # e.g. a group without impostors
            out["fairness"] = {"error": str(err)}
    if sir_comp_type is not None:
        imp = labels == 0
        try:
            out.setdefault("fairness", {})["sir"] = compute_sir(scores[imp], sir_comp_type)[0]
        except ValueError as err:
            out.setdefault("fairness", {})["sir_error"] = str(err)
    return out


def evaluate_kvc(
    session_ids: Sequence[str],
    user_ids: Sequence[str],
    embeddings: np.ndarray,
    user_meta: Optional[Mapping[str, Mapping]] = None,
    seed: int = 0,
    allow_fewer_genuine: bool = False,
    n_enroll: int = 5,
    n_genuine: int = 10,
    n_impostor: int = 20,
    template: str = "mean_score",
) -> Dict:
    """Run the KVC protocol on our own embedded test sessions."""
    by_user: Dict[str, List[str]] = {}
    for sid, u in zip(map(str, session_ids), map(str, user_ids)):
        by_user.setdefault(u, []).append(sid)
    emb = {str(s): embeddings[i] for i, s in enumerate(session_ids)}
    subjects, skipped = build_comparisons(
        by_user, user_meta, n_enroll, n_genuine, n_impostor, seed, allow_fewer_genuine
    )
    if not subjects:
        raise ValueError("no user has enough sessions for the KVC protocol")
    labels, scores, subj, owner = score_comparisons(subjects, emb, template=template)
    attrs = sir = None
    if user_meta:
        g = [_group_of(user_meta, subjects[i].subject) for i in subj]
        if all(x is not None for x in g):
            attrs = np.array([f"{a}|{b}" for a, b in g])
            imp = labels == 0
            sir = np.stack(
                [attrs[imp], np.array([("%s|%s" % _group_of(user_meta, o)) for o in owner[imp]])], axis=1
            )
    rep = kvc_report(labels, scores, subj, attrs, sir)
    rep["protocol"] = {
        "subjects": len(subjects),
        "skipped_users": skipped,
        "n_enroll": n_enroll,
        "n_genuine": n_genuine,
        "n_impostor": n_impostor,
        "template": template,
        "genuine_scores": int(labels.sum()),
        "impostor_scores": int((labels == 0).sum()),
    }
    return rep


# --------------------------------------------------------------------------
# KVC file formats
# --------------------------------------------------------------------------


def read_comparisons(path) -> List[Tuple[str, str]]:
    """Read a KVC ``<scenario>_comparisons.txt`` (a Python list literal of
    session-id pairs on one line). Parsed with ast.literal_eval, never eval."""
    with open(path) as f:
        comps = ast.literal_eval(f.readline())
    return [tuple(map(str, c)) for c in comps]


def write_predictions(scores: Sequence[float], path) -> None:
    """Write ``<scenario>_predictions.txt`` in the format the CodaLab scorer reads."""
    s = np.asarray(scores, dtype=np.float64)
    if s.min() < 0 or s.max() > 1:
        raise ValueError("KVC expects scores in [0, 1]")
    with open(path, "w") as f:
        f.write(str([float(x) for x in s]))


_KEYCODE_TO_CODE = {
    8: "Backspace", 9: "Tab", 13: "Enter", 16: "ShiftLeft", 17: "ControlLeft", 18: "AltLeft",
    20: "CapsLock", 27: "Escape", 32: "Space", 37: "ArrowLeft", 38: "ArrowUp", 39: "ArrowRight",
    40: "ArrowDown", 46: "Delete", 186: "Semicolon", 187: "Equal", 188: "Comma", 189: "Minus",
    190: "Period", 191: "Slash", 192: "Backquote", 219: "BracketLeft", 220: "Backslash",
    221: "BracketRight", 222: "Quote",
}


def _keycode_to_code_key(kc: int) -> Tuple[str, str]:
    if 65 <= kc <= 90:
        return f"Key{chr(kc)}", chr(kc).lower()
    if 48 <= kc <= 57:
        return f"Digit{chr(kc)}", chr(kc)
    code = _KEYCODE_TO_CODE.get(kc, f"Unidentified{kc}")
    key = " " if kc == 32 else code
    return code, key


def kvc_array_to_session(arr, session_id: str, user_id: str, device: str) -> Session:
    """Convert one KVC session (array rows: press_ms, release_ms, keycode) to
    the project session spec."""
    a = np.asarray(arr, dtype=np.float64)
    events = []
    for p, r, kc in a:
        code, key = _keycode_to_code_key(int(kc))
        events.append({"type": "down", "code": code, "key": key, "t": float(p)})
        events.append({"type": "up", "code": code, "key": key, "t": float(r)})
    events.sort(key=lambda e: (e["t"], e["type"] == "down"))
    return Session.from_dict({"session_id": str(session_id), "user_id": str(user_id), "device": device,
                              "source": "kvc", "events": events})


def kvc_dataset_to_sessions(dev_set: Mapping, device: str) -> List[Session]:
    """Convert a KVC dev set (``{user: {session: array}}``, loaded with
    ``np.load(path, allow_pickle=True).item()``) to a list of sessions."""
    out = []
    for u, sessions in dev_set.items():
        for sid, arr in sessions.items():
            out.append(kvc_array_to_session(arr, f"{u}/{sid}", str(u), device))
    return out


def compare_to_leaderboard(report: Mapping, scenario: str = "desktop") -> List[Dict]:
    """Rows placing ``report`` among the published KVC-onGoing results.

    Only meaningful when ``report`` was computed on the KVC evaluation data
    (CodaLab). On other data it is a rough reference, not a ranking."""
    lb = LEADERBOARD[scenario]
    g = report["global"]["eer"]
    p = report["mean_per_subject"]["eer"]
    per = {row[0]: row[1] for row in lb["per_subject"]}
    rows = []
    for team, ge, *_ in lb["global"]:
        pe = per.get(team)
        rows.append({
            "team": team,
            "global_eer": ge,
            "beats_global": g < ge,
            "per_subject_eer": pe,
            "beats_per_subject": None if pe is None else p < pe,
        })
    return rows
