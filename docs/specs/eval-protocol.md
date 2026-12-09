# Spec 3: evaluation protocol

Code: `keystroke.eval` (harness), `python -m keystroke.eval --help`.

## Verification (primary)

For each test user: the first `k` sessions (k ∈ {1, 5}) are enrollment, the next `n_gen` are
genuine probes. Impostor probes are sessions of other test users (never enrollment sessions).

Default protocol mirrors **KVC-onGoing** so numbers are comparable:

* k = 5 enrollment sessions, 10 genuine probes per user,
  impostors: 1 session from each of 20 other users (seeded) → 10 genuine + 20 impostor scores per user.
* Score = cosine(normalised mean of enrollment embeddings, probe embedding).
  (A "mean of k pairwise distances" variant, as in TypeNet, is also reported.)

Reported metrics:

| metric | how |
|---|---|
| **Global EER** | one threshold over all scores of all users (KVC "global distributions") |
| **Mean per-subject EER** | EER per user, averaged (KVC "mean per-subject", TypeNet style) |
| FNMR @ FMR = 0.1 %, 1 %, 10 % | global |
| AUC | global |
| DET curve | saved as PNG + CSV |
| Rank-1 / Rank-5 identification | 1:N over all test users' enrollment templates |

Both k = 1 and k = 5 are reported. Sequence length (keystrokes per session) is reported with
every number (TypeNet/KVC use 50–150).

## Datasets and the numbers to beat

| dataset | metric | best published | source |
|---|---|---|---|
| KVC-onGoing desktop (Aalto) | global EER | 3.33 % (Type2Branch / LSIA) | KVC-onGoing paper, Table IV |
| KVC-onGoing desktop | mean per-subject EER | 0.77 % (Type2Branch) | same |
| KVC-onGoing mobile | global EER | 3.61 % (Type2Branch) | same |
| Aalto desktop, TypeNet protocol | per-subject EER, k=5, L=50 | 2.2 % (TypeNet) | Acien et al. 2021 |
| CMU DSL-StrongPassword (fixed text, 51 users) | EER | ~9.6 % classic (Manhattan scaled); deep metric models report lower | Killourhy & Maxion 2009 |

Official KVC numbers require submitting scores to the KVC CodaLab server (its data needs
registration). Our local "KVC-like" numbers use the same protocol on held-out Aalto users and
are labelled as local, never as leaderboard numbers.

## Implementation notes (`keystroke.eval`)

* `python -m keystroke.eval run --data DIR --splits splits.json --encoder pkg.mod:factory` writes
  `results.json`, `summary.md`, `det.png`, `det.csv`, `cmc.png`. Details: `keystroke/eval/README.md`.
* Two metric conventions are kept apart. `keystroke.eval.metrics` is ISO/IEC 19795-1 style (EER
  interpolated at the crossing, FNMR@FMR = lowest FNMR with FMR ≤ target). `keystroke.eval.kvc`
  mirrors the official KVC `utils/metrics.py` (nearest ROC point for EER and FNMR@FMR,
  `score > threshold` accuracy, per-subject threshold at the subject's EER point). Use `kvc` when
  putting a number next to the leaderboard.
* With 10 genuine + 20 impostor scores per subject, KVC's mean per-subject accuracy cannot exceed
  96.67 % (the per-subject threshold sits on a genuine score that `>` rejects). Compare per-subject
  EER and Rank-1, not accuracy.
* The KVC protocol is reported with both templates: `mean_score` (KVC's own fusion) and
  `mean_embedding` (spec 2).
* Thresholds fixed on `val` users are applied to `test` and the resulting FMR/FNMR is reported.
* Score normalisation (z, t, s, adaptive s-norm) uses a cohort drawn from `train` users only.
