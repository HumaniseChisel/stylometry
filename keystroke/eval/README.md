# keystroke.eval: evaluation harness (spec 3)

Open-set evaluation for any encoder that maps typing sessions to L2-normalised
embeddings. Test users are never seen in training; we enrol them with *k*
sessions and score the rest.

What it reports, for every enrolment size *k* (default 1 and 5) and every score
normalisation:

| | |
|---|---|
| Verification | EER, FNMR (FRR) at FMR (FAR) = 0.1 %, 1 %, 10 %, AUC, d′, DET curve, mean and median per-user EER, optional subject-level bootstrap CI for the EER |
| Identification (1:N, closed set) | Rank-1, Rank-5, Rank-10, CMC curve; ties count as errors |
| Score normalisation | `none`, `znorm`, `tnorm`, `snorm`, `asnorm` (adaptive s-norm), using a cohort from non-test users |
| KVC-onGoing | The challenge protocol (5 enrolment, 10 genuine, 20 impostor sessions per subject, scores averaged over enrolment) and its metrics: global EER, FNMR @ 0.1/1/10 % FMR, AUC, accuracy; mean per-subject EER, AUC, accuracy, Rank-1; fairness STD, SER, FDR, IR, GARBE, SIR when demographics are given |

All `k` settings use the same probe sessions, so they compare directly.

## Install and test

```bash
pip install -e ".[dev]"      # from the repo root
pytest tests/eval
```

## Plug in a model

An encoder is a `keystroke.interfaces.Embedder` (spec 2): `embed(sessions) ->
np.ndarray[n, d]` with L2-normalised rows, where sessions are
`keystroke.schema.Session` objects (spec 1). If it also has
`score(templates [m, d], probes [n, d]) -> [m, n]`, the harness uses that
instead of cosine. Site v1 logs (`keystrokeLogs`) are converted on load.

Splits file: `{"train": [user ids], "val": [...], "test": [...]}`. Test users
must be disjoint from train and val (the loader refuses otherwise). When val
users are present, thresholds are fixed on them (EER point and FMR targets) and
the resulting test FMR/FNMR is reported, which is what a deployment would see.

```bash
python -m keystroke.eval run \
  --data path/to/sessions/ --splits splits.json \
  --encoder mypkg.model:load_encoder --encoder-arg checkpoint=\"runs/best.pt\" \
  --k 1 5 --norm none snorm asnorm --out results/my_model
```

or from Python:

```python
from keystroke.eval import EvalConfig, run_evaluation, load_sessions, load_splits
res = run_evaluation(encoder, load_sessions("data/"), load_splits("splits.json"),
                     EvalConfig(ks=(1, 5), norms=("none", "snorm")), out_dir="results/x")
```

`--encoder handcrafted` runs the built-in classical baseline (latency
statistics + frequent digraphs, fitted on the train split); `--encoder random`
is a chance-level sanity check. `--by-device` evaluates each device separately.

Output: `results.json` (every number plus DET and CMC points), `summary.md`,
`det.png`, `det.csv`, `cmc.png`. Keystrokes per session are reported with every run.

Already have embeddings? Use `keystroke.eval.protocol.evaluate_embeddings(E, user_ids, cfg, cohort)`.

## Metric conventions

Scores are similarities, a comparison is accepted when `score >= threshold`.
`keystroke.eval.metrics` uses the ISO/IEC 19795-1 conventions: EER linearly
interpolated at the FMR/FNMR crossing, FNMR@FMR=x is the lowest FNMR with FMR at
most x. A target is flagged unresolvable when there are fewer than 10 impostor
scores per allowed false match.

`keystroke.eval.kvc` instead mirrors the official KVC code
([utils/metrics.py](https://github.com/gstrag/Keystroke-Verification-Challenge/blob/main/utils/metrics.py),
linked from [BiDAlab/Keystroke_Verification_Challenge](https://github.com/BiDAlab/Keystroke_Verification_Challenge))
operation for operation: sklearn `roc_curve` with defaults, EER at the nearest
ROC point, FNMR at the ROC point nearest the target FMR, accuracy with
`score > threshold`, per-subject threshold at the subject's EER point, Rank-1 by
the same sort. One consequence worth knowing: with 10 genuine and 20 impostor
scores, mean per-subject accuracy tops out at 96.67 % even for a perfect model
(the threshold sits on a genuine score that `>` then rejects), which is why the
leaderboard's per-subject accuracies all sit just below that.

Not public: the exact demographic grouping the CodaLab scorer uses for the
fairness metrics, so ours are indicative only.

## Reference: KVC-onGoing leaderboard (arXiv:2412.20530), in %

| | Desktop global EER | Desktop per-subject EER | Desktop Rank-1 | Mobile global EER | Mobile per-subject EER | Mobile Rank-1 |
|---|---|---|---|---|---|---|
| LSIA (Type2Branch) | 3.33 | 0.77 | 98.04 | 3.61 | 1.03 | 96.11 |
| VeriKVC | 4.03 | 1.32 | 95.67 | 3.78 | 1.35 | 94.64 |
| Keystroke Wizards | 5.22 | 1.78 | 94.04 | 5.83 | 2.66 | 88.05 |

These are on the KVC evaluation set (15,000 desktop / 5,000 mobile subjects).
Numbers from our own data are not comparable to them; to get a leaderboard
number, convert the KVC data with `keystroke.eval.kvc.kvc_dataset_to_sessions`, score its
comparison file with `python -m keystroke.eval kvc-score` and submit the predictions to
CodaLab. The KVC data needs the organisers' licence form first.

## Scale

On synthetic 64-d embeddings for 15,000 test users (KVC desktop size, 150,000
probes, 5 M sampled impostor scores per setting) the open-set protocol took
175 s for four settings (k ∈ {1, 5} × {none, snorm}) and the KVC protocol 40 s,
on a 4-core machine.
