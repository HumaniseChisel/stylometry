# Data and TypeNet baseline: measured results

Every number here was produced in this repo by the command shown, on CPU
(4 threads). Nothing is copied from papers except where marked "published".

## CMU DSL-StrongPassword, user-disjoint (2026-12-09)

```bash
python -m keystroke.datasets.prepare cmu --src data/raw/cmu/DSL-StrongPasswordData.csv --out data/stores/cmu.npz
python tools/cmu_benchmark.py --store data/stores/cmu.npz --out runs/cmu_bench --steps 2000 \
       --train-args "--K 8 --threads 4"
```

Protocol (Killourhy & Maxion 2009): per subject, enroll on reps 1-200, score
reps 201-400 as genuine and the first 5 reps of every impostor; report the
mean per-subject EER. The encoder trains on 4 of 5 user folds (35 train
users, 5 val users) and is scored on the held-out fold, with impostors drawn
from that held-out fold only ("strict"), so no test subject or impostor was
seen in training. Scaled Manhattan is scored under the same strict protocol.

| Scorer | Mean per-subject EER |
|---|---|
| Scaled Manhattan, original protocol, all 50 impostors (published 0.096) | 0.0962 |
| Scaled Manhattan, strict | 0.0912 |
| TypeNet-style embedding, cosine, strict | 0.1135 |
| Embedding + scaled Manhattan, z-score fusion, strict | **0.0701** |

Per fold (embedding / scaled Manhattan / fused):

```
fold 0: embedding 0.1314  scaled-manhattan 0.0927  fused 0.0886
fold 1: embedding 0.0889  scaled-manhattan 0.0998  fused 0.0566
fold 2: embedding 0.0714  scaled-manhattan 0.0549  fused 0.0440
fold 3: embedding 0.1469  scaled-manhattan 0.0914  fused 0.0836
fold 4: embedding 0.1272  scaled-manhattan 0.1168  fused 0.0760
```

The scaled Manhattan row reproduces the paper's 0.096, which checks the
loader and the protocol. With only 35 training users the embedding alone
trails the per-user distance model, but it carries different information:
the fusion cuts the classic detector's error by about a quarter. A deep
encoder needs many more users to win on its own; that is what the Aalto data
is for.

## Smoke checks

* `python -m keystroke.eval run --encoder keystroke.typenet.embedder:load_encoder ...`
  runs end to end on CMU session JSONL (harness integration only; the
  60-step checkpoint used there is not a result).
* `pytest tests`: the new dataset tests pass. Two staging tests fail in this
  sandbox for environment reasons (matplotlib not installed; jsonschema
  missing in the venv), with or without this branch.

## Enrolment size and score normalisation (2026-12-09)

Same five CMU fold checkpoints, scored with the eval harness on each held-out
fold (`python -m keystroke.typenet.evaluate ... --ks 1 5 10 50 200 --norms none
znorm snorm asnorm --max-probes 200`; cohort = 500 train users' sessions).
One "session" here is one 11-key password rep. Mean over the 5 folds:

| Enrolment reps | none: EER / mean-user EER | s-norm: EER / mean-user EER | rank-1 (none) |
|---|---|---|---|
| 1 | 0.366 / 0.341 | 0.353 / 0.323 | 0.216 |
| 5 | 0.286 / 0.253 | 0.277 / 0.246 | 0.363 |
| 10 | 0.257 / 0.229 | 0.252 / 0.227 | 0.423 |
| 50 | 0.199 / 0.176 | 0.191 / 0.169 | 0.532 |
| 200 | 0.153 / 0.139 | 0.147 / 0.132 | 0.663 |

Averaging more enrolment samples is by far the biggest lever on such short
inputs. S-norm helps a little at every size; z-norm is mixed. AS-norm is worse
than no normalisation everywhere (0.203 at 200 reps): its cohort here is raw
sessions, so the top-200 closest cohort scores mostly come from one or two
cohort users.

Fixed by scoring against one template per cohort user (now the default,
`--cohort-mode templates`) and a top-k that fits a 35-user cohort
(`--asnorm-top-k 10`). Mean over 5 folds, global EER / mean-user EER:

| Enrolment reps | none | s-norm | AS-norm, session cohort | AS-norm, template cohort |
|---|---|---|---|---|
| 5 | 0.286 / 0.253 | 0.277 / 0.245 | 0.332 / 0.305 | 0.276 / 0.239 |
| 50 | 0.199 / 0.176 | 0.191 / 0.168 | 0.257 / 0.233 | 0.192 / 0.175 |
| 200 | 0.153 / 0.139 | 0.147 / 0.132 | 0.203 / 0.189 | 0.150 / 0.138 |

AS-norm now matches s-norm instead of hurting. With only 35 cohort users it
has little room to beat it; on Aalto (thousands of cohort users) it is worth
testing again. These harness numbers are not comparable to the benchmark table above, which
uses the classic CMU impostor protocol.

## BKSD (85 users, EN + AR passwords and phrases)

```bash
python -m keystroke.datasets.prepare bksd --src data/raw/bksd --out data/stores/bksd.npz \
       --splits splits/bksd.json --n-val 8 --n-test 17
python -m keystroke.typenet.train --store data/stores/bksd.npz --splits splits/bksd.json \
       --out runs/bksd --max-len 32 --steps 2000 --eval-every 500 --K 8 --threads 4
python -m keystroke.typenet.evaluate --store data/stores/bksd.npz --splits splits/bksd.json \
       --ckpt runs/bksd/best.pt --part test --ks 1 5 10 50 --norms none znorm snorm --max-probes 200
```

60 train users; test = 17 unseen users, 13,484 sessions. Key identity is
unknown in BKSD, so the model sees timing only.

| Enrolment sessions | none: EER / mean-user EER | s-norm: EER / mean-user EER | rank-1 (none) |
|---|---|---|---|
| 1 | 0.226 / 0.199 | 0.219 / 0.190 | 0.381 |
| 5 | 0.153 / 0.146 | 0.155 / 0.141 | 0.484 |
| 10 | 0.139 / 0.130 | 0.150 / 0.120 | 0.546 |
| 50 | 0.117 / 0.117 | 0.121 / 0.104 | 0.643 |

## Training speed, to size GPU runs

```bash
python tools/time_step.py --users 600 --steps 8 --warmup 2 --threads 4
```

Measured on this sandbox's CPU (4 threads), baseline model (738k
parameters), batch 128 users x 4 sessions, 70 keys per session:
4.96 s per step, 103 sessions/s, so **6.7 hours per epoch** of 2.5M
sessions (about the size of Aalto desktop: 168k participants x 15
sentences). Building a batch takes 2 ms, so data loading is not the limit.

Estimate, not measured: one epoch is about 0.7 PFLOP of training compute
(analytic count in the script). A T4 (8 TFLOPS fp32 peak) running cuDNN
LSTMs at 15-35% of peak would take roughly 4-10 minutes per epoch, so 10
epochs is on the order of 1-2 GPU-hours. A T4 is enough for this baseline;
bigger models (transformers, larger hidden sizes, ensembles) scale from
there. Running `tools/time_step.py --device cuda` on the GPU replaces this
estimate with a measurement.
