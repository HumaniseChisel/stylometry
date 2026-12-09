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
