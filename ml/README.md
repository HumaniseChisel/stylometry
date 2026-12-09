# ml/ — keystroke dynamics data and models

`ksd` is the data and baseline-model package: dataset loaders into the shared
session schema, offline features, user-disjoint splits, and a TypeNet-style
embedder exposing `embed(sessions)`.

```
ksd/schema.py     session JSON (spec 1), validation, down/up pairing
ksd/keys.py       KeyboardEvent.code vocabulary; legacy keyCode / character maps
ksd/store.py      packed .npz store (concatenated keystrokes + offsets)
ksd/loaders/      local, cmu, bksd, aalto (desktop + mobile), kvc
ksd/features.py   hold, DD, UD (negative kept), UU, DU; signed-log + clipped seconds
ksd/splits.py     user-disjoint train/val/test splits (spec 2)
ksd/model.py      TypeNet-style LSTM, key embeddings, masked stats pooling, L2 output
ksd/losses.py     SupCon, batch-hard triplet, AM-softmax
ksd/train.py      P x K batches, KVC-style validation, best.pt by val EER
ksd/embed.py      Embedder.load(ckpt).embed(sessions) -> np.ndarray[n, d]
ksd/metrics.py    minimal EER / FRR@FAR=1% (eval package on staging is the reference)
scripts/cmu_benchmark.py   CMU protocol with a user-disjoint encoder
```

## Setup

```bash
cd ml
python -m venv .venv && . .venv/bin/activate
pip install -e '.[dev]'          # numpy, pandas, torch
pytest -q tests
```

## Datasets

| Dataset | Users | Text | Status here |
|---|---|---|---|
| Repo samples (`backend/model/src/model/data`) | 2 | fixed sentence | loaded (v1 format: hold + down time only) |
| CMU DSL-StrongPassword (Killourhy & Maxion 2009) | 51 | `.tie5Roanl` x400 | loaded from a GitHub mirror (freely usable, cite DSN-2009) |
| BKSD bilingual (Altwaijry, MIT) | 85 | passwords / phrases, EN + AR | loaded; typed text unknown, so key ids are `Unidentified` |
| Aalto 136M desktop (Dhakal et al. 2018) | 168k | free-ish sentences | loader ready; **download blocked** (see below) |
| Aalto mobile, Typing37k / ITE (Palin 2019, Leino 2024) | 37k-46k | sentences | loader ready; **download blocked** |
| KVC-onGoing (Stragapede et al.) | 140k desktop + 40k mobile dev | Aalto subsets, official comparisons | loader + submission writer ready; **needs registration** |
| Clarkson II, Buffalo | 100+ | free text | need licence agreements with the owners |

Getting the blocked ones:

* **Aalto desktop / mobile**: the cloud sandbox's network reaches GitHub and
  PyPI but not `userinterfaces.aalto.fi` or `zenodo.org`. Attach the zips to
  a GitHub release on this repo (tag `datasets-aalto`, parts under 2 GB) and
  `scripts/fetch_release.sh` pulls them.
* **KVC**: fill in the KVC registration form and join the CodaLab
  competition with the same email (steps in the
  [challenge repo](https://github.com/gstrag/Keystroke-Verification-Challenge)),
  then download "Public Data" from the Participants tab. Results are only
  leaderboard-comparable on KVC's own comparisons file, and a KVC model must
  train on the KVC dev set only (KVC subjects are Aalto participants).

## Building stores and splits

```bash
python -m ksd.prepare local --src ../backend/model/src/model/data --out data/local.npz
python -m ksd.prepare cmu --src raw/DSL-StrongPasswordData.csv --out data/cmu.npz \
       --splits data/cmu_splits.json --n-val 10 --n-test 10
python -m ksd.prepare bksd --src raw/bksd --out data/bksd.npz
python -m ksd.prepare aalto --src raw/Keystrokes.zip --out data/aalto_desktop.npz \
       --splits data/aalto_desktop_splits.json --n-val 1000 --n-test 1000
python -m ksd.prepare kvc --src raw/KVC_data/desktop --scenario desktop --out data/kvc_desktop_dev.npz \
       --splits data/kvc_desktop_splits.json --n-val 1000 --test-frac 0
```

`--jsonl PATH` also writes the sessions in the shared JSON schema.

## Training and embedding

```bash
python -m ksd.train --store data/aalto_desktop.npz --splits data/aalto_desktop_splits.json \
       --out runs/aalto_desktop --max-len 100 --P 128 --K 4 --steps 50000
```

```python
from ksd.embed import Embedder
emb = Embedder.load("runs/aalto_desktop/best.pt")
E = emb.embed(sessions)            # schema sessions -> float32[n, 128], unit norm
template = emb.enroll(sessions[:5])
score = float(E[5] @ template)     # cosine, higher = same person
```

## Results

Only numbers measured in this repo go here, with the command that produced them.
See `RESULTS.md`.
