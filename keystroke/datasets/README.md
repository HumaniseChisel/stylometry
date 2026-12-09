# Datasets, splits and the TypeNet baseline

Public keystroke datasets loaded into the shared session schema
(`docs/specs/event-schema.md`), packed for fast training, split by user, and a
TypeNet-style embedder that implements the `Embedder` interface
(`docs/specs/embedding-interface.md`) and runs through the eval harness.

```
keystroke/datasets/loaders/   local, cmu, bksd, aalto (desktop + mobile), kvc -> Session objects
keystroke/datasets/keymaps.py legacy JS keyCode and typed characters -> KeyboardEvent.code
keystroke/datasets/store.py   packed .npz store (concatenated keystrokes + offsets),
                              store_features (spec features + clipped seconds), pad_batch
keystroke/datasets/prepare.py CLI: raw dataset -> store (+ splits, + JSONL)
keystroke/splits.py           user-disjoint splits in the spec format, with check
keystroke/typenet/            model, losses, train, embedder, evaluate
tools/cmu_benchmark.py        CMU protocol with a user-disjoint encoder
tools/fetch_release.sh        pull dataset files attached to a GitHub release
tools/run_aalto.sh            Aalto end to end: store, splits, train, test
```

Raw files go in `data/raw/<dataset>/` and stores in `data/stores/`; `data/`
is git-ignored. Splits are small and live in `splits/`.

## Features

`store_features` gives 12 channels per keystroke. Channels 0-5 are exactly
`keystroke.features.featurize(session)["x"]` (a test checks this): signed log
(10 ms scale) of hold, DD, UD (negative kept), UU, DU, and a flag for a key
never released. Channels 6-10 are the same five intervals in seconds, clipped
to [-1, 3], and channel 11 marks a session's first keystroke. Key identity is
`keystroke.features.code_id`, embedded by the model (current and previous key).

## Datasets

| Dataset | Users | Text | Status here |
|---|---|---|---|
| Repo samples (`backend/model/src/model/data`) | 2 | fixed sentence | loaded |
| CMU DSL-StrongPassword (Killourhy & Maxion 2009) | 51 | `.tie5Roanl` x400 | loaded (public CSV, cite DSN-2009) |
| BKSD bilingual (Altwaijry, MIT licence) | 85 | passwords and phrases, EN + AR | loaded; typed text unknown, so keys are `Unidentified` |
| Aalto 136M desktop (Dhakal et al. 2018) | 168k | sentences | loader ready; files arriving through the `datasets-aalto` release |
| Aalto mobile (Palin et al. 2019) | 37k+ | sentences | loader ready; same release |
| KVC-onGoing (Stragapede et al.) | Aalto subsets | official comparisons | loader ready; **needs registration** |
| Clarkson II, Buffalo | 100+ | free text | need licence agreements with their owners |

* **Aalto**: this sandbox cannot reach `userinterfaces.aalto.fi` or Zenodo,
  so the zips are attached to a GitHub release on this repo (tag
  `datasets-aalto`, parts under 2 GB). `tools/fetch_release.sh` downloads
  them into `data/raw/datasets-aalto/` and rejoins split parts.
* **KVC**: register through the
  [challenge repo](https://github.com/gstrag/Keystroke-Verification-Challenge)
  and CodaLab, then download "Public Data". KVC subjects are Aalto
  participants, so a KVC model trains on the KVC dev set only. Official
  scoring and the CodaLab predictions file come from
  `python -m keystroke.eval kvc-score`.

## Commands

```bash
python -m keystroke.datasets.prepare cmu --src data/raw/cmu/DSL-StrongPasswordData.csv \
       --out data/stores/cmu.npz --splits splits/cmu.json
python -m keystroke.datasets.prepare bksd --src data/raw/bksd --out data/stores/bksd.npz
python -m keystroke.datasets.prepare local --src backend/model/src/model/data --out data/stores/local.npz
python -m keystroke.datasets.prepare aalto --src data/raw/datasets-aalto/Keystrokes.zip \
       --out data/stores/aalto_desktop.npz --splits splits/aalto_desktop.json --n-val 1000 --n-test 10000
python -m keystroke.datasets.prepare kvc --src data/raw/kvc/desktop --scenario desktop \
       --out data/stores/kvc_desktop_dev.npz --splits splits/kvc_desktop.json --n-val 1000 --test-frac 0

python -m keystroke.typenet.train --store data/stores/aalto_desktop.npz --splits splits/aalto_desktop.json \
       --out runs/aalto_desktop --max-len 100 --P 128 --K 4 --steps 50000
python -m keystroke.typenet.evaluate --store data/stores/aalto_desktop.npz --splits splits/aalto_desktop.json \
       --ckpt runs/aalto_desktop/best.pt --part test --norms none snorm

# or through the harness, on session JSONL (prepare --jsonl writes it)
python -m keystroke.eval run --data data/cmu_sessions.jsonl --splits splits/cmu.json \
       --encoder keystroke.typenet.embedder:load_encoder --encoder-arg checkpoint=runs/x/best.pt
```

```python
from keystroke.typenet.embedder import TypeNetEmbedder
emb = TypeNetEmbedder.load("runs/aalto_desktop/best.pt")
E = emb.embed(sessions)            # Session list -> float32[n, 128], unit norm
template = emb.enroll(sessions[:5])
score = float(E[5] @ template)     # cosine, higher = same person
```

## Results

Only numbers measured in this repo, with the command behind them: see
`docs/results/data-baseline.md`.
