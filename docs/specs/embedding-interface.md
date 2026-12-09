# Spec 2: embedding interface

Code: [`keystroke/interfaces.py`](../../keystroke/interfaces.py).

The model is an **open-set encoder**, not a classifier:

```
session (any text, any length) -> encoder -> unit vector in R^d   (d = 64..256)
enroll(user)  = normalize(mean of k session embeddings)
verify(probe) = cosine(enrollment, embed(probe)) >= threshold (calibrated on validation users)
identify      = argmax over enrolled users of the cosine score
```

```python
class Embedder(Protocol):
    name: str
    dim: int
    def embed(self, sessions: Sequence[Session]) -> np.ndarray: ...  # [n, dim], rows L2-normalised
```

* `Session` is the parsed event-schema object (`keystroke.schema.Session`).
* `embed` must be deterministic in eval mode and must not look at `user_id`.
* Every row has unit L2 norm (checked by the eval harness).
* Score between two embeddings / templates is cosine similarity (higher = same user).
  Models that need a different score expose `score(a, b)`; the harness uses it if present.

## Splits

`splits/<dataset>.json`:

```json
{"dataset": "aalto-desktop", "seed": 0,
 "train": ["user ids"], "val": ["user ids"], "test": ["user ids"]}
```

* `train`, `val` and `test` user sets are **disjoint** (checked by `keystroke.splits.check`).
* Thresholds, score normalisation and hyper-parameters are tuned on `val` only.
* `test` is touched once per reported number.
