# Spec 1: raw keystroke event schema (v1)

Machine-readable version: [`event-schema.json`](event-schema.json) (JSON Schema 2020-12).
Validator: `python -m keystroke.schema path/to/session.json`.

## Why raw events

v1 of the site stored derived `holdTime` / `flightTime` per key, computed in the browser.
That lost information (negative flight times clamped to 0, overlaps lost, wrong "previous key"
in `handleKeyUp`). From v1 of this schema on, the site stores **only raw down/up events**;
every feature is computed offline by `keystroke.features`, so a bug in features is fixed by
re-running code, not by re-collecting data.

## Session object

```json
{
  "schema_version": 1,
  "session_id": "6f1c…",
  "user_id": "hussein",
  "source": "site",
  "device": "desktop",
  "prompt": "the quick brown fox jumps over the lazy dog",
  "events": [
    {"type": "down", "code": "KeyT",  "key": "t", "t": 56680.1},
    {"type": "down", "code": "KeyH",  "key": "h", "t": 56761.6},
    {"type": "up",   "code": "KeyT",  "key": "t", "t": 56749.5},
    {"type": "up",   "code": "KeyH",  "key": "h", "t": 56825.8}
  ]
}
```

Rules:

1. `events` are sorted by `t` (ties keep emission order). Producers must not reorder by key.
2. Overlaps (rollover: next key down before previous key up) are expected and must be kept.
3. `code` is `KeyboardEvent.code`; `key` is optional (privacy: a model must not need it).
4. Auto-repeat downs are dropped by producers or flagged `repeat: true`; consumers drop them.
5. An `up` with no matching earlier `down` for the same `code` is dropped by consumers; a `down`
   with no `up` gets no hold time (feature = missing, masked).
6. Corrections (Backspace etc.) are kept as normal events. Fixed-text collection may reject
   sessions with errors, but the event stream itself is never edited.
7. Storage: one JSON file per session, `data/<source>/<user_id>/<session_id>.json`, or JSONL
   (one session per line) for large converted corpora.

## Derived per-keystroke features (offline, `keystroke.features`)

Keystrokes are paired down/up events, ordered by **down time**. For keystroke *i*:

| feature | definition | notes |
|---|---|---|
| `hold`  | up_i − down_i | |
| `dd`    | down_i − down_{i−1} | first key: 0, masked |
| `ud`    | down_i − up_{i−1} | **may be negative** (overlap); never clamped |
| `uu`    | up_i − up_{i−1} | |
| `du`    | up_i − down_{i−1} | |
| `code`  | integer id of `code` from a fixed vocabulary | fed to an embedding layer, never scaled |

Times are in ms, transformed as `sign(x)·log1p(|x|/scale)` (or clipped and divided by a constant)
with constants fixed in code; no per-dataset `StandardScaler` fit on test users.
