# Raw keystroke capture

The site records every keydown and keyup as a raw event and posts one **session** per
typing round. Features (hold, flight, digraphs, ...) are computed offline from the events.

## Session format

Sessions follow [spec 1](specs/event-schema.md) exactly (`additionalProperties: false`), so
`keystroke.schema` and `keystroke.features` read them as they are. Everything the site
knows beyond the spec goes in `meta`.

```json
{
  "schema_version": 1,
  "session_id": "3f0c...",
  "user_id": "michael",
  "source": "site",
  "device": "desktop",
  "prompt": "She kept the old map folded inside her winter coat.",
  "events": [
    { "type": "down", "code": "KeyT", "key": "t", "t": 1200.125 },
    { "type": "down", "code": "KeyH", "key": "h", "t": 1270.5 },
    { "type": "up",   "code": "KeyT", "key": "t", "t": 1281.0 },
    { "type": "up",   "code": "KeyH", "key": "h", "t": 1342.875 }
  ],
  "meta": {
    "capture_version": 1,
    "task": { "mode": "copy", "prompt_id": "copy-01", "text": "..." },
    "device_info": { "user_agent": "...", "platform": "macOS", "touch": false, "timer_resolution_ms": 0.005 },
    "started_at": "2026-12-09T02:00:00.000Z",
    "time_origin": 1765245600000.123,
    "marks": [ { "type": "repeat", "t": 1500.0, "code": "Backspace" } ],
    "synthetic_up": [],
    "composing": []
  }
}
```

Validators: `site/src/lib/capture/validate.ts` and `backend/capture/src/capture/schema.py`.
Both run against [`tests/fixtures/sessions`](../tests/fixtures/sessions), which is also
checked against `docs/specs/event-schema.json`, and the page test checks every session the
page sends against that JSON Schema.

### Event fields

| Field | Meaning |
|---|---|
| `type` | `"down"` or `"up"` |
| `code` | `KeyboardEvent.code`, the physical key (`KeyA`, `ShiftLeft`, `Space`). `Unidentified` when the browser gives none (mobile soft keyboards). |
| `key` | `KeyboardEvent.key` at that moment. Can differ between a key's down and up (`A` then `a` if Shift was let go first). `Process` during IME composition. |
| `t` | ms on the `performance.now()` clock, taken from `event.timeStamp` (the time the browser created the event, so it excludes handler delay), rounded to 1 µs. Add `meta.time_origin` for wall-clock ms. |

### What the site guarantees beyond the spec

1. `t` never decreases; events are in the order the browser delivered them.
2. Overlapping presses are kept as they happened (down A, down B, up A, up B), so `ud`
   can be negative. Nothing is clamped.
3. Per `code`, downs and ups alternate, starting with a down and ending with an up, so
   pairing by `code` in order is always unambiguous. When a real keyup never arrives
   (window loses focus, tab hidden, the same key pressed again, session ends) the recorder
   adds an up at that moment and lists its index in **`meta.synthetic_up`**. Its time is
   not a real release: mask the hold time of those presses. Leaving the down open
   instead would make `keystroke.features.pair_keystrokes` treat the next real press of
   that key as auto-repeat.
4. Auto-repeat keydowns are not events. Each one is a `repeat` mark in `meta.marks`.
5. `meta.composing` lists the indices of events pressed during IME composition.
6. `source` is always `"site"`; `device` is `"mobile"` when the device reports touch and a
   coarse pointer, otherwise `"desktop"`; `prompt` is `null` in free writing.

### Marks (`meta.marks`)

Non-key happenings, so offline code can cut or flag sessions:
`focus`, `blur`, `hidden` (tab hidden), `repeat`, `orphan_up` (a keyup with no recorded
down, e.g. a key held while the page got focus; not an event), `paste`, `drop`
(paste and drop are blocked on the page), `composition_start`, `composition_end`
(`length` = characters committed), `caret_move` (mouse/touch in the text box, so the
key stream alone will not rebuild the text), `autocorrect`.

### Task (`meta.task`)

- `fixed`: always the v1 pangram, so new data lines up with the 200 v1 samples.
- `copy`: a random sentence from `site/src/lib/capture/prompts.ts`.
- `free`: a writing question (`meta.task.question`); at least 150 characters in the user's own words.

Typos and Backspace are allowed and recorded in every mode (v1 blocked them). Copy modes
send the session automatically once the text matches the prompt **and every key is up**,
so the last release is included (v1 lost it in all 200 samples). Free mode sends on
Submit or Ctrl/Cmd+Enter, again only after the keys are released.

### Device (`meta.device_info`)

`user_agent`, `platform`, `language`, `touch`, `coarse_pointer`, `timer_resolution_ms` (smallest observed
step of `performance.now()`), `cross_origin_isolated`, `layout_sample`
(`navigator.keyboard` layout map for a few keys, Chromium only, tells QWERTY from AZERTY
or QWERTZ), `screen`.

The page is served with COOP/COEP headers (`src/hooks.server.ts`), which makes the page
cross-origin isolated so browsers give 5 µs timestamps instead of 100 µs (Chrome) or
1 ms (Firefox). A static host needs the same two headers (e.g. a Cloudflare Pages
`_headers` file).

## Backend

- `POST /sessions` (JSON body, `source` must be `"site"`): validates, adds
  `meta.received_at`, then stores it in the spec layout `site/<user_id>/<session_id>.json`
  under `DATA_DIR` (default: the repo's `data/`, gitignored) or, with `SESSION_STORE=s3`,
  under `s3://$S3_BUCKET_NAME/sessions/`.
  Returns 201, or 200 with `"duplicate": true` if that session was already stored
  (the page retries failed uploads). Invalid sessions get 422 with the list of problems.
- `POST /inference/session`: scores a session with the v1 demo model by rebuilding
  v1-style logs (`capture.legacy.session_to_legacy_logs`). Only for the old demo.
- The old `/upload` and `/inference` endpoints still work for v1-format files.
- The API now starts without torch; the inference endpoints then answer 503.

## v1 samples

`data/site-v1/` holds the 200 committed v1 samples converted to spec 1 (`source: "site-v1"`),
with [`REPORT.md`](../data/site-v1/REPORT.md). They pass `keystroke.schema.validate` and go
through `keystroke.features.featurize`. Regenerate with:

```
PYTHONPATH=backend/capture/src python -m capture.convert_v1 backend/model/src/model/data data/site-v1
```

Compared with `keystroke.schema.from_legacy_site`, this converter also drops the 8 stale
presses (their press time came from an earlier attempt) and records per-file counts in
`meta.legacy.report`.

What v1 got wrong and what the conversion recovers:

- v1 stored `keyDownTime` and `holdTime`, which are the exact press and release times,
  so **overlap is fully recoverable**: 1,778 flight times stored as 0 were really negative.
- The current site's `handleKeyUp` compared against the last log entry (the newest press)
  instead of the previous key, so it could only produce flight 0 or a negative value. The
  new recorder stores raw times and leaves flight to offline code.
- Every v1 sample is missing its final key or two (172 end at "lazy do", 28 at "lazy d").
- 8 presses had a press time from an earlier attempt (hold of 2 to 12 s) and are dropped.
- Not recoverable: Shift, Backspace, typos, auto-repeat (v1 only logged correct
  characters), `code` (inferred assuming US QWERTY, flagged `meta.legacy.code_inferred`),
  device and timer precision.

## Run it locally

```
# backend (no torch needed for capture)
cd backend
uv run --package api api/src/api/main.py          # full install, includes torch
# or, lighter:
python -m venv .venv && . .venv/bin/activate && pip install "fastapi[standard]" boto3
PYTHONPATH=api/src:capture/src python api/src/api/main.py

# site
cd site && pnpm install && pnpm dev               # http://localhost:5173
# point it elsewhere with VITE_API_BASE_URL=http://host:8000 pnpm dev
```

Tests:

```
cd site && pnpm test && pnpm check
cd backend && pip install pytest httpx jsonschema && PYTHONPATH=api/src:capture/src python -m pytest api/tests capture/tests
```
