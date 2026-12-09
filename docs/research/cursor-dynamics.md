# Cursor (mouse, trackpad, touch) dynamics: state of the art and a plan for this repo

Status: research note, December 2026. Companion to the keystroke work in `docs/ROADMAP.md`
and specs 1–3 in `docs/specs/`.

## Short answer

**Yes, but per second of input it is weaker than keystroke dynamics, and published numbers are
mostly from protocols that flatter it.**

* On short windows (one action up to ~20 s of movement) with honest protocols, mouse
  verification sits around **13–30 % EER** (Balabit official test set: 18.8 % EER at 20
  actions, 12.7 % EER for one 125-event window with unseen impostors).
* With **disjoint train/test users** (the open-set setting our keystroke encoder uses), the best
  public result is **AUC 94.3 %, FAR 7.9 % / FRR 14.4 %** from ~18.5 s of movement on 130 users.
* Error falls steeply with more movement: **~1–3 % EER after minutes** of movement or 20+
  clicks, but those numbers come from per-user classifiers trained on the same users they test.
* For comparison, the best keystroke result we target is 3.33 % global EER on KVC-onGoing with
  disjoint users and 50–150 keystrokes per probe.
* Fusing keystroke and mouse **roughly halves error** in every study that reports both
  (8.21 % fused vs 22–25 % single-modality in one web study).

So the useful product is a **joint keystroke + cursor encoder**: cursor adds an independent
signal during the time a user is not typing, and it reuses everything we built for keystrokes
(session → L2-normalised embedding, enrol by mean of k, cosine, the same eval harness).

Laptop **trackpads are essentially unstudied**: the only trackpad-specific paper found has 5
users. That is a gap we can fill with our own capture.

## 1. What "mouse dynamics" means

The input is the cursor trajectory: a stream of `(t, x, y)` samples plus button and wheel
events. Almost all work segments the stream into **actions**, following Ahmed & Traore (2007)
and Antal & Egyed-Zsigmond (2019):

| action | definition |
|---|---|
| MM (mouse move) | movement ending without a click (pause above a threshold) |
| PC (point and click) | movement ending in a press/release at roughly the same spot |
| DD (drag and drop) | press, movement with the button held, release |

Features are then either hand-crafted per action (velocity, acceleration, jerk, curvature,
angle-of-curvature histograms, straightness, pause before click, click duration; 39–66
features are typical) or learned from the raw `dx, dy, dt` sequence (1D-CNN, GRU/LSTM,
CNN on images of the trajectory, transformers).

Decisions are made on a **set of actions** (or a window of N events, or T seconds), and the
per-action scores are averaged. The amount of movement per decision is the main driver of
error, so every number below says how much movement it needs.

## 2. Published results, grouped by how honest the protocol is

Legend for protocol:

* **open-set** = test users never seen in training (one model for everyone, like our encoder)
* **unseen impostors** = impostor data comes from sessions/people the model never trained on
* **per-user** = one binary or one-class classifier per enrolled user; impostor negatives drawn
  from the other enrolled users
* **intra-session** = train and test windows from the same sessions (optimistic)

### 2.1 Desktop mouse

| work | data | protocol | movement per decision | result |
|---|---|---|---|---|
| Jin, Zhou & Liao (Multimedia Systems 2025; arXiv 2312.10273) | SapiMouse + Balabit, 130 users | **open-set**, 5-fold over users, CNN+LSTM Siamese | 256 points ≈ 18.5 s of movement | **AUC 94.3 %, FAR 7.9 %, FRR 14.4 %** (Table 2) |
| same | same | all users enrolled, 80/20 chronological | same | AUC 97.7 %, FAR 5.2 %, FRR 7.5 % (Table 3) |
| Antal & Egyed-Zsigmond (IET Biometrics 2019; arXiv 1810.04668) | Balabit, 10 users | per-user RF, **official test sessions (unseen impostors)** | 1 / 10 / 20 actions | EER **30.24 % / 20.86 % / 18.80 %** (Table 10) |
| same | same | per-user RF, CV inside training sessions | 1 / 5 / 10 / 20 actions | EER 21.28 % / 3.75 % / 0.69 % / 0.04 % (Table 7) |
| Li, Devlen & Hou (arXiv 2611.23859) | Balabit | per-user heads, images of trajectory; T2 = official illegal sessions as impostors | 125 events | EER **12.70 %** best (T2), 5.21 % (T1, other users as impostors) (Table IV) |
| same | TWOS / ChaoShen / DFL | per-user, first 2/3 vs last 1/3 of each session (intra-session) | 125 events | EER 4.27 % / 6.16 % / 0.59 % (Table IV) |
| Feher et al. (Information Sciences 2012) | 25 computers, mice + touchpads + styli | multi-class RF, internal and **external** attackers | 1 / 30 / 100 actions | EER ≈26.25 % / 8.53 % / 7.5 %; external-attacker FAR ≈17.66 % at the 30-action threshold (Sec. 4.3) |
| Zheng, Paloski & Wang (CCS 2011) | 30 users + 1,074 forum users as impostors | per-user SVM | 1 / 10 / 20 clicks | FRR/FAR 4.57/18.79 %, 1.27/5.23 %, 0.70/3.32 %; EER 1.3 % at 20 clicks (Table 2, Sec. 5.2.3) |
| Shen et al. (IEEE TIFS 2013) | 37 users, fixed mouse task | one-class learner per user | 11.8 s | FAR 8.74 %, FRR 7.69 % (abstract) |
| Ahmed & Traore (IEEE TDSC 2007) | 22 users | per-user MLP | ~2,000 actions ≈ 13.55 min | FAR ≈ FRR ≈ 2.46 % (secondary sources only: Sayed 2009 thesis, Feher et al., Khan et al. survey Table 4a) |
| Houssel & Leiva (ICISSP 2024) | Balabit | BiGRU, random 90/10 split | 600-value chunks | EER 4.34 % (Table 5) |
| Yildirim & Anarim (IJIS 2022) | Balabit official test | per-session aggregation, ensembles | one test session (avg ~50 actions) | EER 7.46 %, AUC 96.47 % (abstract only) |
| AimNet (GitHub README, not peer-reviewed) | Minecraft aiming, 2,219 players | **open-set**, TypeNet-style LSTM + triplet, 1,000 train / 1,219 test players | 100 movements ≈ 5 s active | EER 23.54 % (1 embedding); "0.00 %" with 30 fused embeddings (≈22 min) |

Sources: see §8 for URLs. Numbers in bold are the ones to compare against.

### 2.2 What the table says

1. **Protocol changes the number by an order of magnitude.** Antal & Egyed-Zsigmond get
   0.04 % EER at 20 actions with cross-validation inside the training data and 18.80 % on the
   official test set of the same dataset, same model ("More modest result of 18.80% EER (20
   actions) was obtained for the test part of the data set").
2. **Absolute screen position leaks the session, not the person.** In Li et al., keeping the
   absolute location (no centring) helps when impostors are other users' normal sessions
   (Balabit T1, 7.17 % EER for Chong's XY-plot input) but hurts badly against the real attack
   sessions (T2, 23.55 %; 20.67 % with centring). A model should see relative motion only.
3. **Unseen attackers are harder than enrolled ones.** Feher et al. measure an
   external-attacker FAR (17.66 %) about double the internal EER (8.53 %) at the same
   threshold.
4. **Open-set work is rare.** Only Jin et al. (peer-reviewed) and AimNet (not peer-reviewed)
   evaluate one model on users it never trained on. Everything else is per-user. That is the gap
   our encoder design addresses directly.

### 2.3 Error vs amount of movement

Rough envelope from the rows above:

| movement per decision | honest protocol | optimistic protocol |
|---|---|---|
| 1 action | 26–30 % EER | 13–21 % |
| 10–30 actions / ~10–20 s | 8–20 % EER (AUC ~0.88–0.94) | 0.04–4 % |
| minutes | 1–3 % (per-user models, same users) | ≈0 % |

Keystroke dynamics at KVC-onGoing scale reaches 3.33 % global EER with 50–150 keystrokes
and disjoint users. Per second of input, keystrokes carry more identity. Cursor movement wins
on **availability**: it happens all the time, including on pages with no text field.

## 3. Touch and trackpad

### 3.1 Phones (touch swipes)

| work | data | protocol | per decision | result |
|---|---|---|---|---|
| Frank et al., Touchalytics (IEEE TIFS 2013; arXiv 1207.6231) | 41 users, 4 Android phones | per-user kNN/SVM | 11 strokes | median EER 0 % intra-session, 2–3 % inter-session, < 4 % one week later; ~13 % for one stroke |
| Sitová et al., HMOG (IEEE TIFS 2016; arXiv 1501.01199) | 100 users | per-user, first 2 sessions train, rest test | 20–140 s scans | HMOG features alone 19.67 % sitting / 13.62 % walking; fused with tap + keystroke 10.05 % / 7.16 % (Tables III–IV) |
| Delgado-Santos et al., SwipeFormer (ESWA 2024) | 464-user in-house; HuMIdb; Frank | **open-set**, transformer + triplet, inter-session | enrol 5 swipes, probe 10 | EER 6.6 % Android / 3.6 % iOS (in-house); ~5–5.6 % HuMIdb; ~11 % Frank |
| Georgiev et al., FETA (arXiv 2201.10606) | 470 iOS + 45 Android users | fair protocol (contiguous training, no attacker data in training) | 1 stroke | mean EER 8.4 % ± 5.57; common pitfalls together shift EER by 8.9 points |
| Stragapede et al., MobileB2C (IJCB 2022; arXiv 2210.03072) | BehavePassDB, 81 users, 20 disjoint eval users | sessions 24 h apart, random + skilled impostors | session | best AUC: vertical swipes 57.63 %, horizontal 61.54 %, keystroke 66.37 % |

FETA is the touch equivalent of the Balabit lesson: 80 % of the 30 surveyed papers put attacker
data in training.

### 3.2 Laptop trackpads

* Chan, Halevi & Memon (CMS 2014): MacBook Air trackpad, **5 users**, 15 min of browsing, random
  10-fold split over individual frames, identification accuracy 96.37 % (RF). No EER, no data
  release.
* DFL and SapiMouse include some touchpad users, but neither labels which device produced which
  event.
* No other trackpad-specific study with an open dataset was found.

Browsers report trackpads as `pointerType: "mouse"`, so a web capture cannot tell them apart
directly (see §5.3 for heuristics). Trackpad motion is shaped by OS acceleration curves and
inertia, so a model trained on mice will likely transfer poorly; we should record which device
was used.

## 4. Keystroke + cursor fusion

| work | data | per decision | result |
|---|---|---|---|
| Traore et al. 2012 (risk-based web authentication) | 24 participants (12 enrolled), social-network web app, 8 weeks | per visit (keystroke records of 10 keys, mouse records of 30 actions) | **fused 8.21 % EER**; keystroke alone 24.78 %, mouse alone 22.41 % |
| Fridman et al. (Computers & Electrical Eng. 2014) | 67 users, ~1 week each | 30 s / 5 min of interaction; per-user, time-ordered split | keystroke + mouse + stylometry: FAR 0.4 % / FRR 1 % at 30 s; below 0.1 % / 0.2 % at 5 min. Individual sensors range "from error rates as low as 0.01 to above 0.3" |
| Bailey, Okolica & Peterson (Computers & Security 2014) | 31 users | not in abstract | keyboard + mouse + GUI: FAR 2.10 %, FRR 2.24 % (abstract only) |
| Sitová et al., HMOG (2016) | 100 phone users | 20 s scan | adding HMOG to tap + keystroke: 17.93 % → 11.74 % (walking) |
| BEACON (arXiv 2605.10867) | 28 game players | 10 s mouse / 45 s keys / 60 s both, closed set | EER 5.71 % mouse, 11.54 % keyboard, 4.31 % combined |

No deep keystroke + mouse model evaluated on public multi-session desktop data with disjoint
users was found. That is the second gap a joint encoder here would fill.

## 5. Datasets

### 5.1 Open (direct download, no account)

| dataset | users | sessions / volume | device | fields | access |
|---|---|---|---|---|---|
| Balabit Mouse Dynamics Challenge (2016) | 10 | 65 training sessions (60,905 actions); 816 labelled test sessions, avg ~50 actions, 405 of them illegal | mouse over remote desktop | client/record timestamp (s), button, state, x, y | https://github.com/balabit/Mouse-Dynamics-Challenge |
| SapiMouse (Antal et al., SACI 2021) | 120 | one 3-min + one 1-min session each | own machines via browser; mice and some touchpads | timestamp, button, state, x, y | http://www.ms.sapientia.ro/~manyi/sapimouse/sapimouse.zip |
| DFL (Antal & Dénes-Fazakas 2019) | 21 | Apr–Nov 2018, free use | 1 desktop, 20 laptops; touchpad and/or mouse (unlabelled) | timestamp, button, state, x, y | per-user zips from https://www.ms.sapientia.ro/~manyi/DFL.html |
| Bogazici (Kılıç et al., Data in Brief 2021) | 24 | ~1 month, "2550 h of active usage", 157,377 sessions | mouse, Windows work PCs | event, epoch timestamp, x, y, button, state, window name | CC BY 4.0, https://data.mendeley.com/datasets/w6cxr8yc7p/2 |
| Chao Shen continuous | 28 | ≥30 sessions × ~30 min each | mouse | not listed | CC BY 4.0, figshare 5619328 (page notes download restrictions; check) |
| Chao Shen static | 56 | fixed pattern × 200 | mouse | not listed | figshare 5619313 |
| Touchalytics | 41 | 3 sessions incl. one a week later | Android touch | time (ms), action, x, y, pressure, area, orientation | https://www.mariofrank.net/touchalytics/data.zip |
| BioIdent | 71 | multiple sessions | 8 Android devices | raw + stroke features | https://www.ms.sapientia.ro/~manyi/bioident/BIOIDENT_RAWDATA.ZIP |
| e-testing mouse (Popkov, Mendeley 2026) | 1,755 (1,067 with ≥5 sessions) | 32 M events, 2015–2018 | mouse | looks derived (speed, length, direction), no raw x/y listed | CC BY 4.0, https://data.mendeley.com/datasets/3rfsbcmgfw/1 |

Also not yet checked in detail: FETA touch data (github.com/ssloxford/evaluation-pitfalls-touch),
BehavePassDB (github.com/BiDAlab/MobileB2C_BehavePassDB), Minecraft mouse (Siddiqui et al.),
BEACON (Hugging Face, CC BY-NC 4.0).

### 5.2 Need an account, an agreement or a licence (Hussein's step, if wanted)

| dataset | why it matters | what access needs |
|---|---|---|
| BB-MAS / SU-AIS (Belman et al. 2019) | 117 users with **both keystroke and mouse on the same desktop**: the best public set for a joint model | free IEEE account login on IEEE DataPort (CC BY 4.0, 1.49 GB) |
| ReMouse | 100 users, repeated sessions | IEEE DataPort subscription and login |
| HMOG | 100 phone users, touch + keystroke + IMU | click-through agreement to terms on the W&M page |
| HuMIdb (BiDA lab) | 600+ phone users, touch + keystroke | licence agreement signed by a permanent member of a research institution; the page says students are not eligible |
| ISOT mouse / mouse+keystroke (Traore lab) | 48 / 24 users | data-use agreement signed by a supervisor, emailed to the lab |
| TWOS | 24 users, mouse + keystroke | access route not confirmed |
| Kaggle mouse sets | small | Kaggle account (and competition rules where applicable) |

### 5.3 Limits

* None of the direct-download hosts above are reachable from this sandbox (the proxy refuses
  `ms.sapientia.ro`, `github.com/balabit/...`), same as Aalto/KVC for keystrokes. Training and
  evaluation need to run on a machine with normal network access.
* The largest public mouse set with many sessions per user is still small (Bogazici, 24 users;
  SapiMouse has 120 users but only 2 sessions each). Our own site capture is the realistic
  route to hundreds of users with both modalities.
* The Attentive Cursor dataset (Leiva & Arapakis 2020, 2,909 users) has one trajectory per user
  and no public URL, so it cannot be used for verification.

## 6. Capture schema proposal (extends spec 1)

Goal: same principles as spec 1 (raw events only, features offline, never edit the stream),
same clock as keystrokes so one session can carry both.

### 6.1 Session envelope

Add an optional `pointer` array to the spec-1 session. Keystroke consumers ignore it; cursor
consumers ignore `events`. Both use the same `performance.now()` time base.

```json
{
  "schema_version": 2,
  "session_id": "…",
  "user_id": "hussein",
  "source": "site",
  "device": "desktop",
  "prompt": "…",
  "events": [ … spec-1 key events … ],
  "pointer": [
    {"type": "move",  "t": 1203.4, "x": 512.25, "y": 300.5, "pt": "mouse", "id": 1, "b": 0},
    {"type": "move",  "t": 1207.6, "x": 515.0,  "y": 301.0, "pt": "mouse", "id": 1, "b": 0, "c": 1},
    {"type": "down",  "t": 1290.1, "x": 530.0,  "y": 305.75, "pt": "mouse", "id": 1, "btn": 0, "b": 1},
    {"type": "up",    "t": 1371.9, "x": 530.5,  "y": 306.0, "pt": "mouse", "id": 1, "btn": 0, "b": 0},
    {"type": "wheel", "t": 1500.2, "x": 530.5,  "y": 306.0, "dx": 0, "dy": 4.5, "dz": 0, "mode": 0, "ctrl": false}
  ],
  "meta": {
    "screen": {"w": 1512, "h": 982, "avail_w": 1512, "avail_h": 945, "dpr": 2},
    "viewport": {"w": 1440, "h": 820},
    "pointer_device": "trackpad",
    "pointer_device_source": "self_reported",
    "any_pointer_fine": true, "any_hover": true,
    "ua_platform": "macOS",
    "viewport_changes": [{"t": 9000.0, "w": 1200, "h": 820, "dpr": 2}]
  }
}
```

### 6.2 Event fields

| field | meaning | browser source |
|---|---|---|
| `type` | `move`, `down`, `up`, `wheel`, `cancel`, `leave`, `enter` | `pointermove` (+ coalesced), `pointerdown`, `pointerup`, `wheel`, `pointercancel`, `pointerleave`/`pointerenter` on the document |
| `t` | ms, same clock as key events, 3 decimals | `event.timeStamp` of each coalesced event |
| `x`, `y` | CSS px, **viewport** coordinates (`clientX/Y`), fractional when the browser gives them | never page/scroll coordinates; scrolling is captured by `wheel` |
| `c` | 1 if this sample came from `getCoalescedEvents()` rather than the dispatched event | lets us measure the true sampling rate (dispatch is capped at the display frame rate; coalesced samples carry the device rate) |
| `pt` | `mouse`, `pen`, `touch` | `pointerType` |
| `id` | `pointerId` (distinguishes fingers on touch) | |
| `btn`, `b` | changed button / bitmask of held buttons | `button`, `buttons` |
| `dx`, `dy`, `dz`, `mode` | wheel deltas and `deltaMode` | `wheel` |
| `ctrl` | ctrl flag on wheel (pinch-zoom gesture on trackpads) | |
| `pressure`, `w`, `h`, `tilt` | only for `pen`/`touch` | |

Rules:

1. Sorted by `t`, ties keep emission order; coalesced samples are emitted in their own order
   before the dispatched sample, duplicates (same `t`, `x`, `y`) dropped.
2. Use `pointerrawupdate` where available (Chromium) instead of `pointermove` to get samples
   above the frame rate; note which one was used in `meta.move_event`.
3. No DOM targets, page URLs or element text (privacy, and they leak task/session). At most a
   coarse `role` on `down` (`text`, `button`, `link`, `other`) if a model needs it later.
4. `movementX/Y` are not recorded: they are inconsistent across browsers and include
   unadjusted device units on some platforms.
5. Window resizes, zoom and DPR changes go to `meta.viewport_changes`; consumers convert to
   physical px with `dpr` where they need it.
6. Device: browsers cannot tell a trackpad from a mouse. Record `pointer_device` from a one-
   time question on the site ("mouse / trackpad / touchscreen / pen"), plus cheap evidence
   (`wheel` events with fractional `dy`, `deltaMode` 0, `ctrl`-pinch and long inertial tails
   point to a trackpad). Store the evidence; decide offline.

### 6.3 What the site should collect

* Keep the typing task as is and record pointer events during it (free, natural movement
  between fields and the Submit button).
* Add one short **pointing task** per session: 10–15 targets at seeded random positions and sizes
  (Fitts'-law style), click each. This gives comparable PC actions across users without
  depending on page layout. Shen et al. (2013) show fixed tasks give usable decisions in ~12 s.
* Target 3+ sessions per user on different days (inter-session is where every method degrades).

## 7. Model and evaluation plan

### 7.1 Reuse, do not fork

Everything in spec 2 and spec 3 is modality-agnostic except the session type and the
"keystrokes per session" report. Plan:

* Generalise `keystroke.schema.Session` to carry `pointer` (schema v2, v1 still parses).
* `Embedder.embed(sessions)` stays the same; a cursor encoder reads `session.pointer`, a joint
  encoder reads both.
* `keystroke.eval` adds a **budget axis**: report every metric against seconds of active
  movement and number of actions per probe (5 s, 10 s, 20 s, 60 s; 1, 5, 10, 20 actions),
  cropping long probes, the way TypeNet/KVC report keystrokes per sample.
* Report per `pointer_device` (mouse vs trackpad) like `--by-device`.

### 7.2 Features (offline, `cursor.features`)

Per sample, relative only (finding 2.2.2): `dt`, `dx`, `dy`, speed, direction change,
button state, wheel `dy`, `coalesced` flag; same `sign(x)·log1p(|x|/scale)` transform as
spec 1. Per action (MM/PC/DD segmentation with pause threshold): duration, path length,
straightness, max/mean speed, acceleration and jerk stats, curvature and angle-of-curvature
histograms (Zheng et al.), pause before press, press duration. Never absolute `x, y`
(only the target-relative end point for PC actions, normalised by target distance).

### 7.3 Cursor encoder

1. **Baseline (week 1):** hand-crafted per-action features → mean/std pooled per session →
   linear projection trained with the same loss as the keystroke baseline. Matches the classic
   RF literature but open-set.
2. **Learned:** two-level encoder. Action encoder (small 1D-CNN or 2-layer GRU over the resampled
   points of one action, ≤128 points) → action tokens + action type + log inter-action gap →
   transformer over up to 64 actions → attention pooling → 128-d, L2-normalised. Trained with
   the same metric loss as the keystroke model (set-based / SupCon), users disjoint.
3. **Self-supervised pretraining** on all unlabeled movement (masked `dt, dx, dy` prediction,
   contrastive views from two crops of the same session). Movement is abundant even when user
   labels are not.
4. Augmentations that keep identity: small rotation and anisotropic scaling of `dx, dy` (screens
   and DPI differ), time-warp within ±10 %, random crops. Never flip handedness.

### 7.4 Joint keystroke + cursor encoder

* **Stage A, score fusion:** z-normalise the keystroke and cursor cosine scores with a train-user
  cohort and add them (weights fixed on `val`). Cheap, and the literature says this alone roughly
  halves error.
* **Stage B, one encoder:** a shared transformer over a merged timeline of keystroke tokens
  (spec-1 features) and action tokens, with a modality embedding. Train with **modality
  dropout** (sometimes only keys, only cursor, or both) so one 128-d template serves sessions
  with either or both. Enrolment and verification stay exactly as spec 2.

### 7.5 Evaluation protocols and numbers to beat

| protocol | data | report | beat |
|---|---|---|---|
| Open-set, inter-session | SapiMouse: enrol on 3-min session windows, probe with 1-min session; users split train/val/test | EER, AUC vs seconds | Jin et al. AUC 94.3 % / FAR 7.9 % / FRR 14.4 % at ~18.5 s (130 users, SapiMouse+Balabit) |
| Unseen impostors | Balabit official test, train on other datasets + Balabit training | EER at 1/10/20 actions and per session | 18.80 % EER at 20 actions (Antal & Egyed-Zsigmond); 12.70 % per 125 events (Li et al. T2) |
| Long-term free use | Bogazici, DFL: day-disjoint enrol/probe | EER vs minutes | no open-set baseline published |
| Joint | BB-MAS desktop (after login), our site data | keystroke, cursor, fused | Traore et al. 8.21 % fused (different data; indicative only) |

Everything follows spec 3's rules: disjoint users, thresholds and fusion weights on `val`,
`test` touched once per number, and every number labelled with its protocol.

### 7.6 Order of work

1. Schema v2 + site pointer recorder + pointing task (`feat/capture-pointer`).
2. Loaders for Balabit, SapiMouse, DFL, Bogazici, Chao Shen → schema v2 (`feat/cursor-data`);
   needs a machine with network access.
3. Budget axis + per-device split in `keystroke.eval` (`feat/eval`).
4. Hand-crafted open-set baseline, then the learned encoder (`feat/exp-cursor-*`).
5. Score fusion, then joint encoder (`feat/exp-joint-*`).

## 8. Sources (read for this note)

Numbers were read in the pages below. Quotes were extracted by tooling, and three key tables
(Antal & Egyed-Zsigmond Tables 7/10, Jin et al. Tables 2/3, Li et al. Table IV) and Fridman et
al.'s conclusion were re-read directly. Check any other number against the paper before citing
it in a publication. "Abstract only" or "secondary" marks where the full paper was not read.

* Antal & Egyed-Zsigmond, "Intrusion detection using mouse dynamics", IET Biometrics 2019. https://ar5iv.labs.arxiv.org/html/1810.04668
* Jin, Zhou & Liao, "User Authentication and Identity Inconsistency Detection via Mouse-trajectory Similarity Measurement". https://ar5iv.labs.arxiv.org/html/2312.10273
* Li, Devlen & Hou, "Temporal Image Representations for Mouse Dynamics Authentication". https://arxiv.org/pdf/2611.23859
* Zheng, Paloski & Wang, "An Efficient User Verification System via Mouse Movements", CCS 2011. https://researchgate.net/profile/Haining-Wang-7/publication/221609904_An_Efficient_User_Verification_System_via_Mouse_Movements/links/54de5c7b0cf2966637865639/An-Efficient-User-Verification-System-via-Mouse-Movements.pdf
* Feher, Elovici, Moskovitch, Rokach & Schclar, "User identity verification via mouse dynamics", Information Sciences 2012. https://www.ise.bgu.ac.il/faculty/liorr/Clint1.pdf
* Shen, Cai, Guan, Du & Maxion, "User Authentication Through Mouse Dynamics", IEEE TIFS 2013 (abstract only). https://bvbvf1.bib-bvb.de/vufind/PrimoRecord/cdi_ieee_primary_6327662
* Ahmed & Traore, IEEE TDSC 2007 (secondary: Sayed 2009 thesis https://dspace.library.uvic.ca/bitstreams/716b4624-426d-43f7-b29a-f7b087e12861/download ; Khan et al. survey)
* Khan, Devlen, Manno & Hou, "Mouse Dynamics Behavioral Biometrics: A Survey", ACM CSUR. https://arxiv.org/pdf/2208.09061v2
* Houssel & Leiva, ICISSP 2024. https://www.scitepress.org/Papers/2024/122966/122966.pdf
* Yildirim & Anarim, Int. J. Inf. Security 2022 (abstract only). https://unpaywall.org/10.1007%2FS10207-021-00544-9
* AimNet-Mouse-Dynamics (README, not peer-reviewed). https://github.com/templateprotection/AimNet-Mouse-Dynamics
* Balabit release post. https://medium.com/balabit-unsupervised/releasing-the-balabit-mouse-dynamics-challenge-data-set-a15a016fba6c
* Kılıç, Yıldırım & Anarım, Bogazici mouse dataset, Data in Brief 2021. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8141654/
* SapiMouse dataset page. https://www.ms.sapientia.ro/~manyi/sapimouse/sapimouse.html
* Frank et al., Touchalytics. https://ar5iv.arxiv.org/html/1207.6231
* Sitová et al., HMOG. https://ar5iv.arxiv.org/html/1501.01199
* Delgado-Santos et al., SwipeFormer, ESWA 2024. https://eprints.soton.ac.uk/489419/1/1-s2.0-S0957417423020390-main.pdf
* Georgiev et al., FETA. https://ar5iv.labs.arxiv.org/html/2201.10606
* Stragapede et al., MobileB2C competition, IJCB 2022. https://ar5iv.labs.arxiv.org/html/2210.03072
* Chan, Halevi & Memon, "Touchpad Input for Continuous Biometric Authentication", CMS 2014. https://link.springer.com/content/pdf/10.1007/978-3-662-44885-4_7.pdf
* Traore et al., "Combining Mouse and Keystroke Dynamics Biometrics for Risk-Based Authentication in Web Environments", 2012 (third-party mirror). https://dark-knowledge.pages.dev/2012%20-%20Combining%20Mouse%20and%20Keystroke%20Dynamics%20Biometrics%20for%20Risk-Based%20Authentication%20in%20Web%20Environments
* Fridman et al., "Multi-modal decision fusion for continuous authentication", 2014. https://lexfridman.com/files/papers/2014_elsevier_cee_fridman_stolerman_multi_modal_decision_fusion_for_continuous_authentication.pdf
* Bailey, Okolica & Peterson, Computers & Security 2014 (abstract only). https://scholar.afit.edu/facpub/1148
* BEACON. https://arxiv.org/html/2605.10867
* Belman et al., BB-MAS. https://arxiv.org/pdf/1912.02736 ; access: https://ieee-dataport.org/open-access/su-ais-bb-mas-syracuse-university-and-assured-information-security-behavioral-biometrics
* Dataset pages: https://github.com/balabit/Mouse-Dynamics-Challenge , https://www.ms.sapientia.ro/~manyi/DFL.html , https://data.mendeley.com/datasets/w6cxr8yc7p/2 , https://figshare.com/articles/Mouse_Behavior_Data_for_Continuous_Authentication/5619328 , https://www.mariofrank.net/touchalytics/data.zip , https://www.ms.sapientia.ro/~manyi/bioident.html , https://data.mendeley.com/datasets/3rfsbcmgfw/1 , https://ieee-dataport.org/documents/remouse-mouse-dynamic-dataset , http://www.cs.wm.edu/~qyang/hmog.html , https://github.com/BiDAlab/HuMIdb , https://onlineacademiccommunity.uvic.ca/isot/2022/11/27/behavioral-biometric-datasets/ , https://pmc.ncbi.nlm.nih.gov/articles/PMC7701271

### Not verified (leads)

Chong et al. TIFS 2020 numbers on Balabit/TWOS (cited elsewhere as 2D-CNN AUC 0.96); the
SapiMouse paper's own AUC/EER beyond the "0.94 AUC for 15 seconds" abstract line; DFL
comparison paper (RF AUC 0.9922 per the Khan survey); Mazumdar & Sundaram 2025 (ViT on
recurrence plots); Mondal & Bours continuous-auth metrics (ANIA/ANGA) and their 2016
keystroke+mouse paper; large-scale rows in the Khan survey (Hamdy et al. 274 users, EER 2.11 %).
