# D — Keystroke-dynamics datasets: what exists, format, licence, access

> Compiled by a research agent on 2026-12-09; [`../README.md`](../README.md) is the reconciled summary.

Research date: 2026-12-09. Every fact below links to the page it came from. "n/s" = the source does not say.
Items marked **[HUSSEIN]** need Hussein to register, sign or accept terms himself. An agent must not do these steps for him.

## 1. Summary table

| Dataset | Users | Sessions / volume | Text | Device | Raw down/up events? | Key codes? | Licence | Access | Source |
|---|---|---|---|---|---|---|---|---|---|
| **KVC-onGoing desktop** (from Aalto 136M) | 115,120 dev (labelled) + 15,000 eval | 15 sessions per subject (5 enrol + 10 verify in eval) | Transcribed sentences ("tweet-length") | Physical keyboard, browser | Yes: press ts, release ts, keycode | ASCII keycode | n/s (no licence text found on the pages) | **[HUSSEIN]** Google form + CodaLab sign-up | [arXiv 2412.20530](https://arxiv.org/pdf/2412.20530), [KVC data page](https://sites.google.com/view/bida-kvc/data) |
| **KVC-onGoing mobile** (from Aalto typing37k) | 25,832 labelled + 14,807 unlabelled dev (40,639) + 5,000 eval | 15 sessions per subject | Transcribed sentences | Phone touch keyboard, browser | Yes | ASCII keycode | n/s | **[HUSSEIN]** same registration | [arXiv 2412.20530](https://arxiv.org/pdf/2412.20530) |
| **Aalto 136M Keystrokes** (Dhakal et al., CHI 2018) | 168,960 (completed all 15 sentences) | 15 sentences each; 136,857,600 keystrokes; ~810 per user; >5 GB | Transcription | Desktop or laptop keyboard | Yes | Yes (KEYCODE column) | "released for scientific use" (no named licence) | Public download from the Aalto page; no registration mentioned | [paper](https://www.pokristensson.com/pubs/DhakalEtAlCHI2018.pdf), [project page](https://userinterfaces.aalto.fi/136Mkeystrokes/), [TypeNet](https://arxiv.org/pdf/2004.03627) |
| **Aalto typing37k mobile** (Palin et al., MobileHCI 2019) | 37,370 after filtering (about 260,000 in the full DB; 62,454 with ≥15 sessions) | 15 sentences each | Transcription | Mobile, browser | Yes (1 ms resolution per TypeFormer) | Keycodes undefined on some Android devices | "openly available" (no licence named) | Public page; link not visible in fetched copy | [paper](https://www.pokristensson.com/pubs/PalinEtAlMobileHCI2019.pdf), [project page](https://userinterfaces.aalto.fi/typing37k/), [TypeFormer](https://ar5iv.labs.arxiv.org/html/2212.13075) |
| **KUPA-KEYS** (LREC-COLING 2024) | 1,006 | 1 session, 2 tasks (300-word copy task + free essay) | Fixed + free | Desktop/laptop (tablets removed), browser | Yes (down/up/insert…) | Yes (`key`, `key_code`, modifier flags, `is_repeat`) | CC BY-NC-SA 4.0 | Hugging Face dataset, 1.19 GB; gating not visible | [paper](https://aclanthology.org/2024.lrec-main.938.pdf), [HF](https://huggingface.co/datasets/ALTACambridge/KUPA-KEYS) |
| **CMU DSL-StrongPassword** (Killourhy & Maxion 2009) | 51 | 8 sessions × 50 reps = 400 reps of `.tie5Roanl` | Fixed password | Desktop | No (only H / DD / UD features, seconds) | Feature names only | CC BY-ND 2.0 (page footer) | Direct download (CSV/TXT/XLS) | [benchmark page](https://roymaxion.github.io/projects/keystroke-benchmark/benchmark-data-set.html) |
| **CMU Free-vs-Transcribed** (LASER 2012) | 20 | 8 exercises (4 free, 4 transcribed) | Free + transcribed | Desktop | No (hold + DD features, seconds) | Key names | n/s | Direct zip | [web supplement](https://www.cs.cmu.edu/~keystroke/laser-2012) |
| **Clarkson I** (Vural et al., IJCB 2014) | 39 (34 did both sessions) | ~10K keystrokes per 1-hour session; ~840K total | Passwords, transcription, free answers | Desktop | Yes (per Clarkson II description style; n/s for I) | n/s | n/s | **[HUSSEIN]** email citer@clarkson.edu | [Clarkson page](https://citer.clarkson.edu/?p=225), [KUPA paper totals](https://aclanthology.org/2024.lrec-main.938.pdf) |
| **Clarkson II** (Murphy et al., IJCB 2017) | 103 (101 files) | 2.5 years; 12.9M keystrokes; ~125K per user | Fully uncontrolled free text | Desktop (own PCs) | Yes: timestamp, press/release flag, key code | Yes | n/s | **[HUSSEIN]** email request (Clarkson CITeR) | [Clarkson page](https://citer.clarkson.edu/?p=4082), [arXiv 2501.07600](https://arxiv.org/html/2501.07600v1) |
| **Buffalo (SUNY) free-text** (Sun et al., WIFS 2016) | 157 recruited (148 used) | 3 sessions about 28 days apart; ~17K keystrokes each; 2.14M total; 4 keyboard types | Transcription + free | Desktop | Yes (KeyDown/KeyUp + mouse) | n/s | n/s | **[HUSSEIN]** email shambhu@buffalo.edu | [CUBS datasets](https://buffalo.edu/cubs/research/datasets.html), [arXiv 2511.12468](https://arxiv.org/pdf/2511.12468v1), [arXiv 2502.16177](https://arxiv.org/pdf/2502.16177) |
| **GREYC Keystroke** (2009) | 133 (100 with ≥5 sessions) | 7,555 captures | Fixed ("greyc laboratory") | 2 keyboards | Yes (press/release, keycode, ts) | Yes | "only in a scholar research environment" | Download keystroke.db (archived copy) | [LaBRI page](https://www.labri.fr/perso/rgiot/resources/greycdb/) |
| **GREYC Web-based** (Giot et al.) | 118 | Weekly sessions over >1 year; 9,087 genuine, 10,043 impostor, 9,346 imposed | Fixed login + password (one password per user) | Web | Yes (`*_raw_press/_raw_release`) | Yes | n/s | tar.gz from LaBRI (archived) | [LaBRI page](https://www.labri.fr/perso/rgiot/resources/webgreycdb) |
| **BB-MAS** (Syracuse/AIS, 2017) | 117 | 1 session of 2–2.5 h; ~3.5M keystroke events | Free + fixed | Desktop, phone, tablet (+ gait, swipe) | Yes (CSV) | n/s on landing page (see BBMAS_README.pdf) | CC BY 4.0 | **[HUSSEIN]** IEEE DataPort login (free account) | [IEEE DataPort](https://ieee-dataport.org/open-access/su-ais-bb-mas-syracuse-university-and-assured-information-security-behavioral-biometrics) |
| **HuMIdb** (BiDA) | >600 | Up to 5 sessions | Fixed + free (short) | Mobile (14 sensors) | Keystroke file `key_data.csv` | ASCII only for age + free-text fields | Signed licence agreement | **[HUSSEIN]** sign licence, email scan to ATVS, receive credentials | [HuMIdb README](https://github.imc.re/BiDAlab/HuMIdb) |
| **BehavePassDB** (BiDA, 2022) | 81 (51 dev, 10 val, 20 eval) | 4 sessions | Free texting | Mobile | Timestamp + ASCII (and touch down/up) | ASCII | n/s | **[HUSSEIN]** registration page (contact mobileb2c.bidalab@gmail.com) | [MobileB2C data](https://sites.google.com/view/mobileb2c/data) |
| **KBOC** (BiDA) | 300 test + 10 dev | 4 sessions over 4 months; 24 samples/user | Fixed (own name + surname) | Desktop | Yes (scancode, D/U, ms since prev) | Scancode | EULA | **[HUSSEIN]** EULA signed by a permanent faculty member, emailed to ATVS | [BiDA KBOC](https://bidalab.eps.uam.es/listdatabases?id=KBOC_DB) |
| **HMOG** (W&M) | 100 | 24 sessions (8 reading, 8 writing, 8 map) | Free (writing sessions) | Mobile + sensors | Touch + key press data | n/s | Non-commercial research; no redistribution | **[HUSSEIN]** accept Terms of Use, then Box download | [HMOG page](https://hmog-dataset.github.io/hmog) |
| **KeyRecs** (2023) | 99 (100 recruited) | Fixed: 2 × 100 reps; Free: 2 × 5 passages | Fixed password `vpwjkeurkb` + transcription | Desktop (Prolific) | No (derived DD/DU/UD/UU latencies, seconds) | Characters | CC BY 4.0 | Open Zenodo download (31 MB) | [Zenodo](https://zenodo.org/records/7886743), [paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC10474054) |
| **IKDD** (2024) | 164 | 533 logfiles; ~1.85M keystrokes | Free (Windows keylogger) | Desktop | **Not published** (only durations + DD digraphs) | VK codes in raw, not shared | n/s | GitHub | [MDPI paper](https://mdpi.com/2078-2489/15/9/511) |
| **SBU deceptive** (Banerjee et al., EMNLP 2014) | 196 | Restaurant reviews 1,000; gun control 800; gay marriage 800 texts | Free + retyping | Desktop, browser | Yes ("[ts] KeyDown/KeyUp [JS keycode]") | JS keycode | n/s (cite paper) | Direct tar.bz2 | [project page](https://www3.cs.stonybrook.edu/~rbanerjee/project-pages/keystrokes/keystrokes.html), [arXiv 2511.12468](https://arxiv.org/pdf/2511.12468v1) |
| **IJCB-2024 LLM-plagiarism set** | 40 | 2 sessions × 4 questions, ≥300 chars | Free + AI-assisted | Desktop | Yes (down/up) | n/s | n/s | GitHub | [arXiv 2406.15335](https://arxiv.org/pdf/2406.15335) |
| **González & Calot distributions** (LSIA/KM/PROSODY) | n/s | >100,000 files | Free | Desktop | No (hold + DD per VK code) | Windows VK codes | CC BY 4.0 | **[HUSSEIN]** IEEE DataPort subscription | [IEEE DataPort](https://ieee-dataport.org/node/3666) |
| **Liveness (human + synthetic) set** | n/s | Human + 5 forgery methods × 5 attacker profiles | Free | Desktop | No (hold/flight ms, VK codes) | VK codes | CC BY-NC 3.0 | Mendeley "Download All" | [Mendeley](https://data.mendeley.com/datasets/mzm86rcxxd/2) |
| **Kaggle: Linking Writing Processes to Writing Quality** (2023) | ~2,500 training essays (1 per writer) | 1 essay each | Free | Desktop | Down/up times + events | Characters anonymised | Kaggle competition rules | **[HUSSEIN]** Kaggle account + accept competition rules | [course page](https://teazrq.github.io/stat432/archive_project/2023Fall/project2023fall.html), [KUPA paper](https://aclanthology.org/2024.lrec-main.938.pdf) |
| Kaggle mirrors (CMU benchmark, "aalto-typing-37k", etc.) | — | — | — | — | — | — | Check each card | **[HUSSEIN]** Kaggle account | [CMU mirror](https://www.kaggle.com/datasets/carnegiecylab/keystroke-dynamics-benchmark-data-set), [Aalto 37k mirror](https://www.kaggle.com/datasets/dhruvansh26/aalto-typing-37k-dataset) (contents not verifiable from fetch) |
| HF `dishamodi/keystroke-dataset-raw-generated` | n/s | ~107M rows | n/s | n/s | Yes (press/release float) | Key labels (420 distinct, e.g. SHIFT, BKSP) | n/s | HF | [HF viewer](https://huggingface.co/datasets/dishamodi/keystroke-dataset-raw-generated/viewer/default/train) — column names match the Aalto schema, so it is **probably an unofficial Aalto re-upload**; provenance unverified, do not use |
| **LMDB** | — | — | — | — | — | — | — | — | Not found under that name in searches; possibly a mislabel. The González/Calot LSIA/KM sets above are the nearest match |

## 2. Per-dataset notes

### 2.1 KVC-onGoing (the benchmark to beat)

- **Sizes.** Desktop: 115,120 dev and 15,000 eval subjects. Mobile: 25,832 labelled plus 14,807 unlabelled dev subjects, and 5,000 eval subjects. Only subjects with all 15 sentences were kept. Each eval subject has 5 enrolment and 10 verification sessions ([arXiv 2412.20530](https://arxiv.org/pdf/2412.20530)).
- **Raw fields.** Each event is a press timestamp, a release timestamp and the "key ASCII code" ([KVC data page](https://sites.google.com/view/bida-kvc/data), [arXiv 2311.06000](https://arxiv.org/html/2311.06000v2)). Neither page states the time unit. Upstream Aalto used `Date.now()`, which gives epoch milliseconds ([TypeNet](https://arxiv.org/pdf/2004.03627)), so the timestamps are almost certainly ms.
- **File layout** ([KVC data page](https://sites.google.com/view/bida-kvc/data), [baseline configs](https://github.com/gstrag/Keystroke-Verification-Challenge/blob/main/utils/configs.py)):
  - The dev set is one `.npy` holding a nested dict: user ID → session ID → array. Files are `desktop_dev_set.npy` and `mobile_dev_set.npy`.
  - The eval set is one `.npy` holding a flat dict: anonymised session ID → array. Files are `{scenario}_test_sessions.npy`.
  - Comparison lists are `desktop_comparison_list.txt` and `mobile_comparison_list.txt`. The baseline config calls them `{scenario}_comparisons.txt`.
  - Dev-set age and gender labels ship with the data.
- **Eval labels are hidden by design.** Eval sessions carry only anonymised IDs. You submit one score in [0,1] per comparison, and CodaLab scores it server-side ([eval criteria](https://sites.google.com/view/bida-kvc/evaluation-criteria), [arXiv 2401.16559](https://ar5iv.labs.arxiv.org/html/2401.16559)). Ranking is by global EER. FNMR at 0.1%, 1% and 10% FMR, AUC, per-subject metrics and fairness metrics are also reported.
- **Submission files.** The zip holds `desktop_predictions.txt` and `mobile_predictions.txt` ([gstrag README](https://github.com/gstrag/Keystroke-Verification-Challenge)). Unconstrained runs instead use `desktop_unconstrained_predictions.txt` and `mobile_unconstrained_predictions.txt` ([KVC data page](https://sites.google.com/view/bida-kvc/data)).
- **Access [HUSSEIN].** Three steps ([gstrag README](https://github.com/gstrag/Keystroke-Verification-Challenge), [Participate page](https://sites.google.com/view/bida-kvc/participate)):
  1. Fill in the KVC Google form with personal information.
  2. Sign up on CodaLab ([competition 14063](https://codalab.lisn.upsaclay.fr/competitions/14063)) using the same email.
  3. Download the "Public Data" from Participate → "Resources for participants".
- **What I could not find.**
  - No licence or EULA text was visible on any public page. It may appear inside the form or the CodaLab terms.
  - No per-day or total submission limit was visible on the public pages ([CodaLab page](https://codalab.lisn.upsaclay.fr/competitions/14063#participate)). Limits may show only after login.
  - Contacts: g.stragapede0@gmail.com and ruben.vera@uam.es.
- **Timeline.** The Evaluation phase opened 2023-06-01. "Evaluation – B" is scheduled for 2027-12-31, and the competition ends 2030-12-31 ([CodaLab](https://codalab.lisn.upsaclay.fr/competitions/14063)).
- **Current public leaderboard.** Twe1v0o 2.0100, ngonzalez 3.3266, vuvko 4.0300 ([CodaLab](https://codalab.lisn.upsaclay.fr/competitions/14063)). The track is not labelled; it is probably desktop global EER. Published 2023 results were LSIA 3.33 / 3.61 and VeriKVC 4.03 / 3.78 (desktop / mobile EER) ([arXiv 2401.16559](https://ar5iv.labs.arxiv.org/html/2401.16559)). **So the bar to "exceed all results" is about 2.0% desktop EER**, and someone has already beaten the paper numbers.
- **Constrained vs unconstrained rule (exact wording).**
  - Constrained: "it is mandatory to use only the provided development dataset."
  - Unconstrained: "it is possible to use any data, as there are no restrictions." ([KVC data page](https://sites.google.com/view/bida-kvc/data))
- **The Challenger footnote** (paper footnote 14, [arXiv 2412.20530](https://arxiv.org/pdf/2412.20530)): "Having used the raw data of the Aalto Databases, from which the KVC-onGoing datasets are obtained … it is likely that some of the subjects in the evaluation set were also used for the pre-training … lifting the open set learning protocol restriction, according to which the development and evaluation sets should not have any subject in common … A dedicated scenario, called Unrestricted, is included in the KVC-onGoing accounting for the option of pre-trained models." Challenger pre-trained on Aalto, HMOG and HuMIdb, and is ranked with an asterisk.

### 2.2 Leakage: raw Aalto vs KVC eval

- KVC desktop has 130,120 subjects in total, drawn from Aalto 136M's 168,960. That leaves about 38.8K Aalto desktop subjects outside KVC.
- KVC mobile has 45,639 subjects, drawn from the about 62,454 typing37k subjects with ≥15 sessions ([TypeFormer](https://ar5iv.labs.arxiv.org/html/2212.13075)). Roughly 16.8K complete-session mobile subjects plus many partial ones lie outside KVC.
- **Training on raw Aalto almost certainly includes the exact eval sessions.** Eval subjects are a subset of the raw DB and the eval sequences are verbatim raw sessions. Worse, an eval session could be matched exactly to its raw participant ID, which is outright label leakage.
- **Recommendation.**
  - Make the headline result **constrained** (KVC dev set only).
  - If an unconstrained run is wanted, first remove every raw-Aalto participant whose sessions exactly match any KVC eval or dev session (hash on keycode plus relative timings). Then use only the remainder plus other corpora, and still submit it under the unconstrained file names with disclosure.
  - Never use raw data to look up eval identities.
- Raw Aalto plus external corpora is fine for representation learning on *non-KVC* evaluations, such as our own app's users.

### 2.3 Aalto raw databases

- **Desktop file schema:** PARTICIPANT_ID, TEST_SECTION_ID, SENTENCE, USER_INPUT, KEYSTROKE_ID, PRESS_TIME, RELEASE_TIME, LETTER, KEYCODE ([arXiv 2502.16177](https://arxiv.org/pdf/2502.16177)).
- **Desktop collection.** Timestamps come from JS `date.now()`, with "expected precision on a regular computer is 10–15 ms". Demographics were also collected: age, gender, country, keyboard type and layout, and fingers used ([Dhakal et al.](https://www.pokristensson.com/pubs/DhakalEtAlCHI2018.pdf)). TypeNet states the keycodes are integers 0–255 ([TypeNet](https://arxiv.org/pdf/2004.03627)).
- **Mobile data-quality caveats.** Keycodes are undefined on some Android devices. On many devices, touch-down and touch-up fire together, giving durations under 10 ms. Multi-touch rollover caused "poor" timestamp accuracy, and the authors did not analyse IKI or hold time because of it ([Palin et al.](https://www.pokristensson.com/pubs/PalinEtAlMobileHCI2019.pdf)). Mobile hold-time features are therefore noisy, which is part of why KVC mobile is harder.
- **Access.** Both pages say the data is released for scientific use; no registration is mentioned. **This sandbox's proxy blocks `userinterfaces.aalto.fi` for shell downloads** (HTTP 403 from the agent proxy, tested 2026-12-09). Fetching the multi-GB zips will need a host or session where that domain is allowed, or a manual download by Hussein.

### 2.4 KUPA-KEYS — best open, raw, modern browser corpus after Aalto

- 1,006 Prolific participants. Columns: id, time, type (down/up/click/insert/capture), key, key_code, alt/ctrl/meta/shift, is_repeat, range_start/end, text ([paper](https://aclanthology.org/2024.lrec-main.938.pdf), [HF](https://huggingface.co/datasets/ALTACambridge/KUPA-KEYS)).
- It has only one session per person, but two long tasks: about 300 words of copy text and an essay. You can make pseudo-sessions by splitting within a task, or use copy-text vs essay as a cross-task pair.
- The licence is NC-SA, so research and non-commercial use only. The schema is closest to what our browser app could capture.

### 2.5 Fixed-text and password sets

CMU, GREYC, GREYC-Web, KBOC and KeyRecs-fixed are useful mainly as **small cross-domain eval sets** for the app's fixed phrase. The app currently uses "the quick brown fox…" and previously used the CMU password `.tie5Roanl`.
- **CMU** has no raw events, only H/DD/UD in seconds, measured with ±200 µs external-clock accuracy ([CMU](https://roymaxion.github.io/projects/keystroke-benchmark/benchmark-data-set.html)). It cannot be turned into KVC-style sequences without loss.
- **GREYC** sets do have raw press/release events with keycodes.

## 3. Our app's recording format vs KVC

Source: `site/src/routes/+page.svelte` and `backend/model/src/model/data.py`.

Each record is `{key: event.key, keyDownTime: performance.now(), holdTime, flightTime}`.

| Aspect | KVC / Aalto | Our app | Consequence |
|---|---|---|---|
| Key identity | Numeric JS keyCode 0–255 (e.g. `a` = 65, Shift = 16, Backspace = 8) | `event.key` string (case- and layout-dependent). `data.py` maps it via `ord(char)`, so `a` becomes 97, and multi-char keys become 0 | Key embeddings won't line up with KVC. Capture `event.keyCode` (or `event.code` → keyCode table) alongside `key` |
| Event coverage | All keys: Shift, Backspace, errors, corrections | `preventDefault()` on every keydown. Any key not matching the expected char is dropped, including Shift, Backspace and typos. `event.repeat` is ignored | Loses modifier timing (Shift hold is a strong biometric), error/correction behaviour, and lets the UI coerce "perfect" typing. Log every keydown/keyup and record correctness separately |
| Release time | Absolute | `keyDownTime + holdTime`, so it is recoverable | OK: raw press/release can be reconstructed |
| flightTime | — | **Bug.** On keyup it uses `keyLogs[length-1]` (the current or a newer key, still held) instead of the previous key. So `flightTime` is 0 for almost every key, and is non-zero (negative) only when a later key was released first | Don't use the stored `flightTime`. Recompute UD/DD/UU/DU from press/release |
| Clock | Epoch ms from `Date.now()` (10–15 ms precision per Dhakal) | `performance.now()` page-relative float ms (sub-ms, coarsened by the browser) | Fine, but quantise to 1 ms at train/infer time to match the KVC distribution |
| Rollover | Overlapping presses preserved | Map keyed by `key` string, so a repeated identical key while held overwrites the entry | Key by `event.code` plus a sequence id |
| Text | ~15 different sentences, free-ish transcription | One fixed 43-char pangram | Domain shift. `data.py` also truncates to 41 events |
| Metadata | Session IDs, demographics | Name only | Add device/OS/browser/keyboard-layout fields and a session timestamp |

## 4. Steps only Hussein can take

1. **KVC:** fill in the Google registration form ([link via README](https://github.com/gstrag/Keystroke-Verification-Challenge)), create a CodaLab account with the same email, then download the Public Data. Any licence text appears there.
2. **HuMIdb / KBOC / BehavePassDB (BiDA):** a signed licence or EULA. KBOC needs a permanent faculty signature. Email the scan to ATVS and receive credentials.
3. **BB-MAS:** a free IEEE account. **González distributions:** an IEEE DataPort subscription.
4. **Clarkson I/II** (citer@clarkson.edu) and **Buffalo** (shambhu@buffalo.edu): email requests that state the dataset and purpose.
5. **HMOG:** accept the non-commercial Terms of Use before downloading.
6. **Kaggle** sets and competition data: a Kaggle account plus acceptance of the rules.
7. **Aalto 136M / typing37k:** no sign-up, but "scientific use" only. The download host is blocked from this sandbox's shell.

## 5. Suggested data plan (for the lead)

- **Primary:** KVC dev desktop (115K subjects × 15 sessions) and mobile (25.8K labelled + 14.8K unlabelled for self-supervised pretraining).
- **Validation:** hold out about 2–5K dev subjects and mimic the KVC protocol (5 enrol, 10 verify, 10 similar plus 10 dissimilar impostors).
- **Unconstrained extras (deduplicated against KVC):** about 38.8K leftover Aalto desktop subjects, Aalto partial-session mobile subjects, KUPA-KEYS, SBU, Clarkson II and Buffalo (if granted).
- **App domain:** fine-tune or calibrate on our own captures once the recorder logs keyCode, all events and raw press/release.
