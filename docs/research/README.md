# Research: how to beat the state of the art in keystroke dynamics

Compiled 2026-12-09 for the `staging` roadmap ("Exceed SOTA" phase). This page is the reconciled summary.
The detailed, fully cited notes are in [`notes/`](notes/), and the runnable plan is in
[`experiment-plan.md`](experiment-plan.md).

| File | What it holds |
|---|---|
| [`notes/01-benchmarks-sota.md`](notes/01-benchmarks-sota.md) | KVC-onGoing protocol and every team's numbers and method; TypeNet, TypeFormer, Type2Branch (from its released code), MSTE, EERLoss, other 2024–2026 work |
| [`notes/02-methods-ssl-losses-text.md`](notes/02-methods-ssl-losses-text.md) | Self-supervised pretraining, text-conditional modelling, loss evidence, architecture lessons from speaker verification |
| [`notes/03-augmentation-scoring-ensembling.md`](notes/03-augmentation-scoring-ensembling.md) | Augmentation, score normalisation, calibration, enrolment, fusion, KVC fairness metrics, a faithful local validation split |
| [`notes/04-datasets-licences.md`](notes/04-datasets-licences.md) | 25+ datasets with size, format, licence and access steps; leakage between raw Aalto and KVC; our recorder vs the KVC format |
| [`experiment-plan.md`](experiment-plan.md) | Ranked experiments with architecture, losses, hyperparameters and compute |

Rules used throughout: every number has a source and a table or section. "[E]" marks our own estimates. "UNVERIFIED" marks a
claim we could not check against a primary source.

---

## 1. The numbers to beat

The comparable benchmark is **KVC-onGoing** (Aalto desktop and mobile data, CodaLab competition 14063), ranked by **global EER**
(one threshold over all subjects). Each evaluation subject has 5 enrolment and 10 verification sessions of about 48 characters,
10 genuine scores, 10 "similar" impostors (same gender and age group) and 10 "dissimilar" impostors. The server averages the
5 enrolment-pair scores. Desktop has 15,000 evaluation subjects (2.25M comparisons) and mobile 5,000 (750k).
Source: [arXiv 2412.20530](https://arxiv.org/html/2412.20530v1) §IV, Table II.

| Result | Desktop | Mobile | Comparable to the official leaderboard? | Source |
|---|---|---|---|---|
| **LSIA / Type2Branch**, global EER (published best) | **3.33 %** | **3.61 %** | Yes | [2412.20530](https://arxiv.org/html/2412.20530v1) Table IV |
| LSIA / Type2Branch, mean per-subject EER | 0.77 % | 1.03 % | Yes (different metric) | same, Table IV |
| VeriKVC (CNN + ArcFace), global EER | 4.03 % | 3.78 % | Yes | same |
| Organiser baselines TypeNet / TypeFormer, global EER | 6.76 % | 9.45 % | Yes | same |
| **Live CodaLab leaderboard #1** ("Twe1v0o", method unknown) | **2.01** (unlabelled; matches the desktop global EER column) | not visible | Yes | [CodaLab 14063](https://codalab.lisn.upsaclay.fr/competitions/14063), read by a research agent from a stored copy on 2026-12-09 |
| **MSTE** (BiLSTM + multi-scale sin/cos timing encoding + SupCon, CRiSIS 2026) | 1.18 % | 2.32 % | Claimed "on the official KVC-onGoing test set", not on the visible leaderboard. **UNVERIFIED** | [repo README](https://github.com/AiGaf1/Multi-Scale-Temporal-Encoding) (MIT) |
| **EERLoss** on the Type2Branch network, global EER, G = 5 / G = 10 enrolment | 1.37 % / 1.15 % (Set2Set: 1.80 % / 1.66 %) | 2.04 % / 2.04 % (Set2Set: 2.11 % / 2.03 %) | No: "official KVC evaluation sets" but with its own G (up to 10) and unstated impostor selection | [arXiv 2606.24586](https://www.arxiv.org/pdf/2606.24586) Table II (read in full) |
| EERLoss, G = 1 | 2.74 % (Set2Set 3.20 %) | 3.35 % (Set2Set 3.44 %) | No, as above | same |

**Target.** To be the best on every column above, the final system should reach, on the official server:
**desktop global EER < 1.0 % and mobile global EER < 1.9 %** [E], plus per-subject EER, FNMR at 0.1/1/10 % FMR, rank-1 and all
seven fairness metrics reported. That beats the live 2.01, the MSTE claim (1.18 / 2.32) and the EERLoss numbers (1.15 / 2.04),
even though the last two are not strictly comparable.

Note for `docs/specs/eval-protocol.md`: its default impostors are 20 random users. KVC uses demographically matched impostors for
half of them, which makes the task markedly harder (TypeFormer: 3.25 % per-subject on its own Aalto protocol vs 5.25 % on KVC;
notes/01 §3). Local numbers with random impostors will look too good. The plan below adds a KVC-faithful local split.

---

## 2. What the winners did, and why it worked

From the ablations in the Type2Branch paper and code ([arXiv 2405.01088](https://arxiv.org/pdf/2405.01088), Tables VII–IX;
[code](https://github.com/lsia/tifs-type2branch)) and the other KVC entries (notes/01 §1.4, §4, §6):

1. **Many users per batch with a set-level loss** is the single biggest factor. Type2Branch ablation (1k users, internal split,
   global EER): triplet with 2 users per batch 15.10 %, triplet with 10 users 8.47 %, Set2Set with 10 users 6.51 % (Table VIII).
   Its full model keeps improving up to 40 users × 15 sessions = 600 per batch (Fig. 5). MSTE uses SupCon over about 1,024
   embeddings. Every team that used plain random triplets finished at 5–10 %.
2. **More training users keeps helping**: 1k → 2k → 5k → 25k users gives 6.51 → 4.56 → 4.43 → 4.07 % (Table IX). The full desktop
   dev set has 115,120 users.
3. **Hard negatives**: a curriculum that adds each anchor's nearest-centroid users to the batch: 7.01 → 6.51 % (Table VIII).
   KVC's "similar" impostors are exactly the hard case.
4. **Text-conditioned residual timing**: Type2Branch feeds hold and flight time *minus* a population typing model's prediction for
   that context. Removing these "synthetic" features: 6.51 → 6.88 % (Table VIII). The code that makes them is not in the repo.
5. **Timing encoding and key embeddings**: learned key-code embeddings (8-d in Type2Branch, 16-d in MSTE); sin/cos encodings of
   timings (VeriKVC, 2nd place; MSTE's multi-scale Fourier features with 32 log-spaced periods were best in its own ablation).
6. **Bidirectional recurrence plus a conv branch**: unidirectional RNN 8.61 %, recurrent-only 6.88 %, conv-only 7.83 %, both 6.51 %
   (Table VII).
7. **Margin softmax is competitive**: VeriKVC, a plain CNN with ArcFace, is 2nd on both tasks and only 0.17 points behind LSIA on
   mobile.

## 3. What nobody on KVC has tried (our headroom)

- **Score normalisation and calibration.** No KVC team reports Z/T/S/AS-norm, quality-measure calibration or fusion
  (2412.20530 §VI; 2401.16559 §VI). The global vs per-subject gap (desktop 3.33 % vs 0.77 %, mobile 3.61 % vs 1.03 %) is mostly
  per-subject score offsets under one threshold. In speaker verification, AS-norm cut error 6–16 % and quality-aware calibration a
  further 10–27 % (notes/03 §2.2–2.3). Plain monotone calibration does nothing for EER; only per-trial adjustments help.
- **Set-level enrolment scoring.** The server averages the 5 per-pair scores. For unit embeddings that equals
  `‖c‖ · cos(ĉ, v̂)`, where `c` is the unnormalised enrolment centroid, so each subject's score carries a per-subject scale factor
  that hurts a global threshold (notes/03 §3.2). If the comparisons file reveals which 5 sessions form each enrolment set, we can
  submit the centroid cosine (or AS-normed score) for every pair. Using the claimed identity's own enrolment sessions is allowed under
  NIST-style rules; using other *test* sessions is not. **Must be checked against the real file and the CodaLab rules first.**
- **Ensembles.** Speaker-verification challenge winners gained 4–13 % from fusion (notes/03 §4). No KVC team fused systems.
- **Margin softmax over all users plus a set term, then large-margin fine-tuning**, the standard recipe in speaker verification
  (large-margin fine-tuning about 15 % relative, notes/02 §3.2). VeriKVC used ArcFace alone; LSIA used Set2Set alone.
- **EER-aligned loss.** EERLoss is from the LSIA group and only appeared in June 2026; it trains over 13× faster than Set2Set and
  beat it at every G on desktop (Table II above).
- **Explicit content disentanglement.** In speaker verification, frame-level phonetic information plus an adversarial content head
  on the embedding cut EER 3.73 → 3.17 % (notes/02 §2.3). Aalto sentences come from a pool of 1,525, so users often type the same
  sentence; same-sentence negatives are free hard negatives.
- **Self-supervised pretraining**: no published keystroke work found, and with ~115k labelled users it is low priority. The 14,807
  unlabelled mobile dev users are the one place it may pay off (as a masked-timing auxiliary loss).

## 4. Datasets and access (details in notes/04)

- **Primary training data: KVC dev sets.** Desktop 115,120 subjects; mobile 25,832 labelled + 14,807 unlabelled; 15 sessions each;
  each event is [press ms, release ms, key code]; `.npy` dicts. Evaluation labels are hidden.
  **Hussein needs to register himself**: the Google registration form linked from the
  [KVC README](https://github.com/gstrag/Keystroke-Verification-Challenge) and a CodaLab account with the same email. Any licence
  text appears there; we did not find it on public pages.
- **Constrained vs unconstrained.** Constrained means "only the provided development dataset". The organisers put "Challenger",
  which pre-trained on raw Aalto/HMOG/HuMIdb, under "Unrestricted" with an asterisk because its data likely contained evaluation
  subjects (2412.20530 Table IV note). **Our headline result should be constrained.** Raw Aalto (168,960 desktop users,
  "scientific use") almost certainly contains the KVC eval sessions and must be deduplicated before any unconstrained run.
- **Best other open raw corpus**: KUPA-KEYS (1,006 users, key codes, CC BY-NC-SA, Hugging Face).
- Other datasets (HuMIdb, KBOC, BehavePassDB, BB-MAS, Clarkson, Buffalo, HMOG, Kaggle sets) each need Hussein to sign a licence,
  make an account or email a request (notes/04 §4).
- **Our own recorder** (`site/`): stores `event.key` not a key code, drops Shift, Backspace and typos, and its `flightTime` is
  almost always 0 because of a bug. Press and release can be rebuilt from `keyDownTime + holdTime` (notes/04 §3). The
  `feat/capture` branch is fixing this per spec 1.

## 5. Compute

The sandbox here has 4 CPU cores and no GPU (`docs/ROADMAP.md`). Published training budgets: Type2Branch full desktop with Set2Set
92 h 47 min on one A100, with EERLoss 6 h 52 min (2606.24586); MSTE trained on one RTX 4080 Super. The plan in
[`experiment-plan.md`](experiment-plan.md) fits in **roughly 150–300 GPU-hours on A100/H100-class GPUs** for everything [E], and the
first three stages fit in under 30 GPU-hours. Score normalisation, calibration and fusion run on CPU.

## 6. Open questions that the first experiments must settle

1. Does the server average 5 per-pair scores (protocol text), or is 3.33 % effectively a 1-vs-1 number? Type2Branch's conclusion
   calls it the "single enrollment sample" result, and EERLoss's Set2Set G = 1 row (3.20 %) is close to it. Settle by scoring an
   LSIA-like baseline locally both ways.
2. Can the 5-session enrolment groups be recovered from `*_comparisons.txt`, and do the CodaLab rules allow set-level and
   cohort-normalised scores? CodaLab rule pages were not readable from here.
3. Does the KVC dev set ship age and gender per subject (needed to build "similar" impostors locally)? The paper says demographics
   exist; the file format is unconfirmed.
4. How often are mobile key codes missing or degenerate, and do KVC eval sentences overlap the dev sentences?
5. Is the 2.01 leaderboard entry desktop, and what method is it? Is MSTE's 1.18 % reproducible with its public code?
6. CodaLab submission limits (unknown): tune on local validation only and submit rarely.
