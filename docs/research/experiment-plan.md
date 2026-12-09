# Experiment plan: exceeding every published keystroke-verification result

Written for the lead thread to run. Sources and reasoning are in [`README.md`](README.md) and [`notes/`](notes/).
All gains and compute figures in this file are **estimates [E]** unless a source is named.

**Goal:** official KVC-onGoing global EER **< 1.0 % desktop and < 1.9 % mobile**, constrained track (KVC dev data only), with
per-subject EER, FNMR@{0.1, 1, 10} % FMR, rank-1 and the seven fairness metrics reported. Bars to clear: 3.33 / 3.61 (published),
2.01 desktop (live leaderboard), 1.18 / 2.32 (MSTE, unverified), 1.15 / 2.04 (EERLoss, own protocol).

**Ground rules**
- Train on KVC dev only. Never train or calibrate on raw Aalto unless deduplicated against KVC eval (unconstrained track only).
- Three-way subject split of the dev set: `train` / `backend` (cohort, calibration, fusion) / `val`. Tune nothing on `val` except
  the final choice; never tune on the server.
- Every change is ablated one at a time at **small scale** (S: 20k desktop train users, 40k steps) and promoted to **full scale**
  (F: all train users, full schedule) only if it wins by more than the noise floor (about 0.1 EER points at 10k val subjects;
  organisers measured σ ≈ 0.04–0.09 points across re-draws, notes/03 §6.1). Use 3 impostor-sampling seeds.
- Embeddings follow `docs/specs/embedding-interface.md` (unit vectors, cosine). Scoring back-ends wrap them.

---

## Stage 0: prerequisites (blocking)

| # | Task | Who | Notes |
|---|---|---|---|
| 0.1 | Register for KVC (Google form from the [KVC README](https://github.com/gstrag/Keystroke-Verification-Challenge)) and make a CodaLab account with the same email; download Public Data | **Hussein only** | Read the licence shown there; note any submission limit and scoring rules |
| 0.2 | Get a GPU: one A100/H100 80 GB is enough for every stage; 4–8 GPUs speed up the ensemble stage | Hussein / lead | Sandbox has no GPU |
| 0.3 | KVC loader → spec-1 `Session` objects (press, release, key code); keep sessions with negative or zero hold times and flag them | lead | `{desktop,mobile}_dev_set.npy`, `*_test_sessions.npy`, `*_comparisons.txt` |
| 0.4 | **KVC-faithful local split** and the organisers' `utils/metrics.py` verbatim | lead | Hold out 10k desktop and 5k mobile labelled users, stratified by gender × 6 age groups; separate 10k desktop / 5k mobile `backend` users. Per val user: sessions 1–5 enrol, 6–15 genuine; 10 "similar" impostors (same gender and age group) + 10 "dissimilar" (different gender and age group), drawn from other users' verification sessions. Score three ways: P1 server style (mean of 5 per-pair scores), P2 1-vs-1, P3 set-level score written to every pair. Recipe: notes/03 §6.1 |
| 0.5 | Inspect the real files: are enrolment groups recoverable from `*_comparisons.txt`? Demographics in dev? Fraction of mobile sessions with missing key codes? Sentence overlap dev vs eval (rebuild text from key codes)? | lead | Answers README §6 Q2–Q4 and decides whether E1 is usable on the server |

## Stage 1: baselines and calibration of the bar (about 10 GPU-hours)

**E0. Reproduce two strong public baselines on the local split.**
- **MSTE** ([repo](https://github.com/AiGaf1/Multi-Scale-Temporal-Encoding), MIT; config from notes/01 §5.1): 50 keys; key
  Embedding(256, 16); HT and UD timings each encoded with 32 log-spaced periods between the 0.01 and 99.99 percentiles, learnable
  sigmoid gates; LayerNorm; BiLSTM 2 × 128, dropout 0.1; masked mean pool; Linear 256 → 256 no bias; L2-normalise. SupCon
  τ = 0.07 on 512 session pairs per batch (50 % same user). AdamW β = (0.95, 0.999), lr 1e-3, cosine warm restarts T₀ = 2,500,
  η_min = lr/100, bf16, grad clip 1.0. [E] about 4–8 GPU-hours to a good checkpoint on one A100.
- **Type2Branch-lite** from the [released code](https://github.com/lsia/tifs-type2branch) (TF/Keras) or a PyTorch port, without the
  synthetic features (their generator is not public). 100 keys; Set2Set α = 1.5, β = 0.05; 40 users × 15 sessions; Adam 1e-4;
  nearest-centroid curriculum.
- **Deliverable:** a table with both under P1/P2/P3. This tells us (a) whether MSTE's 1.18 % is plausible, (b) which local protocol
  reproduces 3.33 %, and therefore how to read every later number.
- **One server submission** of the better baseline to anchor local ↔ official (if 0.1 shows submissions are not tightly limited).

**E1. Scoring back-end on top of E0 (CPU only, hours).** In order, each ablated:
1. Set-level enrolment: cosine to the L2-normalised mean of the 5 enrolment embeddings, written to all 5 pairs (P3). [E] 3–10 %.
2. **AS-norm**: cohort = L2-normalised mean embedding of every `backend` (or all train) user; `s' = ½[(s−μₑ)/σₑ + (s−μₜ)/σₜ]` over the
   top-N cohort scores, sweep N ∈ {100, 200, 400, 1000}. [E] 10–25 % on global EER; speaker verification saw 6–16 %.
3. **Quality-measure calibration**: logistic regression on `backend` trials with the KVC 50/50 similar/dissimilar mix. Inputs:
   AS-normed score, raw score, enrol and probe length, number of distinct bigrams, text overlap between enrolment and probe, enrolment
   spread (mean of the 10 intra-enrolment cosines), cohort impostor mean, typing speed. [E] 5–15 %.
4. Optional: cluster-offset fair score normalisation (k-means k = 100 on embeddings) to cut SIR/GARBE (notes/03 §2.5).
- Back-ends only use the claimed identity's own enrolment sessions, the one probe and dev-set cohorts. Never other test sessions.
- If 0.5 shows enrolment groups are not recoverable, keep only per-pair AS-norm (uses one enrolment session at a time) and QMFs.

## Stage 2: our encoder (about 40–80 GPU-hours including ablations)

**E2. "KeyFormer" encoder, constrained, desktop first.**

*Inputs, per keystroke (sequence length 100 training crops of 32–100, evaluate on the full session up to 150):*
- Key code → Embedding(258, 64) (256 codes + `missing` + `pad`); key-code dropout p = 0.1 (mobile p = 0.2) to replace with `missing`.
- Timings HT, DD (press–press), UD (release→press, may be negative), UU, DU, each in seconds, encoded with MSTE-style multi-scale
  sin/cos (32 periods, log-spaced between the 0.01 and 99.99 percentiles, learnable gates) **plus** `log1p` of the raw value; no
  hard clipping (cap at 30 s only to remove pauses, keep a `long_pause` flag).
- **Population residuals** (E2b): a user-agnostic timing model predicts, for each keystroke, the mean and quantiles of log HT, log DD
  and UD from the previous 4 keys, next key and position in sentence. Train it on all train sessions (small 4-layer causal
  transformer, d = 128, Gaussian NLL; [E] 2 GPU-hours). Feed `actual − predicted` and the z-score as extra channels.
  Source of the idea: Type2Branch's synthetic features (+5.6 % from their removal; notes/01 §4.5).
- Linear projection of the concatenation to d = 256.

*Backbone:*
- 6 conformer blocks, d = 256, 4 heads, FFN 1024, depthwise conv kernel 15, rotary positions, dropout 0.1, pre-norm. [E] ~8M params.
- Multi-layer feature aggregation (concat outputs of all 6 blocks → 1536 → Linear 768).
- Attentive statistics pooling (channel- and context-dependent, as in ECAPA-TDNN), masked for padding → 1536.
- Linear 1536 → 256, BatchNorm, L2-normalise.

*Loss (E2a, the main ablation axis):*
- **Sub-center AAM-softmax** over all train users (≈ 100k classes on desktop, sub-centres K = 1 first then 2), s = 32, margin warm-up
  m: 0 → 0.2 over the first 20k steps.
- **Plus an angular-prototypical (GE2E-style) set term**, weight 1.0, on the same batch: each user's 6 sessions split 1 query / 5
  support, prototype = mean of support, cosine with learnable scale/bias (init w = 10, b = −5).
- Ablate against: Set2Set (α = 1.5, β = 0.05), SupCon (τ = 0.07), MSTE-style pairs.

*Batches:* 128 users × 6 sessions = 768. Half of the users per batch come from a hard-negative pool, refreshed every 5k steps:
(a) each anchor's 10 nearest-centroid users (Type2Branch curriculum, ramped in after 20k steps), (b) users who typed the same sentence
as the anchor (text rebuilt from key codes).

*Optimisation:* AdamW, peak lr 2e-3 (encoder) and 1e-2 (classifier weights), wd 0.05, β = (0.9, 0.98), 3k-step warm-up, cosine to
1e-5, **150k steps** (≈ 115M samples ≈ 67 passes over the 1.7M desktop dev sessions), bf16, grad clip 1.0, EMA of weights 0.999.

*Augmentation (E2c, ablate as a group then individually):* Gaussian jitter on press and release, σ = 5 ms (sweep 3/5/10; keep HT ≥ 0);
random crops 32–100; event drop p = 0.02 and duplicate p = 0.05; key-code dropout above. **No global tempo scaling** (typing speed is
identity information). EERLoss reports 10 ms jitter improved global EER at G = 1 by 9.8 % relative but hurt per-user EER at G = 10
(2606.24586 Table I).

*Compute [E]:* ~8M params × 100 tokens × 3 (fwd+bwd) × 2 FLOPs ≈ 5 GFLOP per sample; 115M samples ≈ 6e17 FLOP; at 10–35 % of
A100 bf16 peak (short sequences use the GPU poorly) ≈ 2–8 GPU-hours per full run. Small-scale ablations (S) ≈ 0.5 GPU-hour each; budget 30–40 of them.

**Promotion criterion:** E2 at full scale must beat E0-MSTE on local P3 global EER before Stage 3.

**E3. Large-margin fine-tuning** (from the best E2 checkpoint): m = 0.4 (sweep 0.3–0.5), full-length sessions only (no crops),
lr 1e-5 constant, 10k steps, hard-negative fraction 0.75. Speaker verification gained about 15 % relative (notes/02 §3.2). [E] 1 GPU-hour.

**E4. EERLoss fine-tuning** (then compare with E3, and E3 → E4): differentiable EER over in-batch genuine/impostor distances with
tanh-smoothed FAR/FRR and a differentiable threshold search, α = 0, β = 0.85, 40 users per batch, as in
[arXiv 2606.24586](https://www.arxiv.org/pdf/2606.24586) (implement from the paper's Algorithm 7). Train 20k steps at lr 5e-5.
EERLoss reported 1.15 % vs 1.66 % for Set2Set at G = 10 on desktop (Table II). [E] 2 GPU-hours.

**E5. Content disentanglement** (only if 0.5 shows real sentence overlap): frame-level auxiliary head that predicts the next key code
from the encoder states (CE, weight 0.1), and an embedding-level gradient-reversal head that predicts the sentence ID (or a bigram
histogram), λ ramped 0 → 0.1. Do **not** reverse at frame level (it hurt in speaker verification, notes/02 §2.3). [E] 0–10 %.

## Stage 3: mobile (about 20–40 GPU-hours)

**E6.** Same recipe, with:
- Initialise from the desktop model (both sets are KVC dev data, so this stays constrained; confirm with the rules in 0.1).
- Key-code dropout 0.2 and a `missing` token for undefined Android codes.
- **Masked-timing auxiliary loss** (predict masked log HT/DD/UD, 15 % of keys, weight 0.2) over labelled + the 14,807 unlabelled
  mobile users; optional pseudo-labels for unlabelled users only from sessions with ≥ 0.95 cosine to one centroid and none to others.
- 25,832 labelled classes for AAM; batch 96 users × 6 sessions; 80k steps.
- The same back-end as E1, with a mobile-specific cohort.

## Stage 4: ensemble and final back-end (about 50–100 GPU-hours)

**E7.** Train 4–6 diverse members per task at full scale: E4-best conformer (2 seeds), a Type2Branch-style BiGRU + conv dual-branch
with the same inputs and loss, an MSTE BiLSTM, and one with sub-centre K = 2 or a larger d = 384 conformer. Fuse z-normalised scores
with logistic regression on `backend` trials, then AS-norm and QMF calibration on the fused score (re-fit). Speaker-verification
fusion gained 4–13 % (notes/03 §4). Test-time augmentation: average embeddings over 3 crops/shifts before normalising.
[E] Ensemble plus back-end 20–40 % relative over the best single encoder.

## Stage 5: report and ship

- One server submission per task with the final system; report global and per-subject EER, FNMR@FMR, AUC, rank-1 and STD, SER, FDR,
  IR, GARBE, SIR (organisers' formulas, notes/03 §5), next to every number in README §1.
- Separately report an "app-domain" result on our own captures after `feat/capture` lands (fine-tune or recalibrate only).
- Export the single best encoder (not the ensemble) for the backend API per spec 2.

---

## Ranked summary

| Rank | Experiment | Why it is ranked here | Expected effect [E] | GPU-hours [E] |
|---|---|---|---|---|
| 1 | 0.4–0.5 KVC-faithful split + file inspection | Every other number is uninterpretable without it | — | 0 |
| 2 | E1 back-end (set-level scoring, AS-norm, QMF calibration) | Untried on KVC, targets the 3.33 vs 0.77 gap, CPU-cheap, works on any encoder | −15 to −40 % global EER | 0 |
| 3 | E0 MSTE reproduction | Cheapest route to a sub-2 % encoder if its claim holds | sets the bar | 5–10 |
| 4 | E2 encoder with AAM + prototypical loss, hard batches, residual inputs | Combines every ingredient that won, plus margin softmax at 100k classes | beat E0 by 10–30 % | 30–50 |
| 5 | E4 EERLoss fine-tune | Strongest published loss result, cheap as a fine-tune | −10 to −30 % | 2–5 |
| 6 | E3 large-margin fine-tune | Proven in speaker verification | −5 to −15 % | 1–3 |
| 7 | E7 ensemble + re-fit back-end | Nobody fused on KVC | −10 to −25 % | 50–100 |
| 8 | E6 mobile transfer + masked-timing auxiliary | Mobile has 4× fewer users and noisier codes | mobile only | 20–40 |
| 9 | E2c augmentation sweep | Mixed evidence | 0 to −10 % | 5 |
| 10 | E5 content disentanglement | Depends on sentence overlap | 0 to −10 % | 5–10 |

Rough path [E]: an E2-level encoder at about 1.5–2 % desktop global, times the back-end and ensemble gains, lands around 0.8–1.2 %.
Reaching < 1.0 % desktop likely needs ranks 2, 4, 5 and 7 together.
