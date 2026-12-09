# C. Everything around the network: augmentation, score normalisation, calibration, enrolment, fusion, fairness, evaluation

> Compiled by a research agent on 2026-12-09; [`../README.md`](../README.md) is the reconciled summary.

Research subagent C, 2026-12-09. Scope: the back-end and training-data side of a keystroke verification system (open-set embedding, enrol k sessions, cosine scoring) that should beat KVC-onGoing.

Conventions:
- **[S]** = sourced number (URL plus table or section). **[E]** = my estimate or inference, not in any source.
- "rel." = relative change.
- Where a fetch failed or a source was ambiguous, I say so.

---

## 0. Five findings that change the plan

1. **The submission is per pair, and the server averages.** KVC participants submit one score per 1-vs-1 session pair from `{scenario}_comparisons.txt`. The organisers then average the 5 enrolment-pair scores per verification session [S: kick-start script `generate_submission_files.py` in the [KVC repo](https://github.com/giuseppe-stragapede/Keystroke-Verification-Challenge) writes one score per `comp` pair; the protocol text in [arXiv 2311.06000 §IV](https://arxiv.org/html/2311.06000v2) says "averaged over the 5 enrolment sessions, resulting in 10 genuine scores per subject"].
   - Desktop: 15,000 subjects × 5 enrol × 30 verification = 2.25 M pairs, which matches the 2,250,000 comparisons in [2412.20530 §IV](https://arxiv.org/html/2412.20530v1).
   - So "enrol mean of k sessions + cosine" is **not** what the server computes unless we choose to submit, for every pair, a score that already uses the whole enrolment set (§3.2).
2. **It is unclear whether the official 3.33 % / 3.61 % are "5-enrolment" or "single-enrolment" numbers.**
   - Type2Branch's conclusion says: "when only a single enrollment sample per subject is available and a fixed global threshold is used, the proposed model still manages to achieve an EER of 3.33 % … and 3.61 %" [S: [arXiv 2405.01088](https://www.arxiv.org/pdf/2405.01088), Conclusions]. Its §IV-D describes 5-enrolment score averaging.
   - EERLoss's Set2Set baseline (the LSIA loss) gets global EER **G=1: 3.20 % desktop / 3.44 % mobile**, but **G=5: 1.80 % / 2.11 %** [S: [arXiv 2606.24586](https://www.arxiv.org/pdf/2606.24586), Table II]. The official 3.33 / 3.61 look like a G=1 operating point, not G=5.
   - **This must be settled empirically on the real data before any comparison** (§6.3, open question 1).
3. **A 2.01 already sits on the live CodaLab leaderboard.** Its top three rows are Twe1v0o **2.0100**, ngonzalez 3.3266 (= LSIA desktop), vuvko 4.0300 (= VeriKVC desktop). The score is unlabelled but matches desktop global EER. Method unknown [S: [CodaLab 14063](https://codalab.lisn.upsaclay.fr/competitions/14063), stored copy, retrieval date not shown].
4. **EERLoss (June 2026) is the newest SOTA claim.** On the LSIA architecture it gives desktop global EER **G=1: 2.74 % vs 3.20 %** (Set2Set) and **G=10: 1.15 % vs 1.66 %** (−30.7 % rel.). Mobile is roughly flat: G=1 3.35 vs 3.44 [S: [2606.24586](https://www.arxiv.org/pdf/2606.24586) Table II, §VII-B]. The paper says it used the "full, official KVC evaluation sets", but does not mention CodaLab or explain how G is implemented. ngonzalez's leaderboard entry is still 3.3266, so these are probably not leaderboard submissions.
5. **The global vs per-subject gap is mostly a score-calibration problem.** Per-subject thresholds cut error by "roughly 50 % to 80 %" [S: 2412.20530 §VII-A]; for LSIA, desktop goes 3.33 → 0.77 and mobile 3.61 → 1.03 [S: Table IV]. No KVC team reports Z/T/S/AS-norm, QMFs or fusion [S: 2412.20530 §VI; 2401.16559 §VI]. This is the least-explored lever.

---

## 1. Data augmentation

### 1.1 What the KVC teams actually did

| Team | Augmentation | Measured gain | Source |
|---|---|---|---|
| LSIA / Type2Branch (1st) | **None** described. Its only "synthetic" input is a pair of features: SHT and SFT are the residuals of the real timings against a population-level synthetic typist, a finite-context model built with the KSDSLD tool on all development samples. | Removing the synthetic features: per-subject EER 6.51 → 6.88 (+5.6 %), reduced model, 1k subjects, G=1 | [2405.01088](https://www.arxiv.org/pdf/2405.01088) §III and Table VIII |
| VeriKVC (2nd) | **Event-level randomisation** in code, per keystroke event (press ms, release ms, keycode):<br>- drop event, p = 0.02<br>- duplicate event, p = 0.1<br>- press time ± U(−50, 50) ms, p = 0.1<br>- release time ± U(−50, 50) ms, p = 0.1<br>- random keycode in [10, 255], p = 0.1<br>- **cyclic-tile to 128 events with a random start offset** (a random crop with wrap-around) | No ablation | Code: [gitlab vuvko/kvc `kick_start_training.py`](https://gitlab.com/vuvko/kvc) (`augment_session`, `get_session_fixed_length`); paper only says "various randomization techniques" ([2412.20530](https://arxiv.org/html/2412.20530v1) §VI-B) |
| VeriKVC, test time | **TTA**: 4 cyclic shifts (start 0/32/64/96 of 128), embeddings averaged, then L2-normalised | No ablation | `kick_start_evaluate.py` (`num_samples = 4`, `.mean(dim=1)`) |
| YYama, U-CRISPER, Keystroke Wizards, BiDA Lab | None described. U-CRISPER clips outliers and standardises, which is preprocessing, not augmentation. The YYama demo code has none. | – | 2412.20530 §VI; [yamagishi0824/kvc-dualnet `train_demo.py`](https://github.com/yamagishi0824/kvc-dualnet) |

### 1.2 Measured augmentation gains on keystrokes (the only ones I found)

- **EERLoss**: "Gaussian noise with a 10 millisecond variance … simulating minor temporal jitter" [S: [2606.24586](https://www.arxiv.org/pdf/2606.24586) Table I, reduced model, 1k desktop users].
  - Global EER, G=1/2/5/7/10: **8.58/6.86/6.00/5.71/5.54 → 7.74/6.27/5.41/5.29/4.80** (G=1 −9.8 % rel., G=10 −13 %).
  - Avg per-user EER moved the other way at large G: G=10 **3.64 → 4.61**.
  - So jitter helped the **global** metric and hurt per-user at high G in this ablation. The paper does not say whether its final Table II model used augmentation.
- **Synthetic-typist residual features** (Type2Branch): +5.6 % EER when removed (above).
- I found **no** keystroke paper that measures crop, drop/insert, time-scaling, session-mixing or generative augmentation for **verification** EER.
- Generative keystroke work exists, but for bot detection or attacks, not for training verifiers:
  - **BeCAPTCHA-Type**: KDE plus a small generative net; synthetic data trains human-vs-bot detectors; no EER [S: [ar5iv 2207.13394](https://ar5iv.labs.arxiv.org/html/2207.13394)].
  - **cGAN presentation attack** against TypeNet; no augmentation [S: [ar5iv 2212.08445](https://ar5iv.labs.arxiv.org/html/2212.08445)].
  - **Timing-forgery LSTM / histogram generators** (2026), an attack paper [S: [2601.17280](https://www.arxiv.org/pdf/2601.17280)].
  - **UserBoost** is smartwatch gestures, not keystrokes; no EER gain [S: [ar5iv 2407.09104](https://ar5iv.labs.arxiv.org/html/2407.09104) Table 1].

### 1.3 Transferable evidence from speaker verification

- **Crop length matters.** IDLab's "large-margin fine-tuning" (longer crops plus a larger margin at the end of training):
  - Vox1-O EER 0.86 → 0.68 (−21 %) and VoxSRC-20 val 3.25 → 2.89 (−11 %).
  - Removing the **duration increase** alone: val 2.89 → 3.58 [S: [ar5iv 2010.11255](https://ar5iv.labs.arxiv.org/html/2010.11255) Tables 1–2].
- **Keystroke analogue: length is decisive.** TypeNet desktop triplet G=1: M=30 8.6 %, M=50 5.4 %, M=70 4.5 %, M≥100 ≈4.1–4.2 % [S: [arXiv 2101.05570](https://arxiv.org/pdf/2101.05570) Table 2]. KVC samples have a **median of 48 keystrokes** [S: 2412.20530 §III].
- [E] Train on random sub-sequence crops (for example 24–full) for robustness. Fine-tune at full length so the model sees every keystroke in a session.

### 1.4 Recommended augmentation set [E]

Ablate each on the local validation set (§6) and keep only what lowers **global** EER.

1. **Timing jitter**: Gaussian with σ ≈ 3–10 ms on press/release, which is about EERLoss's setting. Keep HT ≥ 0.
2. **Random crop / cyclic shift** during training, plus full-length fine-tuning.
3. **Event dropout** (p ≈ 0.02) and **duplication** (p ≈ 0.05–0.1), as in VeriKVC.
4. **Keycode corruption** (p ≈ 0.05–0.1), so the model does not over-rely on text content, which differs across sessions anyway.
5. **Avoid global tempo scaling as a label-preserving transform.** Typing speed is identity-bearing, and two KVC teams engineer speed-ratio features (Keystroke Wizards' hold-to-rollover ratio, [2412.20530 §VI-C](https://arxiv.org/html/2412.20530v1)).
6. **Session mixing.** Two uses:
   - *Positive mixing*: concatenate or crop-splice two sessions of the **same** user to make longer views.
   - *Negative mining*: build "impostor-like" sessions by splicing two users. These must be labelled as a new identity or used only as negatives.

   Untested [E].
7. **Generative synthesis** (GAN, diffusion, LLM): no evidence it helps verification. Low priority.

Expected gain of the whole set: **[E] 0–10 % rel. global EER**. The only measured number is −9.8 % at G=1 for jitter. It may cost per-user EER at large G.

---

## 2. Score normalisation and calibration

### 2.1 Why normalisation is the main lever here

- **Global calibration cannot move EER.** Any monotone transform applied to all trials, such as global logistic-regression calibration or the kick-start `1 − d/max_d` rescale, leaves global EER unchanged [E: a mathematical fact; EER depends only on the ranking of all scores].
- **Only trial-dependent transforms can move it.** These are Z/T/S/AS-norm, QMF-conditioned calibration, cluster or demographic offsets, and learned back-ends.
- **KVC's gap is large.** Every team's global EER is 2.1–4.3× its mean per-subject EER (LSIA desktop 3.33 vs 0.77; mobile 3.61 vs 1.03) [S: 2412.20530 Table IV]. Most of that gap is per-subject threshold variation, which is what Z/S-norm targets.
- [E] The headroom is larger than in VoxCeleb, where embeddings are already near-calibrated and AS-norm gives only about 5–15 %.

### 2.2 Speaker-verification numbers (cohorts, top-N, gains)

| System / paper | Norm setting | Effect | Source |
|---|---|---|---|
| ECAPA-TDNN, VoxCeleb1-O | No norm → S-norm → AS-norm; TAS-norm cohort K = 400 | EER 0.930 → 0.880 (S) → 0.875 (AS) → **0.840** (trainable LIE-TAS) | [ar5iv 2504.04512](https://ar5iv.labs.arxiv.org/html/2504.04512) Table I |
| Same, Vox1-E / Vox1-H | AS-norm | E 1.158 → 1.085; H 2.207 → 2.124. LIE-TAS-norm 1.056 / 1.956 | same, Table II |
| DKU-MSXF VoxSRC-23, SimAM-ResNet100 | AS-norm, cohort of 5,994 speaker-mean embeddings, **top-300** | VoxSRC-23 val EER 3.615 → **3.037** (−16 %). Track 2: 3.369 → 3.041. minDCF on Vox1-O slightly worse (0.045 → 0.047) | [ar5iv 2308.08766](https://ar5iv.labs.arxiv.org/html/2308.08766) Table 2 |
| IDLab VoxSRC-20 | AS-norm, cohort = mean embedding per training speaker, **size 100** (no on/off ablation) | – | [ar5iv 2010.11255](https://ar5iv.labs.arxiv.org/html/2010.11255) §5 |
| ID R&D VoxSRC-23 | AS-norm, cohort = all VoxCeleb2-dev speakers (mean of ≤20 utterances each), **top-N = 100** | Fusion + AS-norm together: dev EER 1.94 → 1.45 (−25 %); not separable | [ar5iv 2308.08294](https://ar5iv.labs.arxiv.org/html/2308.08294) Table 6 |

Rules of thumb from these papers [S]:
- Cohort = one **mean embedding per training speaker**, using thousands of speakers.
- **top-N 100–400**.
- Cosine scores.

### 2.3 Quality-measure functions (QMF) and calibration

- **IDLab QMF calibration**: logistic regression `l(s) = w_s·s + w_qᵀq + b`.
  - Trained on 30k balanced VoxCeleb2 trials: 10k each of short-short, short-long and long-long.
  - QMFs: duration, speech duration, embedding magnitude, **impostor mean** (mean score against the AS-norm cohort).
  - VoxSRC-20 val: 2.89 → **2.59** (−10 %) with speech duration + impostor mean. Magnitude alone was weakest (2.87).
  - On the VoxSRC-20 test fusion: 4.06 → 3.73 (−8 %).
  - [S: [ar5iv 2010.11255](https://ar5iv.labs.arxiv.org/html/2010.11255) Tables 1, 3]
- **ID R&D**: L1-penalised logistic regression over AS-norm scores plus QMFs.
  - Embedding QMFs (L1/L2 norm, cross-crop std): dev 1.45 → **1.06** (−27 %).
  - All QMFs: 0.94. Eval: 1.88 → 1.38 → 1.30.
  - [S: [ar5iv 2308.08294](https://ar5iv.labs.arxiv.org/html/2308.08294) Table 6]
- **DKU QMF**: VoxSRC-23 val 3.037 → **2.391** (−21 %) on top of AS-norm [S: [ar5iv 2308.08766](https://ar5iv.labs.arxiv.org/html/2308.08766) Table 2].

[E] Keystroke QMF candidates, all computable per session and combined symmetrically (min/max/mean over the enrol and test sides):
- number of keystrokes (session length);
- total duration;
- median hold and flight times (typing speed);
- fraction of backspaces, special or unknown keycodes;
- fraction of undefined or degenerate timings, especially on mobile;
- pre-normalisation embedding norm;
- enrolment-set spread: mean pairwise cosine among the 5 enrolment sessions;
- impostor mean (mean of top-N cohort scores).

### 2.4 Keystroke-specific evidence

- **KBOC 2016**: only the ARL system (P4) used score normalisation (μ_j ± 2σ_j min-max per user). Its global EER went **20.17 % → 5.32 %**, with per-user EER 4.62 %. Systems without normalisation had large gaps (e.g. 19.33 vs 11.49) [S: [KBOC paper, core.ac.uk](https://core.ac.uk/download/148026345.pdf) §V-A, Table 4].
  - **Caveat (leakage).** The follow-up analysis calls this the "optimist **a posteriori**" normalisation, with μ_i, σ_i taken from each user's **20 test scores** [S: [Acien et al. ICPRS 2017](http://biometrics.eps.uam.es/fierrez/files/2017_ICPRS_Acien_Keystroke.pdf) §score normalisation, Table 3].
  - In the same paper it gives 23 % / 23 % / 19 % / 73 % rel. global-EER reductions for P1–P4. All of it is **transductive**.
  - KBOC varied genuine counts per user (8–12 of 20) precisely "to avoid algorithms that exploit cohort information" [S: KBOC paper §protocol]. KVC fixes 10 genuine + 20 impostor per subject, so the same trick would be even easier there. **Do not do it** (§6.2).
- **KVC teams**: only BiDA Lab normalised scores, and only by a global `1 − d/max d` rescale, which is monotone and changes nothing [S: 2412.20530 §VI-F; kick-start code]. **No KVC team used a cohort or Z/T/S-norm.**
- **Learned pair scorer (YYama)**: a learned CNN classifier on embedding pairs versus plain Euclidean.
  - Desktop: 5.65 vs 13.07 local, **6.41 vs 14.35** leaderboard.
  - Mobile: 3.09 vs 7.47 local, **4.16 vs 9.75** leaderboard.
  - [S: [ar5iv 2401.16559](https://ar5iv.labs.arxiv.org/html/2401.16559) §VI-E2]
  - The baseline embedding was weak, but this shows a trial-dependent back-end can halve global EER.
  - Downside: YYama had by far the worst demographic skew, SIR_a / SIR_g = 21.0 / 16.3 % desktop and 43.4 / 43.8 % mobile [S: [2412.20530 PDF](https://arxiv.org/pdf/2412.20530) Table V]. A learned back-end can encode demographics.
- **Set2Set's radius penalty** `L_RP` pushes classes toward equal average radii [S: 2405.01088 §loss; β = 0.05]. This is a training-time version of per-subject calibration.

### 2.5 Legitimate normalisation recipes for KVC [E, design]

All of these use only the target's own enrolment sessions, the single test session, and **development-set** cohorts. None uses other test trials.

1. **Cohort**: one L2-normalised mean embedding per dev subject, from 5k to all 115k desktop subjects (mobile: labelled dev). Hold the cohort subjects out of the validation split.
2. **AS-norm**: `s' = ½[(s − μ_e)/σ_e + (s − μ_t)/σ_t]`, with μ/σ from the top-N (100–400) cohort scores of the enrolment template e and of the test session t.
   - Top-N selection is useful here because the nearest cohort members tend to share age and gender. That mirrors KVC's "similar impostors" (same gender and age group) and should reduce SIR [E].
3. **Enrolment-side genuine statistics (F-norm-like)**: the 5 enrolment sessions give 10 intra-template scores, an estimate of that subject's genuine-score location. F-norm uses both client and impostor statistics, and works with "as few as two client-dependent accesses" [S: [Poh & Bengio, EPFL record 83181](https://infoscience.epfl.ch/record/83181/), abstract].
   - [E] Feature for the calibrator: `(s − μ_imp,e) / (μ_gen,e − μ_imp,e)`.
4. **QMF logistic regression**: train on dev trials that mimic the KVC mix (§6.1), with half the impostors "similar" and half "dissimilar". Inputs: AS-norm score, raw score, length QMFs, enrol spread, impostor mean.
5. **Cluster offsets (Fair Score Normalization)**:
   - Method: k-means (k = 100) on dev embeddings; per-cluster threshold at a target FMR; shift each score by −½(Δthr_i + Δthr_j).
   - Face results: FNMR at 1e-3 FMR improved by up to 53.2 % (Morph/FaceNet), and class-wise FNMR STD (bias) fell by up to 82.7 %. One of 17 cases got worse (+4.6 %).
   - [S: [ar5iv 2002.03592](https://ar5iv.labs.arxiv.org/html/2002.03592) Tables 3–4]
   - Unsupervised, and directly targets the KVC fairness metrics [E].

Expected gain [E]:
- **AS-norm: 10–25 % rel. global EER.** SV gives 5–16 %; the KVC gap is larger.
- **QMF/enrol-stat calibration: a further 5–15 %.**
- Per-subject EER will move much less (≤5 %), because it already absorbs per-subject offsets.

### 2.6 Impostor "similar" pairs

- **Protocol**: 10 similar impostors per subject, drawn "randomly … from subjects belonging to the same demographic group" (same gender and age group). 10 dissimilar impostors come from "different gender and age intervals" [S: [2412.20530 §IV](https://arxiv.org/html/2412.20530v1)].
- **Fairness metrics FDR, IR and GARBE** "use only same-demographic-group impostors" [S: 2412.20530 PDF §VII-B].
- **SIR** measures how much higher same-group impostor scores are than cross-group ones. LSIA scores 4.03 % (age) / 3.05 % (gender) on desktop and 5.11 / 4.83 % on mobile [S: Table V].
- **Implication** [E]:
  - Half of all impostors are hard. A global threshold is set by the overlap with the **similar** impostors.
  - Normalisation should use cohorts that look like them (top-N AS-norm does this implicitly), or demographic-matched cohorts. The dev set has age and gender labels [S: 2412.20530 §III].
  - Validation must reproduce the 50/50 mix, or local EER will be optimistic.

---

## 3. Enrolment strategy

### 3.1 Evidence

- **More enrolment sessions help a lot.**
  - TypeNet desktop triplet, M=50: G=1/2/5/7/10 → 5.4/3.6/2.2/1.8/1.6 %. Mobile M=50: 12.6/10.7/9.2/8.5/8.0 % [S: [2101.05570](https://arxiv.org/pdf/2101.05570) Tables 2–3]. TypeNet averages the G **distances** (Eq. 5).
  - EERLoss/Set2Set (official eval sets, own G sampling): desktop global G=1 3.20 → G=5 1.80; EERLoss 2.74 → 1.37 [S: 2606.24586 Table II].
- **Score averaging is the KVC protocol.** LSIA/Type2Branch averages scores, not embeddings: "averaged over the 5 enrollment samples" [S: 2405.01088 §IV-D].
- **Embedding mean vs a set-level back-end.** On CN-Celeb multi-enrolment:
  - ResNet: cosine on the **mean** embedding 11.86 % vs attention back-end 10.77 %.
  - TDNN: 19.86 vs 10.12.
  - PLDA on the mean was mixed: 13.29 (TDNN) / 14.56 (ResNet).
  - [S: [ar5iv 2104.01541](https://ar5iv.labs.arxiv.org/html/2104.01541) Table 3]
  - So a learned set-level enrolment can beat a plain average, but by much less when the encoder is strong (ECAPA: PLDA-mean 9.51 vs attention 8.93).
- **TTA**: VeriKVC averaged 4 cyclic-shift embeddings per session (code, no ablation). ID R&D scored 10 × 4 s chunks per trial, giving 100 cosine scores averaged [S: [ar5iv 2308.08294](https://ar5iv.labs.arxiv.org/html/2308.08294)].

### 3.2 How enrolment interacts with KVC submission [E, analysis]

- **Score-averaging cosines is dot-product with the unnormalised centroid.** The server computes `mean_k s(e_k, v)`. With cosine scores on unit embeddings: `mean_k ⟨ê_k, v̂⟩ = ⟨mean_k ê_k, v̂⟩ = ‖c‖ · cos(ĉ, v̂)`.
  - So the score is cosine to the **normalised centroid**, scaled by a **per-subject factor ‖c‖**, the tightness of that subject's enrolment cluster.
  - That factor is exactly a subject-dependent scale that hurts a global threshold.
  - Fix: submit `cos(ĉ, v̂)` (or a normalised version) as the score of **every one of the 5 pairs**, so the server's average equals the set-level score.
- **Using the Euclidean distance instead** (LSIA's choice) averages `d = √(2 − 2cos)`. That is a different, also non-normalised, aggregation.
- **Grouping requires the comparisons file to expose enrolment groups.** We must infer each subject's 5-session enrolment group from that file (each verification session is paired with the same 5 enrolment sessions). **Verify on the real file.**
- **This counts as legitimate under NIST-style rules.** A decision may use "the specified test segment and target speaker/person enrollment data" [S: [NIST SRE21 eval plan §5](https://www.nist.gov/document/sre21-evaluation-plan)]. Using the other 4 enrolment sessions of the claimed identity is allowed. Using other **test** sessions is not.
- **Options to ablate:**
  - (a) mean of per-pair cosines (server default);
  - (b) cosine with the L2-normalised mean embedding;
  - (c) (b) plus AS-norm;
  - (d) a small attention or set-transformer pooling over the 5 enrolment embeddings, trained with a set-vs-sample loss on dev;
  - (e) TTA over crops or shifts, averaging embeddings before normalisation.
- **Expected gains** [E]: (b) vs (a) 3–10 % rel. global; (d) vs (b) 0–8 %; (e) 0–5 %.

---

## 4. Ensembling / fusion

- **No KVC team fused separate models.**
  - LSIA's two branches sit inside one network. Its ablation: dual 6.51 vs RNN-only 6.88 vs CNN-only 7.83 per-subject EER [S: 2405.01088 Table VII].
  - YYama's "dual network" is embedding plus pair classifier, not fusion [S: 2412.20530 §VI-E].
  - The paper lists no ensembling or TTA for any team [S: [ar5iv 2401.16559](https://ar5iv.labs.arxiv.org/html/2401.16559)]. It suggests combining the LSIA and VeriKVC designs as future work [S: 2412.20530 conclusions].
- **Keystroke fusion precedent**: in KBOC, a weighted-sum fusion of the best P2 and P4 systems was the best overall, but only a DET curve is given, no number [S: [KBOC paper](https://core.ac.uk/download/148026345.pdf) Fig. 4].
- **Speaker-verification fusion gains:**

| System | Single best | Fused | Rel. | Source |
|---|---|---|---|---|
| DKU-MSXF VoxSRC-23 Track 1 (7 systems, manual weights) | test 2.285 / val 2.391 | test **2.191** / val 2.079 | −4 % test / −13 % val | [ar5iv 2308.08766](https://ar5iv.labs.arxiv.org/html/2308.08766) Table 3 |
| DKU-MSXF Track 2 (10 systems) | test 2.350 / val 2.281 | test **2.039** / val 2.029 | −13 % / −11 % | same |
| ID R&D VoxSRC-23 (10 models, LR fusion with AS-norm) | dev 1.94, eval 2.14 | dev 1.45, eval 1.88 | −25 % / −12 % (fusion + AS-norm together) | [ar5iv 2308.08294](https://ar5iv.labs.arxiv.org/html/2308.08294) Table 6 |
| IDLab VoxSRC-20 (6 ECAPA + 4 ResNet) | single not reported on test | 4.20 → 4.06 (+FT) → **3.73** (+QMF) | – | [ar5iv 2010.11255](https://ar5iv.labs.arxiv.org/html/2010.11255) Table 3 |

- **Recommendation** [E]: fuse 2–4 **diverse** encoders at score level, after AS-norm, with logistic-regression weights fit on the dev-validation trials. Candidates: GRU/CNN dual-branch (LSIA-like), a CNN on sin/cos time encodings (VeriKVC-like), a Transformer, and different input features or sequence lengths.
- Expected **5–15 % rel. global EER**. Seed-only ensembles likely give under half of that.
- Fusion also smooths per-model demographic skew, but check SIR, because one skewed model (e.g. a learned pair scorer) can raise it.

---

## 5. Fairness metrics in KVC

Definitions are exactly as in the organisers' code ([`utils/metrics.py`](https://github.com/giuseppe-stragapede/Keystroke-Verification-Challenge)) and the text ([arXiv 2311.06000 §IV-C](https://arxiv.org/html/2311.06000v2), [2412.20530 §V](https://arxiv.org/html/2412.20530v1)). Groups: 12 = 6 age groups (10–13, 14–17, 18–26, 27–35, 36–44, 45–79) × 2 genders.

| Metric | Definition (code) | Threshold | Ideal |
|---|---|---|---|
| **STD** | `np.std(acc_g, ddof=1)` of per-group **accuracy** | global EER threshold | 0 |
| **SER** | `max(acc_g) / min(acc_g)` | global EER threshold | 1 |
| **FDR** | `1 − (α·|maxFNMR − minFNMR| + (1−α)·|maxFMR − minFMR|)`, α = 0.5; reported ×100 | FMR = 1 % | 1 (100) |
| **IR** | `(maxFNMR/minFNMR)^α · (maxFMR/minFMR)^(1−α)`, α = 0.5 | FMR = 1 % | 1 (lower is better) |
| **GARBE** | `α·Gini(FNMR_g) + (1−α)·Gini(FMR_g)`, with Gini = `n/(n−1) · ΣΣ|x_i − x_j| / (2n²x̄)`, α = 0.5 | FMR = 1 % | 0 |
| **SIR_a, SIR_g** | `100·(mean(same-group impostor score) / mean(cross-group impostor score) − 1)` over the group × group matrix of mean impostor scores (age n = 6, gender n = 2) | none | 0 |

- FDR, IR and GARBE use **only same-group (similar) impostors** [S: 2412.20530 PDF §VII-B].
- Paper text says "TMR/TNMR at FMR = 1 %"; the code takes the threshold as an argument.

**Top-team fairness** [S: [2412.20530 PDF](https://arxiv.org/pdf/2412.20530) Table V, LSIA breakdown in Table VI]:

| Desktop | STD % | SER | FDR | IR | GARBE | SIR_a % | SIR_g % |
|---|---|---|---|---|---|---|---|
| LSIA | 0.641 | 1.025 | **97.061** | 2.079 | 0.132 | 4.032 | 3.045 |
| VeriKVC | **0.369** | **1.012** | 97.019 | 1.553 | 0.080 | 2.482 | **1.834** |
| Keystroke Wizards | 0.541 | 1.022 | 96.921 | 1.450 | 0.065 | 2.858 | 2.290 |
| U-CRISPER | 0.574 | 1.022 | 95.801 | 1.455 | 0.064 | **2.474** | 1.976 |
| BiDA Lab | 0.602 | 1.023 | 95.234 | 1.390 | **0.056** | 2.919 | 2.229 |
| BioSense | 0.924 | 1.035 | 95.265 | **1.383** | 0.060 | 3.146 | 2.405 |

| Mobile | STD % | SER | FDR | IR | GARBE | SIR_a % | SIR_g % |
|---|---|---|---|---|---|---|---|
| LSIA | 0.664 | 1.025 | 94.327 | 4.011 | 0.214 | 5.111 | 4.834 |
| VeriKVC | 0.670 | 1.023 | 95.730 | 2.288 | 0.169 | 4.488 | 4.276 |
| YYama | **0.662** | **1.023** | 94.897 | 2.592 | 0.148 | 43.435 | 43.812 |
| U-CRISPER | 1.124 | 1.041 | **95.740** | 2.339 | 0.133 | **3.372** | 4.143 |
| Challenger | 0.882 | 1.032 | 94.938 | 2.598 | **0.130** | 6.068 | 6.535 |
| BioSense | 1.362 | 1.051 | 89.252 | 3.138 | 0.168 | 4.061 | **3.962** |
| Keystroke Wizards | 0.995 | 1.036 | 95.275 | **2.216** | 0.139 | 7.077 | 7.022 |

- **LSIA's groups**: accuracy is lowest for **female 45–79** on desktop (94.42 %) and **female 18–26** on mobile (94.99 %). Female accuracy is lower overall (desktop 95.82 vs 96.44 male; mobile 95.63 vs 96.66) [S: Table VI].
- **IR and GARBE punish accurate systems**: "LSIA had the worst IR in both tasks", which the authors attribute to ratio metrics amplifying tiny differences at low error rates [S: §VII-B]. [E] As our EER falls, IR and GARBE may get **worse** unless the groups are explicitly equalised (FSN or demographic-aware normalisation, §2.5).
- **Target to beat all on fairness** [E]: STD < 0.37 %, SER < 1.012, FDR > 97.06 (desktop) / 95.74 (mobile), SIR_g < 1.83 % (desktop) / 3.96 % (mobile), GARBE < 0.056 / 0.130, IR < 1.38 / 2.22. IR and GARBE at sub-2 % EER will be the hardest.

---

## 6. Evaluation pitfalls and a faithful local validation

### 6.1 Building the local split (mirrors KVC §IV) [design]

**Data:**
- Desktop dev has 115,120 labelled subjects. Mobile dev has 25,832 labelled plus 14,807 unlabelled.
- Every KVC subject has ≥ 15 sessions.
- [S: [2412.20530 §III, Table II](https://arxiv.org/html/2412.20530v1); [2311.06000](https://arxiv.org/html/2311.06000v2) §II]

**Steps:**
1. **Subject-disjoint hold-out.** Take 10–15k desktop and 5k mobile subjects, stratified by gender × 6 age groups.
   - Balance gender, as the official eval sets are gender-balanced [S: 2412.20530 §III].
   - Use **only labelled** mobile subjects; impostor categories need demographics.
   - Keep cohort, calibration and fusion-training subjects **disjoint from both train and val** (three-way split: train / backend-dev / val).
2. **Per val subject.** Sessions 1–5 are enrolment; sessions 6–15 are the 10 genuine verification sessions.
   - Order matters if sessions are chronological. Also test a random choice of 5, because KVC does not say which sessions are enrolment [open question].
3. **Impostors.**
   - 10 **similar**: verification sessions drawn at random from other val subjects with the same gender **and** age group.
   - 10 **dissimilar**: verification sessions from subjects of different gender **and** different age group.
   - Draw impostor sessions from other subjects' **verification** sessions, as the KVC text describes [S: §IV].
4. **Score both protocols:**
   - (P1) the server style: 5 per-pair scores averaged, giving 10 genuine + 20 impostor per subject;
   - (P2) single-enrolment 1-vs-1 pairs, to calibrate against the 3.33 / 3.61 ambiguity (finding 2);
   - (P3) our set-level score submitted per pair.
5. **Metrics.** Use the organisers' `utils/metrics.py` verbatim (global EER via `roc_curve`, FNMR@0.1/1/10 % FMR, AUC, per-subject EER from each subject's 30 scores, all 7 fairness metrics, Rank-1).
6. **Noise floor.**
   - Organisers' reruns: TypeFormer global EER σ = 0.090 % across 10 random subsets, and σ = 0.036–0.045 % when re-drawing impostors only [S: [2311.06000](https://arxiv.org/html/2311.06000v2) footnotes].
   - [E] At 10–15k val subjects, treat differences under about 0.1 percentage points as noise. Use 3 impostor-sampling seeds and a bootstrap over subjects.

### 6.2 Pitfalls

1. **Transductive and "a posteriori" normalisation.**
   - Using the other 29 test scores of a subject, or the fixed 10/20 ratio, or cross-subject consistency of verification sessions, inflates global EER towards per-subject EER.
   - KBOC's 20.17 → 5.32 jump came from such statistics [S: Acien 2017].
   - NIST forbids using "information about other test segments and/or other target speaker/person data" [S: [SRE21 plan §5](https://www.nist.gov/document/sre21-evaluation-plan)].
   - KVC's own rules are not public (CodaLab terms not visible). **Report only per-trial-independent systems as headline results.**
2. **External Aalto data overlaps the eval set.** The "Challenger" team pre-trained on Aalto, HMOG and HuMIdb; because that may include evaluation subjects, it was moved to the "Unrestricted" scenario [S: 2412.20530 footnote 14].
   - The public Aalto desktop (~168k) and mobile (~60k) sets **contain the KVC eval subjects**.
   - Do **not** pre-train, build cohorts or calibrate on them. Use only the KVC dev .npy files.
3. **Local validation is optimistic.** YYama: local 5.65 vs leaderboard 6.41 (desktop) and 3.09 vs 4.16 (mobile) [S: [ar5iv 2401.16559](https://ar5iv.labs.arxiv.org/html/2401.16559) §VI-E2]. The likely cause is an easier impostor mix than KVC's 50 % similar [E].
4. **Model selection on the wrong metric.**
   - TypeNet selected on mean per-subject EER (400 subjects); TypeFormer on global EER (80/20) [S: 2311.06000 §validation].
   - VeriKVC and YYama selected on batch-level pair EER from random pairs, with no similar-impostor control [S: code].
   - Select on **global EER of P1 on the faithful split**.
5. **Global EER ≠ mean per-subject EER.** Never compare our per-subject number to someone's global number. Note that EERLoss reports "avg per-user EER" with its own G sampling.
6. **The EERLoss G-protocol is unspecified**, so its 1.15 % (G=10) is not comparable to the official 3.33 % (finding 4).
7. **Monotone rescaling does nothing**: `1 − d/max d` and global calibration leave EER unchanged. Do not count them as normalisation.
8. **Session text content.** Subjects typed random sentences from a pool of 1,525 [S: 2412.20530 §III], so impostor pairs may share a sentence.
   - [E] A model that matches on keycode sequences can score text overlap, not identity.
   - Check EER split by "same sentence vs different sentence" pairs. Keycode augmentation (§1.4) mitigates this.
9. **Mobile unlabelled subjects**: usable for self-supervised pre-training or as cohort, not for demographic-controlled validation. The papers disagree on mobile size: 37k in EERLoss, 40,639 in 2311.06000.

---

## 7. Ranked recommendations, with expected gains

Gains are relative reductions in **global** EER on a faithful local split. All are **[E] estimates**, anchored on the [S] numbers cited in each row.

| Rank | Action | Anchor evidence [S] | Expected gain [E] | Cost |
|---|---|---|---|---|
| 1 | **Build the faithful val split** (§6.1), wire in the organisers' `metrics.py`, and **resolve the G=1 vs 5-average ambiguity** by reproducing an LSIA-like baseline under P1, P2 and P3 | YYama local vs leaderboard gap 13–35 %; σ ≈ 0.04–0.09 % | Prerequisite; avoids false wins | Low |
| 2 | **Set-level enrolment score submitted per pair** (L2-normalised centroid cosine instead of averaging pair scores), plus embedding-mean TTA over 2–4 crops or shifts | TypeNet G=1 → 5 roughly halves EER; CN-Celeb mean vs attention back-end | 3–10 % (centroid normalisation); TTA 0–5 % | Low |
| 3 | **AS-norm with a dev cohort** (one mean embedding per subject, ≥5k subjects, top-N 100–400) | VoxSRC-23 −16 % (DKU); Vox1 −6 %; the KVC global/per-subject gap is 2–4× | 10–25 % | Low |
| 4 | **QMF + enrol-statistics logistic calibration** (length, speed, enrol spread, impostor mean, embedding norm), trained on backend-dev trials with a 50/50 similar/dissimilar mix | IDLab −10 %; DKU −21 %; ID R&D −27 % (embedding QMFs) | 5–15 % on top of AS-norm | Low–medium |
| 5 | **Score-level fusion of 2–4 diverse encoders** (after AS-norm, LR weights) | DKU −4 to −13 %; ID R&D −12 % eval (with AS-norm) | 5–15 % | High (training) |
| 6 | **Augmentation**: timing jitter σ 3–10 ms, random crop plus full-length fine-tune, event drop/dup, keycode noise; no tempo scaling | EERLoss jitter −9.8 % at G=1 (but per-user worse at G=10); IDLab duration fine-tune −11 to −21 % | 0–10 % | Low |
| 7 | **Fairness-aware post-processing** (FSN cluster offsets or demographic-matched cohorts), reporting all 7 metrics | FSN up to −53 % FNMR and −83 % bias (face) | 0–5 % EER; big drop in IR/GARBE/SIR | Low |
| 8 | (Model side, for coordination) an EER-aligned loss or set loss with a radius penalty | EERLoss −14 % at G=1, −31 % at G=10 (desktop); Set2Set vs triplet −30 % | — (subagent B's area) | — |

**Compounding** [E, rough]: items 2–6 together give maybe **30–50 % rel.** on top of a given encoder. Applied to an LSIA-level encoder at 3.2–3.3 % (G=1-style global), that is roughly **1.7–2.3 %**. Reaching the leaderboard's 2.01 and the < 2 % mobile target likely needs both a stronger encoder (EERLoss-level or better) **and** this back-end.

Do **not** use transductive per-subject normalisation for headline numbers (§6.2-1).

---

## 8. Open questions

1. **What exactly does CodaLab score?**
   - Global EER over 5-averaged scores (the protocol text), or effectively 1-vs-1 (Type2Branch: "single enrollment sample")?
   - Is the 2.01 leader desktop global EER?
   - Can enrolment groups be recovered from `*_comparisons.txt`?
   - Needs the real data files; CodaLab "Learn the details" was empty in the fetch, and the host is proxy-blocked for curl.
2. **KVC rules on evaluation-data use** (unlabelled eval sessions as cohort, transductive scoring) are not public in anything I could read.
3. **Which sessions are enrolment vs verification** (chronological or random)? This affects the local split.
4. **Are impostor verification sessions other eval subjects' genuine verification sessions?** If so, cross-trial leakage is possible and must be avoided.
5. **Is EERLoss Table II on the official comparisons, and was augmentation used for it?** The paper does not say (fetched and read: [2606.24586](https://www.arxiv.org/pdf/2606.24586)).
6. **No published ablation of keystroke crops, session mixing or generative synthesis for verification.** These are our own experiments to run.
7. **How large is the "same sentence" confound in Aalto pairs**, and does it inflate genuine or impostor scores?

## Sources read (full text unless noted)

- KVC-onGoing: [arXiv 2412.20530 HTML](https://arxiv.org/html/2412.20530v1) and [PDF](https://arxiv.org/pdf/2412.20530) (Tables III–VI, §III–VII).
- KVC benchmark: [arXiv 2311.06000v2](https://arxiv.org/html/2311.06000v2) (fairness results section not in the readable range).
- KVC BigData: [ar5iv 2401.16559](https://ar5iv.labs.arxiv.org/html/2401.16559).
- KVC repo: [giuseppe-stragapede/Keystroke-Verification-Challenge](https://github.com/giuseppe-stragapede/Keystroke-Verification-Challenge) (`README.md`, `generate_submission_files.py`, `utils/metrics.py`, `utils/configs.py`, read raw).
- Team code: VeriKVC [gitlab vuvko/kvc](https://gitlab.com/vuvko/kvc) (both scripts, read raw); YYama [kvc-dualnet `train_demo.py`](https://github.com/yamagishi0824/kvc-dualnet) (grepped).
- Papers:
  - Type2Branch [2405.01088](https://www.arxiv.org/pdf/2405.01088)
  - EERLoss [2606.24586](https://www.arxiv.org/pdf/2606.24586) (Tables I–III; protocol details missing in the paper itself)
  - TypeNet [2101.05570](https://arxiv.org/pdf/2101.05570) (Tables 2–3)
  - IDLab [2010.11255](https://ar5iv.labs.arxiv.org/html/2010.11255)
  - DKU-MSXF [2308.08766](https://ar5iv.labs.arxiv.org/html/2308.08766)
  - ID R&D [2308.08294](https://ar5iv.labs.arxiv.org/html/2308.08294)
  - TAS-norm [2504.04512](https://ar5iv.labs.arxiv.org/html/2504.04512)
  - Attention back-end [2104.01541](https://ar5iv.labs.arxiv.org/html/2104.01541)
  - FSN [2002.03592](https://ar5iv.labs.arxiv.org/html/2002.03592)
  - KBOC ([core.ac.uk](https://core.ac.uk/download/148026345.pdf))
  - Acien et al. ICPRS 2017 ([UAM](http://biometrics.eps.uam.es/fierrez/files/2017_ICPRS_Acien_Keystroke.pdf))
  - NIST [SRE21 plan](https://www.nist.gov/document/sre21-evaluation-plan)
  - BeCAPTCHA-Type, cGAN keystroke, UserBoost, 2601.17280, Frontiers 2026 LSTM-ensemble (KDA dataset; jitter not ablated)
- Abstract only: F-norm ([EPFL record](https://infoscience.epfl.ch/record/83181/)).
- Could not read: the ResearchGate "Score Normalization for Keystroke Dynamics Biometrics" (fetch error); the CodaLab detail pages (only the 3-row leaderboard visible; curl to the host blocked by the proxy).
