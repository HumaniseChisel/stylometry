# B — Modelling methods: SSL / pretraining, text-conditioning, losses, architecture

> **Lead's note (2026-12-09).** These notes were compiled by parallel research agents; [`../README.md`](../README.md) is the reconciled summary.
> Where this file says the EERLoss paper (arXiv 2606.24586) could not be read and quotes summary-site numbers: the lead read the
> full text afterwards. Table II there confirms desktop global EER 1.15 % (EERLoss) vs 1.66 % (Set2Set) at G = 10, and gives the full
> G = 1/2/5/7/10 rows (see `03-augmentation-scoring-ensembling.md` and the README). The best loss setting is alpha = 0, beta = 0.85, K = 40.
> The paper says it used "the full, official KVC evaluation sets", but G up to 10 is not the official 5-enrolment comparisons file,
> and it does not say how G is implemented or how impostors are drawn. Treat it as not directly comparable with 3.33 %.

Scope: methods that could take a keystroke verification model (raw key down/up + key codes -> unit embedding; enrol = mean of k sessions; cosine score) past the best published KVC-onGoing numbers (Type2Branch / team LSIA: desktop global EER 3.33 %, mobile 3.61 %).
Compiled 2026-12-09. Every number below has a source link and the table/section it came from. Numbers I derived myself are marked **(derived)**.

---

## 0. The state of play on KVC-onGoing (what we must beat, and what nobody tried)

Source: KVC-onGoing paper, [arXiv 2412.20530](https://arxiv.org/pdf/2412.20530), Table IV and Section VI.

| Team | Desktop global EER | Desktop mean per-subject EER | Mobile global EER | Mobile mean per-subject EER | Model / loss |
|---|---|---|---|---|---|
| LSIA (Type2Branch) | **3.33** | **0.77** | **3.61** | **1.03** | BiGRU + CNN dual branch, attention, Set2set loss |
| VeriKVC | 4.03 | 1.32 | 3.78 | 1.35 | CNN, 512-d, seq len 128, **ArcFace** |
| Keystroke Wizards | 5.22 | 1.78 | 5.83 | 2.66 | GRU (desktop) / hybrid transformer (mobile), triplet |
| U-CRISPER | 6.19 | 2.44 | 8.76 | 5.07 | Siamese GRU, triplet |
| YYama | 6.41 | 2.54 | 4.16 | 1.66 | CNN + transformer embedder, contrastive + pair classifier |
| BiDA Lab (TypeNet/TypeFormer) | 6.76 | 2.71 | 9.45 | 5.25 | LSTM / transformer, triplet |

Cross-cutting observations from the same paper (Section VI summary):
- **No team used self-supervised learning.** Only one entry ("Challenger") used any pretraining (supervised, on external datasets; placed in the unrestricted track).
- **No team reported ensembles.**
- **Score normalisation was reported only by BiDA Lab** (a simple distance-to-similarity mapping), i.e. nobody used cohort normalisation or calibration.
- **Text content was not used** by anyone beyond key-code inputs (learned embedding or ASCII/255).

**Key observation (my inference, numbers from Table IV):** the winner's global EER (3.33 %) is ~4.3x its mean per-subject EER (0.77 %); mobile 3.61 vs 1.03 %. Global EER uses one threshold for all subjects, so subject-dependent score offsets/scales cost most of the error. Making scores comparable across subjects (cohort normalisation + quality-aware calibration, §4) is the most direct, untried lever on the headline metric.

Type2Branch details ([arXiv 2405.01088](https://arxiv.org/pdf/2405.01088), Sec. III–V):
- Inputs per keystroke: key code (learned embedding), hold time, flight time, **synthetic hold time and synthetic flight time** (Sec. III-B; see §2.1 — these are text-conditional residuals). Timings in seconds, clipped at 10.
- Batches: K = 40 subjects x N = 15 samples; curriculum that adds the m nearest subjects (by embedding centre) to each batch (Sec. III-C, IV-A).
- Adam lr 1e-4, 18 epochs x 20k steps (desktop) / 7k (mobile), β (radius penalty) = 0.05 (Sec. IV-A, Fig. 6).
- Euclidean distance, 64-d embedding (Sec. III-D).
- Ablations on a **reduced model trained on 1,000 users** (Tables VII–IX): see §3 and §5.

### 0.1 New (June 2026) result that may already move the bar — EERLoss
[EERLoss, arXiv 2606.24586](https://arxiv.org/abs/2606.24586) (González, Robledo-Moreno, DeAndres-Tame, Vera-Rodriguez, Tolosana). I could **not** read the arXiv full text (fetch service rate-limited twice on arxiv.org for this paper); the numbers below come from the [Emergent Mind summary page](https://www.emergentmind.com/papers/2606.24586) and the [ChatPaper abstract page](https://chatpaper.com/paper/302916) and must be verified against the PDF before being quoted as SOTA:
- Loss = differentiable approximation of EER (tanh-smoothed FAR/FRR, differentiable binary search for the EER threshold, minimises the FAR/FRR overlap area near the threshold, margin term, "delinearization" exponent focusing on near-threshold pairs). Stable with as few as 5 samples/class/batch.
- Retrained the KVC-winning dual-branch architecture (256-d embeddings) with EERLoss: abstract claims "relative EER reduction of up to approx. 30 %" over the original SOTA. Summary page: desktop global EER **1.15 % vs 1.66 %** (Set2set), per-user EER 0.87–0.92 %, a "few-shot" setting 2.74 % vs 3.20 %; **mobile gains small/inconsistent**. These absolute values do not match the official 3.33 % so they are almost certainly on a different protocol (probably an internal split / different enrolment count) — **open question**.
- Reduced-model ablation (1,000 desktop users): EERLoss beats semi-hard triplet, ArcFace, CosFace and Set2set; best global EER 7.74 % **with timing-jitter augmentation**; per-user EER 3.64 % vs 4.70–5.35 % for baselines.
- Claims ~12–13.5x faster training than Set2set (6h52m vs 92h47m on A100 for the full desktop task).
- Argues angular-margin losses assume equal-radius, well-separated clusters, which keystroke data violates (per-subject radii ~3–13, ~50 % neighbour overlap).

---

## 1. Self-supervised / large-corpus pretraining

### 1.1 Keystroke-specific
- **DoubleStrokeNet** ([Electronics 12(20):4309, 2023](https://www.mdpi.com/2079-9292/12/20/4309)) is the only keystroke paper I found that calls its training self-supervised: ELECTRA-style discriminator over bigram tokens; training samples are positive (user + own sequence), negative (wrong user) or **corrupt** (timings after a random pivot replaced by other users' timings for the same bigrams), with probabilities 0.1/0.8/0.1; token-level binary "original vs replaced" loss. 12-layer, 12-head transformer, tokens = [4 bigram timings -> 256-d] ‖ [key1 emb 256] ‖ [key2 emb 256]. **Caveat:** it learns a per-user vector (new users need a learned embedding), so it is not a pure open-set embedder, and it uses its own protocol (per-subject EER, k = 1000 subjects).
  - Table 4 (mobile, M = 50 keystrokes): vanilla transformer 7.62 / 6.56 % (G = 5 / 10) -> + key embeddings 6.92 / 5.97 -> + MLP token mixer 5.04 / 4.08 -> full 4.15 / 2.85; TypeNet on same protocol 9.2 / 8.0 %. RoPE (vs sinusoidal) gave −0.89 / −1.23 points on mobile.
  - Conclusions section: desktop M = 50: G = 5 -> 1.38 %, G = 10 -> 0.84 %; mobile 4.15 % / 2.85 %.
- **KVC-onGoing:** no SSL entries ([2412.20530](https://arxiv.org/pdf/2412.20530), Sec. VI).
- **Masked autoencoding on behavioural sensor data** (smartphone IMU; [KPI 2025 paper](https://scinews.kpi.ua/article/view/344357)): MAE pretraining on HMOG **did not beat** training from scratch on HMOG; HMOG-pretrained init on WISDM: mean EER 9.41 % -> 8.42 %. I.e. modest/no gains.
- **Touch (TouchSeqNet, [arXiv 2504.17271](https://www.arxiv.org/pdf/2504.17271), Table 3):** masked pretraining (TMAE) helped a lot on small datasets (accuracy w/o pretraining 0.8356 -> 0.9902 on BioIdent, 0.8655 -> 0.9908 on Touchalytics) but ~0 on their own 29-user set. Datasets are tiny (tens of users) — not our regime.
- I found **no published masked-timing / next-keystroke-timing pretraining on the Aalto 136M corpus**, and no keystroke "foundation model". Searches: see query log at end.

### 1.2 Analogous domains
- **Speaker verification, WavLM** ([arXiv 2110.13900](https://arxiv.org/pdf/2110.13900), Table II, Vox1-O / E / H EER %): ECAPA on fbank (re-impl.) 1.080 / 1.200 / 2.127; ECAPA on WavLM-Large weighted-layer features 0.617 / 0.662 / 1.318; + large-margin fine-tune + calibration 0.383 / 0.480 / 0.986. HuBERT-Large: 0.808 / 0.822 / 1.678. Pretraining corpus 94k hours vs. 5,994 labelled VoxCeleb2 speakers — SSL helps when the unlabelled corpus is **orders of magnitude larger and more diverse** than the labelled one. Denoising masked prediction (mix in other utterances / noise on ≤ half the input, predict the primary speaker's pseudo-labels) was key for speaker tasks; lower/middle layers carry speaker info.
- **Gait (GaitSSB / GaitLU-1M, [arXiv 2206.13964](https://ar5iv.labs.arxiv.org/html/2206.13964))**: contrastive SSL on ~1.02M unlabelled walking sequences (positives = two clips of the same sequence, symmetrised InfoNCE, predictor + stop-grad); abstract claims it "can save about 50 % and 80 % annotation costs" on GREW and Gait3D. Relevant recipe: **positive = two non-overlapping crops of the same session**.
- **Speaker SSL as adaptation** (SJTU VoxSRC-22, [arXiv 2209.09076](https://arxiv.org/pdf/2209.09076), Table 5): self-supervised angular-prototypical loss on unlabelled target-domain data: 9.950 -> 9.050 % EER; pseudo-label one-head classification 8.825 %. I.e. SSL/pseudo-label adaptation helps under domain shift (useful if desktop->mobile transfer or a new deployment domain matters).

### 1.3 Assessment for us
- We have ~115k **labelled** training users (KVC desktop dev); there is no much-larger unlabelled keystroke corpus with the same format. The WavLM-style win depends on unlabelled >> labelled, so **SSL pretraining is unlikely to be the main lever**. Where it can still help:
  1. **Masked/next timing prediction as an auxiliary task** (predict log hold/flight of masked keystrokes from keys + context). This is exactly the "population typing model" of §2 and forces frame-level features to model text-conditioned motor timing — analogous to the frame-level phonetic multitask gain in §2.3.
  2. **Cross-modal initialisation**: pretrain on desktop + mobile together, then fine-tune per task (Challenger did supervised pretraining across Aalto desktop/mobile/HMOG/HuMIdb; [2412.20530](https://arxiv.org/pdf/2412.20530) Sec. VI-G, but in unrestricted track).
  3. **Session-crop contrastive (GaitSSB/SimCLR-style)** is redundant given labels; supervised multi-session batches already provide better positives.

---

## 2. Text-conditional modelling ("timing = f(text, motor context) + user residual")

### 2.1 Direct keystroke evidence
- **Type2Branch synthetic timings = population residuals** ([2405.01088](https://arxiv.org/html/2405.01088), Sec. III-B, Eqs. 5–9): a synthetic sample w^S = S(A, w) is generated for the same key sequence from a **general-population profile A built from all development samples** by finite-context modelling (matches the short key sequences preceding each key in the profile, infers a timing distribution, samples it; tool: [SoftwareImpacts SIMPAC-2022-276](https://github.com/SoftwareImpacts/SIMPAC-2022-276), method by González/Calot et al.). The extra features are residuals: s^HT_i = t^HT_i − (synthetic HT), s^FT_i = t^FT_i − (synthetic FT). Ablation (reduced model, [2405.01088](https://arxiv.org/pdf/2405.01088) Table VIII): removing them 6.51 -> 6.88 % EER (**+5.6 % relative**). Note the synthetic value is a *sample*, not an expectation — a learned conditional mean/quantiles should be a less noisy residual.
- **Key identity inputs:** DoubleStrokeNet +key embeddings 7.62 -> 6.92 % (Table 4, link above). Type2Branch: no keycode embedding 6.51 -> 6.57 % (+0.9 %, Table VII) — small because the timing residual features already carry key context.
- **Key-pair features:** DoubleStrokeNet tokens are bigrams with separate key-1/key-2 embeddings (256 entries, not 256² bigram table, to avoid sparsity). Momeni & BabaAli ([arXiv 2310.11640](https://ar5iv.labs.arxiv.org/html/2310.11640)) build 5 "spatial" channels by a kernel-2 conv over consecutive learned key embeddings (16-d), concatenated with 5 z-scored timing channels. Keystroke Wizards add current and next key ASCII, rollover duration/count ([2412.20530](https://arxiv.org/pdf/2412.20530) Sec. VI-C).
- **POHMM** ([arXiv 1607.03854](https://arxiv.org/pdf/1607.03854)): HMM whose hidden state is conditioned on the observed key; per-key parameters shrunk toward key-marginal (population-like) parameters by frequency. Beat HMM on 6/6 datasets (Table 3, e.g. Essay EER 0.020 vs 0.145). But on Aalto mobile short free text it gets 40.40 % EER ([TypeFormer 2212.13075](https://arxiv.org/pdf/2212.13075) Table IV) — classical per-user key-conditional density models do not scale to ~50-keystroke sessions; conditioning must live inside a deep model trained across users.
- **Classic free-text n-graph matching** (Gunetti & Picardi, [ACM TISSEC 2005](https://dblp.uni-trier.de/rec/journals/tissec/GunettiP05.html)): compare only shared n-graphs between two samples (relative rank "R" and absolute "A" measures) — an early form of content-matched comparison. Idea transferable as a **pairwise cross-attention / shared-n-gram feature** in a scoring back-end.

### 2.2 Population typing structure (what a population model must capture)
From Dhakal et al., "Observations on typing from 136 million keystrokes", [CHI 2018 PDF](https://www.pokristensson.com/pubs/DhakalEtAlCHI2018.pdf):
- 168,960 analysed participants, 136,857,600 keystrokes, 15 sentences each **drawn from a fixed pool of 1,525 sentences** (Enron mobile email + Gigaword; ≤ 70 chars) (Materials; Table 1).
  - **(derived)** 168,960 x 15 / 1,525 ≈ 1,660 typings of each sentence on average -> a per-sentence, per-position population timing model is estimable, and different users very often type the *same* sentence.
- Mean IKI 238.66 ms (SD 111.60), lower bound ≈ 60 ms; keypress duration 116.25 ms (SD 23.88); IKI vs WPM r = −0.84; duration vs WPM r = −0.29 (Table 3).
- Rollover (next key pressed before previous released) mean 25 % (SD 17 %), r = 0.73 with WPM; fast typists 40–70 % of keystrokes, overlap ~30 ms avg, up to 100 ms ("Rollover Behaviour"). => event ordering/overlap must be represented (press/release events interleave), not just per-key hold + flight.
- Bigram categories differ systematically: left-hand 215.23 ms, right-hand 203.60, alternation 198.26, letter repetition 176.36 ms (Table 3) and the effects **flip sign by skill** (alternation 5–20 ms faster for fast typists, 20–28 ms slower for slow typists). => residual needs interaction of key-pair context with user skill — supports a learned conditional model over a static digraph table.
- Backspace/Delete = 6.31 % of keypresses (Table 3) — corrections are a behavioural signal.
- 8 typist clusters from 38 normalised bigram-IKI features (Table 4).
- Mobile (Palin et al., [MobileHCI 2019 PDF](https://www.pokristensson.com/pubs/PalinEtAlMobileHCI2019.pdf), Sec. 3): **same 1,525-sentence pool**; key inferred from input-field diffs; "keycode is reported as undefined for some Android devices"; on many devices down/up fire together at touch-up (durations < 10 ms); autocorrect/prediction events inferred by heuristic (90.9 % recall). DoubleStrokeNet notes about half the users in the TypeFormer mobile benchmark share a single keycode for all keystrokes (MDPI paper, Datasets). => **mobile text-conditioning must tolerate missing keys; hold time is often meaningless on mobile**.

### 2.3 Analogues: content vs speaker in speech
- **Phonetic information in text-independent speaker embeddings** (Wang et al., Interspeech 2019, [PDF](https://fit.vut.cz/research/group/speech/public/publi/2019/wang_is2019_193036.pdf), Tables 1–3, VoxCeleb1 EER): x-vector baseline 3.73 %; **frame-level phonetic multitask** 3.38 %; frame-level adversarial 5.24 % (worse); **segment-level adversarial** (gradient reversal predicting the segment's phoneme histogram) 3.35 %; **frame-level multitask + segment-level adversarial** 3.17 % (−15 % rel.). Authors: content info should be *used* at frame level and *suppressed* at embedding level.
  - Direct translation: frame-level auxiliary head predicting key identity/next key or population-expected timing; embedding-level gradient-reversal head predicting the session's key/bigram histogram or sentence ID.
- Related (not read in full, idea only): ContentVec does the opposite disentanglement (remove speaker from content representations); text-dependent SV systems condition on phonetic content. Not needed given the direct Wang 2019 evidence.

### 2.4 Hard negatives from shared text
Because the Aalto pool reuses 1,525 sentences, **different users typing the same sentence** are natural content-matched negatives and **same user typing different sentences** are content-mismatched positives. This forces invariance to text. Supporting evidence for hard batches: Type2Branch curriculum (nearest subjects in batch) removing it 6.51 -> 7.01 % (+7.7 %, [2405.01088](https://arxiv.org/pdf/2405.01088) Table VIII); LM-FT hard prototype mining (§3.3). No paper I found does sentence-matched batching for keystrokes — **novel**.

---

## 3. Loss functions — evidence

### 3.1 Keystroke papers
| Source | Comparison | Result |
|---|---|---|
| TypeNet, [arXiv 2101.05570](https://arxiv.org/pdf/2101.05570), Tables 2–3 | softmax / contrastive / triplet, desktop M=70, G=1/5/10 | 14.1/7.7/**4.5**; 7.5/4.8/**1.7**; 6.0/3.9/**1.2** % EER. Mobile M=100: 18.4/13.6/10.7; 13.6/10.9/7.3; 12.3/10.0/6.3. Margin α = 1.5; 512 pairs/triplets per batch; **softmax used only 10,000 classes** (plain softmax, no margin) vs 68k users for metric losses. So "softmax loses" here is confounded. |
| SetMargin, [arXiv 2109.00938](https://ar5iv.labs.arxiv.org/html/2109.00938), Table 3 | contrastive / triplet / SM-CL / SM-TL (G=6) on Aalto desktop, 68k train users | EER 5.40 / 2.20 / 2.42 / **1.85** %. Set-of-G batches, 256 set pairs/batch, G=6 best of {3,6,9}. |
| Type2Branch, [arXiv 2405.01088](https://arxiv.org/pdf/2405.01088), Table VIII (reduced model, 1k users) | Set2set (K=10 sets) / triplet (K=10) / SetMargin (K=2) / triplet (K=2) | **6.51** / 8.47 / 11.64 / 15.10 %. More sets per batch helps (Fig. 5); β = 0.05. |
| Momeni & BabaAli, [arXiv 2310.11640](https://ar5iv.labs.arxiv.org/html/2310.11640), Table 1 | triplet (Euclid/Manhattan/cosine), WDCL (cosine), batch-all triplet (cosine), cross-encoder | Cosine >> Euclidean for triplet (E=10: 0.2362 vs 0.6549 %); batch-all triplet 0.0186 %, WDCL 0.0196 %. **Caution:** absolute numbers are implausibly low vs every other Aalto paper (adaptive per-user threshold, unclear impostor protocol) — trust only the within-paper ordering: **cosine + many-negative losses > single-triplet Euclidean**. Cosine margin 0.25; embedding 64; 6-layer transformer d=256. |
| KVC-onGoing ([2412.20530](https://arxiv.org/pdf/2412.20530) Table IV) | ArcFace (VeriKVC) vs Set2set (LSIA) vs triplet (others) — different architectures | ArcFace CNN 2nd place on both tasks; mobile within 0.17 pt of the winner (3.78 vs 3.61). Triplet systems all ≥ 5.2 % desktop. |
| EERLoss, [2606.24586](https://www.emergentmind.com/papers/2606.24586) (summary only) | EERLoss vs semi-hard triplet, ArcFace, CosFace, Set2set | EERLoss best on desktop; mobile mixed (see §0.1). |

### 3.2 Speaker verification
- **"In defence of metric learning"** (Chung et al. 2020, [arXiv 2003.11982](https://arxiv.org/pdf/2003.11982), Table 2, VoxCeleb1 EER %, Thin-ResNet34 / Fast-ResNet34): softmax 5.82 / 6.46; AM-softmax (m 0.1, s 30) 2.59 / 2.41; **AAM-softmax (m 0.2, s 30) 2.36 / 2.38**; triplet 2.53 / 2.71; GE2E 2.52 / 2.37; prototypical (M=2) 2.34 / 2.32; **angular prototypical 2.21 / 2.22** (best). 5,994 training speakers; 2 s crops. Findings: margin softmax sensitive to (m, s) and can diverge without curriculum; metric losses improve with larger batches (more negatives); prototypical works best when the number of support samples matches the test enrolment.
- **ECAPA-TDNN** ([arXiv 2005.07143](https://arxiv.org/pdf/2005.07143), Sec. 4): AAM-softmax m = 0.2, s = 30; weight decay 2e-5 (2e-4 on the AAM weight matrix); batch 128; cyclical LR 1e-8 to 1e-3; 192-d embedding; 2 s crops; adaptive s-norm (cohort 1000).
- **Large-margin fine-tuning (LM-FT)** (Thienpondt et al., IDLab VoxSRC-20, [arXiv 2010.11255](https://arxiv.org/pdf/2010.11255), Tables 1–2): after normal training, fine-tune with **longer crops (2 s -> 6 s)**, **margin 0.2 -> 0.5**, max LR 1e-5, hard prototype mining. Vox1-O/E/H EER 0.86/1.08/2.01 -> 0.68/0.91/1.72 (~15 % rel.). Ablation (VoxSRC-20 val, 2.89 % with full LM-FT): no margin increase 3.36, **no duration increase 3.58**, no LR decrease 4.87, no hard sampling 2.95, frozen pre-pooling layers 3.12. Longer than 6 s gave no further gain.
- **Sub-center ArcFace + Inter-TopK** recipe (SJTU VoxSRC-22, [arXiv 2209.09076](https://arxiv.org/pdf/2209.09076), Sec. 1.3): s = 32, m = 0.2, K = 3 sub-centres, inter-topK penalty 0.06 with topK = 5; stage II LM-FT m -> 0.5, 6 s segments. (No isolated ablation in that paper.)
- **Sub-center ArcFace** (Deng et al., ECCV 2020, [PDF](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123560715.pdf), Tables 2–3, IJB-C TAR@1e-4): on noisy MS1MV0 K=1 90.27 -> K=3 93.72 -> K=3↓1 + drop > 75° 95.92; on clean MS1MV3 K=1 96.50 vs K=3 96.35 (no gain); K=10 collapses (67.94). s = 64, m = 0.5. => helps only with label noise / multi-modal classes.
- **Scale vs number of classes** (AdaCos, [arXiv 1905.00292](https://ar5iv.labs.arxiv.org/html/1905.00292), Sec. 4.1): fixed scale s ≈ √2 · ln(C − 1). **(derived)** for C ≈ 115,000: s ≈ 16.5; for C = 5,994: s ≈ 12.3 (practice uses 30–32 there). Face recognition with ~85k–500k classes uses s = 64, m = 0.5 (Sub-center ArcFace paper above). So s ∈ [30, 64] is safe for 115k classes.

### 3.3 Takeaways for loss
1. Margin-based classification (AAM/ArcFace) over **all** training users is competitive with the best metric losses in speaker verification, and was 2nd on KVC with a weaker architecture. TypeNet's "softmax worst" result used plain softmax on only 10k of 68k users — not evidence against AAM.
2. Losses with **many negatives and set/prototype structure** (angular prototypical, GE2E, Set2set, batch-all) beat single-triplet losses in every keystroke and speaker comparison above. Prototype size should match enrolment (k = 5 on KVC).
3. **EERLoss** reportedly beats ArcFace/Set2set on desktop and trains much faster; mobile gains small. Best used as a **fine-tuning objective** on top of a strong embedding (my inference; to be tested).
4. Cosine > Euclidean for keystroke embeddings (Momeni & BabaAli ordering).
5. Global-EER-aware objectives (EERLoss computes one threshold per batch over all pairs) directly target our headline metric; class-based losses do not care about cross-subject score calibration — another reason to add the back-end in §4.

---

## 4. Scoring back-end: cohort normalisation and calibration (the global-EER lever)

- **Adaptive S-norm** (Matějka et al., Interspeech 2017, [PDF](https://fit.vut.cz/research/group/speech/public/publi/2017/matejka_interspeech2017_IS170803.pdf), Table 1): score' = ½[(s − μ_e,topN)/σ_e,topN + (s − μ_t,topN)/σ_t,topN], with μ/σ over the top-N most similar cohort embeddings; N = 200 (flat optimum 200–500). DCFmin 0.9538 -> 0.6771 (29 % rel.) with a matched cohort; plain S-norm 13–21 %; a mismatched cohort helps little. => cohort = training-user embeddings of the same task (desktop vs mobile).
- **Quality-aware calibration** (IDLab, [arXiv 2010.11255](https://arxiv.org/pdf/2010.11255), Table 1): logistic regression on [score, quality measures]; QMFs = duration (min/max over the two sides), embedding magnitude, imposter mean (mean score vs cohort). Vox1-O EER 0.68 -> 0.56 % with speech duration + imposter mean (~11 % rel. avg); duration alone gives most of it. Keystroke analogues: number of keystrokes, number of distinct keys/bigrams, fraction of rollover, backspace fraction, typing speed, **text overlap between enrolment and probe (shared bigrams)**, imposter mean.
- ECAPA used adaptive s-norm by default ([2005.07143](https://arxiv.org/pdf/2005.07143)); SJTU used AS-norm (cohort 600) + calibration ([2209.09076](https://arxiv.org/pdf/2209.09076) Sec. 1.4).
- **Fusion of several systems:** SJTU VoxSRC-22 val EER: best single 1.420 %, fusion of 7 systems 1.056 % ([2209.09076](https://arxiv.org/pdf/2209.09076) Table 2); IDLab fusion + FT + QMF 4.20 -> 3.73 % on VoxSRC-20 test (Table 3 of 2010.11255). No KVC team ensembled.
- Why it matters here: KVC winner per-subject vs global EER 0.77 vs 3.33 % ([2412.20530](https://arxiv.org/pdf/2412.20530) Table IV). Normalisation computes only from the enrolment, the probe and a fixed **training** cohort, so it is a legitimate per-comparison scoring function (non-transductive). Whether KVC rules allow non-cosine scores is an open question for the lead (our spec says cosine; AS-norm is still cosine-based).

---

## 5. Architecture lessons

### 5.1 Keystroke
- Type2Branch ablation (reduced model, [2405.01088](https://arxiv.org/pdf/2405.01088) Table VII, baseline 6.51 %): **unidirectional RNN 8.61 (+25 %)**; no self-attention 7.62 (+11 %); single-layer embedding head 7.26 (+11.5 %); recurrent-only 6.88; conv-only 7.83; single conv layer 13.01. => bidirectional context, self-attention, a deep projection head and conv + recurrent mixing all matter.
- Training-user count (Table IX, reduced model): 1k 6.51 -> 2k 4.56 -> 5k 4.43 -> 25k 4.07 %. Gains continue (slowly) with more users; we have ~115k on desktop.
- TypeFormer ([2212.13075](https://arxiv.org/pdf/2212.13075) Table II, mobile L=50, E=1/5/10): vanilla transformer 10.28/7.41/6.61 -> temporal + recurrent 7.12/3.94/3.15 -> + channel branch 6.17/3.25/2.54 %. Best length L = 50 (Table III); L = 100 was worse (8.00/4.79/3.90). Cross-database without fine-tuning degrades strongly (Table V).
- TypeNet: gains beyond M = 70 keystrokes small; G 1 -> 10 enrolment ≈ 50 % rel. error reduction ([2101.05570](https://arxiv.org/pdf/2101.05570)).
- DoubleStrokeNet: RoPE better than sinusoidal on mobile; a token-mixing MLP before attention gave the biggest single gain (Table 4).

### 5.2 Speaker verification
- **ECAPA-TDNN ablation** ([2005.07143](https://arxiv.org/pdf/2005.07143), Table 2, Vox1 EER, full 1.01 %): plain attentive statistics pooling 1.12; channel attention without global context 1.03; no SE 1.27; no Res2Net 1.07; no multi-layer feature aggregation (MFA) 1.10. => **channel- and context-dependent attentive statistics pooling**, SE (global context into frames), MFA all help.
- **MFA-Conformer** ([arXiv 2203.15249](https://arxiv.org/pdf/2203.15249), Tables 1, 3): 6 conformer blocks, d = 256, 4 heads, conv kernel 15, concat all block outputs (MFA) -> LayerNorm -> attentive stats pooling -> 192-d; AM-softmax m 0.2, s 30. Vox1-O EER 0.64 vs ECAPA 0.82 vs ResNet34 1.03. Ablation: w/o MFA 1.24 (+94 %), **w/o conv module 1.42**, w/o relative PE 0.77, w/o Macaron FFN 0.84. Transformer (no conv) worse than conformer at every depth. Less temporal subsampling was better (1/2 best; 1/8 1.48). Its advantage grows on longer test utterances.
- Embedding dims in strong SV systems: 192 (ECAPA, MFA-Conformer); keystroke systems used 64 (TypeNet/TypeFormer/Type2Branch), 128, 256 (EERLoss retrain), 512 (VeriKVC).
- Length: LM-FT shows training on longer crops than the default helps when test segments are long (§3.2). Our sessions are single sentences (≤ 70 chars desktop, Dhakal Materials), so full-session training is cheap; "short crops then full length" maps to random sub-sequence crops early, full sessions in fine-tuning.

---

## 6. Ranked design recommendations

1. **Add a scoring back-end that targets global EER: AS-norm (top-N ≈ 200–500 from a training-user cohort, task-specific) + logistic quality-aware calibration (length, distinct bigrams, text overlap enrol/probe, imposter mean, typing speed).** Reason: the global vs per-subject gap (3.33 vs 0.77 %) is the largest available headroom; nobody on KVC used it; AS-norm gave ~29 % rel. DCF and QMF calibration ~10 % rel. EER in speaker verification. Cheap, model-agnostic, test first.
2. **Text-conditional residual features from a learned population typing model.** Train a user-agnostic model (small transformer over keys + preceding events, or count-based context backoff with sentence-position statistics exploiting the 1,525-sentence pool) predicting mean/quantiles of log hold, log press-to-press, release-to-press, overlap; feed raw + residual (actual − expected) + key embeddings. Reason: Type2Branch's noisier sampled-residual features gave +5.6 %; skill-dependent digraph effects need a learned conditional model; same model doubles as an SSL auxiliary task.
3. **Loss: AAM-softmax over all ~115k users (s ≈ 30–64, m 0.2, margin warm-up) jointly with an angular-prototypical / GE2E set term with k = 5 support per user, then large-margin fine-tuning (m -> 0.3–0.5, full-length sessions, low LR, hard batches), then optionally EERLoss fine-tuning.** Reason: AAM + AP are the best losses in SV comparisons; set losses beat triplets in every keystroke comparison; LM-FT ~15 % rel.; EERLoss claims up to ~30 % rel. on desktop. Run a controlled loss ablation on a fixed backbone because EERLoss claims angular losses underfit keystroke geometry.
4. **Batch construction: P users x 5–15 sessions, with (a) content-matched hard negatives (other users typing the same sentence), (b) nearest-centroid users (Type2Branch curriculum, +7.7 %).** Reason: makes embeddings invariant to text; hard mining is consistently positive.
5. **Backbone: bidirectional conformer-style encoder (conv module + MHSA + relative/rotary positions), event-level tokens (press and release as separate time-ordered events or per-key tokens with overlap features), multi-layer feature aggregation, channel- and context-dependent attentive statistics pooling, 2-layer projection to 192–256-d.** Reason: MFA, conv module, attentive stats pooling and bidirectionality each gave double-digit relative gains in ablations (MFA-Conformer, ECAPA, Type2Branch). Rollover is common (25 %), so event-level modelling of press/release interleaving matters.
6. **Content disentanglement: frame-level auxiliary head (predict key / expected timing) + embedding-level gradient-reversal head (predict sentence ID or bigram histogram).** Reason: Wang 2019 −15 % rel. EER with exactly this combination in speaker verification; frame-level adversarial alone hurt, so do not reverse at frame level.
7. **Use all training users; consider joint desktop+mobile pretraining then task fine-tune.** Reason: Type2Branch Table IX shows monotone gains with users; mobile key codes are unreliable, so a model must handle a missing key channel (key-dropout augmentation).
8. **Ensemble 3–5 diverse models (different seeds/architectures/losses) with score fusion before calibration.** Reason: VoxSRC fusion gains (1.420 -> 1.056 % val EER); no KVC team ensembled.
9. **Augmentation: timing jitter (EERLoss reported its best result with it), random sub-sequence crops, key-code dropout (mobile); avoid global tempo scaling as label-preserving (speed is identity-informative).**
10. **SSL pretraining: low priority.** Only as masked-timing auxiliary loss (same model as #2), not a separate pretraining stage, unless an external unlabelled keystroke corpus far larger than KVC dev becomes available.

## 7. Open questions
- **EERLoss full text** ([arXiv 2606.24586](https://arxiv.org/abs/2606.24586)): which protocol produced 1.15 % vs 1.66 % desktop global EER? Was it the official KVC evaluation (CodaLab) set? If so, the bar is already lower than 3.33 %. Must be read before claiming SOTA.
- Do KVC evaluation enrolment/probe sessions share sentences with each other and with the development set (same 1,525-sentence pool)? If yes, per-sentence population models and text-overlap QMFs are very strong; check by reconstructing text from key codes.
- KVC scoring rules: may submitted scores be arbitrary functions of (enrol, probe, fixed training cohort)? AS-norm/calibration assume yes.
- Enrolment fusion: mean of unit embeddings vs mean of scores vs set-attention over the 5 sessions — not compared in any keystroke paper I read.
- Mobile: how much of KVC mobile has undefined key codes and degenerate (< 10 ms) hold times? Decides whether text-conditioning helps on mobile at all (EERLoss mobile gains were small too).
- Best AAM scale/margin for ~115k classes with ~15 sessions/class and heavy intra-class variability — needs a sweep; sub-center K = 2–3 may help if users have multiple "modes" (fatigue, device), but it gave nothing on clean face data.

## Sources I could not read in full
- arXiv HTML of 2412.20530 was rate-limited; I used the arXiv PDF (read). arXiv 2606.24586 (EERLoss) rate-limited twice: numbers from Emergent Mind / ChatPaper summaries only. The BiDA Lab copy of Type2Branch failed (robots); the arXiv PDF was used instead. ResearchGate copy of 2310.11640 failed; the ar5iv copy was used.

## Search log (no SSL keystroke work found)
"self-supervised learning keystroke dynamics contrastive pretraining free-text", "keystroke dynamics masked pretraining transformer foundation model typing timing next keystroke prediction", "arxiv keystroke self-supervised representation learning", "keystroke pretraining masked OR contrastive OR SimCLR behavioral biometrics Aalto".
