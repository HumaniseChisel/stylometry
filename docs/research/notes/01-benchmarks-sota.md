# A. Keystroke-dynamics verification: benchmarks, SOTA numbers, and the methods behind them

> **Lead's note (2026-12-09).** These notes were compiled by parallel research agents; [`../README.md`](../README.md) is the reconciled summary.
> Where this file says the EERLoss paper (arXiv 2606.24586) could not be read and quotes summary-site numbers: the lead read the
> full text afterwards. Table II there confirms desktop global EER 1.15 % (EERLoss) vs 1.66 % (Set2Set) at G = 10, and gives the full
> G = 1/2/5/7/10 rows (see `03-augmentation-scoring-ensembling.md` and the README). The best loss setting is alpha = 0, beta = 0.85, K = 40.
> The paper says it used "the full, official KVC evaluation sets", but G up to 10 is not the official 5-enrolment comparisons file,
> and it does not say how G is implemented or how impostors are drawn. Treat it as not directly comparable with 3.33 %.

Compiled 2026-12-09. Every number has a source link and a table or section. Items marked **UNVERIFIED** could not be checked against the primary full text.
Abbreviations: HT = hold time (release − press); FT/IPT = press-to-press; IKT/UD = release(i−1) → press(i); IRT = release-to-release; G or E = enrolment sessions; M or L = sequence length.

---

## 0. TL;DR

| Benchmark | Best number I could verify | Who and how | Source |
|---|---|---|---|
| **KVC-onGoing desktop**, global EER (official eval set, 15k subj) | **3.33%** (paper ranking). Live CodaLab leaderboard top score is **2.01** (user "Twe1v0o", unknown method). The MSTE repo claims **1.18%** (UNVERIFIED, see §5.1). | LSIA = Type2Branch | KVC-onGoing Table III/IV; CodaLab 14063 page (read 2026-12-09) |
| **KVC-onGoing mobile**, global EER (5k subj) | **3.61%** (paper). MSTE repo claims **2.32%** (UNVERIFIED) | LSIA = Type2Branch | KVC-onGoing Table IV |
| KVC desktop, mean per-subject EER | **0.77%** | Type2Branch | KVC-onGoing Table IV; Type2Branch Table V |
| KVC mobile, mean per-subject EER | **1.03%** | Type2Branch | same |
| Aalto desktop (TypeNet protocol, 1k test subj, G=5, M=50, per-subject EER) | TypeNet 2.2%. Enhanced-TypeNet 1.6% (2025). Momeni & BabaAli claim 0.025% (adaptive threshold, protocol under-specified, treat with suspicion) | see §2, §5 | TypeNet Table 2; ETASR Table I; Soft Computing 2025 Table 1 |
| Aalto mobile (TypeFormer protocol, 1k test subj, E=5, L=50) | TypeFormer 3.25%. BehaveFormer 1.80% (protocol details missing). Enhanced-TypeNet 1.8% (filtered data) | §3, §5 | TypeFormer Table 3; BehaveFormer Table 2; ETASR Table II |
| Newest loss work | EERLoss on the Type2Branch architecture: desktop global EER 1.15% vs 1.66% for Set2Set, at 10 enrolment samples, **on an internal split, not the official KVC eval** (probably) | Gonzalez et al., June 2026 | arXiv 2606.24586 (full text not readable, rate limited; numbers from emergentmind summary) |

**Main takeaway.** The official, comparable target is KVC-onGoing global EER: desktop 3.33% / mobile 3.61% in the paper. The live leaderboard already has a desktop 2.01, and one 2026 paper (MSTE) claims 1.18% / 2.32% with a very simple BiLSTM + Fourier timing encoding + SupCon. To be "best" we should aim for < 1.0% desktop and < 2.0% mobile **global** EER on the official comparisons file, and report per-subject EER, FNMR@1%FMR and fairness too.

---

## 1. KVC / KVC-onGoing benchmark

Sources:
- KVC-onGoing (Pattern Recognition 2025), arXiv 2412.20530: https://arxiv.org/html/2412.20530v1
- KVC IEEE Access 2024, arXiv 2311.06000: https://arxiv.org/pdf/2311.06000v3
- KVC IEEE BigData 2023, arXiv 2401.16559: https://ar5iv.labs.arxiv.org/html/2401.16559
- Code and README: https://github.com/gstrag/Keystroke-Verification-Challenge
- CodaLab: https://codalab.lisn.upsaclay.fr/competitions/14063

### 1.1 Protocol
- **Data.** Aalto Desktop (Dhakal et al., about 168k subjects) and Aalto Mobile (Palin et al.). Transcription task: sentences drawn from a pool of 1,525. Only subjects with 15 sessions are kept; one session = one sentence (2412.20530 §III).
- **Raw format.** Per keystroke: [press timestamp ms, release timestamp ms, ASCII/key code]. `{scenario}_dev_set.npy` = dict user → dict session → array(N,3). `{scenario}_test_sessions.npy` = dict session_id → array. `{scenario}_comparisons.txt` = list of (session_a, session_b) pairs. Submission = `desktop_predictions.txt` / `mobile_predictions.txt` with one score per comparison (gstrag README; MSTE `benchmark.py` writes similarities in [0,1] as 1 − d/max d).
- **Sizes (2412.20530 Table II; 2311.06000 §II):**

| Task | Dev labelled subj | Dev unlabelled subj | Eval subj | Comparisons |
|---|---|---|---|---|
| Desktop | 115,120 | 0 | 15,000 | 2,250,000 |
| Mobile | 25,832 | 14,807 | 5,000 | 750,000 |

- Mean characters per session: desktop dev 48.65 (σ 18.50), desktop eval 48.77, mobile dev 48.59 (σ 21.84), mobile eval 47.98 (2311.06000 §II).
- **Per eval subject:** 5 enrolment and 10 verification sessions. Genuine: 5×10 = 50 comparisons, averaged over enrolment to give **10 genuine scores**. Impostors: **10 "similar"** (same gender and age group) plus **10 "dissimilar"** impostor scores, each also from 5 enrolment comparisons. So 150 comparisons per subject, and 15,000 × 150 = 2.25M. The impostors are demographically matched, which is harder than random impostors. This is why internal-split numbers (random impostors) are much lower than official ones. Open-set: dev and eval subjects are disjoint.
- **Metrics:** Global (one threshold): EER, FNMR@0.1/1/10% FMR, AUC, accuracy. Mean per-subject (per-subject threshold): EER, AUC, accuracy, rank-1. Fairness: STD, SER, FDR, IR, GARBE, SIR (2412.20530 §V). **Ranking uses global EER.**
- Age groups: 10–13, 14–17, 18–26, 27–35, 36–44, 45–79. Eval sets are gender-balanced (Table II).

### 1.2 Results: KVC-onGoing paper, Table IV (verbatim)

**Desktop, global**

| Team | EER | FNMR@0.1%FMR | FNMR@1%FMR | FNMR@10%FMR | AUC | Acc |
|---|---|---|---|---|---|---|
| LSIA | **3.33** | 44.17 | 11.96 | 0.51 | 99.48 | 96.68 |
| VeriKVC | 4.03 | 59.05 | 18.79 | 1.05 | 99.07 | 95.97 |
| Keystroke Wizards | 5.22 | 67.86 | 27.98 | 1.62 | 98.79 | 94.78 |
| U-CRISPER | 6.19 | 74.77 | 35.24 | 2.68 | 98.37 | 93.81 |
| YYama | 6.41 | 74.16 | 36.96 | 2.88 | 98.28 | 93.59 |
| BiDA Lab (TypeNet) | 6.76 | 77.4 | 39.57 | 3.45 | 98.08 | 93.24 |
| Challenger* | 6.79 | 76.93 | 39.36 | 3.52 | 98.09 | 93.21 |
| BioSense | 10.85 | 84.94 | 54.59 | 12.0 | 95.86 | 89.15 |

**Desktop, mean per-subject**

| Team | EER | AUC | Acc | Rank-1 |
|---|---|---|---|---|
| LSIA | **0.77** | 99.87 | 96.43 | 98.04 |
| VeriKVC | 1.32 | 99.71 | 96.14 | 95.67 |
| Keystroke Wizards | 1.78 | 99.59 | 95.9 | 94.04 |
| U-CRISPER | 2.44 | 99.38 | 95.54 | 91.43 |
| YYama | 2.54 | 99.27 | 95.38 | 89.61 |
| BiDA Lab | 2.71 | 99.26 | 95.31 | 89.81 |
| Challenger* | 2.8 | 99.22 | 95.23 | 89.64 |
| BioSense | 5.17 | 98.23 | 93.51 | 81.16 |

**Mobile, global**

| Team | EER | FNMR@0.1% | FNMR@1% | FNMR@10% | AUC | Acc |
|---|---|---|---|---|---|---|
| LSIA | **3.61** | 63.62 | 17.44 | 0.6 | 99.28 | 96.39 |
| VeriKVC | 3.78 | 65.88 | 18.39 | 0.95 | 99.04 | 96.22 |
| YYama | 4.16 | 69.62 | 24.41 | 0.72 | 99.09 | 95.84 |
| Challenger* | 5.19 | 77.46 | 32.89 | 1.55 | 98.69 | 94.81 |
| Keystroke Wizards | 5.83 | 84.14 | 41.58 | 1.93 | 98.34 | 94.17 |
| U-CRISPER | 8.76 | 94.79 | 67.15 | 6.68 | 96.54 | 91.24 |
| BiDA Lab (TypeFormer) | 9.45 | 94.77 | 67.67 | 8.53 | 96.22 | 90.55 |
| BioSense | 11.83 | 88.11 | 60.48 | 14.43 | 94.83 | 88.17 |

**Mobile, mean per-subject**

| Team | EER | AUC | Acc | Rank-1 |
|---|---|---|---|---|
| LSIA | **1.03** | 99.76 | 96.24 | 96.11 |
| VeriKVC | 1.35 | 99.64 | 96.09 | 94.64 |
| YYama | 1.66 | 99.53 | 95.88 | 92.5 |
| Challenger* | 2.17 | 99.39 | 95.58 | 91.11 |
| Keystroke Wizards | 2.66 | 99.15 | 95.23 | 88.05 |
| U-CRISPER | 5.07 | 97.86 | 93.37 | 73.94 |
| BiDA Lab | 5.25 | 97.89 | 93.28 | 75.92 |
| BioSense | 5.75 | 97.78 | 92.95 | 78.53 |

*Challenger pre-trained on Aalto, HMOG and HuMIdb, which may include eval subjects, so it is listed as "Unrestricted".

**Organiser baselines (IEEE Access, 2311.06000 Table III, 5F config):** TypeNet desktop global EER 6.76, FNMR@1% 39.57, AUC 98.08, per-subject EER 2.71, rank-1 89.81. TypeFormer mobile global 10.17 / per-subject 5.92; best mobile config (10F) global 9.45 / per-subject 5.25. Fairness (5F): TypeNet desktop STD 0.603, SER 1.023, FDR 95.234, IR 1.39, GARBE 0.056, SIRa 2.919%, SIRg 2.229%. TypeFormer mobile STD 1.38, SER 1.051, FDR 95.015, IR 2.113, GARBE 0.138, SIRa 6.901%, SIRg 7.569% (Tables IV–V).

### 1.3 Live leaderboard (CodaLab 14063, read 2026-12-09)
Page shows phase "Evaluation" (from 2023-06-01, open until 2030-12-31) with: **#1 Twe1v0o 2.0100, #2 ngonzalez 3.3266, #3 vuvko 4.0300**. Score is not labelled. It matches desktop global EER (ngonzalez = LSIA 3.33, vuvko = VeriKVC 4.03), so a **2.01% desktop global EER** exists from an unknown team. Mobile leaderboard not visible. Only the top 3 rows were extractable.

### 1.4 Per-team methods (2412.20530 §VI; 2401.16559 Table I)

| Team | Architecture | Features | Loss | Seq len | Training |
|---|---|---|---|---|---|
| **LSIA (Type2Branch)** | Dual branch: BiGRU×2 (512) + 3×Conv1D (1024/2048/4096 in code, k=6) with temporal, self and channel attention, then dense | keycode embedding + HT, FT, SHT, SFT | Set2set (set-of-sets triplet + radius penalty) | 100 (code) | Curriculum with nearest-neighbour impostor sets, K=40 users × N=15 samples per batch; see §4 |
| **VeriKVC** | CNN, 128 starting channels, 512-d embedding, same net for both tasks | sin/cos encoding of timing differences; end−start durations cosine-scaled to [−1,1] | **ArcFace** (margin and scale not given) | 128 | 5000 epochs, batch 512, AdamW lr 0.01, grad clipping, cosine annealing, "various randomization" augmentation. Code: gitlab.com/vuvko/kvc |
| Keystroke Wizards | Desktop: multi-layer GRU + BN + dropout. Mobile: hybrid transformer (channel and temporal modules, multi-scale CNN + GRU, MHA, Gaussian range PE) | 11 feats: HT, IPT, IKT, IRT, rollover duration and count, hold/rollover ratio, ASCII (mobile adds trigram timings) | triplet | 70 desktop / 50 mobile | 160 epochs, 128 batches × 1024 seqs, 80% train |
| U-CRISPER | 2×GRU (64, dropout 0.2) → ReLU → linear 64-d, input 70×5 | HT, IKT, IPT, IRT standardized, ASCII/255, outlier clip, mean impute | triplet (margin 1.5, p=2) | 70 | 200 epochs, batch 512, Adam 1e-3, Optuna TPE |
| YYama | Embedding net (1D CNN + transformer encoder + maxpool + FC) **plus a learned pair classifier** (1D CNN on paired embeddings) | HT, IKT, IPT, IRT, ASCII, ΔHT, ΔASCII | contrastive (margin 1) + BCE for classifier | — | Adam 1e-3, batch 2048, 16 batches per epoch, 1000 (desktop) / 2000 (mobile) epochs. The learned pair classifier vs plain Euclidean: desktop leaderboard 6.41 vs 14.35, mobile 4.16 vs 9.75 (2401.16559) |
| BiDA Lab | TypeNet (desktop), TypeFormer (mobile) | 5F | triplet | 150 / 50 | organiser baselines |
| Challenger* | BehaveFormer-style spatio-temporal dual-attention transformer, GRE, 2D conv in place of FFN | 10 digraph and trigraph timings + ASCII | triplet | — | external pre-training, batch 512, 1050 / 2500 epochs |
| BioSense | Anabel-KA: keycode-attention (Q,K from keycodes, V from timings), 8 heads, 256-d | HT, IKT | softmax CE | 66 | 10-fold CV, ≤60 epochs, batch 128, Adam warm-up 0.01 |

---

## 2. TypeNet (Acien et al., IEEE TBIOM 2021), arXiv 2101.05570
Source: https://arxiv.org/pdf/2101.05570

- **Architecture (§4.2):** Masking → LSTM(128, tanh, recurrent dropout 0.2) → BN → Dropout 0.5 → LSTM(128) → 128-d embedding. 200,458 parameters. Tried 1–4 layers and 8–512 units; marginal gains beyond 2×128.
- **Input (§4.1):** N×5 = [HL, IL (release→press), PL (press→press), RL (release→release), keycode/255]. Timings in seconds. Truncate or zero-pad to M.
- **Training (§4.4):** Adam (0.9, 0.999, 1e-8), **lr 0.05**, margin 1.5 (triplet and contrastive), 200 epochs × 150 batches × 512 sequences. Train subjects: 68,000 desktop, 30,000 mobile (softmax: 10k classes). Random triplets.
- **Protocol:** 1,000 test subjects. G enrolment sessions vs 5 query sessions. Score = mean Euclidean distance to the G gallery embeddings. EER per subject, averaged.
- **Loss comparison:** triplet > contrastive > softmax everywhere.

**Table 2 (desktop, EER %, softmax / contrastive / triplet), selected:**

| M | G=1 | G=5 | G=10 |
|---|---|---|---|
| 50 | 16.8 / 8.2 / 5.4 | 10.8 / 5.4 / **2.2** | 8.8 / 4.3 / 1.6 |
| 70 | 14.1 / 7.7 / 4.5 | 7.5 / 4.8 / 1.7 | 6.0 / 3.9 / 1.2 |
| 100 | 13.8 / 7.7 / 4.2 | 7.4 / 4.7 / 1.6 | 5.7 / 3.9 / 1.2 |
| 150 | 13.8 / 7.7 / 4.1 | 7.4 / 4.7 / 1.6 | 5.8 / 3.8 / 1.2 |

**Table 3 (mobile):** M=50: G=1 17.2/14.6/12.6, G=5 13.8/12.1/**9.2**, G=10 12.7/11.0/8.0. M=100: G=1 18.4/13.6/10.7, G=5 13.6/10.9/7.3, G=10 12.3/10.0/6.3.
- Desktop saturates around M=70. Mobile is best at M=100 (gains beyond 70 not significant). G 1→10 gives about 50% relative EER reduction.
- **Scale (§6.2, Fig. 5, plot only):** desktop EER rises about 5% relative from 1k to 100k test subjects (from 2.2%). The variation across scales is < 2.5 EER points. No numeric table.
- **Cross-DB (Table 4):** desktop model on Aalto desktop 2.2, on mobile 13.7. Mobile model on mobile 9.2, on desktop 21.4.
- **Identification (Table 5, B=1000):** triplet rank-1 67.4% desktop, 25.5% mobile.

### SetMargin loss (Gonzalez, Calot, Ierache, Hasperué 2021), arXiv 2109.00938 — https://ar5iv.labs.arxiv.org/html/2109.00938
- TypeNet backbone, M=50, 68k train / 10k eval Aalto desktop subjects, G=5 vs 5 query.
- SM-TL: L = Σ_k Σ_{q>k} Σ_l [max(0, d²(x_k^i,x_q^i) − d²(x_k^i,x_l^j) + α) + max(0, d²(x_k^j,x_q^j) − d²(x_k^j,x_l^i) + α)], α=1.5.
- **Table 3 EER:** triplet 2.20, quadruplet 2.33, N-pair 2.51, DeepLDA 4.21, softmax 10.8, SM-CL 2.42, **SM-TL (G=6) 1.85**. Table 2 rank-1: SM-TL 45.8% vs triplet 38.2%. ArcFace was "poor" in their setting.
- This is the precursor of Set2set.

---

## 3. TypeFormer (Stragapede et al.), arXiv 2212.13075, published in **Neural Computing and Applications 2024** (doi 10.1007/s00521-024-10140-2), not Pattern Recognition
Sources: https://arxiv.org/pdf/2212.13075 ; https://eprints.soton.ac.uk/492980/1/s00521-024-10140-2.pdf
(The "Pattern Recognition 2025" paper is KVC-onGoing. I found no separate "TypeFormer revisited" paper; the NCA version is the revised one.)

- **Architecture (§V-A):** two-stream THAT-style network.
  - Temporal module: Gaussian Range Encoding (G=20 Gaussians) → N=9 layers / R=2 block-recurrent transformer layers / M=1, F=10 heads each. Multi-scale LSTM (kernels 1, 3, 5, dropout 0.1). Block-recurrent layers (Hutchins et al.) with forget gates replacing residuals.
  - Channel module: H=1 layer, F=5 heads.
  - Then 2 conv layers (kernels 128 and 32, dropout 0.5) → maxpool → linear + sigmoid → S=64-d.
  - About 1.8M params. 46.4 ms per sample inference on an RTX 3070 Ti.
- **Input:** 5 features (HL, IL, PL, RL, ASCII/255), L ∈ {30, 50, 70, 100}.
- **Training (§V-B):** triplet, margin 1.0, Euclidean. Adam 1e-3, 1000 epochs, about 30k triplets per epoch, batch 1024. 30k train / 400 val / 1k test subjects (from 62,454 Aalto-mobile subjects with ≥15 sessions). Model selected by val EER. PyTorch.
- **Table 2 (ablation, L=50, per-subject EER at E=1/2/5/7/10):** vanilla transformer 10.28/8.56/7.41/6.95/6.61. Temporal without recurrence 8.15/…/5.12/…/4.29. Temporal with recurrence 7.12/5.49/3.94/3.63/3.15. Channel only 17.29/…/13.54/…/12.55. **TypeFormer 6.17/4.57/3.25/2.86/2.54**.
- **Table 3 (TypeFormer, E=1 / 5 / 10):** L30 9.48/5.78/4.94. **L50 6.17/3.25/2.54**. L70 6.44/3.72/2.96. L100 8.00/4.79/3.90.
- **Table 4 (NCA version, global EER, L=50):** E=1 9.72, E=5 6.32, E=10 5.52 (TypeNet: 18.20, 14.40, 13.16).
- **Note:** on the KVC mobile eval, TypeFormer only reaches 9.45–10.17 global / 5.25–5.92 per-subject (2311.06000 Table III), against 6.32 global / 3.25 per-subject on its own Aalto protocol. KVC's demographically matched impostors and different sessions make it markedly harder.

---

## 4. Type2Branch (LSIA: Gonzalez, Calot, Ierache et al., IEEE TIFS), arXiv 2405.01088 — the KVC winner
Sources: https://arxiv.org/pdf/2405.01088 , https://arxiv.org/html/2405.01088 , code https://github.com/lsia/tifs-type2branch (cloned and read).

### 4.1 Features (§III-B, Eqs. 3–9, and `generate_dataset.py`)
- Per keystroke: VK (key code), HT = t_R − t_P, FT = t_P,i − t_P,i−1 (**press-to-press**; 0 for i=0), plus **synthetic** SHT = HT − (t_SR − t_SP) and SFT = FT − (t_SP,i − t_SP,i−1). Here t_SP and t_SR are synthetic press and release timestamps produced by a **finite-context-modelling** population model (González & Calot, BIOSIG 2015) fitted on the development set. These features are residuals versus the "average typist" for that context.
- The synthetic features are **computed outside the repo** (`merge_synth_features.py` just merges CSVs), so they are not reproducible from the public code.
- Code: ASCII/255 → `round(x*255)` → **Embedding(256, 8)**. Timings in seconds, negatives set to 0, **clipped at 30 s in code** (the paper says 10). **Sequence length 100** (zero-padded matrix `[100,3]` + 2 synthetic columns). If a user has more than 15 sessions, the "best 15" are kept by a heuristic (key variety × alphanumeric rate × length).

### 4.2 Architecture (`model.py`, TF/Keras)
```
Input(100, F) → EmbedAndConcat(keycode→8-d) → BN
Branch 1: TemporalAttention(512) → BiGRU(512, seq) → BN → Drop0.5 → SelfAttnSequences(512) → BiGRU(512) → BN → Drop0.5
Branch 2: TemporalAttention(512) → [Conv1D(F_1,k6,relu) → BN → Drop → ChannelAttn(SE r=16)] × 3 with F_1=MODEL_FILTERS, 2F, 4F → GAP → Drop
Concat → Dense(512, relu) → BN → Drop → Dense(256, linear)   # embedding 256-d, NOT L2-normalised
```
Large configs: MODEL_WIDTH=512, MODEL_FILTERS=1024, so conv = 1024/2048/4096. The paper text says 256/512/1024 filters and a 64-d embedding, which conflicts with the released code. TemporalAttention concatenates a softmax-over-time weight column (additive attention). Distance: Euclidean, score = mean distance to the gallery.

### 4.3 Set2set loss (paper Eqs. 1, 10–14; `loss.py`)
- Triplet term: L_TL(a,p,n) = max(0, d²(a,p) − d²(a,n) + α).
- Set-triplet: L_STL(m,n,i,j,k) = L_TL(x_i^m, x_j^m, x_k^n) + L_TL(x_i^n, x_j^n, x_k^m).
- Set-margin between two classes: L_SM(m,n) = Σ_{i<j} Σ_k L_STL(m,n,i,j,k).
- Radius penalty: r(k) = mean_i ||x_i^k − c_k||, R = (1/K) Σ_k r(k), L_RP = (1/K) Σ_k |r(k)/R − 1|.
- **L_S2S = β · L_RP + Σ_{m<n} L_SM(m,n)**, with **β = 0.05** (Fig. 6: best 0.04–0.05).
- Code details: α = **1.5**. Distances are **non-squared** pairwise Euclidean. Only one direction (anchors from set m, negatives from set n) is implemented per pair. Normalised by N²(N−1)/2 and by the number of set pairs.

### 4.4 Training
- Batch: **K = 40 users × N = 15 sessions = 600** (N=15 because every user has 15; K=40 is the GPU memory limit, A100 40GB, Keras 2.11 / TF 2.12). Adam lr **1e-4**, no schedule. Early stopping (Δ 1e-4, patience 12 in the paper, 40 in the code); about 18 epochs. Steps per epoch: 20,000 desktop / 7,000 mobile (paper); the code configs say 25,000 desktop / 7,000 mobile.
- **Curriculum:** at each epoch start, compute every user's embedding centroid and build a KD-tree. Batch = 1 anchor user + m nearest-centroid users (m grows by 1 per CURRICULUM_DELAY epochs, max 20 for large configs) + random users.
- Training users: 113k desktop, 68k mobile (the latter includes the unlabelled dev users? config name "mobile.68Kusers"). Development data only.

### 4.5 Results and ablations
- **KVC eval (Table V):** the global and per-subject numbers in §1.2. The abstract says 3.25% desktop global, the tables and leaderboard say 3.33% (3.3266 on CodaLab).
- **Ablation (Table VIII; reduced model, 1k training users, internal eval, global EER):** baseline 6.51. No synthetic features 6.88. No curriculum 7.01. Triplet (K=10) 8.47. SetMargin (K=2) 11.64. Triplet (K=2) 15.10.
- **Architecture ablation (Table VII):** recurrent-only 6.88, conv-only 7.83, unidirectional RNN 8.61, no self-attention 7.62, single conv layer 13.01, single-layer embedding head 7.26, no keycode embedding 6.57.
- **More training users (Table IX):** 1k 6.51, 2k 4.56, 5k 4.43, 25k 4.07.
- **K (Fig. 5):** the full model keeps improving with larger K (more users per batch). The reduced model peaks around K=10.
- **Cross-DB (Table VI, per-subject EER, G=10):** Clarkson II 9.10 / 12.27, LSIA 3.92 / 11.21, KM 2.25 / 6.00 (desktop model / mobile model).

---

## 5. Newer work (2024–2026)

### 5.1 MSTE: Multi-Scale Temporal Encoding (Gaffarov, Ajmi, Karami, Zouari; CRiSIS 2026, Springer LNCS) — **strongest claim, UNVERIFIED**
Source: https://github.com/AiGaf1/Multi-Scale-Temporal-Encoding (README and code read). The paper itself was not found online.
- **Claim:** official KVC-onGoing test set, LSTM + MSTE + SupCon: **global EER 1.18% desktop, 2.32% mobile**. This would beat Type2Branch by about 65% / 36% relative. It is **not reflected on the live leaderboard** (top 2.01), so either it was not submitted publicly or the number was computed differently. Treat as a claim until reproduced.
- **Features:** HT = release − press. FT = press_i − **release_{i−1}** (UD/IKT, can be negative). Raw key code (0–255) → Embedding(256, 16). Invalid codes dropped. Window 50 (truncate from start, zero-pad). Sessions with < 5 keys are dropped. 80/20 user split of dev.
- **MSTE encoding:** per timing feature f with range [min_f, max_f] (0.01 and 99.99 percentiles of positive values), periods P_j = logspace(min_f, max_f, N=32). Frequency ω_j = 2π / P_j. Learnable gate s_j = sigmoid(θ_j), θ initialised to 0. Output [sin(ω_j s_j t), cos(ω_j s_j t)], so dimension 2·2·32 = 128, concatenated with the 16-d key embedding → LayerNorm.
- **Encoder:** BiLSTM 2 layers, hidden 128, dropout 0.1 → **masked mean pooling** → Dropout 0.1 → Linear(256 → 256, no bias) → **L2-normalise**. Score = Euclidean distance on the unit sphere.
- **Loss:** SupCon (pytorch-metric-learning), temperature 0.07. Each batch is 512 random session pairs (50% same-user) → 1024 embeddings with user labels. Alternative: triplet with cosine, margin 0.25.
- **Optimiser:** AdamW (β = 0.95, 0.999), lr 1e-3, CosineAnnealingWarmRestarts T_0 = 2500 steps, η_min = lr/100. bf16 mixed precision, grad clip 1.0. 1000 epochs × 256 batches. Checkpoint chosen on val pair-EER. One RTX 4080 Super.
- **N ablation (fig5 script, validation pair-EER desktop / mobile):** N=2 1.49/2.11, N=4 1.14/2.08, N=8 1.07/2.10, N=16 1.09/1.93, **N=32 0.98/1.89**, N=64 1.00/2.01, N=128 1.02/1.94.
- **Why it might work:** a Fourier/RFF-style multi-scale encoding of heavy-tailed timings (instead of raw seconds or clipping), a large-batch contrastive objective (SupCon with about 1000 samples and in-batch negatives), and L2-normalised embeddings. Cheap: 50 keys, 2×128 BiLSTM.

### 5.2 EERLoss (Gonzalez, Robledo-Moreno, DeAndres-Tame, Vera-Rodriguez, Tolosana; arXiv 2606.24586, 23–24 June 2026)
Sources: https://www.emergentmind.com/papers/2606.24586 (detailed summary). arXiv full text could not be read (fetch-service rate limit on arxiv.org on 4 attempts), so the numbers below are second-hand.
- A differentiable, arbitrarily accurate approximation of EER over the batch's genuine (L) and impostor (I) distance sets. Smoothed FAR and FRR use tanh(K·x) gates (K = 1000). A differentiable binary search finds d_EER (initial interval from batch means, e.g. 0.5·avg(L)). An "area-based" formulation penalises FAR/FRR overlap around the threshold, normalised. Directly minimising smoothed EER gave no gradient signal. Extra margin and a "delinearisation exponent" (down-weights pairs far from the threshold) were chosen by grid search; values not legible.
- **Results (summary):** on the KVC-winning Type2Branch architecture (256-d), retrained from scratch on the full dev sets: **desktop global EER 1.15% vs 1.66% (Set2set), at 10 enrolment samples**. Per-user EER 0.87–0.92%. Few-shot desktop 2.74% vs 3.20%. Mobile: smaller gains, Set2set competitive at some operating points.
  - The 1.66% Set2set baseline is far below the official 3.33%, and the Type2Branch repo's `evaluate.py` uses G ∈ {1,2,5,7,10} and **random impostors on 1,000 held-out dev users**. So these numbers are almost certainly an **internal split, not the official KVC eval** (inference).
- Ablation (1k users, reduced model, Gaussian timing jitter): best global EER 7.74% (1 enrolment), per-user 3.64% vs 4.70–5.35% for baselines (semi-hard triplet, ArcFace, CosFace, Set2set).
- **Training cost:** ablation 23 min vs 4h46m (Set2set) on an RTX 3070. Full desktop 6h52m vs 92h47m on an A100 (> 13.5× faster). Stable with 5 samples per class per batch.

### 5.3 Other works (none comparable to KVC official numbers)

| Work | Claim | Protocol caveats | Source |
|---|---|---|---|
| BehaveFormer (Senerath et al., IJCB 2023 / TBIOM 2024), arXiv 2307.11000 | Aalto (mobile) keystroke-only EER **1.80%** (Table 2/3) vs TypeFormer 3.15* and TypeNet 8.00* (quoted) | 30k train / 1k test / 400 val, 10 features (HL + di/trigraph DU, UD, DD, UU + ASCII), STDAT with GRE, 6 blocks, 5 temporal / 10 channel heads, 64-d, triplet margin 1, Adam 1e-3. Enrolment count and sequence length not stated | https://ar5iv.labs.arxiv.org/html/2307.11000 |
| Enhanced-TypeNet (Bahaa & Aloufi, ETASR 15(4) 2025) | Desktop triplet G=1/5/10: 3.4/1.6/1.3. Mobile: 3.4/1.8/1.5 | Keycode Embedding(256, 32) + 2×LSTM64 on timings → concat → LSTM. AdamW 5e-3, wd 0.1, batch grows 625 → 10,000. Semi-hard mining. Mobile set filtered (about 32k removed). Own splits, 1k test subjects | https://etasr.com/index.php/ETASR/article/download/11468/5344 |
| Momeni & BabaAli, "Free-text keystroke authentication using Transformers…" (Soft Computing 2025; arXiv 2310.11640) | Aalto desktop adaptive EER at L=50: batch-all triplet + cosine E=1 0.0756%, E=10 0.0186% (0.0163% with one-class SVM). Global threshold E=10: 0.1342% | 6-layer transformer (d=256, 8 heads, FF 512), 16-d key embedding + conv over key embeddings (5 channels) + 5 timings, 64-d output, batch-all (64 subj × 8), Adam 1e-3, 75k steps. Impostor count and test size not reported; per-subject "adaptive" threshold is an oracle; no validation split. **Two orders of magnitude better than everyone else, so very likely not comparable.** Still, it suggests that **cosine distance + batch-all/large-batch metric learning + key embeddings** is a big lever (their own Table 1: triplet Euclidean 0.76% → triplet cosine 0.28% → batch-all cosine 0.025% at E=5) | https://assets-eu.researchsquare.com/files/rs-3960768/v1_covered_a14935ca-61b1-45c4-88ae-0c3280419e54.pdf ; https://ar5iv.labs.arxiv.org/html/2310.11640 |
| TempCharBERT (arXiv 2411.07224) | EER 0.0022 | 137-user LSIA dataset, not comparable | https://arxiv.org/html/2411.07224v1 |

---

## 6. What made the winners win (analysis)

1. **Many users per batch with all-pairs set losses.** Type2Branch's biggest ablation gains come from the loss and batch structure: triplet K=2 at 15.10 → Set2set K=10 at 6.51, and the full model improves monotonically with K up to 40×15 = 600 samples. MSTE (SupCon on 1024 samples) and Momeni (batch-all) point the same way. Rich in-batch negatives beat random triplets (TypeNet, TypeFormer, U-CRISPER, Wizards all used plain triplet and land at 5–10%).
2. **Hard-negative curriculum.** Nearest-centroid impostor users in the batch: 7.01 → 6.51 (Type2Branch Table VIII). This matters because KVC impostors are **demographically matched**.
3. **Training on all ~113k / 68k dev users.** Table IX: 1k → 25k users takes EER from 6.51 to 4.07. The scaling curve has not flattened.
4. **Better timing representation.** Synthetic residual features (−5.6%), sin/cos encodings (VeriKVC, 2nd place; MSTE claims a big gain), and a learned key-code embedding rather than ASCII/255 as a scalar.
5. **Bidirectional recurrence plus a conv branch.** Unidirectional RNNs were 25% worse. Conv-only or recurrent-only were 5–20% worse.
6. **Margin-based classification also works.** VeriKVC with ArcFace and a plain CNN is 2nd on both tasks: 4.03 / 3.78, nearly tying LSIA on mobile.
7. **Global-threshold calibration is the gap.** Per-subject EER 0.77% vs global 3.33%: users' score scales differ. Ideas: score normalisation (Z/T/S-norm against a cohort of dev embeddings), L2-normalised embeddings, the radius-equalisation penalty (Set2set's L_RP targets exactly this), a learned pair scorer (YYama's classifier halved EER vs Euclidean), and losses aligned with EER (EERLoss).
8. **Optimise directly for the metric.** EERLoss reports about 30% relative improvement over Set2set and 13× faster training.

**Implied recipe to beat SOTA:**
- Train on the full dev set (desktop 115k; mobile 25.8k labelled, plus maybe pseudo-labelled sessions from the 14.8k unlabelled users).
- Inputs: key embedding + multi-scale Fourier encoding of HT / UD / DD / UU (+ optionally SHT/SFT-style population residuals), sequence length 50–100.
- Encoder: BiLSTM/BiGRU + conv/transformer branches, L2-normalised 256-d embedding.
- Loss: large-batch SupCon/multi-similarity or Set2set with a nearest-neighbour curriculum, optionally an EERLoss fine-tuning stage.
- Score: cohort score normalisation on the official comparisons. Ensemble several models.
- Validate with a KVC-like internal protocol: 5 enrol vs 10 verify, demographically matched impostors using the age and gender metadata. Random-impostor validation under-estimates official EER by about 2×.

---

## 7. Open questions / could not verify
1. **MSTE 1.18% / 2.32%:** paper not found. Not on the visible CodaLab leaderboard (top 2.01). Unknown whether it was computed on the official comparisons with server scoring. Needs reproduction (the code is public, MIT).
2. **CodaLab "Twe1v0o" 2.01:** team, method, and whether it's desktop or mobile unknown. Mobile leaderboard not visible from the fetch.
3. **EERLoss full text:** formulas, margin and exponent values, mobile numbers, and whether any number is on the official eval set. arxiv.org fetches were rate limited (4 tries). Numbers above come from emergentmind's summary.
4. **Type2Branch paper vs code:** embedding 64 (paper) vs 256 (code); filters 256/512/1024 (paper) vs 1024/2048/4096 (large config); clip 10 s vs 30 s; desktop steps 20k vs 25k. The synthetic-feature generator (finite-context model) is not in the repo, and its exact algorithm (context orders, back-off) was not retrieved (BIOSIG 2015 paper; only the abstract was accessible).
5. **KVC-onGoing fairness tables** (per-team STD, SER, etc.) were not extracted from 2412.20530 (beyond the HTML portion that could be parsed). Only the organiser baselines' fairness (2311.06000) is reported above.
6. VeriKVC ArcFace margin and scale and its augmentation details: GitLab repo not readable via fetch.
7. TypeNet EER vs number of test users is only plotted (Fig. 5); no numeric table.
8. Whether any 2025–2026 TBIOM / TIFS / IJCB paper reports official KVC numbers beyond these. Searches found none besides MSTE and EERLoss.
