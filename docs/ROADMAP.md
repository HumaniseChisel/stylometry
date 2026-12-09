# Roadmap: from a 2-person classifier to a state-of-the-art keystroke embedding model

Goal: an open-set keystroke encoder whose verification error beats the best published results
(Type2Branch on KVC-onGoing: 3.33 % global EER / 0.77 % mean per-subject EER on desktop).

## Branches

| branch | scope |
|---|---|
| `staging` | integration branch; always runnable; everything merges here via PR |
| `feat/capture` | site logs raw down/up events per spec 1 (fixes v1 capture bugs) |
| `feat/data-baseline` | dataset loaders → spec 1, feature extraction, TypeNet baseline |
| `feat/eval` | EER / DET / FNMR@FMR / rank-n harness per spec 3 |
| `research` | SOTA survey and experiment plan (docs only) |
| `feat/exp-*` | individual experiments |

## Phases

0. **Specs + staging** (done when this file is on `staging`): event schema, embedding interface,
   eval protocol in `docs/specs/`.
1. **Foundations**: capture fix, loaders for every reachable dataset, eval harness, TypeNet baseline
   reproduced on a public dataset with disjoint train/test users.
2. **Match SOTA**: Type2Branch-style dual branch (GRU + temporal conv/attention), Set2set-style
   set loss, 64-d output, curriculum on impostor hardness, KVC-like protocol.
3. **Exceed SOTA** (candidates, ablated one at a time on the validation users):
   * self-supervised pretraining on all unlabeled sessions (masked-timing modelling, contrastive views)
   * key-code + key-pair embeddings, relative-time features without clamping (negative `ud`)
   * larger encoders (transformer / Mamba-style) with sequence-length curriculum
   * test-time augmentation (crops of long sessions), score normalisation (Z/T/S-norm with a cohort)
   * enrollment-set modelling (attention pooling over the k enrollment sessions)
   * ensembling of heterogeneous encoders
4. **Ship**: export the encoder, serve `embed` from the backend API, enroll/verify on the site.

## Constraints we know about

* Compute here is 4 CPU cores, 15 GB RAM, no GPU. Full-scale Aalto training (113 k users) needs a GPU.
* Aalto and KVC data are not reachable from this sandbox's network; see README "Data".
