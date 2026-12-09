"""Keystroke dynamics toolkit.

Layers, bottom up:
  schema    - the shared raw-event session format (docs/specs) and validation
  keys      - KeyboardEvent.code vocabulary and legacy keyCode/ASCII mappings
  loaders   - one module per public dataset, each yields schema sessions
  store     - compact packed (npz) storage of many sessions for training
  features  - per-keystroke timing features + key ids
  splits    - user-disjoint train/val/test splits
  model     - TypeNet-style recurrent embedder
  train     - metric-learning training loop
  embed     - embed(sessions) -> L2-normalised np.ndarray[n, d]
  metrics   - minimal EER / FRR@FAR (the eval package on staging supersedes it)
"""
__version__ = "0.1.0"
