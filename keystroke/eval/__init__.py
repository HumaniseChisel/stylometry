"""Evaluation harness (spec 3): open-set verification, 1:N identification,
score normalisation and a KVC-onGoing compatible scorer.

Quick start::

    from keystroke.eval import EvalConfig, run_evaluation, load_sessions, load_splits
    res = run_evaluation(my_encoder, load_sessions("data/"), load_splits("splits.json"),
                         EvalConfig(ks=(1, 5), norms=("none", "snorm")), out_dir="results/")
"""

from .data import group_by_user, load_sessions, load_splits, make_splits, save_splits, validate_session
from .encoder import Encoder, HandcraftedEncoder, RandomEncoder, embed_all, load_encoder
from .metrics import auc, eer, fmr_at_fnmr, fnmr_at_fmr, verification_summary
from .protocol import EvalConfig, evaluate_embeddings
from .report import markdown_summary, run_evaluation

__all__ = [
    "EvalConfig", "evaluate_embeddings", "run_evaluation", "markdown_summary",
    "Encoder", "HandcraftedEncoder", "RandomEncoder", "embed_all", "load_encoder",
    "load_sessions", "load_splits", "make_splits", "save_splits", "group_by_user", "validate_session",
    "eer", "fnmr_at_fmr", "fmr_at_fnmr", "auc", "verification_summary",
]
