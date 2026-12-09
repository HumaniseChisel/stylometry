"""Public keystroke datasets -> spec 1 sessions and packed stores.

    from keystroke.datasets import LOADERS, KeystrokeStore
    store = LOADERS["cmu"].to_store("data/raw/cmu/DSL-StrongPasswordData.csv")
    for s in LOADERS["cmu"].iter_sessions(path): ...   # keystroke.schema.Session

CLI: python -m keystroke.datasets.prepare --help. Dataset status: README.md.
"""
from .loaders import LOADERS
from .store import KeystrokeStore, StoreBuilder, pad_batch, store_features

__all__ = ["LOADERS", "KeystrokeStore", "StoreBuilder", "pad_batch", "store_features"]
