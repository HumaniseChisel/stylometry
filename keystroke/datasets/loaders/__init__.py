"""One module per dataset. Each exposes `iter_sessions(src, ...)` yielding
`keystroke.schema.Session` and `to_store(src, ...)` building a packed
`KeystrokeStore` directly (fast path for large corpora)."""
from . import aalto, bksd, cmu, kvc, local

LOADERS = {"aalto": aalto, "bksd": bksd, "cmu": cmu, "kvc": kvc, "local": local}
