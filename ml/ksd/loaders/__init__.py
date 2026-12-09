"""One loader per dataset. Each exposes `iter_sessions(...)` yielding schema
sessions and `to_store(...)` building a packed KeystrokeStore directly."""
from . import aalto, bksd, cmu, kvc, local

LOADERS = {"aalto": aalto, "bksd": bksd, "cmu": cmu, "kvc": kvc, "local": local}
