from .t2b import T2BConfig, Type2BranchEncoder
from .tfm import TfmConfig, TransformerEncoder

ARCHS = {"t2b": (Type2BranchEncoder, T2BConfig), "tfm": (TransformerEncoder, TfmConfig)}


def build(arch: str, **cfg):
    cls, cfg_cls = ARCHS[arch]
    return cls(cfg_cls(**cfg))


__all__ = ["T2BConfig", "Type2BranchEncoder", "TfmConfig", "TransformerEncoder", "ARCHS", "build"]
