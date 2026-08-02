"""Baseline model registry used to reproduce the results table in the README."""

MODELS = {}


def register(name):
    def deco(cls):
        MODELS[name] = cls
        return cls
    return deco


from . import guo          # noqa: E402,F401  -- ResNet + SENet + DWConv
from . import effnet       # noqa: E402,F401  -- EfficientNet1D
from . import transformer  # noqa: E402,F401  -- patch-based 1D Transformer
