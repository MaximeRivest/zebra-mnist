"""Zebra-MNIST: Exact 0-Param Physics & Topology + Pure-C99 L1-Resident Quantized Capsule Nets.

Importing `ZebraV6` / `ZebraV6Runtime` never imports PyTorch; PyTorch-based training models
and legacy Zebra-v5 classes are lazily loaded on access (PEP 562).
"""

from __future__ import annotations

from zebra_mnist.v6_engine import ZebraV6, ZebraV6Runtime

__all__ = [
    "ZebraV6",
    "ZebraV6Runtime",
    "ZebraCascade",
    "STAGE2_SPECS",
    "ZebraFieldV3",
    "ZebraHVC",
    "ZebraV6Tier1",
    "ZebraV6HVC",
]

_LAZY_EXPORTS = {
    "ZebraCascade": ("zebra_mnist.cascade", "ZebraCascade"),
    "STAGE2_SPECS": ("zebra_mnist.cascade", "STAGE2_SPECS"),
    "ZebraFieldV3": ("zebra_mnist.models", "ZebraFieldV3"),
    "ZebraHVC": ("zebra_mnist.models", "ZebraHVC"),
    "ZebraV6Tier1": ("zebra_mnist.models", "ZebraV6Tier1"),
    "ZebraV6HVC": ("zebra_mnist.models", "ZebraV6HVC"),
}


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        mod_name, attr = _LAZY_EXPORTS[name]
        import importlib
        val = getattr(importlib.import_module(mod_name), attr)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
