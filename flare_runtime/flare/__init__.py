"""Path-extending wrapper for the pinned FLARE package.

``import flare`` resolves to this package; its ``__path__`` lists this
directory first (for the inference-time stubs) and then the *pinned* FLARE
source tree from ``GRID_FLARE_SRC``.  Model files are imported from the pinned
checkout unchanged; only ``hubert_pretraining``/``transformer_encoder``/
``decoder`` are replaced because they exist solely for training entry points
that pull in the full fairseq task/criterion stack.
"""
import os
from pathlib import Path

# Resolve the default from this installed wrapper, never from another checkout.
# GRID_FLARE_SRC remains an explicit caller override.
_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
_PINNED = os.environ.get("GRID_FLARE_SRC", "").strip() or str(_REPOSITORY_ROOT)
_pinned_pkg = os.path.join(_PINNED, "flare")
if not os.path.isdir(_pinned_pkg):
    raise ImportError(f"flare_runtime: pinned FLARE package missing: {_pinned_pkg}")

__path__ = [os.path.dirname(os.path.abspath(__file__)), _pinned_pkg]
