"""Minimal, inference-only ``fairseq`` compatibility surface.

Only the names the pinned FLARE inference path imports are provided.  The
implementations mirror upstream fairseq semantics for the operations that can
actually execute in a frozen forward:

* ``LayerNorm`` -> ``torch.nn.LayerNorm`` (eps default ``1e-5``, affine
  parameters named ``weight``/``bias``; identical math in fp32);
* ``GradMultiply`` -> identity forward, scaled backward (upstream semantics);
* ``BaseFairseqModel``/``register_model``/``FairseqDataclass``/``ChoiceEnum``
  -> structural shims;
* ``compute_mask_indices`` -> **fails closed** if called.  The frozen
  extraction always runs with ``mask=False``; a code path that needs masking
  would be a different (training-time) forward and must not silently guess.

Anything not needed by the inference path is intentionally absent so that an
unexpected dependency surfaces as a named error instead of a silent stub.
"""
from __future__ import annotations

import dataclasses
import sys
import types

COMPAT_VERSION = "flare-runtime-fairseq-compat/v1"


def install() -> dict:
    """Install the compatibility modules into ``sys.modules``.

    Returns a receipt describing what was installed.  Idempotent.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    installed = []

    def _mod(name: str) -> types.ModuleType:
        mod = types.ModuleType(name)
        sys.modules[name] = mod
        installed.append(name)
        return mod

    fs = _mod("fairseq")

    utils = _mod("fairseq.utils")

    _ACTIVATIONS = {
        "relu": F.relu,
        "gelu": F.gelu,
        "gelu_fast": lambda x: F.gelu(x, approximate="tanh"),
        "gelu_new": lambda x: F.gelu(x, approximate="tanh"),
        "gelu_python": F.gelu,
        "tanh": torch.tanh,
        "sigmoid": torch.sigmoid,
        "linear": lambda x: x,
    }

    def get_available_activation_fns():
        return set(_ACTIVATIONS)

    def get_activation_fn(name):
        try:
            return _ACTIVATIONS[name]
        except KeyError as exc:  # pragma: no cover - config dependent
            raise ValueError(f"unsupported activation: {name}") from exc

    def buffered_arange(num):
        if not isinstance(num, int):
            num = num.item()
        return torch.arange(num, dtype=torch.long, device="cpu")

    def index_put(x, indices, value):
        x = x.clone()
        x[indices] = value
        return x

    def is_xla_tensor(x):  # pragma: no cover - never true on Cloudpit/Colab
        return False

    utils.get_available_activation_fns = get_available_activation_fns
    utils.get_activation_fn = get_activation_fn
    utils.buffered_arange = buffered_arange
    utils.index_put = index_put
    utils.is_xla_tensor = is_xla_tensor

    data = _mod("fairseq.data")
    data_utils = _mod("fairseq.data.data_utils")

    def compute_mask_indices(*args, **kwargs):
        raise RuntimeError(
            "fairseq.data.data_utils.compute_mask_indices is not used by the "
            "frozen FLARE inference path (mask=False); refusing to guess its "
            "semantics by returning zeros")

    data_utils.compute_mask_indices = compute_mask_indices

    dictionary = _mod("fairseq.data.dictionary")

    class Dictionary:
        """Pickle-only stand-in; the model treats it as an opaque type."""

        def __init__(self, *args, **kwargs):
            pass

    dictionary.Dictionary = Dictionary

    dc = _mod("fairseq.dataclass")

    def ChoiceEnum(choices):
        return frozenset(choices)

    @dataclasses.dataclass
    class FairseqDataclass:
        pass

    dc.ChoiceEnum = ChoiceEnum
    dc.FairseqDataclass = FairseqDataclass

    models = _mod("fairseq.models")

    class BaseFairseqModel(nn.Module):
        def __init__(self):
            super().__init__()

        def upgrade_state_dict_named(self, state_dict, name):
            return state_dict

        def set_num_updates(self, num_updates):
            self.num_updates = num_updates

    def register_model(name, dataclass=None):
        def _decorator(cls):
            return cls

        return _decorator

    models.BaseFairseqModel = BaseFairseqModel
    models.register_model = register_model

    modules = _mod("fairseq.modules")

    class LayerNorm(nn.LayerNorm):
        """Upstream ``fairseq.modules.LayerNorm``: F.layer_norm in fp32."""

        def __init__(self, normalized_shape, eps=1e-5,
                     elementwise_affine=True, export=False):
            if isinstance(normalized_shape, int):
                normalized_shape = (normalized_shape,)
            super().__init__(normalized_shape, eps=eps,
                             elementwise_affine=elementwise_affine)
            self.export = export

    class GradMultiply(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, scale):
            ctx.scale = scale
            return x.clone()

        @staticmethod
        def backward(ctx, grad):
            return grad * ctx.scale, None

    modules.LayerNorm = LayerNorm
    modules.GradMultiply = GradMultiply

    sentence_encoder = _mod("fairseq.modules.transformer_sentence_encoder")

    def init_bert_params(module):  # pragma: no cover - qwenconv never builds it
        return None

    sentence_encoder.init_bert_params = init_bert_params

    fs.utils = utils
    fs.data = data
    fs.dataclass = dc
    fs.models = models
    fs.modules = modules

    optional = {}
    try:
        import omegaconf  # noqa: F401
        optional["omegaconf"] = "installed"
    except Exception:  # noqa: BLE001 - offline runtimes may lack it
        oc = _mod("omegaconf")
        oc.II = lambda key: key
        oc.MISSING = "<MISSING>"
        optional["omegaconf"] = "compat-stub"

    try:
        import joblib  # noqa: F401
        optional["joblib"] = "installed"
    except Exception:  # noqa: BLE001
        jl = _mod("joblib")

        def _joblib_unavailable(*args, **kwargs):
            raise RuntimeError(
                "joblib is absent and the frozen inference path does not use "
                "it; refusing to fake a model load")

        jl.load = _joblib_unavailable
        optional["joblib"] = "compat-stub-unused"

    return {
        "compat_version": COMPAT_VERSION,
        "modules": installed,
        "optional": optional,
    }
