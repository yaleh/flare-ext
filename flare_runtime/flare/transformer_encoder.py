"""Inference-time stub for ``flare.transformer_encoder``.

Unused by the pinned checkpoint (``encoder_type == "qwenconv"``); the module is
imported unconditionally by the model file, so a named placeholder keeps the
import graph faithful without pulling in fairseq's module zoo.
"""
import torch.nn as nn


class TransformerEncoder(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.args = args
        self.kwargs = kwargs

    def forward(self, *args, **kwargs):
        raise RuntimeError(
            "flare.transformer_encoder.TransformerEncoder is not used by the "
            "qwenconv frozen FLARE checkpoint; refusing to fake a forward")
