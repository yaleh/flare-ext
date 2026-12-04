"""Inference-time stub for ``flare.decoder``.

The pinned decoder is a training/ASR-decoding module that imports the full
fairseq task stack.  Feature extraction never constructs it.
"""
import torch.nn as nn


class TransformerDecoder(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.args = args
        self.kwargs = kwargs

    def forward(self, *args, **kwargs):
        raise RuntimeError(
            "flare.decoder.TransformerDecoder is not used by the frozen FLARE "
            "feature extraction path; refusing to fake a forward")
