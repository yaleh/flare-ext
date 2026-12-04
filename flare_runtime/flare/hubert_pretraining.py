"""Inference-time stub for ``flare.hubert_pretraining``.

The pinned module is a fairseq *task* definition (datasets, criteria, masking
targets).  The frozen forward never touches it; the model constructor only
reads ``task_cfg.sample_rate`` and ``task_cfg.avg``.  Providing those two
fields keeps the constructor faithful without importing the training stack.
"""
from dataclasses import dataclass


@dataclass
class AVHubertPretrainingConfig:
    sample_rate: int = 16000
    avg: int = 1
    label_rate: int = 25


class AVHubertPretrainingTask:
    """Opaque stand-in; never instantiated by the inference path."""
