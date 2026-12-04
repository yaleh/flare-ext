"""Build and run the pinned frozen FLARE model with no fairseq install.

The pinned repository (``jxzhanggg/FLARE`` @ ``7c8f76c788a01f9270a3badfd2eeab45a979c44a``)
is imported *unmodified*: this module puts :mod:`flare_runtime.fairseq_compat`
and the path-extending wrapper :mod:`flare_runtime.flare` on ``sys.path`` and
then imports ``flare.hubert_distill_frm_whisper_offline_bestrq``.

Two pinned-source quirks are handled explicitly and recorded, never hidden:

1. ``DBG = len(sys.argv) == 1`` at module import selects a top-level
   (non-package) import style.  The wrapper temporarily sets a two-element
   ``sys.argv`` for the duration of the import.
2. The constructor ``np.load``\\ s a hard-coded ``/work2/...`` statistics file.
   The checkpoint ships the same ``whisper_stat`` buffer in its state dict; the
   constructor is fed that buffer and ``load_state_dict`` then binds the
   checkpoint value.  The audio branch is modality-absent in this task
   (``source["audio"] = None`` -> zero features), so the buffer does not enter
   the forward at all.
"""
from __future__ import annotations

import hashlib
import importlib
import os
import pickle
import sys
import types
from pathlib import Path

from . import fairseq_compat

COMPAT_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = COMPAT_DIR.parent
WRAPPER_DIR = REPOSITORY_ROOT / "flare_runtime"
MODEL_MODULE_NAME = "flare.hubert_distill_frm_whisper_offline_bestrq"
OFFICIAL_CHECKPOINT_SHA256 = "fe8c8ecab633bd4e3e490924e2bc917420b4d18d7309a5cd612902ccc842853b"
MODEL_NAME = "av_hubert_distill_whipser_offline_bestrq"
RUNTIME_VERSION = "flare-runtime/v1"


class FlareRuntimeError(RuntimeError):
    """The frozen FLARE reference forward cannot be built faithfully."""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compat_file_shas() -> dict:
    """SHA-256 of every runtime file actually used for the forward."""
    shas = {}
    for base in (COMPAT_DIR, WRAPPER_DIR):
        for path in sorted(base.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            key = path.relative_to(REPOSITORY_ROOT).as_posix()
            shas[key] = _sha256_file(path)
    return shas


def canonical_weights_sha256(state: dict) -> str:
    """Content hash of the model state dict (key + dtype + shape + bytes)."""
    import numpy as np

    h = hashlib.sha256()
    for key in sorted(state):
        tensor = state[key]
        arr = np.ascontiguousarray(tensor.detach().cpu().numpy())
        h.update(key.encode("utf-8"))
        h.update(b"\x00")
        h.update(str(arr.dtype).encode("utf-8"))
        h.update(b"\x00")
        h.update(str(tuple(arr.shape)).encode("utf-8"))
        h.update(b"\x00")
        h.update(arr.tobytes())
    return h.hexdigest()


def import_reference_model(flare_src: Path | None = None):
    """Import this checkout's pinned model; returns ``(module, receipt)``.

    ``GRID_FLARE_SRC`` or ``flare_src`` explicitly overrides the repository-local
    default for controlled parity runs; the default never searches host paths.
    """
    configured = flare_src or os.environ.get("GRID_FLARE_SRC") or REPOSITORY_ROOT
    src = Path(configured).resolve()
    model_file = src / "flare" / "hubert_distill_frm_whisper_offline_bestrq.py"
    if not model_file.is_file():
        raise FlareRuntimeError(f"flare-src-missing:{model_file}")
    os.environ["GRID_FLARE_SRC"] = str(src)
    compat = fairseq_compat.install()
    for search_path in (str(COMPAT_DIR), str(WRAPPER_DIR)):
        if search_path not in sys.path:
            sys.path.insert(0, search_path)

    # Never let a previously imported third-party/other-checkout `flare` package
    # silently win over the explicitly selected pinned source.
    existing = sys.modules.get("flare")
    if existing is not None:
        existing_paths = [Path(p).resolve() for p in getattr(existing, "__path__", ())]
        wrapper = (WRAPPER_DIR / "flare").resolve()
        pinned = (src / "flare").resolve()
        if wrapper not in existing_paths or pinned not in existing_paths:
            raise FlareRuntimeError("flare-module-already-imported-from-other-source")

    saved_argv = sys.argv
    sys.argv = [saved_argv[0] if saved_argv else "flare-runtime", "--runtime"]
    try:
        module = importlib.import_module(MODEL_MODULE_NAME)
    except Exception as exc:  # noqa: BLE001
        raise FlareRuntimeError(
            f"reference-model-import-failed:{type(exc).__name__}:{str(exc)[:400]}"
        ) from exc
    finally:
        sys.argv = saved_argv

    receipt = {
        "runtime": RUNTIME_VERSION,
        "pinned_src": str(src),
        "pinned_model_file": str(model_file.relative_to(src)),
        "pinned_model_file_sha256": _sha256_file(model_file),
        "compat": compat,
        "compat_files_sha256": compat_file_shas(),
        "argv_guard": "sys.argv padded to 2 during import (pinned DBG switch)",
        "stat_source": "checkpoint state_dict['whisper_stat']",
    }
    return module, receipt


def _load_checkpoint_raw(checkpoint: Path) -> dict:
    """Unpickle the fairseq archive without importing fairseq."""
    import torch

    class _Stub:
        def __init__(self, *args, **kwargs):
            self._args = args
            self._kwargs = kwargs

        def __setstate__(self, state):
            self._state = state

    class StubUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module.startswith("fairseq"):
                return type(name, (_Stub,), {})
            return super().find_class(module, name)

    shim = types.ModuleType("flare_runtime_stub_unpickler")
    shim.Unpickler = StubUnpickler
    return torch.load(str(checkpoint), map_location="cpu", weights_only=False,
                      pickle_module=shim)


def load_frozen_model(flare_src: Path | None, checkpoint: Path, device: str = "cpu",
                      *, expected_checkpoint_sha256: str | None = None):
    """Build the frozen FLARE model after verifying its checkpoint bytes.

    Returns ``(model, receipt)``. A caller must provide a trusted expected SHA;
    missing or mismatched assets fail before PyTorch unpickles the checkpoint.
    """
    import torch

    ckpt = Path(checkpoint)
    if not ckpt.is_file():
        raise FlareRuntimeError(f"checkpoint-missing:{ckpt}")
    if not expected_checkpoint_sha256:
        raise FlareRuntimeError("checkpoint-expected-sha256-required")
    actual_sha = _sha256_file(ckpt)
    if actual_sha.lower() != expected_checkpoint_sha256.lower():
        raise FlareRuntimeError(f"checkpoint-sha256-mismatch:{actual_sha}")
    module, receipt = import_reference_model(flare_src)

    blob = _load_checkpoint_raw(ckpt)
    try:
        cfg_dict = dict((blob.get("cfg") or {}).get("model") or {})
        task_cfg_dict = dict((blob.get("cfg") or {}).get("task") or {})
        state = blob["model"]
    except Exception as exc:  # noqa: BLE001
        raise FlareRuntimeError(
            f"checkpoint-shape-invalid:{type(exc).__name__}:{str(exc)[:300]}"
        ) from exc
    if not isinstance(cfg_dict, dict) or not state:
        raise FlareRuntimeError("checkpoint-shape-invalid:cfg/model missing")
    cfg_dict.pop("_name", None)
    name = (blob.get("cfg") or {}).get("model", {}).get("_name")
    if name != MODEL_NAME:
        raise FlareRuntimeError(f"checkpoint-model-name:{name}")

    avg = task_cfg_dict.get("avg", 1)
    if avg not in (1, 8):
        raise FlareRuntimeError(f"checkpoint-task-avg-unsupported:{avg}")

    stat = state.get("whisper_stat")
    if stat is None:
        raise FlareRuntimeError("checkpoint-missing-whisper_stat")

    task_module = importlib.import_module("flare.hubert_pretraining")
    task_cfg = task_module.AVHubertPretrainingConfig(
        sample_rate=int(task_cfg_dict.get("sample_rate", 16000)),
        avg=int(avg),
        label_rate=int(cfg_dict.get("label_rate", 25)),
    )

    import numpy as np

    original_load = np.load
    stat_np = stat.detach().cpu().numpy().copy()

    def _patched_load(path, *args, **kwargs):
        if str(path).endswith(".stat.npy"):
            return stat_np
        return original_load(path, *args, **kwargs)

    np.load = _patched_load
    try:
        cfg = module.AVHubertConfig(**cfg_dict)
        model = module.AVHubertModel(cfg, task_cfg, [])
    except Exception as exc:  # noqa: BLE001
        raise FlareRuntimeError(
            f"reference-model-build-failed:{type(exc).__name__}:{str(exc)[:400]}"
        ) from exc
    finally:
        np.load = original_load

    try:
        model.load_state_dict(state, strict=True)
    except Exception as exc:  # noqa: BLE001
        raise FlareRuntimeError(
            f"checkpoint-state-dict-mismatch:{type(exc).__name__}:{str(exc)[:400]}"
        ) from exc

    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    if device != "cpu":
        model.to(device)

    receipt.update({
        "checkpoint": str(ckpt),
        "checkpoint_file_sha256": _sha256_file(ckpt),
        "checkpoint_size_bytes": ckpt.stat().st_size,
        "checkpoint_state_tensors": len(state),
        "checkpoint_state_strict_load": True,
        "weights_content_sha256": canonical_weights_sha256(state),
        "model_name": name,
        "encoder_type": cfg_dict.get("encoder_type"),
        "encoder_layers": cfg_dict.get("encoder_layers"),
        "encoder_embed_dim": cfg_dict.get("encoder_embed_dim"),
        "frontend": cfg_dict.get("frontend"),
        "modality_fuse": cfg_dict.get("modality_fuse"),
        "device": device,
        "torch": getattr(torch, "__version__", None),
        "parameters_require_grad": False,
    })
    del blob, state
    return model, receipt


def configure_precision(device: str) -> dict:
    """Force fp32 / tf32=false for the frozen forward (pinned import sets True)."""
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_grad_enabled(False)
    return {
        "compute_dtype": "float32",
        "tf32": False,
        "cudnn_deterministic": True,
        "cudnn_benchmark": False,
        "device": device,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device_name": (torch.cuda.get_device_name(0)
                             if torch.cuda.is_available() else None),
    }


def capture_forward(model, lip_t88, face_t88, device, *, face_present: bool):
    """Run one real frozen forward and capture conv/L4/L12 ``[T,512]`` f32.

    ``lip_t88``/``face_t88`` are ``float32 [1,1,T,88,88]`` numpy arrays.
    ``face_present`` selects the real face (A1/A2) or the modality-absent zero
    face (A0/A3).  ``extract_finetune`` is the pinned inference entry point: it
    gates ``enhanced_feature_drop_bft`` behind ``if self.training``, so with
    ``model.eval()`` the forward is deterministic.
    """
    import numpy as np
    import torch

    lip = torch.from_numpy(np.ascontiguousarray(lip_t88)).to(device)
    if face_present:
        if face_t88 is None:
            raise FlareRuntimeError("face-required-but-absent")
        face = torch.from_numpy(np.ascontiguousarray(face_t88)).to(device)
    else:
        face = torch.zeros_like(lip)
    frames = int(lip.shape[2])
    face_mask = torch.full((1,), bool(face_present), dtype=torch.bool,
                           device=device)
    lip_mask = torch.ones(1, dtype=torch.bool, device=device)
    source = {
        "audio": None,                       # modality-absent -> zero features
        "video": (face, lip),
        "face_lip_mask": (face_mask, lip_mask),
    }
    padding_mask = torch.zeros(1, frames, dtype=torch.bool, device=device)

    captured = {}

    def _conv_hook(_module, _inputs, output):
        # SubModel returns [B, 512, T]; store [B, T, 512]
        captured["conv"] = output.detach().transpose(1, 2)

    hooks = [model.feature_extractor_video_lip.register_forward_hook(_conv_hook)]
    for name, index in (("L4", 3), ("L12", 11)):
        def _block_hook(_module, _inputs, output, _name=name):
            captured[_name] = output[0].detach()
        hooks.append(model.encoder.layers[index].register_forward_hook(_block_hook))

    try:
        with torch.no_grad():
            model.extract_finetune(source, padding_mask=padding_mask, mask=False)
    finally:
        for hook in hooks:
            hook.remove()

    missing = [name for name in ("conv", "L4", "L12") if name not in captured]
    if missing:
        raise FlareRuntimeError(f"capture-missing-taps:{missing}")
    out = {name: captured[name].float().cpu().numpy()[0].astype(np.float32)
           for name in ("conv", "L4", "L12")}
    for name, arr in out.items():
        if arr.shape != (frames, 512):
            raise FlareRuntimeError(f"capture-shape:{name}:{arr.shape}!={(frames, 512)}")
        if not np.isfinite(arr).all():
            raise FlareRuntimeError(f"capture-nonfinite:{name}")
    return out
