"""Exact CPU serving-path latency optimizations for the pinned FLARE model.

This module is **additive**.  It imports the provenance-pinned runtime through
:mod:`tools.flare_native_runtime` and never edits ``flare/``, ``flare_llm/``,
``flare_ext/runtime.py``, ``flare_ext/decode.py``, ``flare_ext/decode_legacy.py``
or any other pinned file.

Two optimizations are provided.  Both are exact: they remove redundant work and
never change a floating-point operation that contributes to the native
transcript.

1. **A3 zero-face constant.**  The A3 route feeds an all-zero face stream.  The
   ConvNeXt face front-end (``feature_extractor_video_face``) is frame-wise and
   stateless across frames, so for an all-zero input every frame produces the
   identical vector (zero padding at the temporal boundary is itself zero).
   The vector is materialised once at load and broadcast for every frame; any
   non-zero face input takes the real branch and is recorded as
   ``fallback=True``.
2. **Single decode per turn.**  The native flush (``transcribe``), the R0/span
   confidence export (``transcribe_with_confidence``) and the sentence K50
   export (``transcribe_k50``) all decode the *same* frame tensor.  A
   single-slot, key-checked cache shares one ``(encoder pack, hyps)`` so one
   turn performs one encoder forward and one beam search.  The cache key is
   ``(input_sha256, beam_size, len_penalty, device, decoder_version)``.

Both optimizations are toggleable so the performance checker can re-measure the
pre-optimization semantics on the same committed code (``set_optimizations``).

Decode variants are explicit.  ``legacy`` (the default) uses
``flare_ext.decode_legacy.beam_search``; ``fixed`` uses
``flare_ext.decode.beam_search_fixed_v1``.  The variant used for a reading is
recorded next to it, and a caller compares only same-variant readings.

Private assets resolve only through ``FLARE_MODELS_DIR`` (documented default
``$FLARE_MODELS_DIR``); no private absolute root is hardcoded.
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.util
import os
import sys
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODELS_DIR = Path(os.environ.get("FLARE_MODELS_DIR", str(Path.home() / "flare-models"))).expanduser()
PINNED_CHECKPOINT_SHA256 = (
    "fe8c8ecab633bd4e3e490924e2bc917420b4d18d7309a5cd612902ccc842853b"
)
SCHEMA = "flare-ext-serving/v1"

#: The two exact optimizations.
ZERO_FACE_T0 = 16
ZERO_FACE_MIN_T = 8
DETERMINISM_SELF_CHECK_FRAMES = 8

#: Supported decode variants.  ``legacy`` stays the default on purpose.
DECODE_VARIANTS: dict[str, dict[str, Any]] = {
    "legacy": {
        "module": "flare_ext.decode_legacy",
        "function": "beam_search",
        "version": "FLARE_NATIVE_DECODE_LEGACY_V1",
    },
    "fixed": {
        "module": "flare_ext.decode",
        "function": "beam_search_fixed_v1",
        "version": "FLARE_BEAM_REORDER_FIX_V1",
    },
}
DEFAULT_DECODE_VARIANT = "legacy"

#: Default clip named by the task (resolved under ``FLARE_MODELS_DIR``).
DEFAULT_CLIP_REL = "shofo_dualflare_v1/streams/dual/6876448689582279941/sent000"
DEFAULT_PRETRAINED_REL = "grid/gh50/flare/checkpoint_51_800000.pt"
DEFAULT_OFFICIAL_REL = "flare_native_01/checkpoint_last.pt"


class ServingError(RuntimeError):
    """A serving-path precondition failed (fail closed)."""


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(array) -> str:
    """Deterministic digest: dtype + shape + C-order bytes.

    The same scheme is used for the raw ``uint8`` clip array and for the
    ``float32`` encoder output, so a const-vs-real comparison is a byte
    comparison.  The scheme is recorded in the receipt.
    """
    import numpy as np

    a = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(a.dtype).encode("utf-8"))
    digest.update(b"\x00")
    digest.update(str(tuple(a.shape)).encode("utf-8"))
    digest.update(b"\x00")
    digest.update(a.tobytes())
    return digest.hexdigest()


ARRAY_DIGEST_SCHEME = "sha256(dtype + 0x00 + shape + 0x00 + C-order bytes)"


def resolve_models_dir(explicit: str | Path | None = None) -> Path:
    raw = explicit or os.environ.get("FLARE_MODELS_DIR") or DEFAULT_MODELS_DIR
    return Path(raw).expanduser().resolve()


def resolve_checkpoint(
    explicit: str | Path | None = None,
    *,
    models_dir: str | Path | None = None,
) -> Path:
    if explicit:
        return Path(explicit).expanduser().resolve()
    env = os.environ.get("FLARE_CPU_PERF_CHECKPOINT") or os.environ.get(
        "FLARE_OFFICIAL_CHECKPOINT")
    if env:
        return Path(env).expanduser().resolve()
    return resolve_models_dir(models_dir) / DEFAULT_OFFICIAL_REL


def resolve_pretrained(
    explicit: str | Path | None = None,
    *,
    models_dir: str | Path | None = None,
) -> Path:
    if explicit:
        return Path(explicit).expanduser().resolve()
    env = os.environ.get("FLARE_PRETRAINED_CHECKPOINT")
    if env:
        return Path(env).expanduser().resolve()
    return resolve_models_dir(models_dir) / DEFAULT_PRETRAINED_REL


def resolve_clip(
    explicit: str | Path | None = None,
    *,
    models_dir: str | Path | None = None,
) -> Path:
    if explicit:
        return Path(explicit).expanduser().resolve()
    env = os.environ.get("FLARE_CPU_PERF_CLIP")
    if env:
        return Path(env).expanduser().resolve()
    return resolve_models_dir(models_dir) / DEFAULT_CLIP_REL


def asset_ref(path: str | Path, models_dir: str | Path | None = None) -> str:
    """Render a private path as a logical ``$FLARE_MODELS_DIR/...`` alias."""
    resolved = Path(path).expanduser().resolve()
    root = resolve_models_dir(models_dir)
    try:
        return "$FLARE_MODELS_DIR/" + resolved.relative_to(root).as_posix()
    except ValueError:
        try:
            return "$GRID_FLARE_SRC/" + resolved.relative_to(REPO_ROOT).as_posix()
        except ValueError:
            return resolved.as_posix()


# --------------------------------------------------------------------------- #
# interpreter selection (torch lives in the project's private venv)
# --------------------------------------------------------------------------- #
def torch_importable() -> bool:
    try:
        import torch  # noqa: F401
    except Exception:  # noqa: BLE001 - any import failure means "no torch here"
        return False
    return True


def resolve_flare_python() -> tuple[Path, str]:
    """Return ``(interpreter, source)``; fail closed if none exists."""
    env = os.environ.get("FLARE_PYTHON")
    candidates: list[tuple[str, str]] = []
    if env:
        candidates.append((env, "FLARE_PYTHON"))
    candidates.append((str(DEFAULT_MODELS_DIR / "fr03_env" / "bin" / "python"),
                       "default"))
    for raw, source in candidates:
        path = Path(raw).expanduser()
        if path.is_file():
            # Do NOT resolve(): the venv's ``bin/python`` is a symlink to the
            # base interpreter, and resolving it loses the venv (and torch).
            return path.absolute(), source
    raise ServingError(
        "no-torch-interpreter: set FLARE_PYTHON to a torch-capable interpreter"
    )


def ensure_torch_interpreter(script: str | Path, argv: list[str]) -> None:
    """Re-exec ``script`` under ``FLARE_PYTHON`` when this interpreter has no torch.

    ``tools/check_cpu_perf.py`` is documented as ``python3 tools/...`` in the
    task's acceptance criteria, while torch is installed only in the private
    project venv.  Re-exec keeps that literal command working and records the
    interpreter that actually ran the measurement.
    """
    if torch_importable():
        return
    if os.environ.get("_FX09_REEXEC") == "1":
        raise ServingError(
            "torch-unavailable-after-reexec: FLARE_PYTHON cannot import torch"
        )
    python, _source = resolve_flare_python()
    env = os.environ.copy()
    env["_FX09_REEXEC"] = "1"
    target = str(Path(script).resolve())
    os.execve(str(python), [str(python), target, *argv], env)


# --------------------------------------------------------------------------- #
# pinned runtime build (single source of truth: tools/flare_native_runtime.py)
# --------------------------------------------------------------------------- #
def load_native_runtime_module():
    """Load ``tools/flare_native_runtime.py`` as a private module."""
    for path in (str(REPO_ROOT), str(REPO_ROOT / "tools")):
        if path not in sys.path:
            sys.path.insert(0, path)
    module_path = REPO_ROOT / "tools" / "flare_native_runtime.py"
    if not module_path.is_file():
        raise ServingError(f"native-runtime-missing:{module_path}")
    spec = importlib.util.spec_from_file_location(
        "fx09_flare_native_runtime", module_path)
    if spec is None or spec.loader is None:
        raise ServingError(f"native-runtime-unloadable:{module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def build_runtime(
    *,
    models_dir: str | Path,
    checkpoint: str | Path,
    pretrained: str | Path,
):
    """Build ``(encoder, decoder, dictionary, cfg, receipt)`` from this checkout."""
    models_dir = Path(models_dir).expanduser().resolve()
    checkpoint = Path(checkpoint).expanduser().resolve()
    pretrained = Path(pretrained).expanduser().resolve()
    module = load_native_runtime_module()
    # The pinned runtime reads these module globals; point them at the caller's
    # assets instead of copying or editing the module.
    module.PRIVATE_ROOT = models_dir
    module.OFFICIAL_CKPT = checkpoint
    module.PRETRAINED_CKPT = pretrained
    module.STREAMS_ROOT = models_dir / "shofo_dualflare_v1" / "streams" / "dual"
    if not checkpoint.is_file():
        raise ServingError(f"checkpoint-missing:{checkpoint}")
    if not pretrained.is_file():
        raise ServingError(f"pretrained-missing:{pretrained}")
    enc, dec, dictionary, cfg, runtime_receipt = module._build_runtime()
    receipt = dict(runtime_receipt)
    receipt.update({
        "checkpoint_ref": asset_ref(checkpoint, models_dir),
        "checkpoint_file": str(checkpoint),
        "checkpoint_file_sha256": sha256_file(checkpoint),
        "pretrained_ref": asset_ref(pretrained, models_dir),
        "pretrained_file": str(pretrained),
        "pretrained_file_sha256": sha256_file(pretrained),
        "pinned_runtime_module": str(
            (REPO_ROOT / "tools" / "flare_native_runtime.py").relative_to(REPO_ROOT)),
    })
    return enc, dec, dictionary, cfg, receipt, module


def load_clip_frames(path: str | Path):
    """Load a real clip's official 88x88 lip stream (``uint8 [T,88,88]``)."""
    import numpy as np

    clip_dir = Path(path).expanduser().resolve()
    streams = clip_dir / "streams.npz"
    if not streams.is_file():
        raise ServingError(f"clip-missing:{streams}")
    data = np.load(streams, allow_pickle=False)
    if "lip88_official" not in data:
        raise ServingError(f"clip-missing-lip88_official:{streams}")
    frames = np.ascontiguousarray(data["lip88_official"])
    if frames.dtype != np.uint8 or frames.ndim != 3 or frames.shape[1:] != (88, 88):
        raise ServingError(
            f"clip-shape-invalid:{frames.dtype}:{frames.shape}")
    return frames, streams


def frontend88(frames):
    """Official 88x88 frontend: /255, (x - 0.421) / 0.165, float32."""
    import numpy as np

    a = np.asarray(frames)
    if a.dtype != np.uint8 or a.ndim != 3 or a.shape[1:] != (88, 88):
        raise ServingError(f"frontend-input-invalid:{a.dtype}:{a.shape}")
    x = a.astype(np.float32) * np.float32(1.0 / 255.0)
    x = (x - np.float32(0.421)) / np.float32(0.165)
    return np.ascontiguousarray(x, dtype=np.float32)


def determinism_self_check_frames(n_frames: int = DETERMINISM_SELF_CHECK_FRAMES):
    """Deterministic synthetic ``[n,88,88] uint8`` ramp (no RNG)."""
    import numpy as np

    grid = np.arange(n_frames * 88 * 88, dtype=np.uint64)
    mixed = (grid * np.uint64(2654435761)) >> np.uint64(13)
    return (mixed & np.uint64(0xFF)).astype(np.uint8).reshape(n_frames, 88, 88)


# --------------------------------------------------------------------------- #
# optimization 1: zero-face constant
# --------------------------------------------------------------------------- #
def install_zero_face_constant(
    enc,
    *,
    device,
    T0: int = ZERO_FACE_T0,
    min_T: int = ZERO_FACE_MIN_T,
) -> dict[str, Any]:
    """Materialise the A3 all-zero face front-end output once and patch the branch.

    The constant is a plain attribute (not a parameter or buffer), so
    ``state_dict()`` stays byte-identical to the unpatched model.  Any non-zero
    face input takes the real branch; the constant is never silently reused.
    """
    import torch

    face_mod = enc.feature_extractor_video_face
    if getattr(face_mod, "_zero_face_installed", False):
        return dict(face_mod._zero_face_stats)

    param = next(enc.parameters())
    dtype = param.dtype
    torch_device = torch.device(device)
    zeros = torch.zeros(1, 1, T0, 88, 88, dtype=dtype, device=torch_device)
    with torch.no_grad():
        full = face_mod(zeros)
    expected = (1, int(enc.encoder_embed_dim), T0)
    if tuple(full.shape) != expected:
        raise ServingError(
            f"zero-face-shape:expected {expected}, got {tuple(full.shape)}")
    const = full[:, :, :1].contiguous()

    stats: dict[str, Any] = {
        "installed": True,
        "T0": int(T0),
        "min_T": int(min_T),
        "const_shape": list(const.shape),
        "dtype": str(const.dtype),
        "device": str(const.device),
        "const_sha256": array_sha256(const.detach().cpu().numpy()),
        "hits": 0,
        "fallbacks": 0,
        "fallback": False,
    }
    real_forward = face_mod.forward

    def _forward_const(x):
        try:
            T = int(x.shape[2])
            scalar_layout = int(x.shape[0]) == 1 and int(x.shape[1]) == 1
            if scalar_layout and T >= min_T and not bool(torch.count_nonzero(x)):
                stats["hits"] += 1
                return const.repeat(1, 1, T)
        except Exception:  # noqa: BLE001 - fail closed to the real branch
            pass
        stats["fallbacks"] += 1
        stats["fallback"] = True
        return real_forward(x)

    face_mod._zero_face_installed = True
    face_mod._zero_face_stats = stats
    face_mod._zero_face_const = const
    face_mod._zero_face_real_forward = real_forward
    face_mod._zero_face_const_forward = _forward_const
    face_mod.forward = _forward_const
    return stats


# --------------------------------------------------------------------------- #
# engine
# --------------------------------------------------------------------------- #
class ServingEngine:
    """Pinned FLARE encoder+decoder with the two exact serving optimizations."""

    def __init__(
        self,
        *,
        decode_variant: str = DEFAULT_DECODE_VARIANT,
        beam_size: int = 50,
        len_penalty: float = 1.0,
        threads: int = 8,
        device: str = "cpu",
        checkpoint: str | Path | None = None,
        pretrained: str | Path | None = None,
        models_dir: str | Path | None = None,
        enable_cache: bool = True,
        enable_zero_face: bool = True,
        seed: int = 0,
    ) -> None:
        if decode_variant not in DECODE_VARIANTS:
            raise ServingError(
                f"decode-variant-unknown:{decode_variant} "
                f"(expected one of {sorted(DECODE_VARIANTS)})")
        self.decode_variant = decode_variant
        self.decoder_version = DECODE_VARIANTS[decode_variant]["version"]
        self.beam_size = int(beam_size)
        self.len_penalty = float(len_penalty)
        self.threads = int(threads)
        self.device = str(device)
        self.seed = int(seed)
        self.enable_cache = bool(enable_cache)
        self.enable_zero_face = bool(enable_zero_face)
        self.models_dir = resolve_models_dir(models_dir)
        self.checkpoint = resolve_checkpoint(checkpoint, models_dir=self.models_dir)
        self.pretrained = resolve_pretrained(pretrained, models_dir=self.models_dir)

        self._enc = None
        self._dec = None
        self._dictionary = None
        self._beam_fn: Callable | None = None
        self._loaded = False
        self.receipt: dict[str, Any] = {}

        self._decode_cache: dict[str, Any] | None = None
        self._decode_cache_hits = 0
        self._decode_cache_misses = 0
        self._zero_face_stats: dict[str, Any] | None = None
        self._determinism_self_check: dict[str, Any] | None = None

    # -- lifecycle --------------------------------------------------------
    def load(self) -> "ServingEngine":
        import torch

        if self._loaded:
            return self
        if self.device != "cpu":
            raise ServingError(f"device-unsupported:{self.device} (CPU-only task)")
        torch.set_num_threads(self.threads)
        torch.manual_seed(self.seed)
        torch.set_grad_enabled(False)

        enc, dec, dictionary, cfg, runtime_receipt, _mod = build_runtime(
            models_dir=self.models_dir,
            checkpoint=self.checkpoint,
            pretrained=self.pretrained,
        )
        enc.eval()
        dec.eval()

        variant = DECODE_VARIANTS[self.decode_variant]
        try:
            variant_module = importlib.import_module(variant["module"])
        except Exception as exc:  # noqa: BLE001
            raise ServingError(
                f"decode-variant-import-failed:{self.decode_variant}:{exc}") from exc
        beam_fn = getattr(variant_module, variant["function"])
        variant_source = Path(variant_module.__file__).resolve()

        self._enc, self._dec, self._dictionary = enc, dec, dictionary
        self._beam_fn = beam_fn
        self.receipt = {
            "schema": SCHEMA,
            "decode_variant": self.decode_variant,
            "decoder_version": self.decoder_version,
            "decoder_source": str(variant_source.relative_to(REPO_ROOT)),
            "decoder_source_sha256": sha256_file(variant_source),
            "beam_size": self.beam_size,
            "len_penalty": self.len_penalty,
            "threads": self.threads,
            "torch_num_threads": int(torch.get_num_threads()),
            "device": self.device,
            "seed": self.seed,
            "python": sys.version.split()[0],
            "interpreter": sys.executable,
            "torch_version": torch.__version__,
            "runtime": runtime_receipt,
        }
        # Always materialise the constant; the flag only selects which forward
        # the face module uses, so the checker can toggle both semantics.
        self._zero_face_stats = install_zero_face_constant(enc, device=self.device)
        self.receipt["zero_face_constant"] = dict(self._zero_face_stats)
        # Mark loaded before the self-check: ``_encode`` refuses unloaded engines.
        self._loaded = True
        try:
            self._determinism_self_check = self._run_determinism_self_check()
        except Exception:
            self._loaded = False
            raise
        self.receipt["determinism_self_check"] = dict(self._determinism_self_check)
        if not self._determinism_self_check["ok"]:
            self._loaded = False
            raise ServingError(
                "nondeterministic-decode: two consecutive decodes of the same "
                f"input disagree: {self._determinism_self_check['token_ids_sha256']}")
        return self

    def _run_determinism_self_check(self) -> dict[str, Any]:
        """Decode one deterministic input twice and require identical tokens."""
        import numpy as np

        frames = determinism_self_check_frames()
        shas: list[str] = []
        texts: list[str] = []
        for _ in range(2):
            pack, T = self._encode(frames)
            hyps = self._beam_fn(
                self._dec, pack, self._dictionary,
                beam_size=self.beam_size, max_len=T, len_penalty=self.len_penalty)
            token_ids = [int(t) for t in hyps[0]["tokens"].tolist()]
            shas.append(hashlib.sha256(
                np.asarray(token_ids, dtype=np.int64).tobytes()).hexdigest())
            texts.append(self.detokenize(token_ids))
        return {
            "ok": shas[0] == shas[1] and texts[0] == texts[1],
            "attempts": 2,
            "n_frames": int(frames.shape[0]),
            "token_ids_sha256": shas,
            "text_sha256": [hashlib.sha256(t.encode("utf-8")).hexdigest()
                            for t in texts],
            "input_sha256": array_sha256(frames),
        }

    # -- status / toggles -------------------------------------------------
    def status(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "loaded": self._loaded,
            "decode_variant": self.decode_variant,
            "decoder_version": self.decoder_version,
            "beam_size": self.beam_size,
            "len_penalty": self.len_penalty,
            "threads": self.threads,
            "device": self.device,
            "perf": self.perf_counters(),
            "receipt": self.receipt or None,
        }

    def perf_counters(self) -> dict[str, Any]:
        return {
            "enable_cache": self.enable_cache,
            "enable_zero_face": self.enable_zero_face,
            "decode_cache_hits": self._decode_cache_hits,
            "decode_cache_misses": self._decode_cache_misses,
            "zero_face": dict(self._zero_face_stats) if self._zero_face_stats else None,
            "determinism_self_check": (
                dict(self._determinism_self_check)
                if self._determinism_self_check else None),
        }

    def clear_decode_cache(self) -> None:
        self._decode_cache = None

    def reset_zero_face_stats(self) -> None:
        if self._zero_face_stats is not None:
            self._zero_face_stats["fallback"] = False

    def set_optimizations(
        self,
        *,
        cache: bool | None = None,
        zero_face: bool | None = None,
    ) -> dict[str, Any]:
        """Toggle the optimizations; never changes a decoded byte."""
        if cache is not None:
            self.enable_cache = bool(cache)
            if not self.enable_cache:
                self.clear_decode_cache()
        if zero_face is not None:
            self.enable_zero_face = bool(zero_face)
            face_mod = getattr(self._enc, "feature_extractor_video_face", None)
            if face_mod is not None and getattr(face_mod, "_zero_face_installed", False):
                face_mod.forward = (
                    face_mod._zero_face_const_forward if self.enable_zero_face
                    else face_mod._zero_face_real_forward)
        return self.perf_counters()

    # -- input + encode ---------------------------------------------------
    @staticmethod
    def validate_frames(frames) -> None:
        import numpy as np

        if not isinstance(frames, np.ndarray):
            raise ServingError(f"frames-not-ndarray:{type(frames).__name__}")
        if frames.dtype != np.uint8 or frames.ndim != 3 or frames.shape[1:] != (88, 88):
            raise ServingError(
                f"frames-invalid:{frames.dtype}:{frames.shape} (expected uint8 [T,88,88])")
        if frames.shape[0] < 1:
            raise ServingError("frames-empty")

    def input_sha256(self, frames) -> str:
        self.validate_frames(frames)
        return array_sha256(frames)

    def engine_input_sha256(self, frames) -> str:
        """Digest of the float32 tensor actually fed to the encoder."""
        self.validate_frames(frames)
        return array_sha256(frontend88(frames))

    def _encode(self, frames):
        """Validate + run the encoder once; return ``(pack, T)``."""
        import torch

        self.validate_frames(frames)
        if not self._loaded:
            raise ServingError("engine-not-loaded")
        lip_np = frontend88(frames)
        face_np = lip_np.copy()
        face_np[...] = 0.0
        T = int(lip_np.shape[0])
        torch_device = torch.device(self.device)
        lip = torch.from_numpy(lip_np)[None, None].to(torch_device)
        face = torch.from_numpy(face_np)[None, None].to(torch_device)
        source = {
            "audio": None,
            "video": (face, lip),
            "face_lip_mask": (
                torch.ones(1, dtype=torch.bool, device=torch_device),
                torch.ones(1, dtype=torch.bool, device=torch_device),
            ),
        }
        padding_mask = torch.zeros(1, T, dtype=torch.bool, device=torch_device)
        with torch.no_grad():
            enc_out, enc_pad = self._enc.extract_finetune(
                source, padding_mask=padding_mask, mask=False)
            pack = {"encoder_out": enc_out, "padding_mask": enc_pad}
        return pack, T

    def encode_only(self, frames):
        """Public encoder-only helper (used by the zero-face equivalence check)."""
        return self._encode(frames)

    # -- single-slot decode cache ----------------------------------------
    def decode_cache_key(
        self,
        frames,
        beam_size: int | None = None,
        *,
        len_penalty: float | None = None,
        device: str | None = None,
        decoder_version: str | None = None,
    ) -> tuple:
        """Public view of every input that can change the decoded bytes."""
        self.validate_frames(frames)
        return (
            array_sha256(frames),
            int(self.beam_size if beam_size is None else beam_size),
            float(self.len_penalty if len_penalty is None else len_penalty),
            self.device if device is None else str(device),
            self.decoder_version if decoder_version is None else str(decoder_version),
        )

    def _decode_cached(self, frames, beam_size: int):
        """Return ``(pack, hyps, T)`` decoding at most once for one input."""
        self.validate_frames(frames)
        if not self._loaded:
            raise ServingError("engine-not-loaded")
        key = self.decode_cache_key(frames, beam_size)
        if self.enable_cache:
            cached = self._decode_cache
            if cached is not None and cached["key"] == key:
                self._decode_cache_hits += 1
                return cached["pack"], cached["hyps"], cached["T"]

        import torch

        pack, T = self._encode(frames)
        with torch.no_grad():
            hyps = self._beam_fn(
                self._dec, pack, self._dictionary,
                beam_size=int(beam_size), max_len=T,
                len_penalty=self.len_penalty)
        if self.enable_cache:
            self._decode_cache = {"key": key, "pack": pack, "hyps": hyps, "T": T}
            self._decode_cache_misses += 1
        return pack, hyps, T

    # -- public transcribe paths -----------------------------------------
    def detokenize(self, token_ids) -> str:
        from flare_ext.decode_legacy import decode_token_ids_to_text

        return decode_token_ids_to_text(list(token_ids), self._dictionary)

    @staticmethod
    def _norm_text(text: str) -> str:
        return " ".join(str(text).lower().split())

    def _token_sha(self, token_ids) -> str:
        import numpy as np

        return hashlib.sha256(
            np.asarray(token_ids, dtype=np.int64).tobytes()).hexdigest()

    def transcribe(self, frames) -> dict[str, Any]:
        _pack, hyps, T = self._decode_cached(frames, self.beam_size)
        best = hyps[0]
        token_ids = [int(t) for t in best["tokens"].tolist()]
        return {
            "text": self.detokenize(token_ids),
            "token_ids": token_ids,
            "token_ids_sha256": self._token_sha(token_ids),
            "score": float(best["score"]),
            "n_frames": T,
            "input_sha256": self.input_sha256(frames),
            "engine_input_sha256": self.engine_input_sha256(frames),
            "decode_variant": self.decode_variant,
            "decoder_version": self.decoder_version,
            "beam_size": self.beam_size,
            "len_penalty": self.len_penalty,
            "checkpoint_sha256": PINNED_CHECKPOINT_SHA256,
        }

    def transcribe_with_confidence(self, frames) -> dict[str, Any]:
        """Native decode plus teacher-forced per-token confidence.

        The native ``text``/``token_ids`` are exactly the beam-search output
        ``transcribe`` returns.  With the cache disabled (pre-optimization
        semantics) the teacher-forced forward re-encodes the frames; with the
        cache enabled it reuses the shared decode pack.
        """
        import math

        import torch

        pack, hyps, T = self._decode_cached(frames, self.beam_size)
        best = hyps[0]
        token_ids = [int(t) for t in best["tokens"].tolist()]
        if not token_ids:
            raise ServingError("confidence-unavailable: beam search produced no ids")
        if not self.enable_cache:
            pack, T_enc = self._encode(frames)
            if T_enc != T:
                raise ServingError(
                    f"confidence-unavailable: encoder frames {T_enc} != {T}")
        eos = int(self._dictionary.eos())
        prev = [eos] + token_ids[:-1]
        device = pack["encoder_out"].device
        with torch.no_grad():
            prev_tensor = torch.tensor([prev], dtype=torch.long, device=device)
            logits, _ = self._dec(prev_tensor, pack)
            logsm = torch.log_softmax(logits.float(), dim=-1)[0]
            gathered = logsm.gather(
                1, torch.tensor(token_ids, dtype=torch.long,
                                device=device).unsqueeze(1)).squeeze(1)
            logprobs = [float(v) for v in gathered.detach().cpu().tolist()]

        symbols = getattr(self._dictionary, "symbols", None) or []
        tokens: list[dict[str, Any]] = []
        for index, (token_id, logprob) in enumerate(zip(token_ids, logprobs)):
            piece = ""
            if token_id not in (0, 1, 2) and 0 <= token_id < len(symbols):
                piece = str(symbols[token_id])
            frame = int(round(index * T / max(1, len(token_ids))))
            confidence = float(math.exp(logprob)) if math.isfinite(logprob) else float("nan")
            if not math.isfinite(logprob) or not math.isfinite(confidence):
                raise ServingError("confidence-unavailable: non-finite logprob")
            tokens.append({
                "index": index,
                "id": token_id,
                "frame": frame,
                "piece": piece,
                "logprob": logprob,
                "confidence": confidence,
                "confidence_source": "teacher_forced_native_token_logprob",
            })
        return {
            "text": self.detokenize(token_ids),
            "token_ids": token_ids,
            "token_ids_sha256": self._token_sha(token_ids),
            "tokens": tokens,
            "confidence": [t["confidence"] for t in tokens],
            "confidence_source": "teacher_forced_native_token_logprob",
            "score": float(best["score"]),
            "n_frames": T,
            "input_sha256": self.input_sha256(frames),
            "decode_variant": self.decode_variant,
            "decoder_version": self.decoder_version,
            "beam_size": self.beam_size,
            "len_penalty": self.len_penalty,
        }

    def transcribe_k50(self, frames, *, k: int | None = None) -> dict[str, Any]:
        """Native decode plus read-only K-hypothesis statistics."""
        beam = self.beam_size if k is None else int(k)
        _pack, hyps, T = self._decode_cached(frames, beam)
        best = hyps[0]
        token_ids = [int(t) for t in best["tokens"].tolist()]
        text = self.detokenize(token_ids)
        scores = [float(h["score"]) for h in hyps]
        texts = [self.detokenize([int(t) for t in h["tokens"].tolist()])
                 for h in hyps]
        best_norm = self._norm_text(text)
        consensus = (sum(1 for t in texts if self._norm_text(t) == best_norm)
                     / len(texts)) if texts else 0.0
        margin = (scores[0] - scores[1]) if len(scores) > 1 else None
        return {
            "text": text,
            "token_ids": token_ids,
            "token_ids_sha256": self._token_sha(token_ids),
            "score": float(best["score"]),
            "n_frames": T,
            "input_sha256": self.input_sha256(frames),
            "decode_variant": self.decode_variant,
            "decoder_version": self.decoder_version,
            "beam_size": beam,
            "len_penalty": self.len_penalty,
            "k50": {
                "n_hyps": len(hyps),
                "beam_size": beam,
                "best_score": scores[0] if scores else None,
                "score_margin": margin,
                "consensus_top1_text_fraction": consensus,
                "hyps_scores": scores,
                "hyps_texts": texts,
                "consensus_definition": (
                    "fraction of the retained hyps whose whitespace-normalised "
                    "detokenised text equals the top-1 detokenised text"),
            },
        }
