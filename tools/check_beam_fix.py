#!/usr/bin/env python3
"""FX-08 -- executable coverage for the two pinned FLARE native beam-search defects.

FLARE-BEAM-01 diagnosed two coupled defects of ``native_decode.beam_search`` for
``beam >= 2`` and FLARE-BEAM-02 produced the additive, versioned fix
``FLARE_BEAM_REORDER_FIX_V1``:

1. the per-beam incremental K/V caches are reordered through the fairseq base
   **no-op** ``reorder_incremental_state`` instead of
   ``reorder_incremental_state_scripting``;
2. the encoder output, which ``AVHubert.extract_finetune`` returns as
   ``[B, T, C]``, is broadcast with ``repeat(1, K, 1)`` as if it were fairseq
   ``[T, B, C]``, so for ``K > 1`` cross-attention reads a garbled
   ``[1, K*T, C]`` tensor.

Four fail-closed arms:

* ``--provenance`` -- SHA-verify the two pinned falcon sources and the three
  falcon evidence JSONs, confirm the two local migration targets are
  byte-identical to their pins, and prove no falcon artifact was copied into
  this repository.
* ``--tiny``       -- build a deterministic tiny decoder from scratch and sweep
  ``K = 1, 2, 5, 15, 50`` for legacy / reorder-only / encoder-only / complete;
  every top hypothesis is re-scored cache-free (``incremental_state=None``).
* ``--real``       -- the same residual check on the SHA-pinned official
  checkpoint and one real clip supplied by environment variables.
* ``--mutations``  -- every named forgery must be rejected by the *same*
  verifier the positive arms use.

Genuine runtime readings only: no CER/WER claim, no training, no GPU runtime.
``python3`` without torch re-execs the arm under a torch-capable interpreter
(``FLARE_PYTHON`` when set, otherwise a recorded discovery); the original
invocation is recorded in the receipt.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = Path(__file__).resolve().parent
for _path in (str(REPO_ROOT), str(TOOLS_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from beam_variant_cli import _tiny_decoder  # noqa: E402  (tools dir on sys.path)

TASK_ID = "FX-08"
SCHEMA = "flare-ext-beam-defect-evidence/v1"

# Provenance pins.  The three falcon evidence SHAs are the FLARE-BEAM-01/02/03
# receipts; they are verified by SHA only and are NOT re-measured here.
PIN_LEGACY = "ffc156c0dc10906b2a4c88b2fa1014b84a039d701c0d85ebd7ede79318316686"
PIN_FIXED = "51101728ccb68a19428c8ee0f95775d1c6bdc8661cd35c07fca42600e67004b3"
CHECKPOINT_SHA = "fe8c8ecab633bd4e3e490924e2bc917420b4d18d7309a5cd612902ccc842853b"
FALCON_SOURCE_RELS = {
    "experiments_weak_voice/grid_h50_skill/colab/flare_runtime/native_decode.py": PIN_LEGACY,
    "experiments_weak_voice/grid_h50_skill/colab/flare_runtime/native_decode_fixed_v1.py": PIN_FIXED,
}
FALCON_EVIDENCE_RELS = {
    "experiments_weak_voice/grid_h50_skill/evidence/FLARE_BEAM_01_DIAGNOSIS.json":
        "02dff09b6fd52ae3bd0803a88e37c14918cffab7f4a0d43940f795ba373c885d",
    "experiments_weak_voice/grid_h50_skill/evidence/FLARE_BEAM_02_BUGFIX.json":
        "53faa6587fc022a054b6ae7e3cec59e98a25622c7f23aaa95bf67c107d472dae",
    "experiments_weak_voice/grid_h50_skill/evidence/FLARE_BEAM_03_PAIRED_EVAL.json":
        "9fec81b11b8422ffa9daefebea408fa497872b0fe108f6e758b38e4a3e6ecd5f",
}
# The two sanctioned migration targets: byte-identical to the falcon sources.
LOCAL_SOURCES = {
    "flare_ext/decode.py": PIN_FIXED,
    "flare_ext/decode_legacy.py": PIN_LEGACY,
}
SANCTIONED_LOCAL_COPIES = frozenset(LOCAL_SOURCES)

BEAM_SWEEP = (1, 2, 5, 15, 50)
LEGACY_MIN_TOL = 1e-3      # legacy residual must be STRICTLY greater
FIXED_MAX_TOL = 1e-4       # complete fixed residual must be AT OR BELOW
K1_SCORE_TOL = 1e-9
TINY_SEED = 1234
TINY_T = 12

VARIANT_CONFIG = {
    "legacy": {"incremental_reorder": "legacy", "encoder_layout": "legacy",
               "call": "pinned-legacy"},
    "reorder_only": {"incremental_reorder": "scripting", "encoder_layout": "legacy",
                     "call": "beam_search"},
    "encoder_only": {"incremental_reorder": "legacy", "encoder_layout": "b2t",
                     "call": "beam_search"},
    "complete": {"incremental_reorder": "scripting", "encoder_layout": "b2t",
                 "call": "beam_search"},
}

TORCH_REEXEC_ENV = "FLARE_BEAM_TORCH_REEXEC"
TORCH_REEXEC_REASON_ENV = "FLARE_BEAM_TORCH_REEXEC_REASON"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_json(value) -> str:
    return sha256_text(json.dumps(value, sort_keys=True, separators=(",", ":")))


# --------------------------------------------------------------------------- #
# interpreter resolution (plain ``python3`` has no torch on this host)
# --------------------------------------------------------------------------- #
def _in_process_has_torch() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except Exception:
        return False


def _python_imports_torch(python: str) -> bool:
    try:
        proc = subprocess.run([python, "-c", "import torch"],
                              capture_output=True, text=True, timeout=180)
    except Exception:
        return False
    return proc.returncode == 0


def _default_models_dir() -> Path:
    raw = os.environ.get("FLARE_MODELS_DIR")
    if raw:
        return Path(raw).expanduser()
    return Path(os.environ.get("FLARE_MODELS_DIR", str(Path.home() / "flare-models"))).expanduser()


def _candidate_interpreters():
    out = []
    explicit = os.environ.get("FLARE_PYTHON")
    if explicit:
        out.append((explicit, "FLARE_PYTHON"))
    models = _default_models_dir()
    for name in ("fr03_env/bin/python", "fr04_env/bin/python", "avctx_demo_env/bin/python"):
        out.append((str(models / name), "$FLARE_MODELS_DIR/" + name))
    try:
        for path in sorted(models.glob("*/bin/python")):
            out.append((str(path), "$FLARE_MODELS_DIR/" + path.parent.parent.name + "/bin/python"))
    except Exception:
        pass
    return out


def resolve_torch_python():
    if _in_process_has_torch():
        return sys.executable, "in-process"
    seen = set()
    for candidate, reason in _candidate_interpreters():
        if candidate in seen:
            continue
        seen.add(candidate)
        if os.path.isfile(candidate) and _python_imports_torch(candidate):
            return candidate, reason
    return None, None


def maybe_reexec(argv):
    """Re-exec a torch arm under a torch-capable interpreter; returns only on failure."""
    if _in_process_has_torch():
        return
    python, reason = resolve_torch_python()
    if not python:
        print("check_beam_fix: no torch-capable interpreter found "
              "(set FLARE_PYTHON or FLARE_MODELS_DIR)", file=sys.stderr)
        raise SystemExit(2)
    env = os.environ.copy()
    env[TORCH_REEXEC_ENV] = sys.executable
    env[TORCH_REEXEC_REASON_ENV] = str(reason)
    os.execve(python, [python, str(Path(__file__).resolve()), *argv], env)


def _torch_interpreter_receipt(threads: int) -> dict:
    import torch
    explicit = bool(os.environ.get("FLARE_PYTHON"))
    return {
        # Private interpreter paths stay behind env references, never absolute.
        "torch_python_ref": ("$FLARE_PYTHON" if explicit else
                             os.environ.get(TORCH_REEXEC_REASON_ENV, "in-process")),
        "invoked_by": os.environ.get(TORCH_REEXEC_ENV, "in-process"),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "threads": threads,
        "device": "cpu",
    }


# --------------------------------------------------------------------------- #
# provenance arm
# --------------------------------------------------------------------------- #
def _resolve_check_path(ref: str, falcon_root):
    if not ref:
        return None
    if ref.startswith("$FLARE_FALCON_ROOT/"):
        root = falcon_root or os.environ.get("FLARE_FALCON_ROOT")
        if not root:
            return None
        return Path(root) / ref[len("$FLARE_FALCON_ROOT/"):]
    path = Path(ref)
    return path if path.is_absolute() else REPO_ROOT / path


def _verify_sha_entries(checks: dict, falcon_root=None):
    """Re-hash every recorded check; a mismatch is a rejection. Shared by the
    positive provenance arm and the forged-SHA mutation."""
    reasons = []
    for name, entry in (checks or {}).items():
        if not isinstance(entry, dict):
            reasons.append(f"{name}:malformed-entry")
            continue
        path = _resolve_check_path(entry.get("path"), falcon_root)
        if path is None:
            reasons.append(f"{name}:path-unresolved")
            continue
        if not path.is_file():
            reasons.append(f"{name}:missing")
            continue
        actual = sha256_file(path)
        expected = entry.get("expected_sha256")
        if actual != expected:
            reasons.append(f"{name}:sha-mismatch:{actual}!={expected}")
    return reasons


def _iter_repo_files():
    skip_dirs = {".git", "__pycache__", ".pytest_cache", ".mypy_cache",
                 "node_modules", ".quay"}
    for root, dirs, files in os.walk(REPO_ROOT):
        dirs[:] = [d for d in dirs if d not in skip_dirs]
        for name in files:
            path = Path(root) / name
            try:
                if path.stat().st_size > 64 * 1024 * 1024:
                    continue
            except OSError:
                continue
            yield path


def _scan_falcon_copies():
    """List repo files (outside the sanctioned migration targets) whose bytes
    equal any falcon source or evidence SHA."""
    falcon_shas = set(FALCON_SOURCE_RELS.values()) | set(FALCON_EVIDENCE_RELS.values())
    copies = []
    for path in _iter_repo_files():
        rel = path.relative_to(REPO_ROOT).as_posix()
        if rel in SANCTIONED_LOCAL_COPIES:
            continue
        try:
            if sha256_file(path) in falcon_shas:
                copies.append(rel)
        except OSError:
            continue
    return sorted(copies)


def collect_provenance(falcon_root: Path):
    checks = {}
    for rel, expected in FALCON_SOURCE_RELS.items():
        path = falcon_root / rel
        checks["falcon/source/" + rel] = {
            "path": "$FLARE_FALCON_ROOT/" + rel,
            "expected_sha256": expected,
            "actual_sha256": sha256_file(path) if path.is_file() else None,
        }
    for rel, expected in FALCON_EVIDENCE_RELS.items():
        path = falcon_root / rel
        checks["falcon/evidence/" + rel] = {
            "path": "$FLARE_FALCON_ROOT/" + rel,
            "expected_sha256": expected,
            "actual_sha256": sha256_file(path) if path.is_file() else None,
        }
    for rel, expected in LOCAL_SOURCES.items():
        path = REPO_ROOT / rel
        checks["local/" + rel] = {
            "path": rel,
            "expected_sha256": expected,
            "actual_sha256": sha256_file(path) if path.is_file() else None,
        }
    copies = _scan_falcon_copies()
    payload = {
        "falcon_root": "$FLARE_FALCON_ROOT",
        "falcon_root_present": True,
        "checks": checks,
        "artifact_copies": copies,
        "no_falcon_artifact_copied": not copies,
        "sanctioned_local_migration_targets": sorted(SANCTIONED_LOCAL_COPIES),
        "note": "falcon evidence SHAs are verified, not re-measured; only local "
                "decode.py/decode_legacy.py are byte-identical by design (FX-02).",
    }
    reasons = verify_provenance(payload, falcon_root)
    return payload, reasons


def verify_provenance(payload: dict, falcon_root=None):
    reasons = list(_verify_sha_entries(payload.get("checks") or {}, falcon_root))
    checks = payload.get("checks") or {}
    expected_names = (
        {"falcon/source/" + rel for rel in FALCON_SOURCE_RELS}
        | {"falcon/evidence/" + rel for rel in FALCON_EVIDENCE_RELS}
        | {"local/" + rel for rel in LOCAL_SOURCES}
    )
    missing = sorted(expected_names - set(checks))
    if missing:
        reasons.append("missing-sha-checks:" + ",".join(missing))
    if payload.get("no_falcon_artifact_copied") is not True:
        reasons.append("falcon-artifact-copied")
    if payload.get("artifact_copies"):
        reasons.append("falcon-artifact-copy-list:" + ",".join(payload["artifact_copies"]))
    return reasons


# --------------------------------------------------------------------------- #
# shared decode helpers
# --------------------------------------------------------------------------- #
def _state_sha(decoder) -> str:
    """Hash the *parameters* that determine behaviour.

    ``SinusoidalPositionalEmbedding`` keeps an uninitialised ``_float_tensor``
    buffer in ``state_dict``; hashing buffers would make two identical builds
    differ by garbage bytes, so only named parameters are hashed.
    """
    digest = hashlib.sha256()
    for key, value in sorted(decoder.named_parameters()):
        digest.update(key.encode("utf-8"))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def teacher_force_score(decoder, encoder_out: dict, dictionary, token_ids,
                        *, len_penalty: float = 1.0) -> dict:
    """Cache-free (``incremental_state=None``) full-prefix re-scoring at bsz=1.

    ``encoder_out["encoder_out"]`` is the raw runtime ``[B, T, C]`` tensor.  At
    ``B == 1`` that flattening is the same as fairseq ``[T, 1, C]``, so this is
    the true single-sequence conditioning (it is exactly the reference the
    legacy bag-of-defects drifts away from).
    """
    import torch
    toks = [int(token) for token in token_ids]
    if not toks:
        return {"length": 0, "total_logprob": 0.0, "true_score": 0.0,
                "per_token_logprob": []}
    target = torch.tensor([toks], dtype=torch.long)
    prefix = torch.cat([torch.full((1, 1), dictionary.eos(), dtype=torch.long),
                        target[:, :-1]], dim=1)
    enc1 = {"encoder_out": encoder_out["encoder_out"],
            "padding_mask": encoder_out["padding_mask"]}
    with torch.no_grad():
        logits, _ = decoder(prefix, enc1, None)
    logp = torch.log_softmax(logits.float(), dim=-1)
    per = logp.gather(2, target.unsqueeze(-1)).squeeze(-1)[0]
    total = float(per.sum())
    length = len(toks)
    return {"length": length, "total_logprob": total,
            "true_score": total / (length ** len_penalty),
            "per_token_logprob": [float(v) for v in per]}


def _run_beam(decoder, encoder_out, dictionary, beam_size, cfg, max_len):
    from flare_ext import decode as FD

    if cfg["call"] == "pinned-legacy":
        hypotheses = FD.legacy_beam_search(
            decoder, encoder_out, dictionary,
            beam_size=beam_size, max_len=max_len, len_penalty=1.0)
    else:
        hypotheses = FD.beam_search(
            decoder, encoder_out, dictionary,
            beam_size=beam_size, max_len=max_len, len_penalty=1.0,
            incremental_reorder=cfg["incremental_reorder"],
            encoder_layout=cfg["encoder_layout"])
    top = hypotheses[0]
    token_ids = [int(token) for token in top["tokens"].tolist()]
    forced = teacher_force_score(decoder, encoder_out, dictionary, token_ids)
    reported = float(top["score"])
    return {
        "beam_size": int(beam_size),
        "n_hypotheses": len(hypotheses),
        "reported_score": reported,
        "teacher_forced_score": forced["true_score"],
        "absdiff": abs(forced["true_score"] - reported),
        "length": len(token_ids),
        "teacher_forced_length": forced["length"],
        "ends_with_eos": bool(token_ids and token_ids[-1] == dictionary.eos()),
        "token_ids": token_ids,
        "token_ids_sha256": sha256_json(token_ids),
        "hypothesis_sha256": sha256_text(dictionary.string(top["tokens"])),
        "per_token_logprob_sha256": sha256_json(forced["per_token_logprob"]),
    }


def _cache_snapshot(decoder, incremental_state) -> dict:
    snap = {}
    for layer_index, layer in enumerate(getattr(decoder, "layers", [])):
        for kind, module in (("self", getattr(layer, "self_attn", None)),
                             ("cross", getattr(layer, "encoder_attn", None))):
            if module is None:
                continue
            try:
                buffer = module._get_input_buffer(incremental_state)
            except Exception:
                continue
            if not buffer:
                continue
            for key, value in buffer.items():
                if value is None:
                    continue
                snap[f"{layer_index}.{kind}.{key}"] = value.detach().clone()
    return snap


def _snapshot_max_diff(left: dict, right: dict) -> float:
    keys = set(left) | set(right)
    if not keys:
        return 0.0
    worst = 0.0
    for key in keys:
        if key not in left or key not in right:
            return float("inf")
        worst = max(worst, float((left[key] - right[key]).abs().max().item()))
    return worst


def direct_reorder(seed: int) -> dict:
    """Identity / inverse / legacy-no-op behaviour of the direct cache reorder."""
    import torch

    from flare_ext import native_decode as ND

    dictionary, decoder, encoder_out = _tiny_decoder(seed)
    beams = 3
    encoder_out_k = {
        "encoder_out": encoder_out["encoder_out"].transpose(0, 1).repeat(1, beams, 1),
        "padding_mask": encoder_out["padding_mask"].repeat(beams, 1),
    }
    tokens = torch.tensor([[dictionary.eos(), 11, 12, 13],
                           [dictionary.eos(), 21, 22, 23],
                           [dictionary.eos(), 31, 32, 33]], dtype=torch.long)
    incremental_states = [{}]
    for step in range(tokens.size(1)):
        ND.decoder_log_probs_last(decoder, tokens[:, : step + 1],
                                  encoder_out_k, incremental_states[0])

    snapshot = _cache_snapshot(decoder, incremental_states[0])

    def apply_scripting(order):
        decoder.reorder_incremental_state_scripting(
            incremental_states[0], torch.tensor(order, dtype=torch.long))
        return _cache_snapshot(decoder, incremental_states[0])

    after_identity = apply_scripting([0, 1, 2])
    identity_diff = _snapshot_max_diff(snapshot, after_identity)
    after_permutation = apply_scripting([2, 0, 1])
    permutation_diff = _snapshot_max_diff(snapshot, after_permutation)
    after_inverse = apply_scripting([1, 2, 0])
    inverse_diff = _snapshot_max_diff(snapshot, after_inverse)

    before_legacy = _cache_snapshot(decoder, incremental_states[0])
    decoder.reorder_incremental_state(
        incremental_states, torch.tensor([2, 0, 1], dtype=torch.long))
    after_legacy = _cache_snapshot(decoder, incremental_states[0])
    legacy_diff = _snapshot_max_diff(before_legacy, after_legacy)

    return {
        "n_batches": beams,
        "n_layers": len(getattr(decoder, "layers", [])),
        "n_cache_tensors": len(snapshot),
        "identity_diff": identity_diff,
        "permutation_diff": permutation_diff,
        "inverse_diff": inverse_diff,
        "legacy_diff": legacy_diff,
        "identity_noop": identity_diff == 0.0 and len(snapshot) > 0,
        "permutation_changed": permutation_diff > 0.0,
        "inverse_restores": inverse_diff <= 1e-6,
        "legacy_noop": legacy_diff == 0.0 and len(snapshot) > 0,
    }


def unknown_modes(seed: int) -> dict:
    from flare_ext import decode as FD

    dictionary, decoder, encoder_out = _tiny_decoder(seed)
    out = {}
    for field, kwargs in (
        ("incremental_reorder", {"incremental_reorder": "bogus"}),
        ("encoder_layout", {"encoder_layout": "bogus"}),
    ):
        try:
            FD.beam_search(decoder, encoder_out, dictionary,
                           beam_size=2, max_len=4, **kwargs)
        except FD.FlareNativeError as exc:
            out[field] = {"raised": True, "error_type": "FlareNativeError",
                          "message": str(exc)}
        except Exception as exc:  # pragma: no cover - wrong failure mode is a red
            out[field] = {"raised": False, "error_type": type(exc).__name__,
                          "message": str(exc)}
        else:
            out[field] = {"raised": False, "error_type": None, "message": None}

    proc = subprocess.run(
        [sys.executable, str(TOOLS_DIR / "beam_variant_cli.py"),
         "--decode-variant", "bogus"],
        capture_output=True, text=True, timeout=120)
    stderr_lines = [line for line in proc.stderr.strip().splitlines() if line]
    out["cli_bogus_exit_code"] = proc.returncode
    out["cli_bogus_stderr_tail"] = stderr_lines[-1] if stderr_lines else ""
    return out


def build_tiny_readings(seed: int = TINY_SEED) -> dict:
    import torch

    torch.set_num_threads(1)
    dictionary, decoder, encoder_out = _tiny_decoder(seed)
    _dictionary2, decoder2, _encoder2 = _tiny_decoder(seed)
    variants = {}
    for name, cfg in VARIANT_CONFIG.items():
        beams = [_run_beam(decoder, encoder_out, dictionary, k, cfg, TINY_T)
                 for k in BEAM_SWEEP]
        variants[name] = {
            "incremental_reorder": cfg["incremental_reorder"],
            "encoder_layout": cfg["encoder_layout"],
            "call": cfg["call"],
            "beams": beams,
            "residuals": {str(beam["beam_size"]): beam["absdiff"] for beam in beams},
        }

    legacy_k1 = variants["legacy"]["beams"][0]
    complete_k1 = variants["complete"]["beams"][0]
    k1_identical = (
        legacy_k1["token_ids"] == complete_k1["token_ids"]
        and abs(legacy_k1["reported_score"] - complete_k1["reported_score"]) <= K1_SCORE_TOL
    )

    payload = {
        "decoder": {"hidden": 8, "layers": 2, "heads": 2, "vocab": len(dictionary),
                    "T": TINY_T, "encoder_dim": 16, "seed": seed, "device": "cpu",
                    "encoder_layout_runtime": "B,T,C"},
        "decoder_state_sha256": _state_sha(decoder),
        "decoder_state_sha256_second_build": _state_sha(decoder2),
        "beam_sweep": list(BEAM_SWEEP),
        "variants": variants,
        "k1_identical": bool(k1_identical),
        "direct_reorder": direct_reorder(seed),
        "unknown_modes": unknown_modes(seed),
        "thresholds": _tiny_thresholds(variants, k1_identical),
        "interpreter": _torch_interpreter_receipt(threads=1),
    }
    return payload


def _variant_residual(variants: dict, name: str, beam_size: int):
    for beam in (variants.get(name) or {}).get("beams", []):
        if beam.get("beam_size") == beam_size:
            return beam.get("absdiff")
    return None


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _tiny_thresholds(variants: dict, k1_identical) -> dict:
    return {
        "legacy_gt_1e-3_k_ge_5": all(
            _is_number(_variant_residual(variants, "legacy", k))
            and _variant_residual(variants, "legacy", k) > LEGACY_MIN_TOL
            for k in (5, 15, 50)),
        "complete_le_1e-4_all_k": all(
            _is_number(_variant_residual(variants, "complete", k))
            and _variant_residual(variants, "complete", k) <= FIXED_MAX_TOL
            for k in BEAM_SWEEP),
        "reorder_only_retains_gt_1e-3_k_ge_5": any(
            _is_number(_variant_residual(variants, "reorder_only", k))
            and _variant_residual(variants, "reorder_only", k) > LEGACY_MIN_TOL
            for k in (5, 15, 50)),
        "encoder_only_retains_gt_1e-3_k_ge_5": any(
            _is_number(_variant_residual(variants, "encoder_only", k))
            and _variant_residual(variants, "encoder_only", k) > LEGACY_MIN_TOL
            for k in (5, 15, 50)),
        "k1_identical": bool(k1_identical),
    }


def verify_tiny(payload: dict):
    """The tiny arm's gate.  Mutations are judged by this same function."""
    reasons = []
    variants = payload.get("variants") or {}
    for name, cfg in VARIANT_CONFIG.items():
        variant = variants.get(name)
        if not isinstance(variant, dict):
            reasons.append(f"{name}:missing")
            continue
        if variant.get("incremental_reorder") != cfg["incremental_reorder"]:
            reasons.append(f"{name}:incremental_reorder!={cfg['incremental_reorder']}")
        if variant.get("encoder_layout") != cfg["encoder_layout"]:
            reasons.append(f"{name}:encoder_layout!={cfg['encoder_layout']}")
        beams = variant.get("beams") or []
        beam_sizes = sorted(beam.get("beam_size") for beam in beams
                            if isinstance(beam, dict))
        if beam_sizes != list(BEAM_SWEEP):
            reasons.append(f"{name}:beam-sweep:{beam_sizes}")
        for beam in beams:
            if not isinstance(beam, dict):
                reasons.append(f"{name}:malformed-beam")
                continue
            size = beam.get("beam_size")
            if beam.get("ends_with_eos") is not True:
                reasons.append(f"{name}:k{size}:no-eos")
            if beam.get("teacher_forced_length") != beam.get("length"):
                reasons.append(f"{name}:k{size}:length-mismatch")
            if not _is_number(beam.get("absdiff")):
                reasons.append(f"{name}:k{size}:missing-absdiff")
            for key in ("token_ids_sha256", "hypothesis_sha256"):
                if not isinstance(beam.get(key), str) or len(beam[key]) != 64:
                    reasons.append(f"{name}:k{size}:{key}")

    for k in (5, 15, 50):
        value = _variant_residual(variants, "legacy", k)
        if not (_is_number(value) and value > LEGACY_MIN_TOL):
            reasons.append(f"legacy:k{k}:residual-not-gt-1e-3:{value}")
    for k in BEAM_SWEEP:
        value = _variant_residual(variants, "complete", k)
        if not (_is_number(value) and value <= FIXED_MAX_TOL):
            reasons.append(f"complete:k{k}:residual-not-le-1e-4:{value}")
    for name in ("reorder_only", "encoder_only"):
        # "Retains its residual": the single-defect control still shows the
        # defect at beam >= 5.  A single beam size can coincide numerically, so
        # the control is judged over the K >= 5 sweep (per-K values are kept).
        retained = any(
            _is_number(_variant_residual(variants, name, k))
            and _variant_residual(variants, name, k) > LEGACY_MIN_TOL
            for k in (5, 15, 50))
        if not retained:
            reasons.append(f"{name}:control-residual-lost")

    legacy_k1 = next((b for b in (variants.get("legacy") or {}).get("beams", [])
                      if b.get("beam_size") == 1), None)
    complete_k1 = next((b for b in (variants.get("complete") or {}).get("beams", [])
                        if b.get("beam_size") == 1), None)
    if not legacy_k1 or not complete_k1:
        reasons.append("k1:missing")
    elif (legacy_k1.get("token_ids") != complete_k1.get("token_ids")
          or abs(float(legacy_k1.get("reported_score", 0.0))
                 - float(complete_k1.get("reported_score", 0.0))) > K1_SCORE_TOL):
        reasons.append("k1-not-identical")

    if payload.get("decoder_state_sha256") != payload.get("decoder_state_sha256_second_build"):
        reasons.append("tiny-decoder-not-deterministic")

    direct = payload.get("direct_reorder") or {}
    for key in ("identity_noop", "permutation_changed", "inverse_restores", "legacy_noop"):
        if direct.get(key) is not True:
            reasons.append(f"direct-reorder:{key}")

    modes = payload.get("unknown_modes") or {}
    for field in ("incremental_reorder", "encoder_layout"):
        entry = modes.get(field) or {}
        if entry.get("raised") is not True:
            reasons.append(f"unknown-{field.replace('_', '-')}-not-rejected")
    cli_exit = modes.get("cli_bogus_exit_code")
    if not (isinstance(cli_exit, int) and cli_exit != 0):
        reasons.append("cli-bogus-did-not-exit-nonzero")

    return reasons


# --------------------------------------------------------------------------- #
# real arm
# --------------------------------------------------------------------------- #
def _models_ref(path, models_root) -> str:
    try:
        relative = Path(path).resolve().relative_to(Path(models_root).resolve())
        return "$FLARE_MODELS_DIR/" + relative.as_posix()
    except (TypeError, ValueError):
        return "<external>/" + Path(path).name


PRETRAINED_SHA = "887b76fe0c043fee2a86af6e9b3a1a977f82160b7d90f95e6949cc55ecd765da"
PRETRAINED_REL = "grid/gh50/flare/checkpoint_51_800000.pt"
DICT_WRD_REL = "flare/data_demo/tsv_merge_face_lip_dataset/dict.wrd.txt"


def _frontend88(array) -> "object":
    """Existing-88 float32 frontend, same operation order as the pinned runtime."""
    import numpy as np

    a = np.asarray(array)
    if a.dtype != np.uint8 or a.ndim != 3 or a.shape[1:] != (88, 88):
        raise ValueError(f"frontend88-input-invalid:{a.dtype}:{a.shape}")
    x = a.astype(np.float32) * np.float32(1.0 / 255.0)
    x = (x - np.float32(0.421)) / np.float32(0.165)
    return np.ascontiguousarray(x, dtype=np.float32)


def _build_real_model(checkpoint_path: Path, models_root: Path):
    """Build the AVHubert encoder + native decoder, strict-loading both.

    Implemented locally from the committed ``flare_ext.runtime`` /
    ``flare_ext.native_decode`` API (the FX-04 *tool* is not on ``develop``);
    no fairseq import, no stub, no random-init decoder.
    """
    import torch

    from flare_ext import native_decode as ND
    from flare_ext import runtime as RT

    pretrained = Path(models_root).expanduser() / PRETRAINED_REL
    if not pretrained.is_file():
        raise FileNotFoundError(
            "pretrained-checkpoint-missing:$FLARE_MODELS_DIR/" + PRETRAINED_REL)

    official = RT._load_checkpoint_raw(checkpoint_path)
    fmodel = official["model"]
    fcfg = official.get("cfg") or {}
    encoder_state = {key[len("encoder.w2v_model."):]: value
                     for key, value in fmodel.items()
                     if key.startswith("encoder.w2v_model.")}
    decoder_state = {key[len("decoder."):]: value
                     for key, value in fmodel.items() if key.startswith("decoder.")}
    leftover = [key for key in fmodel
                if not key.startswith("encoder.") and not key.startswith("decoder.")]
    if leftover:
        raise ValueError(f"unexpected-top-level-keys:{leftover[:5]}")

    encoder_model, encoder_receipt = RT.load_frozen_model(
        REPO_ROOT, pretrained, expected_checkpoint_sha256=PRETRAINED_SHA)
    missing, unexpected = encoder_model.load_state_dict(encoder_state, strict=True)
    if len(missing) or len(unexpected):
        raise ValueError(f"encoder-strict-mismatch:{list(missing)[:5]}:{list(unexpected)[:5]}")
    encoder_model.eval()

    encoder_embed_dim = int(encoder_receipt.get("encoder_embed_dim") or 512)
    decoder_cfg = ND.build_decoder_args(dict(fcfg.get("model") or {}), encoder_embed_dim)
    dictionary = ND.FairseqDictionary.load(REPO_ROOT / DICT_WRD_REL)
    decoder = ND.build_decoder(decoder_cfg, dictionary)
    decoder_receipt = ND.load_decoder_state_strict(decoder, decoder_state)
    decoder.eval()

    receipt = {
        "torch_version": torch.__version__,
        "encoder_embed_dim": encoder_embed_dim,
        "decoder_config": vars(decoder_cfg),
        "encoder_strict_load": {"missing_count": 0, "unexpected_count": 0,
                                "state_tensors": len(encoder_state)},
        "decoder_strict_load": decoder_receipt,
    }
    return encoder_model, decoder, dictionary, receipt


def _encode_real_clip(encoder_model, clip_path: Path):
    import numpy as np
    import torch

    streams = np.load(clip_path / "streams.npz", allow_pickle=False)
    lip88 = _frontend88(streams["lip88_official"])
    face88 = _frontend88(streams["face88"])
    frames = int(lip88.shape[0])
    lip = torch.from_numpy(lip88[None, None, :, :, :])
    face = torch.from_numpy(face88[None, None, :, :, :])
    source = {
        "audio": None,
        "video": (face, lip),
        "face_lip_mask": (torch.ones(1, dtype=torch.bool),
                          torch.ones(1, dtype=torch.bool)),
    }
    padding_mask = torch.zeros(1, frames, dtype=torch.bool)
    with torch.no_grad():
        encoder_out, encoder_padding = encoder_model.extract_finetune(
            source, padding_mask=padding_mask, mask=False)
    return {"encoder_out": encoder_out, "padding_mask": encoder_padding}, frames


def run_real(clip, checkpoint):
    """Decode one real clip through legacy vs the complete fixed variant."""
    errors = []
    if not clip:
        errors.append("missing-FLARE_BEAM_CLIP")
    if not checkpoint:
        errors.append("missing-FLARE_BEAM_CHECKPOINT")
    if not os.environ.get("FLARE_PYTHON"):
        errors.append("missing-FLARE_PYTHON")
    models_root = os.environ.get("FLARE_MODELS_DIR")
    if not models_root:
        errors.append("missing-FLARE_MODELS_DIR")
    if errors:
        return None, errors

    clip_path = Path(clip).expanduser()
    checkpoint_path = Path(checkpoint).expanduser()
    if not clip_path.is_dir():
        errors.append("missing-clip-path:" + str(clip_path))
    elif not (clip_path / "streams.npz").is_file():
        errors.append("missing-clip-streams:" + str(clip_path / "streams.npz"))
    if not checkpoint_path.is_file():
        errors.append("missing-checkpoint-path:" + str(checkpoint_path))
    if errors:
        return None, errors

    checkpoint_sha = sha256_file(checkpoint_path)
    if checkpoint_sha != CHECKPOINT_SHA:
        errors.append(f"checkpoint-sha256-mismatch:{checkpoint_sha}")
        return None, errors

    import torch

    torch.set_num_threads(8)
    started = time.monotonic()
    try:
        encoder_model, decoder, dictionary, runtime_receipt = _build_real_model(
            checkpoint_path, Path(models_root))
        encoder_pack, frames = _encode_real_clip(encoder_model, clip_path)
    except Exception as exc:
        errors.append(f"real-runtime-error:{type(exc).__name__}:{exc}")
        return None, errors

    if int(frames) != 185:
        errors.append(f"clip-T!=185:{frames}")
        return None, errors

    variants = {}
    for name in ("legacy", "complete"):
        cfg = VARIANT_CONFIG[name]
        beams = [_run_beam(decoder, encoder_pack, dictionary, k, cfg, int(frames))
                 for k in BEAM_SWEEP]
        variants[name] = {
            "incremental_reorder": cfg["incremental_reorder"],
            "encoder_layout": cfg["encoder_layout"],
            "call": cfg["call"],
            "beams": beams,
            "residuals": {str(beam["beam_size"]): beam["absdiff"] for beam in beams},
        }

    legacy_k1 = variants["legacy"]["beams"][0]
    complete_k1 = variants["complete"]["beams"][0]
    k1_identical = (
        legacy_k1["token_ids"] == complete_k1["token_ids"]
        and abs(legacy_k1["reported_score"] - complete_k1["reported_score"]) <= K1_SCORE_TOL
    )
    payload = {
        "checkpoint": {
            "reference": _models_ref(checkpoint_path, models_root),
            "sha256": checkpoint_sha,
            "expected_sha256": CHECKPOINT_SHA,
        },
        "clip": {
            "reference": _models_ref(clip_path, models_root),
            "T": int(frames),
            "streams_npz_sha256": sha256_file(clip_path / "streams.npz"),
        },
        "interpreter": _torch_interpreter_receipt(threads=8),
        "runtime": {"decoder_strict_load": runtime_receipt.get("decoder_strict_load"),
                    "encoder_strict_load": runtime_receipt.get("encoder_strict_load")},
        "beam_sweep": list(BEAM_SWEEP),
        "variants": variants,
        "k1_identical": bool(k1_identical),
        "thresholds": _real_thresholds(variants, k1_identical),
        "encoder_out_layout": "B,T,C (AVHubert.extract_finetune)",
        "wall_seconds": round(time.monotonic() - started, 3),
        "note": "residual = |beam reported score - cache-free full-prefix "
                "teacher-forced score|; no CER/WER is computed or claimed.",
    }
    return payload, verify_real(payload)


def _real_thresholds(variants: dict, k1_identical) -> dict:
    return {
        "legacy_gt_1e-3_k_ge_5": all(
            _is_number(_variant_residual(variants, "legacy", k))
            and _variant_residual(variants, "legacy", k) > LEGACY_MIN_TOL
            for k in (5, 15, 50)),
        "complete_le_1e-4_all_k": all(
            _is_number(_variant_residual(variants, "complete", k))
            and _variant_residual(variants, "complete", k) <= FIXED_MAX_TOL
            for k in BEAM_SWEEP),
        "k1_identical": bool(k1_identical),
    }


def verify_real(payload: dict):
    reasons = []
    checkpoint = payload.get("checkpoint") or {}
    if checkpoint.get("sha256") != CHECKPOINT_SHA:
        reasons.append("checkpoint-sha256")
    clip = payload.get("clip") or {}
    if clip.get("T") != 185:
        reasons.append(f"clip-T!=185:{clip.get('T')}")
    if not isinstance(clip.get("streams_npz_sha256"), str):
        reasons.append("clip-streams-sha256-missing")
    variants = payload.get("variants") or {}
    for name in ("legacy", "complete"):
        variant = variants.get(name) or {}
        expected = VARIANT_CONFIG[name]
        if variant.get("incremental_reorder") != expected["incremental_reorder"]:
            reasons.append(f"{name}:incremental_reorder")
        if variant.get("encoder_layout") != expected["encoder_layout"]:
            reasons.append(f"{name}:encoder_layout")
        sizes = sorted(b.get("beam_size") for b in variant.get("beams", []))
        if sizes != list(BEAM_SWEEP):
            reasons.append(f"{name}:beam-sweep:{sizes}")
        for beam in variant.get("beams", []):
            if beam.get("ends_with_eos") is not True:
                reasons.append(f"{name}:k{beam.get('beam_size')}:no-eos")
            if beam.get("teacher_forced_length") != beam.get("length"):
                reasons.append(f"{name}:k{beam.get('beam_size')}:length-mismatch")
    for k in (5, 15, 50):
        value = _variant_residual(variants, "legacy", k)
        if not (_is_number(value) and value > LEGACY_MIN_TOL):
            reasons.append(f"legacy:k{k}:residual-not-gt-1e-3:{value}")
    for k in BEAM_SWEEP:
        value = _variant_residual(variants, "complete", k)
        if not (_is_number(value) and value <= FIXED_MAX_TOL):
            reasons.append(f"complete:k{k}:residual-not-le-1e-4:{value}")
    legacy_k1 = next((b for b in (variants.get("legacy") or {}).get("beams", [])
                      if b.get("beam_size") == 1), None)
    complete_k1 = next((b for b in (variants.get("complete") or {}).get("beams", [])
                        if b.get("beam_size") == 1), None)
    if not legacy_k1 or not complete_k1:
        reasons.append("k1:missing")
    elif (legacy_k1.get("token_ids") != complete_k1.get("token_ids")
          or abs(float(legacy_k1.get("reported_score", 0.0))
                 - float(complete_k1.get("reported_score", 0.0))) > K1_SCORE_TOL):
        reasons.append("k1-not-identical")
    return reasons


# --------------------------------------------------------------------------- #
# mutation arm
# --------------------------------------------------------------------------- #
def run_mutations(seed: int = TINY_SEED) -> dict:
    """Every named forgery must be rejected by the same verifiers used above."""
    tiny = build_tiny_readings(seed)
    baseline_reasons = verify_tiny(tiny)
    if baseline_reasons:
        return {"ok": False, "error": "baseline-not-clean-for-mutation",
                "baseline_reasons": baseline_reasons, "mutations": []}

    results = []

    def check(name, mutate):
        mutated = copy.deepcopy(tiny)
        mutate(mutated)
        reasons = verify_tiny(mutated)
        results.append({"name": name, "rejected": bool(reasons),
                        "first_reason": reasons[0] if reasons else None})

    def copy_variant(source):
        def mutate(payload):
            payload["variants"]["complete"] = copy.deepcopy(payload["variants"][source])
        return mutate

    check("legacy-equals-fixed forgery", copy_variant("legacy"))
    check("missing b2t layout",
          lambda p: p["variants"]["complete"].pop("encoder_layout", None))
    check("missing scripting reorder",
          lambda p: p["variants"]["complete"].pop("incremental_reorder", None))

    def change_k1_token(payload):
        beam = next(b for b in payload["variants"]["complete"]["beams"]
                    if b["beam_size"] == 1)
        beam["token_ids"] = list(beam["token_ids"])
        beam["token_ids"][0] = (beam["token_ids"][0] + 1) % 64

    check("K=1 token change", change_k1_token)
    check("reorder-only labelled complete", copy_variant("reorder_only"))
    check("encoder-only labelled complete", copy_variant("encoder_only"))

    # Forged evidence SHA: the positive control accepts the genuine SHA; the
    # forgery must be rejected by the very same re-hash verifier.
    handle = tempfile.NamedTemporaryFile(delete=False)
    try:
        handle.write(b"fx08-forged-evidence-sha\n")
        handle.close()
        genuine = sha256_file(Path(handle.name))
        good = _verify_sha_entries(
            {"forged-evidence": {"path": handle.name, "expected_sha256": genuine}})
        forged = _verify_sha_entries(
            {"forged-evidence": {"path": handle.name, "expected_sha256": "0" * 64}})
    finally:
        try:
            os.unlink(handle.name)
        except OSError:
            pass
    rejected = (not good) and any("sha-mismatch" in reason for reason in forged)
    results.append({"name": "forged evidence SHA", "rejected": bool(rejected),
                    "first_reason": forged[0] if forged else None,
                    "positive_control_reasons": good})

    return {"ok": all(item["rejected"] for item in results),
            "baseline_reasons": [], "mutations": results,
            "note": "each mutation is applied to a fresh copy of the genuine "
                    "tiny readings and judged by verify_tiny / _verify_sha_entries"}


# --------------------------------------------------------------------------- #
# evidence assembly
# --------------------------------------------------------------------------- #
CODE_ARTIFACTS = (
    "tools/beam_variant_cli.py",
    "tools/check_beam_fix.py",
    "tests/test_decode_beam.py",
    "flare_ext/decode.py",
    "flare_ext/decode_legacy.py",
)


def _code_artifact_shas() -> dict:
    out = {}
    for rel in CODE_ARTIFACTS:
        path = REPO_ROOT / rel
        out[rel] = sha256_file(path) if path.is_file() else None
    return out


def _argv_ref(argv) -> list:
    """Render argv with private roots behind env references (never absolute)."""
    roots = (("$FLARE_MODELS_DIR", os.environ.get("FLARE_MODELS_DIR")),
             ("$FLARE_FALCON_ROOT", os.environ.get("FLARE_FALCON_ROOT")))
    ref = ["<python>"]
    for item in argv:
        text = str(item)
        path = Path(text)
        if not path.is_absolute():
            ref.append(text)
            continue
        resolved = path.resolve()
        rendered = None
        for env_name, root in roots:
            if not root:
                continue
            try:
                rendered = env_name + "/" + resolved.relative_to(Path(root).resolve()).as_posix()
                break
            except (ValueError, OSError):
                continue
        if rendered is None:
            try:
                rendered = resolved.relative_to(REPO_ROOT).as_posix()
            except (ValueError, OSError):
                rendered = "<external>/" + path.name
        ref.append(rendered)
    return ref


def merge_write(out_path: Path, section: str, payload: dict, argv) -> None:
    document = {}
    if out_path.is_file():
        try:
            document = json.loads(out_path.read_text())
        except json.JSONDecodeError:
            document = {}
    document["schema"] = SCHEMA
    document["task"] = TASK_ID
    document.setdefault("commands", {})
    document["commands"][section] = {
        "argv": _argv_ref(argv),
        "exit_code": 0,
        "status": "pass",
        "recorded_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    document[section] = payload
    document["artifacts"] = _code_artifact_shas()
    document["claims"] = {
        "implementation_only": True,
        "training": False,
        "gpu_runtime_started": False,
        "cer_wer_or_performance_claim": False,
    }
    threads = 8 if section == "real" else 1
    document["resource_envelope"] = {
        "classification": "measured, not compliant",
        "processes": 1,
        "threads": threads,
        "sustained_cores_target": 32,
        "note": "single-process CPU implementation check; measured, not compliant "
                "with the sustained N x 8 >= 32-core envelope; no GPU runtime.",
    }
    document["provenance_pins"] = {
        "legacy_native_decode_sha256": PIN_LEGACY,
        "fixed_v1_native_decode_sha256": PIN_FIXED,
        "official_checkpoint_sha256": CHECKPOINT_SHA,
    }
    document["upstream_boundary"] = {
        "modifies_flare_or_flare_llm": False,
        "modifies_provenance_pinned_migration_targets": False,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = out_path.with_name(out_path.name + ".tmp")
    temporary.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, out_path)


# --------------------------------------------------------------------------- #
# entry point
# --------------------------------------------------------------------------- #
def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provenance", action="store_true")
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--real", action="store_true")
    parser.add_argument("--mutations", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--clip", default=None,
                        help="real clip dir (or $FLARE_BEAM_CLIP)")
    parser.add_argument("--checkpoint", default=None,
                        help="official checkpoint (or $FLARE_BEAM_CHECKPOINT)")
    parser.add_argument("--seed", type=int, default=TINY_SEED)
    parser.add_argument("--print-interpreter", action="store_true")
    return parser, parser.parse_args(argv)


def _emit(payload: dict) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True))


def main(argv=None) -> int:
    parser, args = _parse_args(argv)

    if args.print_interpreter:
        python, reason = resolve_torch_python()
        if not python:
            print("check_beam_fix: no torch-capable interpreter found", file=sys.stderr)
            return 2
        _emit({"torch_python": python, "reason": reason,
               "in_process": python == sys.executable})
        return 0

    selected = [name for name in ("provenance", "tiny", "real", "mutations")
                if getattr(args, name)]
    if len(selected) != 1:
        parser.error("select exactly one of --provenance/--tiny/--real/--mutations")
    arm = selected[0]
    if arm in ("tiny", "real", "mutations") and not _in_process_has_torch():
        print("check_beam_fix: this arm needs torch; run under a torch-capable "
              "interpreter (or set FLARE_PYTHON)", file=sys.stderr)
        return 2

    if arm == "provenance":
        root_env = os.environ.get("FLARE_FALCON_ROOT")
        if not root_env:
            print("check_beam_fix: missing FLARE_FALCON_ROOT", file=sys.stderr)
            return 2
        falcon_root = Path(root_env).expanduser()
        if not falcon_root.is_dir():
            print("check_beam_fix: FLARE_FALCON_ROOT is not a directory: "
                  "$FLARE_FALCON_ROOT", file=sys.stderr)
            return 2
        payload, reasons = collect_provenance(falcon_root)
        if reasons:
            _emit({"ok": False, "arm": arm, "reasons": reasons})
            return 1
        if args.out is not None:
            merge_write(args.out, arm, payload, argv if argv is not None else sys.argv[1:])
        _emit({"ok": True, "arm": arm, "checks": sorted(payload["checks"]),
               "no_falcon_artifact_copied": payload["no_falcon_artifact_copied"],
               "out": str(args.out) if args.out else None})
        return 0

    if arm == "tiny":
        payload = build_tiny_readings(args.seed)
        reasons = verify_tiny(payload)
        if reasons:
            _emit({"ok": False, "arm": arm, "reasons": reasons})
            return 1
        if args.out is not None:
            merge_write(args.out, arm, payload, argv if argv is not None else sys.argv[1:])
        _emit({"ok": True, "arm": arm,
               "legacy_residuals": payload["variants"]["legacy"]["residuals"],
               "complete_residuals": payload["variants"]["complete"]["residuals"],
               "reorder_only_residuals": payload["variants"]["reorder_only"]["residuals"],
               "encoder_only_residuals": payload["variants"]["encoder_only"]["residuals"],
               "thresholds": payload["thresholds"],
               "out": str(args.out) if args.out else None})
        return 0

    if arm == "real":
        clip = args.clip or os.environ.get("FLARE_BEAM_CLIP")
        checkpoint = args.checkpoint or os.environ.get("FLARE_BEAM_CHECKPOINT")
        payload, reasons = run_real(clip, checkpoint)
        if reasons:
            _emit({"ok": False, "arm": arm, "reasons": reasons})
            return 1
        if args.out is not None:
            merge_write(args.out, arm, payload, argv if argv is not None else sys.argv[1:])
        _emit({"ok": True, "arm": arm, "T": payload["clip"]["T"],
               "checkpoint_sha256": payload["checkpoint"]["sha256"],
               "legacy_residuals": payload["variants"]["legacy"]["residuals"],
               "complete_residuals": payload["variants"]["complete"]["residuals"],
               "thresholds": payload["thresholds"],
               "wall_seconds": payload["wall_seconds"],
               "out": str(args.out) if args.out else None})
        return 0

    result = run_mutations(args.seed)
    if not result.get("ok"):
        _emit({"ok": False, "arm": arm, **result})
        return 1
    if args.out is not None:
        merge_write(args.out, arm, result, argv if argv is not None else sys.argv[1:])
    _emit({"ok": True, "arm": arm, "mutations": result["mutations"],
           "out": str(args.out) if args.out else None})
    return 0


if __name__ == "__main__":
    _argv = sys.argv[1:]
    if (any(flag in _argv for flag in ("--tiny", "--real", "--mutations"))
            and "--print-interpreter" not in _argv):
        maybe_reexec(_argv)
    raise SystemExit(main(_argv))
