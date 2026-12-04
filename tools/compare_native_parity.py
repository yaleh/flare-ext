#!/usr/bin/env python3
"""Compare the Falcon anchor and the migrated runtime on one real dev clip.

Two decoding variants are supported, each executed independently on both sides
with identical real input arrays, the same SHA-verified checkpoints, the same
precision/thread settings and the same decode options:

``legacy``
    Falcon anchor: ``scripts/flare_native_runtime.py`` + the pinned
    ``flare_runtime.native_decode.beam_search``.  Migrated side:
    ``tools/flare_native_runtime.py`` + ``flare_runtime.native_decode``
    (``flare_ext.native_decode``).  A match here preserves the pinned behaviour;
    it is *not* evidence that the two FLARE-BEAM-01 defects are absent.

``fixed``
    Falcon anchor: ``colab/flare_runtime/native_decode_fixed_v1.py`` +
    ``beam_search_fixed_v1``.  Migrated side:
    ``flare_ext.decode.beam_search_fixed_v1``.  The receipt binds the fixed
    module SHA-256, the ``FLARE_BEAM_REORDER_FIX_V1`` version constant and the
    falcon ``FLARE_BEAM_02_BUGFIX.json`` evidence SHA-256.

The receipt (``--out``) is deterministic: no wall times, timestamps or absolute
paths.  Timing/environment is written separately to ``FX-04-config.json``.

``--check RECEIPT`` exits 0 only when both variants are present with their own
source and evidence bindings and the recorded fixed bindings verify.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PIN = "7c8f76c788a01f9270a3badfd2eeab45a979c44a"
CHECKPOINT_SHA = "fe8c8ecab633bd4e3e490924e2bc917420b4d18d7309a5cd612902ccc842853b"
PRETRAINED_SHA = "887b76fe0c043fee2a86af6e9b3a1a977f82160b7d90f95e6949cc55ecd765da"
FIXED_MODULE_SHA = "51101728ccb68a19428c8ee0f95775d1c6bdc8661cd35c07fca42600e67004b3"
FIXED_VERSION = "FLARE_BEAM_REORDER_FIX_V1"
FALCON_BUGFIX_SHA = "53faa6587fc022a054b6ae7e3cec59e98a25622c7f23aaa95bf67c107d472dae"

SKILL_REL = "experiments_weak_voice/grid_h50_skill"
ANCHOR_RUNTIME_REL = f"{SKILL_REL}/scripts/flare_native_runtime.py"
ANCHOR_FRONTEND_REL = f"{SKILL_REL}/colab/colab_dualflare_extract.py"
ANCHOR_LEGACY_MODULE_REL = f"{SKILL_REL}/colab/flare_runtime/native_decode.py"
ANCHOR_DECODE_LAYERS_REL = f"{SKILL_REL}/colab/flare_runtime/decode_layers.py"
ANCHOR_FIXED_MODULE_REL = f"{SKILL_REL}/colab/flare_runtime/native_decode_fixed_v1.py"
ANCHOR_BUGFIX_REL = f"{SKILL_REL}/evidence/FLARE_BEAM_02_BUGFIX.json"

MIGRATED_LEGACY_MODULES = (
    "tools/flare_native_runtime.py",
    "flare_ext/native_decode.py",
    "flare_ext/decode_legacy.py",
    "flare_ext/decode_layers.py",
    "flare_runtime/native_decode.py",
    "flare_runtime/runtime.py",
)
MIGRATED_FIXED_MODULE = "flare_ext/decode.py"

DECODE_COMPARE_KEYS = (
    "T",
    "token_ids",
    "token_ids_sha256",
    "hypothesis",
    "hypothesis_sha256",
    "hypothesis_normalised_chars_sha256",
    "clip_id",
    "route",
)
HEX64 = re.compile(r"^[0-9a-f]{64}$")

# --------------------------------------------------------------------------- #
# subprocess payloads (run with the pinned torch interpreter, isolated mode)
# --------------------------------------------------------------------------- #
LEGACY_ANCHOR_RUN = r'''
import json, sys, pathlib
root = pathlib.Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root / "experiments_weak_voice/grid_h50_skill/scripts"))
import flare_native_runtime as m
sys.path.insert(0, str(m.COLAB_DIR))
import colab_dualflare_extract as x
beam_size = int(sys.argv[2])
e = m.verify(beam_size=beam_size)
item = m._enumerate_dev_clips()[0]
z = m._load_streams(item["clip_dir"])
tensor = x.model_layout(x.frontend(z["lip88_official"], is96=False))
print(json.dumps({
    "decode": e["decode_smoke"],
    "input_tensor_sha256": x.sha256_array(tensor),
    "logits": e["logits"],
    "strict": {"encoder": e["runtime"]["encoder_strict_load"],
               "decoder": e["runtime"]["decoder_strict_load"]},
    "environment": {"python": e["runtime"]["python"],
                    "torch_version": e["runtime"]["torch_version"]},
}, sort_keys=True))
'''

LEGACY_MIGRATED_RUN = r'''
import json, sys, pathlib
root = pathlib.Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root / "tools"))
import flare_native_runtime as m
beam_size = int(sys.argv[2])
e = m.verify(beam_size=beam_size)
print(json.dumps({
    "decode": e["decode_smoke"],
    "input_tensor_sha256": e["decode_smoke"]["input_tensor_sha256"],
    "logits": e["logits"],
    "strict": {"encoder": e["runtime"]["encoder_strict_load"],
               "decoder": e["runtime"]["decoder_strict_load"]},
    "environment": {"python": e["runtime"]["python"],
                    "torch_version": e["runtime"]["torch_version"]},
}, sort_keys=True))
'''

# Shared body for the fixed variant: build the runtime, run the real 88x88
# frontend/encoder, beam-decode with the side's beam_search_fixed_v1, and
# compute the variant-independent teacher-forced logits receipt.
_FIXED_BODY = r'''
def _run_fixed(m, beam_search_fixed_v1, version_constant, array_sha):
    import hashlib
    import numpy as np
    import torch
    from flare_runtime import native_decode as ND

    beam_size = int(sys.argv[2])
    enc_model, decoder, dictionary, cfg, runtime_receipt = m._build_runtime()
    item = m._enumerate_dev_clips()[0]
    rec = item["record"]
    face, lip, T = m._frontend_and_layout(
        m._load_streams(item["clip_dir"]), "face88", "lip88_official")
    source = {
        "audio": None,
        "video": (face, lip),
        "face_lip_mask": (torch.ones(1, dtype=torch.bool),
                          torch.ones(1, dtype=torch.bool)),
    }
    padding_mask = torch.zeros(1, T, dtype=torch.bool)
    with torch.no_grad():
        enc_out, enc_pad = enc_model.extract_finetune(
            source, padding_mask=padding_mask, mask=False)
    enc_pack = {"encoder_out": enc_out, "padding_mask": enc_pad}
    hyps = beam_search_fixed_v1(
        decoder, enc_pack, dictionary, beam_size=beam_size,
        max_len=T, len_penalty=1.0)
    best = hyps[0]
    tok = best["tokens"]
    text = ND.decode_token_ids_to_text(tok, dictionary)
    norm = m._normalise_chars(text)
    logits = m._logits_receipt(
        enc_model, decoder, dictionary, item["clip_dir"], face_key="face88")
    print(json.dumps({
        "decode": {
            "T": int(T),
            "token_ids": [int(t) for t in tok.tolist()],
            "token_ids_sha256": hashlib.sha256(
                np.asarray(tok.tolist(), dtype=np.int64).tobytes()).hexdigest(),
            "hypothesis": text,
            "hypothesis_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "hypothesis_normalised_chars_sha256": hashlib.sha256(
                norm.encode("utf-8")).hexdigest(),
            "clip_id": rec.get("sentence_id"),
            "route": "A2_real_face_plus_official_lip",
            "score": float(best["score"]),
            "beam_size": beam_size,
        },
        "input_tensor_sha256": array_sha(lip.numpy()),
        "logits": logits,
        "strict": {"encoder": runtime_receipt["encoder_strict_load"],
                   "decoder": runtime_receipt["decoder_strict_load"]},
        "environment": {"python": runtime_receipt["python"],
                        "torch_version": runtime_receipt["torch_version"]},
        "version_constant": version_constant,
    }, sort_keys=True))
'''

FIXED_ANCHOR_RUN = r'''
import json, sys, pathlib
root = pathlib.Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root / "experiments_weak_voice/grid_h50_skill/scripts"))
import flare_native_runtime as m
sys.path.insert(0, str(m.COLAB_DIR))
import colab_dualflare_extract as x
from flare_runtime import native_decode_fixed_v1 as FIX
''' + _FIXED_BODY + '''
_run_fixed(m, FIX.beam_search_fixed_v1, FIX.FLARE_BEAM_REORDER_FIX_V1,
           x.sha256_array)
'''

FIXED_MIGRATED_RUN = r'''
import json, sys, pathlib
root = pathlib.Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root / "tools"))
import flare_native_runtime as m
from flare_ext.decode import beam_search_fixed_v1
from flare_ext.decode import FLARE_BEAM_REORDER_FIX_V1
from flare_ext.g01_roi import sha256_array
''' + _FIXED_BODY + '''
_run_fixed(m, beam_search_fixed_v1, FLARE_BEAM_REORDER_FIX_V1, sha256_array)
'''

RUNNER_VARIANT_CODE = {
    "legacy": {"anchor": LEGACY_ANCHOR_RUN, "migrated": LEGACY_MIGRATED_RUN},
    "fixed": {"anchor": FIXED_ANCHOR_RUN, "migrated": FIXED_MIGRATED_RUN},
}


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_tree(root: Path, rels) -> dict:
    out = {}
    for rel in rels:
        path = Path(root) / rel
        out[rel] = sha256_file(path) if path.is_file() else None
    return out


def compare(anchor: dict, migrated: dict) -> dict:
    """Fail-closed comparison of one side's readings against the other's."""
    reasons = []
    for key in DECODE_COMPARE_KEYS:
        if anchor["decode"].get(key) != migrated["decode"].get(key):
            reasons.append(f"decode-{key}-mismatch")
    if anchor.get("input_tensor_sha256") != migrated.get("input_tensor_sha256"):
        reasons.append("input-tensor-sha256-mismatch")
    if anchor["logits"].get("shape") != migrated["logits"].get("shape"):
        reasons.append("logits-shape-mismatch")
    if anchor["logits"].get("array_sha256") != migrated["logits"].get("array_sha256"):
        reasons.append("logits-sha256-mismatch")
    if anchor.get("strict") != migrated.get("strict"):
        reasons.append("strict-load-counts-mismatch")
    return {"identical": not reasons, "reasons": reasons}


def _run_side(python: Path, code: str, root_arg: Path, beam_size: int,
              env: dict, cwd: Path, label: str, timeout: int = 900) -> tuple:
    start = time.monotonic()
    proc = subprocess.run(
        [str(python), "-I", "-c", code, str(root_arg), str(beam_size)],
        env=env, cwd=str(cwd), text=True, capture_output=True, timeout=timeout)
    elapsed = round(time.monotonic() - start, 3)
    if proc.returncode:
        raise RuntimeError(
            f"{label}-failed(exit={proc.returncode}):{proc.stderr[-4000:]}")
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    if not lines:
        raise RuntimeError(f"{label}-empty-output")
    return json.loads(lines[-1]), elapsed


def _variant_receipt(variant: str, anchor: dict, migrated: dict,
                     anchor_binding: dict, migrated_binding: dict) -> dict:
    result = compare(anchor, migrated)
    decode = anchor["decode"]
    section = {
        "decode_variant": variant,
        "clip_id": decode.get("clip_id"),
        "route": decode.get("route"),
        "frames": decode.get("T"),
        "beam_size": decode.get("beam_size"),
        "checkpoint_sha256": CHECKPOINT_SHA,
        "pretrained_checkpoint_sha256": PRETRAINED_SHA,
        "input_tensor_sha256": anchor["input_tensor_sha256"],
        "token_ids": decode.get("token_ids"),
        "token_ids_sha256": decode.get("token_ids_sha256"),
        "text": decode.get("hypothesis"),
        "text_sha256": decode.get("hypothesis_sha256"),
        "text_normalised_chars_sha256": decode.get(
            "hypothesis_normalised_chars_sha256"),
        "tensor_sha256": anchor["logits"].get("array_sha256"),
        "tensor_shape": anchor["logits"].get("shape"),
        "encoder_strict_load": anchor["strict"].get("encoder"),
        "decoder_strict_load": anchor["strict"].get("decoder"),
        "anchor": anchor_binding,
        "migrated": migrated_binding,
        "comparison": result,
        "identical": bool(result["identical"]),
    }
    if variant == "fixed":
        section["fixed_module_sha256"] = anchor_binding["fixed_module_sha256"]
        section["version_constant"] = anchor_binding["version_constant"]
        section["falcon_evidence_sha256"] = anchor_binding["falcon_evidence_sha256"]
    return section


def build_bindings(variant: str, anchor_root: Path, repo_root: Path) -> tuple:
    anchor_files = {
        "runtime": ANCHOR_RUNTIME_REL,
        "frontend_helper": ANCHOR_FRONTEND_REL,
        "native_decode": ANCHOR_LEGACY_MODULE_REL,
        "decode_layers": ANCHOR_DECODE_LAYERS_REL,
        "fixed_module": ANCHOR_FIXED_MODULE_REL,
        "bugfix_evidence": ANCHOR_BUGFIX_REL,
    }
    anchor_sha = sha256_tree(anchor_root, anchor_files.values())
    migrated_sha = sha256_tree(repo_root, MIGRATED_LEGACY_MODULES)

    anchor_binding = {
        "source_root": "$FLARE_ANCHOR_SOURCE_ROOT",
        "source_sha256": {key: anchor_sha[rel] for key, rel in anchor_files.items()},
        "decode_entry": (
            "native_decode.beam_search" if variant == "legacy"
            else "native_decode_fixed_v1.beam_search_fixed_v1"),
    }
    migrated_binding = {
        "source_root": "$REPO_ROOT",
        "source_sha256": migrated_sha,
        "decode_entry": (
            "flare_runtime.native_decode.beam_search (flare_ext.native_decode)"
            if variant == "legacy" else "flare_ext.decode.beam_search_fixed_v1"),
    }
    if variant == "fixed":
        for binding in (anchor_binding, migrated_binding):
            binding["fixed_module_sha256"] = FIXED_MODULE_SHA
            binding["version_constant"] = FIXED_VERSION
        anchor_binding["falcon_evidence_sha256"] = FALCON_BUGFIX_SHA
        anchor_binding["falcon_evidence_path"] = (
            f"$FLARE_ANCHOR_SOURCE_ROOT/{ANCHOR_BUGFIX_REL}")
        anchor_binding["anchor_present"] = True
        anchor_binding["fixed_module_path"] = (
            f"$FLARE_ANCHOR_SOURCE_ROOT/{ANCHOR_FIXED_MODULE_REL}")
        migrated_binding["fixed_module_path"] = MIGRATED_FIXED_MODULE
    return anchor_binding, migrated_binding


# --------------------------------------------------------------------------- #
# receipt check
# --------------------------------------------------------------------------- #
def _has_readings(section: dict, name: str) -> list:
    errors = []
    decode = section.get("decode_variant")
    if decode != name:
        errors.append(f"{name}:decode-variant-mismatch")
    if section.get("checkpoint_sha256") != CHECKPOINT_SHA:
        errors.append(f"{name}:checkpoint-sha256-mismatch")
    if not HEX64.match(str(section.get("input_tensor_sha256") or "")):
        errors.append(f"{name}:input-tensor-sha256-missing")
    token_ids = section.get("token_ids")
    if not isinstance(token_ids, list) or not token_ids:
        errors.append(f"{name}:token-ids-missing")
    text = section.get("text")
    if not isinstance(text, str) or not text.strip():
        errors.append(f"{name}:text-missing")
    if not HEX64.match(str(section.get("text_sha256") or "")):
        errors.append(f"{name}:text-sha256-missing")
    if not HEX64.match(str(section.get("tensor_sha256") or "")):
        errors.append(f"{name}:tensor-sha256-missing")
    if section.get("identical") is not True:
        errors.append(f"{name}:not-identical")
    comparison = section.get("comparison") or {}
    if comparison.get("identical") is not True:
        errors.append(f"{name}:comparison-not-identical")
    return errors


def validate_receipt(receipt: dict, *, repo_root: Path = ROOT,
                     anchor_source_root: Path | None = None) -> list:
    """Return a list of validation errors (empty list == receipt is valid)."""
    errors = []
    if receipt.get("schema") != "flare-ext-native-parity/v2":
        errors.append("schema-mismatch")
    if receipt.get("upstream_pin") != PIN:
        errors.append("upstream-pin-mismatch")

    variants = receipt.get("variants") or {}
    for name in ("legacy", "fixed"):
        if name not in variants:
            errors.append(f"missing-variant:{name}")
    if errors:
        return errors

    legacy = variants["legacy"]
    fixed = variants["fixed"]
    errors.extend(_has_readings(legacy, "legacy"))
    errors.extend(_has_readings(fixed, "fixed"))

    # Legacy must carry its own anchor and migrated source bindings.
    legacy_anchor = legacy.get("anchor") or {}
    legacy_migrated = legacy.get("migrated") or {}
    if not (legacy_anchor.get("source_sha256") or {}).get("runtime"):
        errors.append("legacy:missing-anchor-runtime-binding")
    if not (legacy_anchor.get("source_sha256") or {}).get("native_decode"):
        errors.append("legacy:missing-anchor-legacy-module-binding")
    if not (legacy_migrated.get("source_sha256") or {}).get(
            "flare_ext/native_decode.py"):
        errors.append("legacy:missing-migrated-source-binding")

    # Fixed must carry the versioned fix + falcon evidence bindings.
    fixed_anchor = fixed.get("anchor") or {}
    fixed_migrated = fixed.get("migrated") or {}
    if fixed_anchor.get("fixed_module_sha256") != FIXED_MODULE_SHA:
        errors.append("fixed:anchor-fixed-module-sha-mismatch")
    if fixed_migrated.get("fixed_module_sha256") != FIXED_MODULE_SHA:
        errors.append("fixed:migrated-fixed-module-sha-mismatch")
    if fixed_anchor.get("version_constant") != FIXED_VERSION:
        errors.append("fixed:anchor-version-constant-mismatch")
    if fixed_migrated.get("version_constant") != FIXED_VERSION:
        errors.append("fixed:migrated-version-constant-mismatch")
    if fixed_anchor.get("falcon_evidence_sha256") != FALCON_BUGFIX_SHA:
        errors.append("fixed:falcon-evidence-sha-mismatch")
    if fixed_anchor.get("anchor_present") is not True:
        errors.append("fixed:anchor-missing")
    if fixed.get("falcon_evidence_sha256") != FALCON_BUGFIX_SHA:
        errors.append("fixed:top-level-falcon-evidence-sha-mismatch")
    if fixed.get("version_constant") != FIXED_VERSION:
        errors.append("fixed:top-level-version-constant-mismatch")

    # Bindings must still match the files on disk.
    current_fixed = sha256_tree(repo_root, (MIGRATED_FIXED_MODULE,))[
        MIGRATED_FIXED_MODULE]
    if current_fixed != fixed_migrated.get("fixed_module_sha256"):
        errors.append("fixed:fixed-module-sha-mismatch")
    current_legacy = sha256_tree(repo_root, MIGRATED_LEGACY_MODULES)
    recorded_legacy = legacy_migrated.get("source_sha256") or {}
    for rel, current in current_legacy.items():
        if recorded_legacy.get(rel) != current:
            errors.append(f"legacy:migrated-source-sha-mismatch:{rel}")

    if anchor_source_root is not None:
        anchor_root = Path(anchor_source_root)
        rec_anchor = (legacy_anchor.get("source_sha256") or {})
        for rel, expected in sha256_tree(
                anchor_root, (ANCHOR_RUNTIME_REL, ANCHOR_FRONTEND_REL)
        ).items():
            key = "runtime" if rel == ANCHOR_RUNTIME_REL else "frontend_helper"
            if rec_anchor.get(key) != expected:
                errors.append(f"legacy:anchor-source-sha-mismatch:{key}")
        if sha256_file(anchor_root / ANCHOR_FIXED_MODULE_REL) != FIXED_MODULE_SHA:
            errors.append("fixed:anchor-fixed-module-file-sha-mismatch")
        if sha256_file(anchor_root / ANCHOR_BUGFIX_REL) != FALCON_BUGFIX_SHA:
            errors.append("fixed:falcon-evidence-file-sha-mismatch")
    return errors


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def _load_receipt(path: Path) -> dict:
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise SystemExit(f"receipt is not a JSON object: {path}")
    return data


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")


def _config_path(out: Path) -> Path:
    name = "FX-04-config.json"
    return out.parent / name


def run_variant(variant: str, anchor_root: Path, python: Path, beam_size: int,
                out: Path) -> dict:
    repo_root = ROOT
    if not (anchor_root / ANCHOR_RUNTIME_REL).is_file():
        raise SystemExit(
            "anchor source tree must contain the provenance-pinned runtime: "
            f"{ANCHOR_RUNTIME_REL}")
    if variant == "fixed":
        for rel in (ANCHOR_FIXED_MODULE_REL, ANCHOR_BUGFIX_REL):
            if not (anchor_root / rel).is_file():
                raise SystemExit(f"fixed anchor missing: {rel}")

    env = os.environ.copy()
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[key] = "8"
    env["PYTHONHASHSEED"] = "0"
    env.setdefault("FLARE_MODELS_DIR", str(Path.home() / "work" / "flare-models"))

    code = RUNNER_VARIANT_CODE[variant]
    anchor, anchor_wall = _run_side(
        python, code["anchor"], anchor_root, beam_size, env,
        anchor_root, f"{variant}-anchor")
    migrated, migrated_wall = _run_side(
        python, code["migrated"], repo_root, beam_size, env,
        repo_root, f"{variant}-migrated")

    anchor_binding, migrated_binding = build_bindings(
        variant, anchor_root, repo_root)
    section = _variant_receipt(
        variant, anchor, migrated, anchor_binding, migrated_binding)

    receipt = _load_receipt(out)
    if receipt and receipt.get("schema") not in (None,
                                                 "flare-ext-native-parity/v2"):
        raise SystemExit(
            f"refusing to overwrite receipt with foreign schema: {out}")
    receipt.setdefault("schema", "flare-ext-native-parity/v2")
    receipt["task"] = "FX-04"
    receipt["upstream_pin"] = PIN
    receipt["threads"] = 8
    receipt["beam_size"] = beam_size
    receipt.setdefault("variants", {})[variant] = section
    _write_json(out, receipt)

    config = _load_receipt(_config_path(out))
    config.setdefault("schema", "flare-ext-native-parity-config/v1")
    config["task"] = "FX-04"
    config.setdefault("runs", {})[variant] = {
        "decode_variant": variant,
        "anchor_wall_seconds": anchor_wall,
        "migrated_wall_seconds": migrated_wall,
        "python": "$FLARE_PYTHON",
        "anchor_source_root": "$FLARE_ANCHOR_SOURCE_ROOT",
        "threads": 8,
        "beam_size": beam_size,
        "environment": {
            "anchor": anchor.get("environment"),
            "migrated": migrated.get("environment"),
        },
        "commands": {
            "anchor": (
                "$FLARE_PYTHON -I -c <inline: Falcon anchor runtime; real clip> "
                "$FLARE_ANCHOR_SOURCE_ROOT <beam_size>"),
            "migrated": (
                "$FLARE_PYTHON -I -c <inline: migrated runtime; real clip> "
                "$REPO_ROOT <beam_size>"),
            "comparator": (
                "python tools/compare_native_parity.py "
                "--decode-variant %s "
                "--anchor-source-root \"$FLARE_ANCHOR_SOURCE_ROOT\" "
                "--python \"$FLARE_PYTHON\" --beam-size %d "
                "--out docs/evidence/FX-04-parity.json" % (variant, beam_size)),
        },
        "resource_envelope": {
            "processes": 1,
            "threads": 8,
            "classification": (
                "implementation-only single-process smoke; "
                "measured, not compliant with the sustained >=32-core envelope"),
        },
    }
    _write_json(_config_path(out), config)

    print(json.dumps({
        "decode_variant": variant,
        "ok": section["identical"],
        "reasons": section["comparison"]["reasons"],
        "clip_id": section["clip_id"],
        "input_tensor_sha256": section["input_tensor_sha256"],
        "token_ids_sha256": section["token_ids_sha256"],
        "token_count": len(section["token_ids"] or []),
        "text_sha256": section["text_sha256"],
        "tensor_sha256": section["tensor_sha256"],
        "fixed_module_sha256": (
            section.get("fixed_module_sha256") if variant == "fixed" else None),
        "falcon_evidence_sha256": (
            section.get("falcon_evidence_sha256") if variant == "fixed" else None),
        "out": str(out),
        "receipt_sha256": sha256_file(out),
    }, sort_keys=True))
    return section


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decode-variant", choices=("legacy", "fixed"),
                        default="legacy")
    parser.add_argument("--anchor-source-root", type=Path,
                        default=os.environ.get("FLARE_ANCHOR_SOURCE_ROOT"))
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--beam-size", type=int, default=50)
    parser.add_argument("--out", type=Path,
                        default=ROOT / "docs/evidence/FX-04-parity.json")
    parser.add_argument("--check", type=Path, metavar="RECEIPT",
                        help="validate a receipt instead of executing")
    args = parser.parse_args(argv)

    if args.check is not None:
        receipt = _load_receipt(args.check)
        if not receipt:
            print(json.dumps({"ok": False,
                              "errors": [f"receipt-missing:{args.check}"]},
                             sort_keys=True))
            return 1
        anchor_root = (args.anchor_source_root
                       if args.anchor_source_root is not None else
                       (Path(os.environ["FLARE_ANCHOR_SOURCE_ROOT"])
                        if os.environ.get("FLARE_ANCHOR_SOURCE_ROOT") else None))
        errors = validate_receipt(
            receipt, repo_root=ROOT,
            anchor_source_root=Path(anchor_root) if anchor_root else None)
        print(json.dumps({"ok": not errors, "errors": errors,
                          "anchor_source_root_checked": anchor_root is not None,
                          "check": str(args.check)}, sort_keys=True))
        return 0 if not errors else 1

    if args.anchor_source_root is None:
        parser.error("--anchor-source-root is required (or set "
                     "$FLARE_ANCHOR_SOURCE_ROOT)")
    section = run_variant(args.decode_variant, Path(args.anchor_source_root),
                          Path(args.python), args.beam_size, Path(args.out))
    return 0 if section["identical"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
