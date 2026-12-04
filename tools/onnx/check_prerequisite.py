#!/usr/bin/env python3
"""FX-05 prerequisite gate — verify FX-04's real dual-variant parity receipt.

The FX-05 export/parity work is only valid if FX-04's *real* native decode
parity receipt verifies.  This checker is stdlib-only (it runs under the system
``python3``) and recomputes every digest it can from the receipt itself plus the
repository bytes:

* both ``legacy`` and ``fixed`` variants are present and ``comparison.identical``;
* each variant records non-empty token/text/tensor/input digests, and the
  token-id digest and text digest are **recomputed** from the recorded values;
* the checkpoint SHA is the pinned official checkpoint;
* the strict loads report zero missing/unexpected tensors and no stub/random
  init;
* the ``fixed`` variant binds ``FLARE_BEAM_REORDER_FIX_V1``, the pinned fixed
  module SHA and the pinned falcon bug-fix evidence SHA;
* the migrated source bindings match the bytes actually in this repository;
* when ``FLARE_ANCHOR_SOURCE_ROOT`` is set, the anchor source/evidence files are
  re-hashed too.

Evidence-name resolution
------------------------
The FX-05 task body names ``docs/evidence/FX-04.json``; FX-04's registered
receipt is ``docs/evidence/FX-04-parity.json``.  When the literal ``--evidence``
path does not exist *but is the task's canonical evidence location*
(``docs/evidence/<task>.json``), this checker resolves the task's parity receipt
(``docs/evidence/<task>-*.json``) *by schema*, refuses if the match is not
unique, and prints both the requested and the resolved path.  A path outside
the canonical evidence directory fails closed.  It never invents or rewrites
evidence.

Usage::

    python tools/onnx/check_prerequisite.py --task FX-04 \
        --evidence docs/evidence/FX-04.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[2]

UPSTREAM_PIN = "7c8f76c788a01f9270a3badfd2eeab45a979c44a"
CHECKPOINT_SHA = "fe8c8ecab633bd4e3e490924e2bc917420b4d18d7309a5cd612902ccc842853b"
FIXED_MODULE_SHA = "51101728ccb68a19428c8ee0f95775d1c6bdc8661cd35c07fca42600e67004b3"
FALCON_BUGFIX_SHA = "53faa6587fc022a054b6ae7e3cec59e98a25622c7f23aaa95bf67c107d472dae"
VERSION_CONSTANT = "FLARE_BEAM_REORDER_FIX_V1"

PARITY_SCHEMAS = {"flare-ext-native-parity/v2"}


class PrerequisiteError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def is_sha256(value: Any) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    return all(c in "0123456789abcdef" for c in value.lower())


def token_ids_sha256(token_ids: List[int]) -> str:
    """Match the native runtime: sha256(int64 little-endian token bytes)."""
    packed = struct.pack(f"<{len(token_ids)}q", *[int(t) for t in token_ids])
    return hashlib.sha256(packed).hexdigest()


def resolve_evidence(task: str, requested: Path) -> Dict[str, Any]:
    if requested.is_file():
        return {"requested": str(requested), "resolved": str(requested),
                "resolution": "literal"}
    evidence_dir = (REPO_ROOT / "docs" / "evidence").resolve()
    # Alias resolution is only for the task's *named canonical* evidence path
    # (``docs/evidence/<task>.json``), i.e. the FX-05 body's
    # ``docs/evidence/FX-04.json`` vs FX-04's registered
    # ``docs/evidence/FX-04-parity.json``.  A path anywhere else, or a task
    # with no matching receipt, fails closed.
    if requested.resolve().parent != evidence_dir:
        raise PrerequisiteError(
            f"prerequisite-evidence-missing:{requested}:not-in-canonical-evidence-dir")
    candidates: List[Path] = []
    for path in sorted(evidence_dir.glob(f"{task}-*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if payload.get("schema") in PARITY_SCHEMAS:
            candidates.append(path)
    if not candidates:
        raise PrerequisiteError(
            f"prerequisite-evidence-unresolved:requested={requested}:"
            f"no {task}-*.json with schema in {sorted(PARITY_SCHEMAS)}")
    if len(candidates) > 1:
        raise PrerequisiteError(
            "prerequisite-evidence-ambiguous:"
            + ",".join(str(p) for p in candidates))
    return {
        "requested": str(requested),
        "resolved": str(candidates[0]),
        "resolution": "canonical-task-receipt (literal path absent; unique schema match)",
    }


def _verify_variant(label: str, variant: Dict[str, Any], checks: List[str]) -> None:
    if variant.get("decode_variant") != label:
        raise PrerequisiteError(f"{label}:decode-variant-mismatch")
    if not (variant.get("comparison") or {}).get("identical"):
        raise PrerequisiteError(f"{label}:comparison-not-identical")

    token_ids = variant.get("token_ids")
    if not isinstance(token_ids, list) or not token_ids:
        raise PrerequisiteError(f"{label}:token-ids-missing")
    if variant.get("token_ids_sha256") != token_ids_sha256(token_ids):
        raise PrerequisiteError(f"{label}:token-ids-sha256-mismatch")
    checks.append(f"{label}.token_ids_sha256")

    text = variant.get("text")
    if not isinstance(text, str) or not text:
        raise PrerequisiteError(f"{label}:text-missing")
    if variant.get("text_sha256") != hashlib.sha256(text.encode("utf-8")).hexdigest():
        raise PrerequisiteError(f"{label}:text-sha256-mismatch")
    checks.append(f"{label}.text_sha256")

    for key in ("tensor_sha256", "input_tensor_sha256", "checkpoint_sha256"):
        if not is_sha256(variant.get(key)):
            raise PrerequisiteError(f"{label}:{key}-missing-or-invalid")
        checks.append(f"{label}.{key}")
    if variant["checkpoint_sha256"] != CHECKPOINT_SHA:
        raise PrerequisiteError(f"{label}:checkpoint-sha-not-pinned")

    shape = variant.get("tensor_shape")
    if not (isinstance(shape, list) and len(shape) == 3 and shape[0] == 1):
        raise PrerequisiteError(f"{label}:tensor-shape-invalid:{shape}")

    enc = variant.get("encoder_strict_load") or {}
    if int(enc.get("missing_count", -1)) != 0 or int(enc.get("unexpected_count", -1)) != 0:
        raise PrerequisiteError(f"{label}:encoder-strict-load-not-clean")
    dec = variant.get("decoder_strict_load") or {}
    if int(dec.get("missing_count", -1)) != 0 or int(dec.get("unexpected_count", -1)) != 0:
        raise PrerequisiteError(f"{label}:decoder-strict-load-not-clean")
    if dec.get("stub") or dec.get("random_init"):
        raise PrerequisiteError(f"{label}:decoder-stub-or-random-init")
    checks.append(f"{label}.strict-loads")

    migrated = variant.get("migrated") or {}
    bindings = migrated.get("source_sha256") or {}
    if not bindings:
        raise PrerequisiteError(f"{label}:migrated-bindings-missing")
    for rel, expected in sorted(bindings.items()):
        path = REPO_ROOT / rel
        if not path.is_file():
            raise PrerequisiteError(f"{label}:migrated-binding-file-missing:{rel}")
        actual = sha256_file(path)
        if actual != expected:
            raise PrerequisiteError(
                f"{label}:migrated-binding-sha-mismatch:{rel}:"
                f"expected={expected}:actual={actual}")
    checks.append(f"{label}.migrated-source-bindings")


def verify_fx04(payload: Dict[str, Any], checks: List[str]) -> None:
    if payload.get("task") != "FX-04":
        raise PrerequisiteError(f"task-mismatch:{payload.get('task')}")
    if payload.get("schema") not in PARITY_SCHEMAS:
        raise PrerequisiteError(f"schema-not-parity-receipt:{payload.get('schema')}")
    if payload.get("upstream_pin") != UPSTREAM_PIN:
        raise PrerequisiteError(f"upstream-pin-mismatch:{payload.get('upstream_pin')}")
    checks.append("receipt.schema/task/pin")

    variants = payload.get("variants")
    if not isinstance(variants, dict) or not {"legacy", "fixed"} <= set(variants):
        raise PrerequisiteError("dual-variant-missing")
    checks.append("receipt.has-both-variants")
    _verify_variant("legacy", variants["legacy"], checks)
    _verify_variant("fixed", variants["fixed"], checks)

    fixed = variants["fixed"]
    if fixed.get("version_constant") != VERSION_CONSTANT:
        raise PrerequisiteError("fixed:version-constant-mismatch")
    if fixed.get("fixed_module_sha256") != FIXED_MODULE_SHA:
        raise PrerequisiteError("fixed:fixed-module-sha-mismatch")
    if fixed.get("falcon_evidence_sha256") != FALCON_BUGFIX_SHA:
        raise PrerequisiteError("fixed:falcon-evidence-sha-mismatch")
    anchor = fixed.get("anchor") or {}
    if anchor.get("version_constant") != VERSION_CONSTANT:
        raise PrerequisiteError("fixed:anchor-version-constant-mismatch")
    if anchor.get("fixed_module_sha256") != FIXED_MODULE_SHA:
        raise PrerequisiteError("fixed:anchor-fixed-module-sha-mismatch")
    checks.append("fixed.version-constant/fixed-module/falcon-evidence")

    source_root = os.environ.get("FLARE_ANCHOR_SOURCE_ROOT")
    if source_root:
        root = Path(source_root)
        for rel, expected in sorted((anchor.get("source_sha256") or {}).items()):
            # Anchor bindings are keyed by logical names; map them onto the
            # provenance-pinned anchor layout.
            logical = {
                "runtime": "experiments_weak_voice/grid_h50_skill/scripts/flare_native_runtime.py",
                "frontend_helper": "experiments_weak_voice/grid_h50_skill/colab/colab_dualflare_extract.py",
                "decode_layers": "experiments_weak_voice/grid_h50_skill/colab/flare_runtime/decode_layers.py",
                "native_decode": "experiments_weak_voice/grid_h50_skill/colab/flare_runtime/native_decode.py",
                "fixed_module": "experiments_weak_voice/grid_h50_skill/colab/flare_runtime/native_decode_fixed_v1.py",
                "bugfix_evidence": "experiments_weak_voice/grid_h50_skill/evidence/FLARE_BEAM_02_BUGFIX.json",
            }.get(rel)
            if logical is None:
                continue
            path = root / logical
            if not path.is_file():
                raise PrerequisiteError(f"anchor-binding-missing:{rel}:{path}")
            actual = sha256_file(path)
            if actual != expected:
                raise PrerequisiteError(
                    f"anchor-binding-sha-mismatch:{rel}:expected={expected}:actual={actual}")
        checks.append("anchor.source-bindings")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", required=True)
    ap.add_argument("--evidence", required=True)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    requested = Path(args.evidence)
    if not requested.is_absolute():
        requested = REPO_ROOT / requested
    try:
        if args.task != "FX-04":
            raise PrerequisiteError(f"no-verifier-for-task:{args.task}")
        resolved = resolve_evidence(args.task, requested)
        path = Path(resolved["resolved"])
        payload = json.loads(path.read_text(encoding="utf-8"))
        checks: List[str] = []
        verify_fx04(payload, checks)
        result = {
            "ok": True,
            "task": args.task,
            "requested_evidence": resolved["requested"],
            "resolved_evidence": resolved["resolved"],
            "resolution": resolved["resolution"],
            "evidence_sha256": sha256_file(path),
            "variants": sorted(payload["variants"]),
            "checks": checks,
            "anchor_rehashed": bool(os.environ.get("FLARE_ANCHOR_SOURCE_ROOT")),
        }
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    except (PrerequisiteError, OSError, json.JSONDecodeError) as exc:
        print(json.dumps({
            "ok": False,
            "task": args.task,
            "requested_evidence": str(requested),
            "error": f"{type(exc).__name__}: {exc}",
        }, indent=2, sort_keys=True), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
