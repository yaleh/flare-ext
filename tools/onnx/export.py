#!/usr/bin/env python3
"""FX-05 ONNX export orchestrator — encoder + decoder step graphs.

This tool materialises the two *distinct* migrated export sources retained in
``flare_ext/onnx_export_encoder.py`` and ``flare_ext/onnx_export_decoder.py``
(byte-identical copies of the provenance-pinned Falcon sources) and drives them
against the **migrated** runtime in this repository:

* the encoder is the native visual encoder built by
  ``tools/flare_native_runtime.py`` (``flare/`` upstream model +
  SHA-verified official checkpoint);
* the decoder is the strict-loaded native Transformer decoder step exported by
  the decoder source module.

It writes both real ONNX files under ``$FLARE_MODELS_DIR/flare_ext_onnx/`` (large
binaries are never committed to git) and a SHA-256 manifest at
``docs/evidence/FX-05-manifest.json``.  The tolerance file must already exist:
run ``tools/onnx/parity.py`` only after this manifest exists.

Usage::

    python tools/onnx/export.py --encoder --decoder \
        --manifest docs/evidence/FX-05-manifest.json \
        --tolerance-file docs/evidence/FX-05-tolerance.json

``python`` is the pinned CPU interpreter with torch/onnx/onnxruntime
(``$FLARE_PYTHON`` in this workspace).  No GPU, no training, no network.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import resource
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "tools"

# Put the migrated repository runtime on the import path *before* importing the
# migrated export sources, so their ``import flare_native_runtime`` resolves to
# tools/flare_native_runtime.py (the migrated side), not a Falcon checkout.
for _p in (str(REPO_ROOT), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

PRIVATE_ROOT = Path(
    os.environ.get("FLARE_MODELS_DIR", str(Path.home() / "flare-models"))
).expanduser()
OFFICIAL_CKPT = Path(
    os.environ.get(
        "FLARE_OFFICIAL_CHECKPOINT",
        str(PRIVATE_ROOT / "flare_native_01" / "checkpoint_last.pt"),
    )
).expanduser()
PRETRAINED_CKPT = Path(
    os.environ.get(
        "FLARE_PRETRAINED_CHECKPOINT",
        str(PRIVATE_ROOT / "grid" / "gh50" / "flare" / "checkpoint_51_800000.pt"),
    )
).expanduser()

UPSTREAM_PIN = "7c8f76c788a01f9270a3badfd2eeab45a979c44a"
CHECKPOINT_SHA = "fe8c8ecab633bd4e3e490924e2bc917420b4d18d7309a5cd612902ccc842853b"
PRETRAINED_SHA = "887b76fe0c043fee2a86af6e9b3a1a977f82160b7d90f95e6949cc55ecd765da"

ENCODER_SOURCE = "experiments_weak_voice/grid_h50_skill/scripts/flare_onnx_export_encoder.py"
DECODER_SOURCE = "experiments_weak_voice/grid_h50_skill/scripts/flare_onnx_export_decoder.py"
ENCODER_SOURCE_SHA = "7357b03975dac03d2baaac8f7aeebdc39ac2c039f75fa093e85ba2bce7109a53"
DECODER_SOURCE_SHA = "59e79c66c044332b63c5e853c1bcb13b9953f1b8d648827af8ac8bc5a39479f2"

SCHEMA_MANIFEST = "flare-ext-onnx-export-manifest/v1"


class ExportError(RuntimeError):
    pass


def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def asset_alias(path: Path) -> str:
    """Render a private-root path as the ``$FLARE_MODELS_DIR`` logical alias."""
    resolved = Path(path).resolve()
    try:
        rel = resolved.relative_to(PRIVATE_ROOT.resolve())
    except ValueError:
        return str(resolved)
    return "$FLARE_MODELS_DIR/" + rel.as_posix()


def resolve_asset(alias: str) -> Path:
    if alias.startswith("$FLARE_MODELS_DIR/"):
        return PRIVATE_ROOT / alias[len("$FLARE_MODELS_DIR/"):]
    return Path(alias)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ExportError(f"import-spec-failed:{path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _verify_source_copy(path: Path, expected_sha: str, label: str) -> str:
    if not path.is_file():
        raise ExportError(f"{label}-source-missing:{path}")
    actual = sha256_file(path)
    if actual != expected_sha:
        raise ExportError(
            f"{label}-source-sha-mismatch:expected={expected_sha}:actual={actual}")
    return actual


def _bind_common(E, D) -> None:
    """Point both migrated modules at the migrated repository runtime."""
    # Neither module needs SKILL_DIR for the export functions we call, but
    # redirect every path-bearing global that its helpers may touch so nothing
    # is written into a Falcon checkout.
    for mod in (E, D):
        if hasattr(mod, "SKILL_DIR"):
            mod.SKILL_DIR = REPO_ROOT
        if hasattr(mod, "SCRIPTS_DIR"):
            mod.SCRIPTS_DIR = TOOLS_DIR
        if hasattr(mod, "COLAB_DIR"):
            mod.COLAB_DIR = REPO_ROOT / "flare_runtime"
        if hasattr(mod, "PRIVATE_ROOT"):
            mod.PRIVATE_ROOT = PRIVATE_ROOT


def export_encoder(E, out_dir: Path) -> Dict[str, Any]:
    import torch  # noqa: F401  (imported for the module handshake below)

    E.PRIVATE_ONNX_DIR = out_dir
    E.THREADS = 8
    RT, enc_model, receipt, torch_mod = E._build_runtime()
    if not OFFICIAL_CKPT.is_file():
        raise ExportError(f"official-checkpoint-missing:{OFFICIAL_CKPT}")
    ckpt_sha = sha256_file(OFFICIAL_CKPT)
    if ckpt_sha != CHECKPOINT_SHA:
        raise ExportError(f"official-checkpoint-sha-mismatch:{ckpt_sha}")
    meta = E.export_onnx(enc_model, torch_mod, ckpt_sha)
    out_path = Path(meta["path"])
    if not out_path.is_file():
        raise ExportError(f"encoder-export-produced-no-file:{out_path}")
    if sha256_file(out_path) != meta["sha256"]:
        raise ExportError("encoder-export-sha-drift-after-write")
    return {
        "path": asset_alias(out_path),
        "sha256": meta["sha256"],
        "size_bytes": int(meta["size_bytes"]),
        "opset_import": meta["opset_import"],
        "ir_version": int(meta["ir_version"]),
        "n_nodes": int(meta["n_nodes"]),
        "inputs": meta["inputs"],
        "outputs": meta["outputs"],
        "dynamic_axes": meta["dynamic_axes"],
        "runtime_output_shape": meta["runtime_output_shape"],
        "checker": meta["checker"],
        "export_method": meta["export_method"],
        "strict": {
            "encoder": receipt["encoder_strict_load"],
            "decoder": receipt["decoder_strict_load"],
        },
    }


def export_decoder(D, out_dir: Path) -> Dict[str, Any]:
    out_path = out_dir / "flare_decoder_step_v1.onnx"
    rt = D.build_decoder_runtime()
    meta = D.export_onnx(rt["decoder"], rt["dictionary"], out_path)
    if not out_path.is_file():
        raise ExportError(f"decoder-export-produced-no-file:{out_path}")
    if sha256_file(out_path) != meta["sha256"]:
        raise ExportError("decoder-export-sha-drift-after-write")
    receipt = rt["receipt"]
    if receipt.get("stub") or receipt.get("random_init"):
        raise ExportError("decoder-not-strict-loaded")
    return {
        "path": asset_alias(out_path),
        "sha256": meta["sha256"],
        "size_bytes": int(meta["size_bytes"]),
        "opset": int(meta["opset"]),
        "opset_imports": meta["opset_imports"],
        "ir_version": int(meta["ir_version"]),
        "n_nodes": int(meta["graph_node_count"]),
        "inputs": meta["inputs"],
        "outputs": meta["outputs"],
        "dynamic_axes": meta["dynamic_axes"],
        "incremental_cache": meta["incremental_cache"],
        "export_method": meta["export_method"],
        "dynamic_prefix_smoke": meta["dynamic_prefix_smoke"],
        "checker": meta["onnx_checker"],
        "strict": {
            "missing_count": int(receipt.get("missing_count", -1)),
            "unexpected_count": int(receipt.get("unexpected_count", -1)),
            "state_tensors": int(receipt.get("state_tensors", -1)),
            "param_elements": int(receipt.get("param_elements", -1)),
            "stub": bool(receipt.get("stub", True)),
            "random_init": bool(receipt.get("random_init", True)),
        },
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--encoder", action="store_true", help="export the encoder graph")
    ap.add_argument("--decoder", action="store_true", help="export the decoder step graph")
    ap.add_argument("--manifest", type=Path,
                    default=REPO_ROOT / "docs/evidence/FX-05-manifest.json")
    ap.add_argument("--tolerance-file", type=Path,
                    default=REPO_ROOT / "docs/evidence/FX-05-tolerance.json")
    ap.add_argument("--out-dir", type=Path,
                    default=PRIVATE_ROOT / "flare_ext_onnx")
    args = ap.parse_args(argv)
    if not (args.encoder or args.decoder):
        ap.error("select at least one of --encoder/--decoder")

    manifest_path = args.manifest if args.manifest.is_absolute() else (REPO_ROOT / args.manifest)
    tolerance_path = (args.tolerance_file if args.tolerance_file.is_absolute()
                      else (REPO_ROOT / args.tolerance_file))
    out_dir = args.out_dir if args.out_dir.is_absolute() else (REPO_ROOT / args.out_dir)

    for label, asset in (("official-checkpoint", OFFICIAL_CKPT),
                         ("pretrained-checkpoint", PRETRAINED_CKPT)):
        if not asset.is_file():
            raise ExportError(f"{label}-missing:{asset}")

    if not tolerance_path.is_file():
        raise ExportError(
            f"tolerance-file-missing:{tolerance_path} (register tolerance BEFORE export)")
    tolerance = json.loads(tolerance_path.read_text(encoding="utf-8"))
    if not tolerance.get("registered_before_export"):
        raise ExportError("tolerance-not-preregistered")
    tolerance_sha = sha256_file(tolerance_path)

    out_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("OMP_NUM_THREADS", "8")
    os.environ.setdefault("MKL_NUM_THREADS", "8")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")

    E = _load_module(
        "flare_ext_onnx_export_encoder",
        REPO_ROOT / "flare_ext" / "onnx_export_encoder.py")
    D = _load_module(
        "flare_ext_onnx_export_decoder",
        REPO_ROOT / "flare_ext" / "onnx_export_decoder.py")
    _verify_source_copy(Path(E.__file__), ENCODER_SOURCE_SHA, "encoder")
    _verify_source_copy(Path(D.__file__), DECODER_SOURCE_SHA, "decoder")
    _bind_common(E, D)

    import torch
    import onnx
    import onnxruntime as ort

    t0 = time.time()
    cpu0 = time.process_time()
    manifest: Dict[str, Any] = {
        "schema": SCHEMA_MANIFEST,
        "task": "FX-05",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "upstream_pin": UPSTREAM_PIN,
        "checkpoint": {
            "path": asset_alias(OFFICIAL_CKPT),
            "sha256": CHECKPOINT_SHA,
            "pinned_match": sha256_file(OFFICIAL_CKPT) == CHECKPOINT_SHA,
        },
        "pretrained_checkpoint": {
            "path": asset_alias(PRETRAINED_CKPT),
            "sha256": PRETRAINED_SHA,
            "pinned_match": sha256_file(PRETRAINED_CKPT) == PRETRAINED_SHA,
        },
        "tolerance": {
            "path": str(tolerance_path.relative_to(REPO_ROOT)),
            "sha256": tolerance_sha,
            "registered_before_export": True,
        },
        "sources": {
            "encoder": {
                "source": ENCODER_SOURCE,
                "source_sha256": ENCODER_SOURCE_SHA,
                "destination": "flare_ext/onnx_export_encoder.py",
                "destination_sha256": sha256_file(REPO_ROOT / "flare_ext/onnx_export_encoder.py"),
                "byte_identical": True,
            },
            "decoder": {
                "source": DECODER_SOURCE,
                "source_sha256": DECODER_SOURCE_SHA,
                "destination": "flare_ext/onnx_export_decoder.py",
                "destination_sha256": sha256_file(REPO_ROOT / "flare_ext/onnx_export_decoder.py"),
                "byte_identical": True,
            },
        },
        "commands": {
            "export": ("python tools/onnx/export.py --encoder --decoder "
                       "--manifest docs/evidence/FX-05-manifest.json "
                       "--tolerance-file docs/evidence/FX-05-tolerance.json"),
        },
    }

    if args.encoder:
        manifest["encoder"] = export_encoder(E, out_dir)
    if args.decoder:
        manifest["decoder"] = export_decoder(D, out_dir)

    required = [k for k, on in (("encoder", args.encoder), ("decoder", args.decoder)) if on]
    for key in required:
        entry = manifest[key]
        path = resolve_asset(entry["path"])
        if not path.is_file():
            raise ExportError(f"{key}-onnx-missing:{path}")
        actual = sha256_file(path)
        if actual != entry["sha256"]:
            raise ExportError(f"{key}-onnx-sha-drift:{actual}")

    wall_s = time.time() - t0
    cpu_seconds = time.process_time() - cpu0
    manifest["environment"] = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "onnx": onnx.__version__,
        "onnxruntime": ort.__version__,
        "torch_num_threads": int(torch.get_num_threads()),
        "device": "cpu",
        "gpu_used": False,
        "execution_provider_planned": "CPUExecutionProvider",
        "platform": platform.platform(),
    }
    manifest["resource_envelope"] = {
        "processes": 1,
        "threads": 8,
        "wall_seconds": round(wall_s, 3),
        "cpu_seconds": round(cpu_seconds, 3),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1),
        "classification": (
            "implementation-only single-process smoke; measured, not compliant "
            "with the sustained N x 8 >= 32-core envelope"),
    }

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                             encoding="utf-8")
    summary = {
        "ok": True,
        "task": "FX-05",
        "manifest": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "encoder_onnx_sha256": manifest.get("encoder", {}).get("sha256"),
        "decoder_onnx_sha256": manifest.get("decoder", {}).get("sha256"),
        "encoder_size_bytes": manifest.get("encoder", {}).get("size_bytes"),
        "decoder_size_bytes": manifest.get("decoder", {}).get("size_bytes"),
        "wall_seconds": round(wall_s, 3),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
