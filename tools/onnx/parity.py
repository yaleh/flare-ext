#!/usr/bin/env python3
"""FX-05 ONNX Runtime vs native parity on real exported graphs.

Preconditions: ``tools/onnx/export.py`` produced both ONNX files and
``docs/evidence/FX-05-manifest.json``; ``docs/evidence/FX-05-tolerance.json`` was
registered *before* the export.

What this tool measures (all on real graph bytes, CPU
``CPUExecutionProvider``):

* encoder — torch-native ``extract_finetune`` (A3 zero-face route) vs the
  exported ONNX graph on the first/middle/last real dev clips and the pinned
  length sweep;
* decoder — torch-native strict-loaded decoder step vs the exported decoder
  step graph on teacher-forced logits and greedy tokens, using the real encoder
  output of the first dev clip.

Every reading is compared against the thresholds in the pre-registered
tolerance file.  Results (with artifact SHA-256s, digests, environment and the
recorded ``python -m pytest tests/test_onnx.py -q`` output) are written to
``docs/evidence/FX-05.json``.  Exit 0 only when every reading is within
tolerance and the recorded test run exits 0.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import resource
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "tools"
for _p in (str(REPO_ROOT), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

PRIVATE_ROOT = Path(
    os.environ.get("FLARE_MODELS_DIR", str(Path.home() / "flare-models"))
).expanduser()

SCHEMA_EVIDENCE = "flare-ext-onnx-evidence/v1"
CHECKPOINT_SHA = "fe8c8ecab633bd4e3e490924e2bc917420b4d18d7309a5cd612902ccc842853b"
TEST_COMMAND = "python -m pytest tests/test_onnx.py -q"

# Pinned validation inputs, registered in FX-05-tolerance.json before export.
TEACHER_PREFIX = [2, 4, 5, 6, 7]
GREEDY_MAX_LEN = 8


class ParityError(RuntimeError):
    pass


def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def resolve_asset(alias: str) -> Path:
    if alias.startswith("$FLARE_MODELS_DIR/"):
        return PRIVATE_ROOT / alias[len("$FLARE_MODELS_DIR/"):]
    if alias.startswith("$REPO_ROOT/"):
        return REPO_ROOT / alias[len("$REPO_ROOT/"):]
    return Path(alias)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ParityError(f"import-spec-failed:{path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _bind_common(E, D) -> None:
    for mod in (E, D):
        if hasattr(mod, "SKILL_DIR"):
            mod.SKILL_DIR = REPO_ROOT
        if hasattr(mod, "SCRIPTS_DIR"):
            mod.SCRIPTS_DIR = TOOLS_DIR
        if hasattr(mod, "COLAB_DIR"):
            mod.COLAB_DIR = REPO_ROOT / "flare_runtime"
        if hasattr(mod, "PRIVATE_ROOT"):
            mod.PRIVATE_ROOT = PRIVATE_ROOT


def load_manifest(path: Path, tolerance_path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise ParityError(f"manifest-missing:{path}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "flare-ext-onnx-export-manifest/v1":
        raise ParityError(f"manifest-schema:{manifest.get('schema')}")
    if not path.is_file() or not tolerance_path.is_file():
        raise ParityError(f"tolerance-missing:{tolerance_path}")
    if manifest.get("tolerance", {}).get("sha256") != sha256_file(tolerance_path):
        raise ParityError("tolerance-sha-does-not-match-manifest-binding")
    for key in ("encoder", "decoder"):
        entry = manifest.get(key)
        if not isinstance(entry, dict):
            raise ParityError(f"manifest-{key}-missing")
        asset = resolve_asset(entry["path"])
        if not asset.is_file():
            raise ParityError(f"{key}-onnx-missing:{asset}")
        actual = sha256_file(asset)
        if actual != entry["sha256"]:
            raise ParityError(f"{key}-onnx-sha-drift:actual={actual}")
    return manifest


def load_tolerance(path: Path) -> Dict[str, Any]:
    tol = json.loads(path.read_text(encoding="utf-8"))
    if tol.get("schema") != "flare-ext-onnx-tolerance/v1":
        raise ParityError(f"tolerance-schema:{tol.get('schema')}")
    if not tol.get("registered_before_export"):
        raise ParityError("tolerance-not-preregistered")
    enc = tol.get("encoder") or {}
    dec = tol.get("decoder") or {}
    for key in ("max_abs_diff", "min_cosine"):
        if not isinstance(enc.get(key), (int, float)):
            raise ParityError(f"tolerance-encoder-{key}-missing")
    for key in ("max_abs_logit_diff",):
        if not isinstance(dec.get(key), (int, float)):
            raise ParityError(f"tolerance-decoder-{key}-missing")
    if dec.get("greedy_tokens_identical") is not True:
        raise ParityError("tolerance-decoder-greedy-not-pinned")
    if enc.get("lengths") != [16, 32, 64]:
        raise ParityError(f"tolerance-encoder-lengths:{enc.get('lengths')}")
    if dec.get("teacher_prefix") != TEACHER_PREFIX:
        raise ParityError("tolerance-teacher-prefix-mismatch")
    return tol


def encoder_parity(E, manifest, tol, checks: List[str]) -> Dict[str, Any]:
    import numpy as np
    import onnxruntime as ort

    onnx_path = resolve_asset(manifest["encoder"]["path"])
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    if "CPUExecutionProvider" not in sess.get_providers():
        raise ParityError(f"cpu-provider-unavailable:{sess.get_providers()}")

    RT, enc_model, receipt, torch = E._build_runtime()
    wrapper = E._build_export_wrapper(enc_model, torch)
    selected = E.select_clips(RT)
    if len(selected["chosen"]) < 3:
        raise ParityError(f"need >= 3 real clips, got {len(selected['chosen'])}")

    readings: List[Dict[str, Any]] = []
    for _T, item in selected["chosen"]:
        video, pad, n = E._make_inputs(RT, item, None, torch)
        with torch.no_grad():
            res = E._parity_one(wrapper, sess, video, pad)
        rec = item["record"]
        readings.append({
            "kind": "real_clip",
            "clip_id": rec.get("sentence_id"),
            "video_id": rec.get("video_id"),
            "T": n,
            "route": "A3_zero_face",
            "shape": res["shape"],
            "torch_digest": E.array_sha256(res["torch"]),
            "ort_digest": E.array_sha256(res["ort"]),
            "max_abs_diff": res["max_abs_diff"],
            "min_cosine": res["min_cosine"],
            "finite_torch": res["finite_torch"],
            "finite_ort": res["finite_ort"],
        })

    sweep_clip = next(((T, item) for T, item in selected["chosen"]
                       if T >= max(tol["encoder"]["lengths"])), None)
    if sweep_clip is None:
        raise ParityError("no-chosen-clip-long-enough-for-sweep")
    for length in tol["encoder"]["lengths"]:
        video, pad, n = E._make_inputs(RT, sweep_clip[1], length, torch)
        with torch.no_grad():
            res = E._parity_one(wrapper, sess, video, pad)
        readings.append({
            "kind": "length_sweep",
            "clip_id": sweep_clip[1]["record"].get("sentence_id"),
            "length": int(n),
            "route": "A3_zero_face",
            "shape": res["shape"],
            "torch_digest": E.array_sha256(res["torch"]),
            "ort_digest": E.array_sha256(res["ort"]),
            "max_abs_diff": res["max_abs_diff"],
            "min_cosine": res["min_cosine"],
            "finite_torch": res["finite_torch"],
            "finite_ort": res["finite_ort"],
        })

    worst_abs = max(r["max_abs_diff"] for r in readings)
    worst_cos = min(r["min_cosine"] for r in readings)
    within = (worst_abs <= tol["encoder"]["max_abs_diff"]
              and worst_cos >= tol["encoder"]["min_cosine"]
              and all(r["finite_torch"] and r["finite_ort"] for r in readings))
    checks.append(f"encoder.max_abs_diff={worst_abs:.6g}")
    checks.append(f"encoder.min_cosine={worst_cos:.9g}")
    if not within:
        raise ParityError(
            f"encoder-out-of-tolerance:max_abs={worst_abs}:min_cos={worst_cos}")

    # Save the torch encoder output used for decoder parity.
    first = selected["chosen"][0]
    video, pad, n = E._make_inputs(RT, first[1], None, torch)
    with torch.no_grad():
        torch_enc = wrapper(video, pad).detach().float().cpu().numpy()
    return {
        "ok": True,
        "execution_provider": "CPUExecutionProvider",
        "device": "cpu",
        "gpu_used": False,
        "providers": sess.get_providers(),
        "tolerance": {
            "max_abs_diff": tol["encoder"]["max_abs_diff"],
            "min_cosine": tol["encoder"]["min_cosine"],
        },
        "readings": readings,
        "worst_max_abs_diff": worst_abs,
        "worst_min_cosine": worst_cos,
        "all_within_tolerance": bool(within),
        "_torch_enc": torch_enc,
        "_clip": first[1]["record"].get("sentence_id"),
        "_T": int(n),
    }


def decoder_parity(D, manifest, tol, torch_enc, checks: List[str]) -> Dict[str, Any]:
    import numpy as np
    import torch

    onnx_path = resolve_asset(manifest["decoder"]["path"])
    rt = D.build_decoder_runtime()
    decoder, dictionary = rt["decoder"], rt["dictionary"]
    sess = D.make_ort_session(onnx_path)
    pad = dictionary.pad()

    enc = np.ascontiguousarray(torch_enc)  # [1, T, 512]
    pm = np.zeros((1, int(enc.shape[1])), dtype=bool)
    prefix = torch.tensor([TEACHER_PREFIX], dtype=torch.long)
    with torch.no_grad():
        torch_logits, _ = decoder(prefix, {
            "encoder_out": torch.from_numpy(enc).float(),
            "padding_mask": torch.from_numpy(pm),
        })
    torch_logits = torch_logits.float().cpu().numpy()

    L = len(TEACHER_PREFIX)
    feeds = {
        "prev_tokens": np.asarray([TEACHER_PREFIX], dtype=np.int64),
        "positions": D.positions_for(L, pad),
        "attn_mask": D.causal_additive_mask(L),
        "encoder_out": np.ascontiguousarray(np.transpose(enc, (1, 0, 2))),
        "encoder_padding_mask": pm.astype(bool),
    }
    ort_logits = sess.run(["logits"], feeds)[0]
    if list(ort_logits.shape) != list(torch_logits.shape):
        raise ParityError(
            f"decoder-logits-shape:{list(ort_logits.shape)}!={list(torch_logits.shape)}")
    max_abs = float(np.max(np.abs(ort_logits - torch_logits)))
    within = max_abs <= tol["decoder"]["max_abs_logit_diff"]
    checks.append(f"decoder.max_abs_logit_diff={max_abs:.6g}")
    if not within:
        raise ParityError(f"decoder-logits-out-of-tolerance:{max_abs}")

    tfn = D.make_torch_step_fn(decoder, enc, pm)
    ofn = D.make_onnx_step_fn(sess, enc, pad)
    t_tokens = D.greedy_generic(tfn, max_len=GREEDY_MAX_LEN, pad=pad,
                                eos=dictionary.eos(), unk=dictionary.unk())
    o_tokens = D.greedy_generic(ofn, max_len=GREEDY_MAX_LEN, pad=pad,
                                eos=dictionary.eos(), unk=dictionary.unk())
    if tol["decoder"]["greedy_tokens_identical"] and t_tokens != o_tokens:
        raise ParityError(f"decoder-greedy-token-mismatch:{t_tokens}!={o_tokens}")
    checks.append(f"decoder.greedy_tokens_identical={t_tokens == o_tokens}")

    return {
        "ok": True,
        "execution_provider": "CPUExecutionProvider",
        "device": "cpu",
        "gpu_used": False,
        "tolerance": {"max_abs_logit_diff": tol["decoder"]["max_abs_logit_diff"]},
        "teacher_forced": {
            "prefix": list(TEACHER_PREFIX),
            "torch_logits_shape": list(torch_logits.shape),
            "ort_logits_shape": list(ort_logits.shape),
            "torch_digest": D.array_sha256(torch_logits.astype(np.float32)),
            "ort_digest": D.array_sha256(np.ascontiguousarray(ort_logits, dtype=np.float32)),
            "max_abs_logit_diff": max_abs,
            "within_tolerance": bool(within),
            "all_finite": bool(np.isfinite(ort_logits).all()),
        },
        "greedy": {
            "max_len": GREEDY_MAX_LEN,
            "torch_tokens": t_tokens,
            "ort_tokens": o_tokens,
            "all_match": t_tokens == o_tokens,
        },
        "strict_load": {
            "missing_count": int(rt["receipt"].get("missing_count", -1)),
            "unexpected_count": int(rt["receipt"].get("unexpected_count", -1)),
            "stub": bool(rt["receipt"].get("stub", True)),
            "random_init": bool(rt["receipt"].get("random_init", True)),
        },
        "teacher_prefix": TEACHER_PREFIX,
    }


def record_tests(path: Path) -> Dict[str, Any]:
    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "8")
    completed = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/test_onnx.py", "-q"],
        cwd=str(REPO_ROOT), env=env, text=True, capture_output=True)
    return {
        "command": TEST_COMMAND,
        "invoked_argv": [sys.executable, "-m", "pytest", "tests/test_onnx.py", "-q"],
        "exit_code": int(completed.returncode),
        "stdout": completed.stdout,
        "stderr": completed.stderr,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path,
                    default=REPO_ROOT / "docs/evidence/FX-05-manifest.json")
    ap.add_argument("--tolerance-file", type=Path,
                    default=REPO_ROOT / "docs/evidence/FX-05-tolerance.json")
    ap.add_argument("--out", type=Path,
                    default=REPO_ROOT / "docs/evidence/FX-05.json")
    ap.add_argument("--no-record-tests", action="store_true",
                    help="do not run/record the pytest command")
    args = ap.parse_args(argv)
    manifest_path = (args.manifest if args.manifest.is_absolute()
                     else REPO_ROOT / args.manifest)
    tolerance_path = (args.tolerance_file if args.tolerance_file.is_absolute()
                      else REPO_ROOT / args.tolerance_file)
    out_path = args.out if args.out.is_absolute() else (REPO_ROOT / args.out)

    os.environ.setdefault("OMP_NUM_THREADS", "8")
    os.environ.setdefault("MKL_NUM_THREADS", "8")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")

    manifest = load_manifest(manifest_path, tolerance_path)
    tol = load_tolerance(tolerance_path)
    checks: List[str] = []

    E = _load_module("flare_ext_onnx_export_encoder",
                     REPO_ROOT / "flare_ext" / "onnx_export_encoder.py")
    D = _load_module("flare_ext_onnx_export_decoder",
                     REPO_ROOT / "flare_ext" / "onnx_export_decoder.py")
    _bind_common(E, D)

    import torch
    import onnx
    import onnxruntime as ort

    t0 = time.time()
    cpu0 = time.process_time()
    enc_reading = encoder_parity(E, manifest, tol, checks)
    torch_enc = enc_reading.pop("_torch_enc")
    clip_id = enc_reading.pop("_clip")
    frames = enc_reading.pop("_T")
    dec_reading = decoder_parity(D, manifest, tol, torch_enc, checks)

    wall_s = time.time() - t0
    cpu_seconds = time.process_time() - cpu0
    artifacts = {
        "manifest": {"path": str(manifest_path.relative_to(REPO_ROOT)),
                     "sha256": sha256_file(manifest_path)},
        "tolerance": {"path": str(tolerance_path.relative_to(REPO_ROOT)),
                      "sha256": sha256_file(tolerance_path)},
        "encoder_onnx": {
            "path": manifest["encoder"]["path"],
            "sha256": manifest["encoder"]["sha256"],
            "size_bytes": manifest["encoder"]["size_bytes"],
        },
        "decoder_onnx": {
            "path": manifest["decoder"]["path"],
            "sha256": manifest["decoder"]["sha256"],
            "size_bytes": manifest["decoder"]["size_bytes"],
        },
        "sources": manifest["sources"],
    }
    evidence: Dict[str, Any] = {
        "schema": SCHEMA_EVIDENCE,
        "task": "FX-05",
        "ok": True,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "prerequisite": {"task": "FX-04", "checked_by": "tools/onnx/check_prerequisite.py"},
        "checkpoint_sha256": manifest["checkpoint"]["sha256"],
        "clip_id": clip_id,
        "frames": frames,
        "artifacts": artifacts,
        "artifact_sha256": {
            "manifest": artifacts["manifest"]["sha256"],
            "tolerance": artifacts["tolerance"]["sha256"],
            "encoder_onnx": artifacts["encoder_onnx"]["sha256"],
            "decoder_onnx": artifacts["decoder_onnx"]["sha256"],
            "encoder_source": manifest["sources"]["encoder"]["destination_sha256"],
            "decoder_source": manifest["sources"]["decoder"]["destination_sha256"],
        },
        "tolerance": {
            "path": artifacts["tolerance"]["path"],
            "sha256": artifacts["tolerance"]["sha256"],
            "registered_before_export": True,
            "encoder": tol["encoder"],
            "decoder": tol["decoder"],
        },
        "encoder_parity": enc_reading,
        "decoder_parity": dec_reading,
        "checks": checks,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "onnx": onnx.__version__,
            "onnxruntime": ort.__version__,
            "torch_num_threads": int(torch.get_num_threads()),
            "device": "cpu",
            "gpu_used": False,
            "execution_provider": "CPUExecutionProvider",
            "platform": platform.platform(),
        },
        "resource_envelope": {
            "processes": 1,
            "threads": 8,
            "wall_seconds": round(wall_s, 3),
            "cpu_seconds": round(cpu_seconds, 3),
            "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1),
            "classification": (
                "implementation-only single-process smoke; measured, not compliant "
                "with the sustained N x 8 >= 32-core envelope"),
        },
        "commands": {
            "export": manifest["commands"]["export"],
            "parity": ("python tools/onnx/parity.py --manifest "
                       "docs/evidence/FX-05-manifest.json --tolerance-file "
                       "docs/evidence/FX-05-tolerance.json"),
            "tests": TEST_COMMAND,
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n",
                        encoding="utf-8")
    if not args.no_record_tests:
        evidence["tests"] = record_tests(out_path)
        if evidence["tests"]["exit_code"] != 0:
            evidence["ok"] = False
        out_path.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n",
                            encoding="utf-8")

    summary = {
        "ok": bool(evidence["ok"]),
        "encoder_worst_max_abs_diff": enc_reading["worst_max_abs_diff"],
        "encoder_worst_min_cosine": enc_reading["worst_min_cosine"],
        "decoder_max_abs_logit_diff": dec_reading["teacher_forced"]["max_abs_logit_diff"],
        "decoder_greedy_match": dec_reading["greedy"]["all_match"],
        "out": str(out_path),
        "out_sha256": sha256_file(out_path),
        "tests_exit": (evidence.get("tests") or {}).get("exit_code"),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if evidence["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
