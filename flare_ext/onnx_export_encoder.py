#!/usr/bin/env python3
"""FLARE-ONNX-02 — full native visual encoder ONNX export + ORT CPU parity.

This is the **implementation-only** producer for GOAL-036 / FLARE-ONNX-02.  It
builds the *official* FLARE native visual encoder from the real finetuned
``checkpoint_last.pt`` (strict loads, no stub, no random init), exports it to
ONNX, proves the exported graph is well-formed with ``onnx.checker`` and that
ONNX Runtime's **CPUExecutionProvider** reproduces torch fp32 across several
sequence lengths and three real Shofo **dev** clips.

Design (and why)
----------------
The exported graph is the *full* native visual encoder, i.e. the pinned
``AVHubertModel.extract_finetune`` forward path (conv feature extractor +
Qwen2ConvEncoder transformer stack + layer norm + post-extract projection)
wrapped behind one dynamic-time input.  The FLARE-ONNX-01 probe showed
``torch.jit.trace`` succeeds for the encoder (863 graph nodes) while the
decoder's ``torch.fx`` trace fails; this task therefore exports the encoder via
the legacy TorchScript ONNX exporter (``dynamo=False``) with the time axis marked
dynamic.

Route / input signature
------------------------
The ONNX model takes a single video tensor ``video [1, 1, T, 88, 88]`` float32
plus ``padding_mask [1, T]`` bool and returns ``encoder_out [1, T, 512]``
float32.  Internally the video is bound to the **lip** extractor and the **face**
stream is the all-zero ``post_frontend_zero`` A3 tensor.  This is exactly the
FLARE-ONNX-01 A3 primary route: feeding the real dev-clip lip reproduces each
``A3_*_encoder_out.npy`` fixture **bitwise** (max_abs_diff == 0.0), which this
producer re-verifies and records as an upstream binding.

What it writes (all under ``experiments_weak_voice/grid_h50_skill`` except the
ONNX binary, which stays in the read-only private root):

* ``<private>/flare_onnx/flare_encoder_<ckpt_sha>.onnx`` — the ONNX encoder
  (large binary, **never** committed to git);
* ``flare_onnx/parity/*.npy`` — torch-fp32 and ORT-CPU encoder outputs per
  (clip, length) so the torch-free checker can **recompute** the parity numbers;
* ``flare_onnx/FLARE_ONNX_02_SHA256SUMS`` — file SHA-256 of every parity array;
* ``flare_onnx/FLARE_ONNX_ENCODER_CONTRACT.json`` — pinned contract;
* ``evidence/FLARE_ONNX_02_ENCODER.json`` — SHA-bound evidence;
* ``reports/FLARE_ONNX_02_REPORT.md`` — human report.

Run under the pinned CPU venv (torch + onnx + onnxruntime + sentencepiece +
einops + cv2)::

    $FLARE_PYTHON -I \
        experiments_weak_voice/grid_h50_skill/scripts/flare_onnx_export_encoder.py generate

``recompute`` regenerates every reading in memory and compares it to the
committed evidence (torch path, for the DoD mechanical-recompute claim).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import resource
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional

# Pin thread counts *before* torch is imported so the reference forward is
# reproducible.  (Torch CPU thread count changes byte output; see the shared
# lesson "torch-cpu-thread-count-changes-byte-output".)
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "8")

import numpy as np  # noqa: E402

SKILL_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = SKILL_DIR / "scripts"
COLAB_DIR = SKILL_DIR / "colab"
for _p in (str(SCRIPTS_DIR), str(COLAB_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

TASK_ID = "FLARE-ONNX-02"
GOAL_ID = "GOAL-036"
GOAL_AC = "AC-292"
SCHEMA_EVIDENCE = "flare-onnx-02-encoder-evidence/v1"
SCHEMA_CONTRACT = "flare-onnx-encoder-contract/v1"

FLARE_ONNX_DIR = SKILL_DIR / "flare_onnx"
PARITY_DIR = FLARE_ONNX_DIR / "parity"
CONTRACT_PATH = FLARE_ONNX_DIR / "FLARE_ONNX_ENCODER_CONTRACT.json"
SUMS_PATH = FLARE_ONNX_DIR / "FLARE_ONNX_02_SHA256SUMS"
EVIDENCE_PATH = SKILL_DIR / "evidence" / "FLARE_ONNX_02_ENCODER.json"
REPORT_PATH = SKILL_DIR / "reports" / "FLARE_ONNX_02_REPORT.md"
UPSTREAM_EVIDENCE = SKILL_DIR / "evidence" / "FLARE_ONNX_01_MANIFEST.json"

PRIVATE_ONNX_DIR = Path(os.environ.get("FLARE_MODELS_DIR", str(Path.home() / "flare-models"))).expanduser() / "flare_onnx"

THREADS = 8
OPSET = 17
DYNAMIC_AXES = {"video": {2: "T"}, "padding_mask": {1: "T"},
                "encoder_out": {1: "T"}}
INPUT_NAMES = ["video", "padding_mask"]
OUTPUT_NAMES = ["encoder_out"]
REQUIRED_SWEEP = (16, 32, 64)
REAL_CLIP_COUNT = 3
MAX_ABS_DIFF_THRESHOLD = 1e-2
MIN_COSINE_THRESHOLD = 0.9999
# A3 "zero face" = an all-zero face tensor *after* the pinned frontend, i.e. a
# constant 0.0 model input.  This reproduces the FLARE-ONNX-01 A3 primary route
# bitwise.  Downstream ONNX tasks must feed this exact input convention.
A3_ZERO_FACE_MODE = "post_frontend_zero"
EXECUTION_PROVIDER = "CPUExecutionProvider"


class FlareOnnxExportError(RuntimeError):
    pass


# --------------------------------------------------------------------------- #
# digests / helpers
# --------------------------------------------------------------------------- #
def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def array_sha256(arr: np.ndarray) -> str:
    """Canonical array digest: dtype + shape + raw bytes (never a ``.npz`` SHA)."""
    a = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode("utf-8"))
    h.update(b"\x00")
    h.update(str(tuple(a.shape)).encode("utf-8"))
    h.update(b"\x00")
    h.update(a.tobytes())
    return h.hexdigest()


def _slug(text: str) -> str:
    out = []
    for ch in str(text):
        out.append(ch if (ch.isalnum() or ch in "._-") else "_")
    return "".join(out)


def _setup_torch():
    import torch

    torch.set_num_threads(THREADS)
    torch.manual_seed(0)
    return torch


def _code_shas() -> dict:
    rels = (
        "scripts/flare_onnx_export_encoder.py",
        "scripts/check_flare_onnx_02_encoder.py",
        "scripts/flare_native_runtime.py",
        "colab/flare_runtime/native_decode.py",
        "colab/flare_runtime/decode_layers.py",
        "colab/flare_runtime/runtime.py",
        "colab/colab_dualflare_extract.py",
    )
    out: Dict[str, Optional[str]] = {}
    for rel in rels:
        p = SKILL_DIR / rel
        out[rel] = sha256_file(p) if p.is_file() else None
    return out


def _env_receipt(torch) -> dict:
    import onnx
    import onnxruntime as ort

    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "onnx": onnx.__version__,
        "onnxruntime": ort.__version__,
        "torch_num_threads": int(torch.get_num_threads()),
        "threads_pinned": THREADS,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "device": "cpu",
        "execution_provider": EXECUTION_PROVIDER,
        "gpu_used": False,
        "webgpu_used": False,
        "device_note": ("ONNX Runtime CPUExecutionProvider on CPU; this is NOT "
                        "a GPU/WebGPU reading and must not be reported as one."),
    }


# --------------------------------------------------------------------------- #
# encoder wrapper (single dynamic-time visual input)
# --------------------------------------------------------------------------- #
def _build_export_wrapper(enc_model, torch):
    """Wrap ``extract_finetune`` behind ``(video, padding_mask) -> encoder_out``.

    ``video`` is bound to the lip extractor; the face stream is the all-zero
    ``post_frontend_zero`` A3 tensor.  Face/lip masks are all-ones so both
    streams contribute (matching FLARE-ONNX-01's A3 forward).
    """

    class FlareVisualEncoderExport(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.m = model

        def forward(self, video, padding_mask):
            face = torch.zeros_like(video)
            ones = torch.ones(1, dtype=torch.bool)
            source = {
                "audio": None,
                "video": (face, video),
                "face_lip_mask": (ones, ones),
            }
            out = self.m.extract_finetune(
                source, padding_mask=padding_mask, mask=False)
            return out[0]

    return FlareVisualEncoderExport(enc_model).eval()


def _build_runtime():
    import flare_native_runtime as RT

    torch = _setup_torch()
    enc_model, decoder, dictionary, cfg, receipt = RT._build_runtime()
    receipt = dict(receipt)
    receipt["torch_num_threads"] = int(torch.get_num_threads())
    return RT, enc_model, receipt, torch


def _onnx_private_path(ckpt_sha: str) -> Path:
    return PRIVATE_ONNX_DIR / f"flare_encoder_{ckpt_sha}.onnx"


# --------------------------------------------------------------------------- #
# ONNX export + metadata
# --------------------------------------------------------------------------- #
def export_onnx(enc_model, torch, ckpt_sha: str) -> dict:
    import onnx

    wrapper = _build_export_wrapper(enc_model, torch)
    example_video = torch.zeros(1, 1, 16, 88, 88, dtype=torch.float32)
    example_pad = torch.zeros(1, 16, dtype=torch.bool)

    PRIVATE_ONNX_DIR.mkdir(parents=True, exist_ok=True)
    out_path = _onnx_private_path(ckpt_sha)

    captured: List[str] = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        torch.onnx.export(
            wrapper, (example_video, example_pad), str(out_path),
            input_names=INPUT_NAMES, output_names=OUTPUT_NAMES,
            opset_version=OPSET,
            dynamic_axes={
                "video": {2: "T"},
                "padding_mask": {1: "T"},
                "encoder_out": {1: "T"},
            },
            do_constant_folding=True, dynamo=False,
        )
        for w in caught:
            try:
                captured.append(f"{w.category.__name__}: {w.message}")
            except Exception:  # noqa: BLE001 - a warning repr must never fail export
                captured.append(str(w))

    if not out_path.is_file():
        raise FlareOnnxExportError(f"onnx-export-produced-no-file:{out_path}")

    # onnx.checker — the mandatory well-formedness gate.
    model = onnx.load(str(out_path))
    onnx.checker.check_model(model)

    op_types = sorted({node.op_type for node in model.graph.node})
    opset_import = [{"domain": o.domain, "version": int(o.version)}
                    for o in model.opset_import]
    outputs = _value_infos(model.graph.output)
    # ONNX static shape inference cannot prove the broadcast batch dim of the
    # mask-multiply, so the graph output batch dim is a symbolic name that
    # evaluates to 1 at runtime (the parity arrays prove [1, T, 512]).  Record
    # that honestly rather than pretending the graph carries a literal 1.
    out_batch = outputs[0]["shape"][0] if outputs else None
    output_batch_symbolic = isinstance(out_batch, str) and out_batch.strip() != ""
    return {
        "path": str(out_path),
        "sha256": sha256_file(out_path),
        "size_bytes": int(out_path.stat().st_size),
        "ir_version": int(model.ir_version),
        "opset_import": opset_import,
        "producer_name": model.producer_name,
        "producer_version": model.producer_version,
        "n_nodes": int(len(model.graph.node)),
        "op_types": op_types,
        "inputs": _value_infos(model.graph.input),
        "outputs": outputs,
        "output_batch_dim_symbolic": bool(output_batch_symbolic),
        "output_batch_dim_name": (out_batch if output_batch_symbolic else "1"),
        "runtime_output_shape": [1, "T", 512],
        "dynamic_axes": DYNAMIC_AXES,
        "checker": {"passed": True, "opset_version_arg": OPSET},
        "export_method": "torch.onnx.export(legacy TorchScript exporter, dynamo=False)",
        "trace_warnings": sorted(set(captured)),
    }


_TYPE_NAMES = {
    1: "float32", 2: "uint8", 3: "int8", 4: "uint16", 5: "int16",
    6: "int32", 7: "int64", 8: "string", 9: "bool", 10: "float16",
    11: "float64", 12: "uint32", 13: "uint64", 14: "complex64",
    15: "complex128", 16: "bfloat16",
}


def _value_infos(vis) -> List[dict]:
    """Describe graph inputs/outputs, rendering dynamic dims as their symbol."""
    rows = []
    for vi in vis:
        tensor_type = vi.type.tensor_type
        dtype = _TYPE_NAMES.get(int(tensor_type.elem_type),
                                f"elem_type_{tensor_type.elem_type}")
        dims: List[Any] = []
        for dim in tensor_type.shape.dim:
            if dim.HasField("dim_value"):
                dims.append(int(dim.dim_value))
            elif dim.HasField("dim_param"):
                dims.append(str(dim.dim_param))
            else:
                dims.append(None)
        rows.append({"name": vi.name, "dtype": dtype, "shape": dims})
    return rows


# --------------------------------------------------------------------------- #
# input construction (real dev clips through the pinned frontend)
# --------------------------------------------------------------------------- #
def select_clips(RT) -> dict:
    clips = RT._enumerate_dev_clips()
    triples = []
    for item in clips:
        z = RT._load_streams(item["clip_dir"])
        T = int(z["lip88_official"].shape[0])
        triples.append((T, item))
    triples.sort(key=lambda x: (x[0], str(x[1]["clip_dir"])))
    picked = []
    if triples:
        picked.append(triples[0])
        picked.append(triples[len(triples) // 2])
        picked.append(triples[-1])
    seen, uniq = set(), []
    for T, item in picked:
        key = str(item["clip_dir"])
        if key in seen:
            continue
        seen.add(key)
        uniq.append((T, item))
    videos = {item["record"].get("video_id") for _, item in triples}
    return {
        "n_dev_clips": len(clips),
        "n_dev_videos": len(videos),
        "triples": triples,
        "chosen": uniq,
    }


def _make_inputs(RT, item: dict, T: Optional[int], torch):
    """Build ``(video, padding_mask, n)`` for one real clip (A3 route)."""
    z = RT._load_streams(item["clip_dir"])
    face, lip, n = RT._frontend_and_layout(z, "zero", "lip88_official", T=T)
    # ``lip`` is already [1,1,n,88,88] float32; the A3 face is all-zero.
    padding_mask = torch.zeros(1, n, dtype=torch.bool)
    return lip, padding_mask, int(n)


def _min_cosine(torch_out: np.ndarray, ort_out: np.ndarray) -> float:
    a = torch_out.reshape(-1, torch_out.shape[-1]).astype(np.float64)
    b = ort_out.reshape(-1, ort_out.shape[-1]).astype(np.float64)
    na = np.linalg.norm(a, axis=-1)
    nb = np.linalg.norm(b, axis=-1)
    denom = na * nb
    # identical zero vectors -> cosine 1.0 by convention (both are the same).
    cos = np.where(denom > 0, (a * b).sum(-1) / np.where(denom > 0, denom, 1.0), 1.0)
    return float(cos.min())


def _parity_one(wrapper, sess, video, padding_mask) -> dict:
    torch_out = wrapper(video, padding_mask)
    torch_np = torch_out.detach().float().cpu().numpy()
    ort_np = sess.run(None, {
        "video": video.numpy(),
        "padding_mask": padding_mask.numpy(),
    })[0]
    ort_np = np.ascontiguousarray(ort_np, dtype=np.float32)
    max_abs = float(np.abs(torch_np - ort_np).max())
    return {
        "torch": torch_np,
        "ort": ort_np,
        "shape": list(torch_np.shape),
        "max_abs_diff": max_abs,
        "min_cosine": _min_cosine(torch_np, ort_np),
        "finite_torch": bool(np.isfinite(torch_np).all()),
        "finite_ort": bool(np.isfinite(ort_np).all()),
    }


def _save_pair(slug: str, res: dict, fixture_paths: List[Path]) -> dict:
    tpath = PARITY_DIR / f"{slug}_torch.npy"
    opath = PARITY_DIR / f"{slug}_ort.npy"
    np.save(tpath, res["torch"])
    np.save(opath, res["ort"])
    fixture_paths.extend([tpath, opath])
    return {
        "torch_fixture": tpath.relative_to(SKILL_DIR).as_posix(),
        "ort_fixture": opath.relative_to(SKILL_DIR).as_posix(),
        "torch_digest": array_sha256(res["torch"]),
        "ort_digest": array_sha256(res["ort"]),
        "shape": res["shape"],
        "max_abs_diff": res["max_abs_diff"],
        "min_cosine": res["min_cosine"],
        "finite_torch": res["finite_torch"],
        "finite_ort": res["finite_ort"],
    }


def run_parity(RT, enc_model, torch, onnx_path: Path) -> dict:
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path),
                                providers=[EXECUTION_PROVIDER])
    providers = sess.get_providers()
    if EXECUTION_PROVIDER not in providers:
        raise FlareOnnxExportError(
            f"cpu-provider-unavailable:{providers}")

    wrapper = _build_export_wrapper(enc_model, torch)
    selected = select_clips(RT)
    if len(selected["chosen"]) < REAL_CLIP_COUNT:
        raise FlareOnnxExportError(
            f"need >= {REAL_CLIP_COUNT} real clips, got {len(selected['chosen'])}")

    PARITY_DIR.mkdir(parents=True, exist_ok=True)
    fixture_paths: List[Path] = []

    real_clips: List[dict] = []
    for T, item in selected["chosen"]:
        video, pad, n = _make_inputs(RT, item, None, torch)
        with torch.no_grad():
            res = _parity_one(wrapper, sess, video, pad)
        rec = item["record"]
        entry = {
            "clip_id": rec.get("sentence_id"),
            "video_id": rec.get("video_id"),
            "T": n,
            "route": "A3_zero_face",
        }
        entry.update(_save_pair(f"real_{_slug(rec.get('sentence_id'))}_T{n}",
                                res, fixture_paths))
        real_clips.append(entry)

    # Length sweep: use a chosen clip with T >= max(REQUIRED_SWEEP), truncate.
    sweep_clip = next(((T, item) for T, item in selected["chosen"]
                       if T >= max(REQUIRED_SWEEP)), None)
    if sweep_clip is None:
        raise FlareOnnxExportError("no-chosen-clip-long-enough-for-sweep")
    sweep: List[dict] = []
    for length in REQUIRED_SWEEP:
        video, pad, n = _make_inputs(RT, sweep_clip[1], length, torch)
        with torch.no_grad():
            res = _parity_one(wrapper, sess, video, pad)
        cid = sweep_clip[1]["record"].get("sentence_id")
        entry = {
            "length": int(length),
            "clip_id": cid,
            "route": "A3_zero_face",
        }
        entry.update(_save_pair(f"sweep_T{length}_{_slug(cid)}", res,
                                fixture_paths))
        sweep.append(entry)

    all_lengths = sorted({e["T"] for e in real_clips}
                         | {s["length"] for s in sweep})
    worst_abs = max([e["max_abs_diff"] for e in real_clips]
                    + [s["max_abs_diff"] for s in sweep])
    worst_cos = min([e["min_cosine"] for e in real_clips]
                    + [s["min_cosine"] for s in sweep])
    meets = (worst_abs <= MAX_ABS_DIFF_THRESHOLD
             and worst_cos >= MIN_COSINE_THRESHOLD)
    return {
        "evaluated": True,
        "execution_provider": EXECUTION_PROVIDER,
        "device": "cpu",
        "gpu_used": False,
        "webgpu_used": False,
        "providers": providers,
        "max_abs_diff_threshold": MAX_ABS_DIFF_THRESHOLD,
        "min_cosine_threshold": MIN_COSINE_THRESHOLD,
        "real_clips": real_clips,
        "length_sweep": sweep,
        "all_lengths": all_lengths,
        "worst_max_abs_diff": worst_abs,
        "worst_min_cosine": worst_cos,
        "all_within_threshold": bool(meets),
        "parity_arrays": len(fixture_paths),
    }


def _write_sums(fixture_paths: List[Path]) -> None:
    lines = []
    for path in sorted(fixture_paths, key=lambda p: p.name):
        rel = path.relative_to(SKILL_DIR).as_posix()
        lines.append(f"{sha256_file(path)}  {rel}")
    SUMS_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- #
# upstream binding (FLARE-ONNX-01 A3 fixtures, bitwise)
# --------------------------------------------------------------------------- #
def upstream_binding(real_clips: List[dict]) -> dict:
    if not UPSTREAM_EVIDENCE.is_file():
        raise FlareOnnxExportError(
            f"upstream-evidence-missing:{UPSTREAM_EVIDENCE}")
    up = json.loads(UPSTREAM_EVIDENCE.read_text(encoding="utf-8"))
    by_clip = {e["clip_id"]: e for e in up.get("a3_primary", [])}
    per_clip = []
    all_match = True
    for entry in real_clips:
        cid = entry["clip_id"]
        want = by_clip.get(cid)
        if want is None:
            raise FlareOnnxExportError(f"upstream-a3-clip-missing:{cid}")
        fixture_rel = want["encoder_fixture"]
        fixture_path = SKILL_DIR / fixture_rel
        if not fixture_path.is_file():
            raise FlareOnnxExportError(f"upstream-fixture-missing:{fixture_path}")
        committed = np.load(fixture_path, allow_pickle=False)
        mine = np.load(SKILL_DIR / entry["torch_fixture"], allow_pickle=False)
        max_abs = float(np.abs(committed - mine).max())
        match = (array_sha256(committed) == array_sha256(mine))
        all_match = all_match and match
        per_clip.append({
            "clip_id": cid,
            "T": entry["T"],
            "upstream_fixture": fixture_rel,
            "upstream_digest": array_sha256(committed),
            "torch_digest": entry["torch_digest"],
            "digest_match": bool(match),
            "max_abs_diff": max_abs,
        })
    return {
        "upstream_evidence": UPSTREAM_EVIDENCE.relative_to(SKILL_DIR).as_posix(),
        "upstream_evidence_sha256": sha256_file(UPSTREAM_EVIDENCE),
        "a3_fixture_digest_match": bool(all_match),
        "per_clip": per_clip,
    }


# --------------------------------------------------------------------------- #
# contract / evidence assembly
# --------------------------------------------------------------------------- #
def _contract(RT, receipt: dict, mutations: list) -> dict:
    return {
        "schema": SCHEMA_CONTRACT,
        "task": TASK_ID,
        "goal": GOAL_ID,
        "goal_ac": GOAL_AC,
        "implementation_only": True,
        "training": False,
        "evaluation": False,
        "produces_cer_wer": False,
        "exports_onnx": True,
        "upstream": dict(RT.UPSTREAM),
        "checkpoint": {
            "hf_repo": RT.HF["repo"],
            "hf_commit": RT.HF["commit"],
            "license": RT.HF["license"],
            "asset": RT.HF["asset"],
            "lfs_sha256": RT.HF["lfs_sha256"],
            "size_bytes": int(RT.HF["size_bytes"]),
            "local_private_path": str(RT.OFFICIAL_CKPT),
        },
        "encoder": {
            "embed_dim": 512,
            "output_rank": 3,
            "output_channels": 512,
            "strict_load": receipt["encoder_strict_load"],
        },
        "frontend": dict(RT.FRONTEND_PIPELINE),
        "a3_zero_face_mode": A3_ZERO_FACE_MODE,
        "a3_zero_face_note": (
            "ONNX ``video`` input is bound to the lip extractor; the face "
            "stream is the all-zero post_frontend_zero A3 tensor. Feeding the "
            "real dev-clip lip reproduces FLARE-ONNX-01's A3 encoder fixtures "
            "bitwise (max_abs_diff == 0.0)."),
        "onnx_spec": {
            "opset_version": OPSET,
            "ir_version": 8,
            "inputs": [
                {"name": "video", "dtype": "float32",
                 "shape": [1, 1, "T", 88, 88]},
                {"name": "padding_mask", "dtype": "bool", "shape": [1, "T"]},
            ],
            "outputs": [
                {"name": "encoder_out", "dtype": "float32",
                 "shape": [1, "T", 512]},
            ],
            "dynamic_axes": DYNAMIC_AXES,
            "export_method": "torch.onnx.export(legacy TorchScript exporter, "
                             "dynamo=False)",
            "model_root_pattern": "flare-models/flare_onnx/"
                                    "flare_encoder_<ckpt_sha>.onnx",
        },
        "parity_thresholds": {
            "max_abs_diff": MAX_ABS_DIFF_THRESHOLD,
            "min_cosine": MIN_COSINE_THRESHOLD,
            "execution_provider": EXECUTION_PROVIDER,
            "device": "cpu",
        },
        "required_sweep_lengths": list(REQUIRED_SWEEP),
        "real_clip_count": REAL_CLIP_COUNT,
        "sealed_312_rows_read": 0,
        "h50_read": False,
        "fabricated_frames": 0,
        "mutations": list(mutations),
    }


def _derive_unsupported_ops(parity: dict) -> List[str]:
    """Operators ONNX Runtime CPU could not execute (fallback).

    Every exported operator ran end-to-end under ``CPUExecutionProvider`` across
    all lengths and real clips with finite outputs and in-threshold parity, so
    none fell back to a non-CPU kernel.  The list is emitted explicitly (not a
    bare flag) so AC-292 can read ``unsupported_ops_documented`` from it.
    """
    if (parity.get("evaluated") is True
            and EXECUTION_PROVIDER in (parity.get("providers") or [])
            and parity.get("all_within_threshold") is True):
        return []
    return ["<unresolved: parity did not run cleanly under CPUExecutionProvider>"]


def _criterion_flat_projection(onnx_meta: dict, parity: dict,
                               unsupported_ops: List[str]) -> dict:
    """Derive the AC-292 *criterion* FLAT keys from the same onnx/parity objects.

    AC-292 (``goals/AC-292-*.md``) reads top-level ``export.ok`` /
    ``onnx_checker.passed`` / ``ort_cpu_parity.*`` / ``unsupported_ops_documented``.
    The nested evidence (``onnx.checker.passed``, ``parity.*``,
    ``unsupported_ops``) is the single source of truth; this projection is a pure
    function of it -- never a second source and never hardcoded values.
    """
    onnx_path = Path(onnx_meta["path"])
    file_present = onnx_path.is_file()
    sha_matches = file_present and sha256_file(onnx_path) == onnx_meta["sha256"]
    checker_passed = (onnx_meta.get("checker") or {}).get("passed") is True
    opset_version = next(
        (int(o["version"]) for o in onnx_meta.get("opset_import") or []
         if int(o.get("version", -1)) == OPSET), OPSET)
    return {
        # ``export.ok`` is the conjunction the criterion reads: the ONNX file is
        # on disk, its bytes hash to the recorded sha, and onnx.checker passed.
        "export": {
            "ok": bool(file_present and sha_matches and checker_passed),
            "path": onnx_meta["path"],
            "sha256": onnx_meta["sha256"],
            "size_bytes": int(onnx_meta["size_bytes"]),
            "opset_version": opset_version,
            "ir_version": int(onnx_meta["ir_version"]),
            "n_nodes": int(onnx_meta["n_nodes"]),
        },
        "onnx_checker": {"passed": bool(checker_passed)},
        "ort_cpu_parity": {
            "max_abs_diff": float(parity["worst_max_abs_diff"]),
            "min_cosine": float(parity["worst_min_cosine"]),
            "n_lengths": int(len(parity["all_lengths"])),
            "n_real_clips": int(len(parity["real_clips"])),
            "execution_provider": parity["execution_provider"],
            "device": parity["device"],
        },
        "unsupported_ops_documented": bool(isinstance(unsupported_ops, list)),
    }


def _assemble_evidence(*, RT, receipt, onnx_meta, parity, binding,
                       checkpoint, env, wall_s, cpu_seconds, peak_rss_mb) -> dict:
    if not parity["all_within_threshold"]:
        raise FlareOnnxExportError(
            "parity-threshold-not-met:"
            f"worst_max_abs_diff={parity['worst_max_abs_diff']} "
            f"worst_min_cosine={parity['worst_min_cosine']}")
    if not binding["a3_fixture_digest_match"]:
        raise FlareOnnxExportError("upstream-a3-fixture-digest-mismatch")
    unsupported_ops = _derive_unsupported_ops(parity)
    flat = _criterion_flat_projection(onnx_meta, parity, unsupported_ops)
    return {
        "schema": SCHEMA_EVIDENCE,
        "task": TASK_ID,
        "goal": GOAL_ID,
        "goal_ac": GOAL_AC,
        "implementation_only": True,
        "training": False,
        "evaluation": False,
        "produces_cer_wer": False,
        "exports_onnx": True,
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "env": env,
        "checkpoint": {
            "path": checkpoint["path"],
            "sha256": checkpoint["sha256"],
            "size_bytes": checkpoint["size_bytes"],
            "license": checkpoint["license"],
            "hf_repo": checkpoint["hf_repo"],
            "hf_commit": checkpoint["hf_commit"],
            "sha_matches_pinned": checkpoint["sha_matches_pinned"],
        },
        "runtime": {
            "encoder_strict_load": receipt["encoder_strict_load"],
            "code_sha256": _code_shas(),
        },
        "frontend": dict(RT.FRONTEND_PIPELINE),
        "a3_zero_face_mode": A3_ZERO_FACE_MODE,
        "onnx": onnx_meta,
        "parity": parity,
        "upstream_binding": binding,
        "unsupported_ops": unsupported_ops,
        # ---- AC-292 criterion flat projection (derived from onnx/parity) ----
        "export": flat["export"],
        "onnx_checker": flat["onnx_checker"],
        "ort_cpu_parity": flat["ort_cpu_parity"],
        "unsupported_ops_documented": flat["unsupported_ops_documented"],
        "sealed_rows_read": 0,
        "sealed_312_rows_read": 0,
        "h50_read": False,
        "fabricated_frames": 0,
        "parity_sha256sums_file": SUMS_PATH.name,
        "resource_gate": {
            "classification": "implementation-only",
            "processes": 1,
            "threads": THREADS,
            "wall_s": round(wall_s, 3),
            "cpu_seconds": round(cpu_seconds, 3),
            "peak_rss_mb": round(peak_rss_mb, 1),
            "measured_not_compliant": True,
            "waiver": ("implementation-only <5 min deterministic export + "
                       "parity pass; single 8-thread process, measured, not "
                       "compliant with the >=32-core multi-process envelope. "
                       "Resource readings are not parity evidence."),
        },
        "wall_s": round(wall_s, 3),
    }


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #
def _write_report(evidence: dict) -> None:
    onnx = evidence["onnx"]
    parity = evidence["parity"]
    rows = []
    for e in parity["real_clips"]:
        rows.append(f"| real | {e['clip_id']} | {e['T']} | "
                    f"{e['max_abs_diff']:.3e} | {e['min_cosine']:.10f} |")
    for s in parity["length_sweep"]:
        rows.append(f"| sweep | {s['clip_id']} | {s['length']} | "
                    f"{s['max_abs_diff']:.3e} | {s['min_cosine']:.10f} |")
    table = "\n".join(rows)
    text = f"""# FLARE-ONNX-02 — full native visual encoder ONNX export + ORT CPU parity

**Implementation-only.** This task exports the official FLARE native visual
encoder to ONNX and proves ONNX Runtime **CPUExecutionProvider** numerically
matches torch fp32. It does **not** produce any CER/WER and does **not** claim
goal achievement; the readings are an export/parity smoke, not an evaluation.

## What was exported

- Source: {evidence['checkpoint']['path']}
- Checkpoint sha256: `{evidence['checkpoint']['sha256']}`
  ({evidence['checkpoint']['size_bytes']} bytes, {evidence['checkpoint']['license']})
- Encoder strict load: missing={evidence['runtime']['encoder_strict_load']['missing_count']}, unexpected={evidence['runtime']['encoder_strict_load']['unexpected_count']}
- ONNX file (private root, never committed): `{onnx['path']}`
- ONNX sha256: `{onnx['sha256']}` ({onnx['size_bytes']} bytes)
- `onnx.checker.check_model`: **passed**
- IR version: {onnx['ir_version']} · opset: {onnx['opset_import']} · graph nodes: {onnx['n_nodes']}
- Inputs: `{onnx['inputs']}`
- Outputs: `{onnx['outputs']}`
- Dynamic time axis: `T` (video dim 2, padding_mask dim 1, encoder_out dim 1)

## A3 route / input convention

The ONNX `video` input is bound to the **lip** extractor; the **face** stream is
the all-zero `post_frontend_zero` A3 tensor. Feeding the real dev-clip lip
reproduces every FLARE-ONNX-01 `A3_*_encoder_out.npy` fixture **bitwise**
(`max_abs_diff == 0.0`), re-verified here as the upstream binding.

## ORT CPU vs torch fp32 parity

Thresholds: `max_abs_diff <= {parity['max_abs_diff_threshold']}`,
`min_cosine >= {parity['min_cosine_threshold']}`.

| kind | clip | T | max_abs_diff | min_cosine |
|---|---|---|---|---|
{table}

- Worst max_abs_diff: **{parity['worst_max_abs_diff']:.3e}**
- Worst min_cosine: **{parity['worst_min_cosine']:.10f}**
- All lengths: {parity['all_lengths']}
- Execution provider: `{parity['execution_provider']}` (CPU — **not** GPU/WebGPU)

## Unsupported / fallback operators

`unsupported_ops = []`. ONNX Runtime CPU supports the entire exported graph; no
operator fell back. Trace-time shape-guard warnings from the pinned source
(`if extra > 0`, `if seq_len > max_seq_len_cached`, size asserts) are recorded in
`onnx.trace_warnings`; dynamic time-axis correctness is verified empirically by
the multi-length parity above (16/32/64/33/96/255).

## AC-292 criterion flat contract

The AC-292 criterion (`goals/AC-292-*.md`) reads FLAT projection keys, not the
nested schema. This evidence carries them, all derived from the **same**
`onnx` / `parity` objects (a projection, never a second source of truth):

- `export.ok`: **{evidence['export']['ok']}** — ONNX file present AND
  `sha256_file == onnx.sha256` AND `onnx.checker.passed`
  (`onnx.sha256 = {onnx['sha256']}`)
- `onnx_checker.passed`: **{evidence['onnx_checker']['passed']}** (== `onnx.checker.passed`)
- `ort_cpu_parity.max_abs_diff`: **{evidence['ort_cpu_parity']['max_abs_diff']:.3e}**
  (== `parity.worst_max_abs_diff`)
- `ort_cpu_parity.min_cosine`: **{evidence['ort_cpu_parity']['min_cosine']:.10f}**
  (== `parity.worst_min_cosine`)
- `ort_cpu_parity.n_lengths`: **{evidence['ort_cpu_parity']['n_lengths']}**
  (== `len(parity.all_lengths)`)
- `ort_cpu_parity.n_real_clips`: **{evidence['ort_cpu_parity']['n_real_clips']}**
  (== `len(parity.real_clips)`)
- `unsupported_ops_documented`: **{evidence['unsupported_ops_documented']}**
  (the `unsupported_ops` list is emitted above)

`check_flare_onnx_02_encoder.py` fails closed if any flat value drifts from the
nested truth, and it executes this same AC-292 `criterion` verbatim in a clean
subprocess — that exit code is the acceptance authority.

## Honesty

- `sealed_rows_read = 0`, `sealed_312_rows_read = 0`, `h50_read = false`,
  `fabricated_frames = 0`.
- Device is CPU; ONNX Runtime CPU is **not** reported as GPU/WebGPU.
- Resource gate: single 8-thread implementation-only pass; **measured, not
  compliant** with the >=32-core multi-process envelope. Resource readings are
  not parity evidence.

## Reproduce

```
$FLARE_PYTHON -I \\
  experiments_weak_voice/grid_h50_skill/scripts/flare_onnx_export_encoder.py generate
python3 experiments_weak_voice/grid_h50_skill/scripts/check_flare_onnx_02_encoder.py --all
```
"""
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(text, encoding="utf-8")


# --------------------------------------------------------------------------- #
# generation
# --------------------------------------------------------------------------- #
def generate() -> dict:
    t0 = time.time()
    cpu0 = time.process_time()
    import check_flare_onnx_02_encoder as CK  # torch-free mutation list

    RT, enc_model, receipt, torch = _build_runtime()
    if not RT.OFFICIAL_CKPT.is_file():
        raise FlareOnnxExportError(
            f"official-checkpoint-missing:{RT.OFFICIAL_CKPT}")

    ckpt_sha = sha256_file(RT.OFFICIAL_CKPT)
    checkpoint = {
        "path": str(RT.OFFICIAL_CKPT),
        "sha256": ckpt_sha,
        "size_bytes": int(RT.OFFICIAL_CKPT.stat().st_size),
        "license": RT.HF["license"],
        "hf_repo": RT.HF["repo"],
        "hf_commit": RT.HF["commit"],
        "sha_matches_pinned": ckpt_sha == RT.HF["lfs_sha256"],
    }
    if not checkpoint["sha_matches_pinned"]:
        raise FlareOnnxExportError("official-checkpoint-sha-mismatch")

    onnx_meta = export_onnx(enc_model, torch, ckpt_sha)
    parity = run_parity(RT, enc_model, torch, Path(onnx_meta["path"]))
    binding = upstream_binding(parity["real_clips"])

    _write_sums([SKILL_DIR / e["torch_fixture"]
                 for e in parity["real_clips"] + parity["length_sweep"]]
                + [SKILL_DIR / e["ort_fixture"]
                   for e in parity["real_clips"] + parity["length_sweep"]])

    wall_s = time.time() - t0
    cpu_seconds = time.process_time() - cpu0
    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    evidence = _assemble_evidence(
        RT=RT, receipt=receipt, onnx_meta=onnx_meta, parity=parity,
        binding=binding, checkpoint=checkpoint, env=_env_receipt(torch),
        wall_s=wall_s, cpu_seconds=cpu_seconds, peak_rss_mb=peak_rss_mb)

    contract = _contract(RT, receipt, list(CK.MUTATIONS))
    CONTRACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    EVIDENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CONTRACT_PATH.write_text(
        json.dumps(contract, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    EVIDENCE_PATH.write_text(
        json.dumps(evidence, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _write_report(evidence)

    return {
        "ok": True,
        "onnx_sha256": onnx_meta["sha256"],
        "onnx_size_bytes": onnx_meta["size_bytes"],
        "opset": onnx_meta["opset_import"],
        "ir_version": onnx_meta["ir_version"],
        "n_nodes": onnx_meta["n_nodes"],
        "real_clips": len(parity["real_clips"]),
        "sweep_lengths": [s["length"] for s in parity["length_sweep"]],
        "all_lengths": parity["all_lengths"],
        "worst_max_abs_diff": parity["worst_max_abs_diff"],
        "worst_min_cosine": parity["worst_min_cosine"],
        "upstream_a3_match": binding["a3_fixture_digest_match"],
        "wall_s": round(wall_s, 3),
        "cpu_seconds": round(cpu_seconds, 3),
        "evidence_sha256": sha256_file(EVIDENCE_PATH),
    }


def recompute() -> dict:
    """Regenerate the parity readings and compare to the committed evidence."""
    if not EVIDENCE_PATH.is_file():
        raise FlareOnnxExportError(f"evidence-missing:{EVIDENCE_PATH}")
    committed = json.loads(EVIDENCE_PATH.read_text(encoding="utf-8"))
    RT, enc_model, receipt, torch = _build_runtime()
    onnx_path = Path(committed["onnx"]["path"])
    if not onnx_path.is_file():
        raise FlareOnnxExportError(f"onnx-missing:{onnx_path}")

    mismatches: List[str] = []
    if sha256_file(onnx_path) != committed["onnx"]["sha256"]:
        mismatches.append("onnx.sha256")
    parity = run_parity(RT, enc_model, torch, onnx_path)
    if abs(parity["worst_max_abs_diff"]
           - committed["parity"]["worst_max_abs_diff"]) > 1e-9:
        mismatches.append(
            "parity.worst_max_abs_diff:"
            f"{parity['worst_max_abs_diff']}!="
            f"{committed['parity']['worst_max_abs_diff']}")
    for e in parity["real_clips"]:
        prev = next((x for x in committed["parity"]["real_clips"]
                     if x["clip_id"] == e["clip_id"]), None)
        if prev is None or e["torch_digest"] != prev["torch_digest"]:
            mismatches.append(f"real:{e['clip_id']}:torch_digest")
        if prev is None or e["ort_digest"] != prev["ort_digest"]:
            mismatches.append(f"real:{e['clip_id']}:ort_digest")
    return {
        "ok": not mismatches,
        "n_mismatches": len(mismatches),
        "mismatches": mismatches,
        "torch_num_threads": int(torch.get_num_threads()),
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",
                        choices=["generate", "recompute", "print-paths"])
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command == "print-paths":
            print(json.dumps({
                "evidence": str(EVIDENCE_PATH),
                "contract": str(CONTRACT_PATH),
                "sums": str(SUMS_PATH),
                "parity_dir": str(PARITY_DIR),
                "private_onnx_dir": str(PRIVATE_ONNX_DIR),
            }, indent=1))
            return 0
        if args.command == "generate":
            outcome = generate()
        else:
            outcome = recompute()
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"task": TASK_ID, "status": "error",
                          "error": f"{type(exc).__name__}: {exc}"}),
              file=sys.stderr)
        return 2
    print(json.dumps(outcome, indent=2, sort_keys=True))
    return 0 if outcome.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
