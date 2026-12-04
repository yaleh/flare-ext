#!/usr/bin/env python3
"""FX-09 — local CPU serving latency measurements for the two exact optimizations.

The task's acceptance criteria spell every command as
``python3 tools/check_cpu_perf.py <mode>``.  Torch lives in the project's
private venv, so the script re-execs itself under ``FLARE_PYTHON`` (or the
documented default under ``$FLARE_MODELS_DIR``) when the current
interpreter cannot import torch; the interpreter that actually ran is recorded
in the receipt.

Modes (each merges its section into ``--out``, default ``docs/evidence/FX-09.json``):

* ``--provenance``    verify the falcon FLARE-CPU-PERF-01 source/evidence SHAs
                      (read-only; no artifact is copied here);
* ``--baseline``      measure the *local* pre-optimization semantics
                      (3 encodes + 2 beam searches + 1 teacher-forced forward);
* ``--zero-face``     prove the A3 zero-face constant is bit-identical for
                      T in {8,16,50,89,131}, falls back on a non-zero face, and
                      meets the encoder-ratio threshold;
* ``--single-decode`` enable both optimizations and prove one encode + one beam
                      per turn, unchanged text/token ids on >=4 real clips
                      (including T>120), the local latency thresholds, cache-key
                      invalidation, and startup determinism;
* ``--routes``        sentence / span / K50 / R0 share one cache and one decode;
* ``--mutations``     every named mutation must make a validator exit non-zero;
* ``--selftest``      one-load internal suite (used by ``tests/test_cpu_perf.py``);
* ``--sums``          write ``docs/evidence/FX-09_SHA256SUMS`` (repo-relative);
* ``--validate``      internal: validate an evidence document (mutation oracle).

Nothing here claims CER/WER or model quality: this is an implementation-only
latency measurement.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shlex
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from flare_ext import serving  # noqa: E402

EVIDENCE_PATH = REPO_ROOT / "docs" / "evidence" / "FX-09.json"
SUMS_PATH = REPO_ROOT / "docs" / "evidence" / "FX-09_SHA256SUMS"
EVIDENCE_SCHEMA = "flare-ext-fx09-evidence/v1"
TASK_ID = "FX-09"

TORCH_MODES = {"baseline", "zero-face", "single-decode", "routes", "selftest"}
ALL_MODES = TORCH_MODES | {"provenance", "mutations", "sums"}
MODES = {
    "provenance": "provenance",
    "baseline": "baseline",
    "zero-face": "zero_face",
    "single-decode": "single_decode",
    "routes": "routes",
    "mutations": "mutations",
    "selftest": "selftest",
    "sums": "sums",
}

#: Falcon FLARE-CPU-PERF-01 source/evidence pins (provenance references only —
#: these are *not* local measurements and never enter the baseline section).
FALCON_FILES = [
    ("serving/falcon_roi/flare_engine.py",
     "12cfc28091d2c68a8057ba9bd17ea499abace02fea3536d7c3e6a7040f97f0c6"),
    ("serving/falcon_roi/app.py",
     "cfd12c314e606a19a013e0822e935f2a04d02056c0b6e3ae727d76eb69d82628"),
    ("serving/scripts/check_flare_cpu_perf.py",
     "32e21ec7a0c8e81a0eff0d253e78a943e468725f5c4e82fe43d5ea7a4b333864"),
    ("serving/evidence/flare_cpu_perf/FLARE_CPU_PERF_BASELINE.json",
     "5fa95cd951ca8fc6f39d93b4963f8815eeca3e2781e151917bf9c7dbef2a8970"),
    ("serving/evidence/flare_cpu_perf/FLARE_CPU_PERF_AFTER.json",
     "7f95a83b11a35382b04f9dc31d211e984e245f8feb214475c89ea33b7569bac5"),
    ("serving/evidence/flare_cpu_perf/FLARE_CPU_PERF_MUTATIONS.json",
     "bcc0676bb5393be8f71f1339107dd3baa9c244ead3686edd6d4182a5f889460c"),
    ("serving/docs/FLARE_CPU_PERF_01_REPORT.md",
     "20e8539f8e549cf7874438e9194c2ae550d2715fe9f7f307e980b125cd18a004"),
]

MUTATION_NAMES = [
    "native_turn_scope_swap",
    "page_number_forged",
    "face_nonzero_uses_cache",
    "cache_value_drift",
    "double_encode_remains",
    "native_text_rewritten",
    "latency_threshold_forged",
]

ZERO_FACE_GRID = (8, 16, 50, 89, 131)
ENCODER_RATIO_MAX = 0.70
TURN_RATIO_MAX = 0.50
NATIVE_RATIO_MAX = 1.05
FLOAT_TOLERANCE = 1e-6
REQUIRED_CLIPS = 4
REQUIRED_LONG_T = 120

ARTIFACT_FILES = [
    "flare_ext/serving.py",
    "tools/serving_cli.py",
    "tools/check_cpu_perf.py",
    "tests/test_cpu_perf.py",
]


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def load_doc(path: Path) -> dict:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def write_json_atomic(path: Path, payload: dict) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(payload, ensure_ascii=False, indent=2,
                       sort_keys=True) + "\n").encode("utf-8")
    fd, name = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)
    return hashlib.sha256(data).hexdigest()


def host_load1() -> float:
    try:
        return round(float(os.getloadavg()[0]), 4)
    except OSError:
        return float("nan")


def cpu_affinity() -> list[int]:
    try:
        return sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return []


def resource_gate(*, threads: int) -> dict:
    affinity = cpu_affinity()
    return {
        "device": "cpu",
        "processes": 1,
        "threads": int(threads),
        "torch_threads": int(threads),
        "cpu_affinity_count": len(affinity),
        "cpu_affinity": affinity[:32],
        "host_load1": host_load1(),
        "classification": "measured, not compliant",
        "note": ("short (<5 min) implementation-only measurement; 1 process x 8 "
                 "threads per the project light-resource waiver; resource "
                 "readings are not evidence of accuracy"),
    }


def artifact_shas() -> dict:
    result = {}
    for rel in ARTIFACT_FILES:
        path = REPO_ROOT / rel
        result[rel] = sha256_file(path) if path.is_file() else None
    return result


def _python_version() -> str:
    return sys.version.split()[0]


def _torch_version() -> str | None:
    try:
        import torch  # noqa: F401
    except Exception:  # noqa: BLE001
        return None
    return torch.__version__


def render_command(mode: str, args: argparse.Namespace) -> str:
    parts = []
    if os.environ.get("FLARE_PYTHON"):
        parts.append("FLARE_PYTHON=$FLARE_PYTHON")
    if os.environ.get("FLARE_MODELS_DIR"):
        parts.append("FLARE_MODELS_DIR=$FLARE_MODELS_DIR")
    if os.environ.get("FLARE_CPU_PERF_CLIP"):
        parts.append("FLARE_CPU_PERF_CLIP=$FLARE_CPU_PERF_CLIP")
    if os.environ.get("FLARE_CPU_PERF_CHECKPOINT"):
        parts.append("FLARE_CPU_PERF_CHECKPOINT=$FLARE_CPU_PERF_CHECKPOINT")
    if os.environ.get("FLARE_FALCON_ROOT"):
        parts.append("FLARE_FALCON_ROOT=$FLARE_FALCON_ROOT")
    parts.append("python3 tools/check_cpu_perf.py")
    parts.append(f"--{mode}")
    parts.extend(_mode_argv(args))
    return " ".join(parts)


def _render_asset(value: str, args: argparse.Namespace) -> str:
    """Render a private path as a ``$FLARE_MODELS_DIR/...`` alias."""
    models_dir = serving.resolve_models_dir(args.models_dir)
    return serving.asset_ref(value, models_dir)


def _repo_relative(path: str | Path) -> str:
    try:
        return Path(path).resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


def _mode_argv(args: argparse.Namespace) -> list[str]:
    out = []
    out.extend(["--out", _repo_relative(args.out)])
    if args.clip:
        out.extend(["--clip", _render_asset(args.clip, args)])
    if args.checkpoint:
        out.extend(["--checkpoint", _render_asset(args.checkpoint, args)])
    if args.decode_variant != serving.DEFAULT_DECODE_VARIANT:
        out.extend(["--decode-variant", args.decode_variant])
    return out


def record_run(doc: dict, *, mode: str, args: argparse.Namespace,
               exit_code: int, ok: bool) -> None:
    entry = {
        "mode": mode,
        "command": render_command(mode, args),
        "argv": shlex.split(render_command(mode, args)),
        "exit_code": int(exit_code),
        "ok": bool(ok),
        "utc": utc_now(),
        "interpreter": sys.executable,
        "torch_version": _torch_version(),
    }
    runs = [r for r in doc.get("runs", []) if r.get("mode") != mode]
    runs.append(entry)
    doc["runs"] = runs


def update_meta(doc: dict, *, args: argparse.Namespace) -> None:
    doc["schema"] = EVIDENCE_SCHEMA
    doc["task"] = TASK_ID
    doc["generated_at_utc"] = utc_now()
    doc["interpreter"] = sys.executable
    doc["python_version"] = _python_version()
    doc["torch_version"] = _torch_version()
    doc["array_digest_scheme"] = serving.ARRAY_DIGEST_SCHEME
    doc["artifact_shas"] = artifact_shas()
    doc["resource_gate"] = resource_gate(threads=args.threads)
    doc["default_decode_variant"] = serving.DEFAULT_DECODE_VARIANT
    doc["claims"] = {
        "training_performed": False,
        "gpu_runtime_created": False,
        "checkpoint_updated": False,
        "cer_wer_claimed": False,
        "model_quality_claimed": False,
        "falcon_historical_values_used_as_local_baseline": False,
    }
    provenance = doc.get("provenance") or {}
    doc["falcon_artifacts_copied_into_repo"] = provenance.get(
        "copied_into_repo", None)


# --------------------------------------------------------------------------- #
# real instrumentation (never self-reported)
# --------------------------------------------------------------------------- #
class Counter:
    """Counts the three heavy calls by patching the actual call sites."""

    def __init__(self) -> None:
        self.counts: dict[str, int] = {}
        self.times: dict[str, float] = {}
        self._in_beam = False
        self._installed = False
        self._originals = None

    def install(self, engine) -> None:
        orig_encode = engine._encode
        orig_beam = engine._beam_fn
        orig_dec = engine._dec.forward

        def enc(*a, **k):
            start = time.perf_counter()
            try:
                return orig_encode(*a, **k)
            finally:
                self.times["encode"] = self.times.get("encode", 0.0) + (
                    time.perf_counter() - start) * 1000.0
                self.counts["encode"] = self.counts.get("encode", 0) + 1

        def bm(*a, **k):
            start = time.perf_counter()
            self._in_beam = True
            try:
                return orig_beam(*a, **k)
            finally:
                self._in_beam = False
                self.times["beam"] = self.times.get("beam", 0.0) + (
                    time.perf_counter() - start) * 1000.0
                self.counts["beam"] = self.counts.get("beam", 0) + 1

        def dec_forward(*a, **k):
            if self._in_beam:
                return orig_dec(*a, **k)
            start = time.perf_counter()
            try:
                return orig_dec(*a, **k)
            finally:
                self.times["tf"] = self.times.get("tf", 0.0) + (
                    time.perf_counter() - start) * 1000.0
                self.counts["tf"] = self.counts.get("tf", 0) + 1

        engine._encode = enc
        engine._beam_fn = bm
        engine._dec.forward = dec_forward
        self._originals = (engine, orig_encode, orig_beam, orig_dec)
        self._installed = True

    def uninstall(self) -> None:
        if not self._installed:
            return
        engine, orig_encode, orig_beam, orig_dec = self._originals
        engine._encode = orig_encode
        engine._beam_fn = orig_beam
        engine._dec.forward = orig_dec
        self._installed = False

    def reset(self) -> None:
        self.counts = {"encode": 0, "beam": 0, "tf": 0}
        self.times = {"encode": 0.0, "beam": 0.0, "tf": 0.0}

    def snapshot(self) -> tuple[dict[str, int], dict[str, float]]:
        return dict(self.counts), {k: round(v, 3) for k, v in self.times.items()}


# --------------------------------------------------------------------------- #
# measurements
# --------------------------------------------------------------------------- #
def measure_native(engine, counter: Counter, frames) -> dict[str, Any]:
    engine.clear_decode_cache()
    counter.reset()
    start = time.perf_counter()
    result = engine.transcribe(frames)
    wall = (time.perf_counter() - start) * 1000.0
    counts, times = counter.snapshot()
    return {
        "wall_ms": wall,
        "counts": counts,
        "component_ms": times,
        "text": result["text"],
        "token_ids_sha256": result["token_ids_sha256"],
        "result": result,
    }


def measure_turn(engine, counter: Counter, frames) -> dict[str, Any]:
    engine.clear_decode_cache()
    counter.reset()
    start = time.perf_counter()
    native = engine.transcribe(frames)
    confidence = engine.transcribe_with_confidence(frames)
    wall = (time.perf_counter() - start) * 1000.0
    counts, times = counter.snapshot()
    return {
        "wall_ms": wall,
        "counts": counts,
        "component_ms": times,
        "text": native["text"],
        "token_ids_sha256": native["token_ids_sha256"],
        "conf_token_ids_sha256": confidence["token_ids_sha256"],
    }


def median_components(runs: list[dict[str, Any]]) -> dict[str, Any]:
    def med(key):
        return round(statistics.median(r[key] for r in runs), 3)

    return {
        "wall_ms": med("wall_ms"),
        "component_ms": {
            k: round(statistics.median(r["component_ms"][k] for r in runs), 3)
            for k in ("encode", "beam", "tf")
        },
        "counts": dict(runs[0]["counts"]),
        "text": runs[0].get("text"),
        "token_ids_sha256": runs[0].get("token_ids_sha256"),
    }


def clip_meta(frames, streams: Path, models_dir: Path, clip: Path) -> dict[str, Any]:
    # Private roots are recorded as logical aliases only; no absolute private
    # path is pinned in the evidence.
    return {
        "ref": serving.asset_ref(clip, models_dir),
        "T": int(frames.shape[0]),
        "fps": 25.0,
        "duration_s": round(frames.shape[0] / 25.0, 3),
        "lip88_official_sha256": serving.array_sha256(frames),
        "engine_input_sha256": serving.array_sha256(serving.frontend88(frames)),
        "streams_npz_sha256": sha256_file(streams),
    }


def clip_T(clip: Path) -> int:
    import numpy as np

    data = np.load(Path(clip) / "streams.npz", allow_pickle=False)
    return int(data["lip88_official"].shape[0])


def select_invariance_clips(main_clip: Path, models_dir: Path,
                            need: int = REQUIRED_CLIPS) -> tuple[list[Path], str]:
    """Deterministically pick >=4 real dev clips, including one with T>120."""
    main_clip = Path(main_clip).resolve()
    streams_root = Path(models_dir) / "shofo_dualflare_v1" / "streams" / "dual"
    chosen = [main_clip]
    same_video = sorted(p.resolve() for p in main_clip.parent.glob("sent*"))
    others = sorted(p.resolve() for p in streams_root.glob("*/sent*"))
    for candidate in same_video + others:
        if candidate == main_clip or not (candidate / "streams.npz").is_file():
            continue
        if candidate in chosen:
            continue
        chosen.append(candidate)
        if len(chosen) >= need:
            break
    def has_long(items):
        return any(clip_T(p) > REQUIRED_LONG_T for p in items)

    if not has_long(chosen):
        for candidate in others:
            if candidate in chosen or not (candidate / "streams.npz").is_file():
                continue
            if clip_T(candidate) > REQUIRED_LONG_T:
                chosen[-1] = candidate
                break
    selection = ("first same-video sents in lexical order, then the first "
                 "lexical dev clips; one clip is forced to T>120")
    return chosen, selection


def _build_engine(args: argparse.Namespace, *, cache: bool,
                  zero_face: bool) -> tuple[Any, Path]:
    models_dir = serving.resolve_models_dir(args.models_dir)
    checkpoint = serving.resolve_checkpoint(args.checkpoint, models_dir=models_dir)
    engine = serving.ServingEngine(
        decode_variant=args.decode_variant,
        beam_size=args.beam_size,
        threads=args.threads,
        checkpoint=checkpoint,
        models_dir=models_dir,
        enable_cache=cache,
        enable_zero_face=zero_face,
        seed=args.seed,
    ).load()
    return engine, models_dir


def _baseline_payload(engine, counter: Counter, args: argparse.Namespace, *,
                      frames, streams: Path, clip: Path, checkpoint: Path,
                      pretrained: Path, models_dir: Path,
                      measured_inline: bool) -> dict:
    """Measure the pre-optimization semantics on an already loaded engine."""
    import torch

    engine.set_optimizations(cache=False, zero_face=False)
    native_runs = [measure_native(engine, counter, frames)
                   for _ in range(args.runs)]
    turn_runs = [measure_turn(engine, counter, frames)
                 for _ in range(args.runs)]
    native = median_components(native_runs)
    turn = median_components(turn_runs)
    native.pop("result", None)

    sample = native_runs[0]["result"]
    serialize_times = []
    for _ in range(5):
        start = time.perf_counter()
        json.dumps(sample, ensure_ascii=False, default=str)
        serialize_times.append((time.perf_counter() - start) * 1000.0)
    serialize_median = round(statistics.median(serialize_times), 3)

    return {
        "command": None,  # filled by the run record
        "measured_inline": bool(measured_inline),
        "interpreter": sys.executable,
        "python_version": _python_version(),
        "torch_version": torch.__version__,
        "torch_threads": int(torch.get_num_threads()),
        "seed": int(args.seed),
        "decode_variant": engine.decode_variant,
        "decoder_version": engine.decoder_version,
        "beam_size": engine.beam_size,
        "len_penalty": engine.len_penalty,
        "checkpoint": {
            "ref": serving.asset_ref(checkpoint, models_dir),
            "sha256": sha256_file(checkpoint),
            "pinned_sha256": serving.PINNED_CHECKPOINT_SHA256,
            "sha_matches_pinned": (
                sha256_file(checkpoint) == serving.PINNED_CHECKPOINT_SHA256),
        },
        "pretrained": {
            "ref": serving.asset_ref(pretrained, models_dir),
            "sha256": sha256_file(pretrained),
        },
        "clip": clip_meta(frames, streams, models_dir, clip),
        "pre_optimization_semantics": {
            "enable_cache": False,
            "enable_zero_face": False,
        },
        "n_runs": int(args.runs),
        "native_scope": native,
        "turn_scope": turn,
        "serialize_median_ms": serialize_median,
        "page_display_formula": (
            "native_median_ms + json_serialize_median_ms (local surrogate; no "
            "falcon historical value is used)"),
        "page_display_ms": round(native["wall_ms"] + serialize_median, 3),
        "falcon_historical_values_used_as_local_baseline": False,
        "determinism_self_check": engine.perf_counters()["determinism_self_check"],
        "resource_gate": resource_gate(threads=args.threads),
    }


def measure_baseline_section(args: argparse.Namespace) -> tuple[dict, Any, Any]:
    """Build the pinned model and measure the pre-optimization semantics."""
    models_dir = serving.resolve_models_dir(args.models_dir)
    clip = serving.resolve_clip(args.clip, models_dir=models_dir)
    checkpoint = serving.resolve_checkpoint(args.checkpoint, models_dir=models_dir)
    pretrained = serving.resolve_pretrained(args.pretrained, models_dir=models_dir)
    frames, streams = serving.load_clip_frames(clip)

    engine = serving.ServingEngine(
        decode_variant=args.decode_variant,
        beam_size=args.beam_size,
        threads=args.threads,
        checkpoint=checkpoint,
        pretrained=pretrained,
        models_dir=models_dir,
        enable_cache=False,
        enable_zero_face=False,
        seed=args.seed,
    ).load()
    counter = Counter()
    counter.install(engine)
    payload = _baseline_payload(
        engine, counter, args, frames=frames, streams=streams, clip=clip,
        checkpoint=checkpoint, pretrained=pretrained, models_dir=models_dir,
        measured_inline=False)
    counter.uninstall()
    return payload, engine, frames


def run_zero_face(engine, args: argparse.Namespace, *,
                  baseline_section: dict | None) -> dict:
    """Equivalence, non-zero fallback, and the encoder-only median ratio."""
    import torch

    models_dir = serving.resolve_models_dir(args.models_dir)
    clip = serving.resolve_clip(args.clip, models_dir=models_dir)
    frames, _streams = serving.load_clip_frames(clip)
    base = serving.determinism_self_check_frames(max(ZERO_FACE_GRID))

    per_T = []
    all_equal = True
    all_sha_equal = True
    for T in ZERO_FACE_GRID:
        sample = base[:T]
        engine.set_optimizations(cache=False, zero_face=True)
        pack_const, _ = engine.encode_only(sample)
        engine.set_optimizations(cache=False, zero_face=False)
        pack_real, _ = engine.encode_only(sample)
        const_out = pack_const["encoder_out"]
        real_out = pack_real["encoder_out"]
        equal = bool(torch.equal(const_out, real_out))
        sha_const = serving.array_sha256(const_out.detach().cpu().numpy())
        sha_real = serving.array_sha256(real_out.detach().cpu().numpy())
        all_equal = all_equal and equal
        all_sha_equal = all_sha_equal and sha_const == sha_real
        per_T.append({
            "T": int(T),
            "equal": equal,
            "sha_equal": sha_const == sha_real,
            "encoder_out_sha256": sha_const,
        })

    engine.set_optimizations(cache=False, zero_face=True)
    face_mod = engine._enc.feature_extractor_video_face
    const = face_mod._zero_face_const
    engine.reset_zero_face_stats()
    torch.manual_seed(int(args.seed))
    nonzero = torch.rand(1, 1, 16, 88, 88, dtype=torch.float32)
    out = face_mod(nonzero)
    fallback_nonzero = bool(engine._zero_face_stats.get("fallback")) and not bool(
        torch.equal(out, const.repeat(1, 1, 16)))

    def encoder_ms(zero_face: bool) -> float:
        engine.set_optimizations(cache=False, zero_face=zero_face)
        times = []
        for _ in range(3):
            start = time.perf_counter()
            engine.encode_only(frames)
            times.append((time.perf_counter() - start) * 1000.0)
        return round(statistics.median(times), 3)

    real_ms = encoder_ms(False)
    const_ms = encoder_ms(True)
    ratio = round(const_ms / real_ms, 4) if real_ms else 1e9
    engine.set_optimizations(cache=True, zero_face=True)

    baseline_single_encode = None
    encoder_vs_baseline_ratio = None
    if baseline_section:
        try:
            turn = baseline_section["turn_scope"]
            baseline_single_encode = round(
                float(turn["component_ms"]["encode"])
                / int(turn["counts"]["encode"]), 3)
            encoder_vs_baseline_ratio = (
                round(const_ms / baseline_single_encode, 4)
                if baseline_single_encode else None)
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            baseline_single_encode = None
            encoder_vs_baseline_ratio = None

    ok = (all_equal and all_sha_equal and fallback_nonzero
          and ratio <= ENCODER_RATIO_MAX
          and (encoder_vs_baseline_ratio is None
               or encoder_vs_baseline_ratio <= ENCODER_RATIO_MAX))
    return {
        "clip": serving.asset_ref(clip, models_dir),
        "clip_sha256": serving.array_sha256(frames),
        "T_values": list(ZERO_FACE_GRID),
        "per_T": per_T,
        "all_equal": all_equal,
        "all_sha_equal": all_sha_equal,
        "fallback_nonzero": fallback_nonzero,
        "const_sha256": engine._zero_face_stats.get("const_sha256"),
        "const_shape": engine._zero_face_stats.get("const_shape"),
        "encoder_real_ms": real_ms,
        "encoder_const_ms": const_ms,
        "encoder_ratio": ratio,
        "encoder_ratio_max": ENCODER_RATIO_MAX,
        "encoder_speedup": round(real_ms / const_ms, 3) if const_ms else None,
        "baseline_single_encode_ms": baseline_single_encode,
        "encoder_vs_baseline_ratio": encoder_vs_baseline_ratio,
        "ok": ok,
    }


def run_cache_key_invalidation(engine) -> dict:
    """Prove each cache-key component changes the key, and real misses occur."""
    frames_a = serving.determinism_self_check_frames(16)
    frames_b = frames_a.copy()
    frames_b[0, 0, 0] = (int(frames_b[0, 0, 0]) + 1) % 256

    engine.set_optimizations(cache=True, zero_face=True)
    engine.clear_decode_cache()
    base_key = engine.decode_cache_key(frames_a)
    key_input = engine.decode_cache_key(frames_b)
    key_beam = engine.decode_cache_key(frames_a, engine.beam_size - 1)
    key_len = engine.decode_cache_key(frames_a, len_penalty=engine.len_penalty + 0.1)
    key_device = engine.decode_cache_key(frames_a, device="cuda:0")
    key_version = engine.decode_cache_key(
        frames_a, decoder_version="FLARE_DECODER_OTHER")

    misses_before = engine.perf_counters()["decode_cache_misses"]
    engine.transcribe(frames_a)          # warm (miss)
    engine.transcribe(frames_a)          # hit
    misses_after_hit = engine.perf_counters()["decode_cache_misses"]
    engine.transcribe(frames_b)          # input sha changed -> miss
    misses_after_input = engine.perf_counters()["decode_cache_misses"]
    engine.transcribe_k50(frames_b, k=max(2, engine.beam_size - 1))  # beam -> miss
    misses_after_beam = engine.perf_counters()["decode_cache_misses"]

    original_penalty = engine.len_penalty
    engine.len_penalty = original_penalty + 0.1
    try:
        engine.transcribe(frames_b)      # len penalty -> miss
        misses_after_penalty = engine.perf_counters()["decode_cache_misses"]
    finally:
        engine.len_penalty = original_penalty

    # Device component: ``cpu:0`` is still CPU execution (torch normalises it),
    # but the key string differs, so a real decode misses the cache.  This is
    # an exercised miss, not a key-only claim.
    original_device = engine.device
    engine.device = "cpu:0"
    try:
        engine.transcribe(frames_b)      # device component -> miss
        misses_after_device = engine.perf_counters()["decode_cache_misses"]
    finally:
        engine.device = original_device

    # Decoder-version component: change the version string, decode again.
    original_version = engine.decoder_version
    engine.decoder_version = "FLARE_DECODER_OTHER"
    try:
        engine.transcribe(frames_b)      # decoder version -> miss
        misses_after_version = engine.perf_counters()["decode_cache_misses"]
    finally:
        engine.decoder_version = original_version
    engine.clear_decode_cache()

    return {
        "base_key": list(base_key),
        "key_fields": ["input_sha256", "beam_size", "len_penalty", "device",
                       "decoder_version"],
        "input_sha_differs": key_input[0] != base_key[0],
        "beam_size_differs": key_beam[1] != base_key[1],
        "len_penalty_differs": key_len[2] != base_key[2],
        "device_differs": key_device[3] != base_key[3],
        "decoder_version_differs": key_version[4] != base_key[4],
        "misses_before": misses_before,
        "misses_after_hit": misses_after_hit,
        "misses_after_input_change": misses_after_input,
        "misses_after_beam_change": misses_after_beam,
        "misses_after_len_penalty_change": misses_after_penalty,
        "misses_after_device_change": misses_after_device,
        "misses_after_decoder_version_change": misses_after_version,
        "hit_from_cache": misses_after_hit == misses_before + 1,
        "miss_on_input_change": misses_after_input == misses_after_hit + 1,
        "miss_on_beam_change": misses_after_beam == misses_after_input + 1,
        "miss_on_len_penalty_change": (
            misses_after_penalty == misses_after_beam + 1),
        "device_change_exercised": True,
        "device_change_note": (
            "device component set to cpu:0 for one call; torch still executes "
            "on CPU, but the key differs and a real decode misses"),
        "miss_on_device_change": misses_after_device == misses_after_penalty + 1,
        "miss_on_decoder_version_change": (
            misses_after_version == misses_after_device + 1),
    }


def run_single_decode(args: argparse.Namespace, doc: dict) -> tuple[dict, bool]:
    """Enable both optimizations and prove the after readings."""
    import torch

    models_dir = serving.resolve_models_dir(args.models_dir)
    clip = serving.resolve_clip(args.clip, models_dir=models_dir)
    checkpoint = serving.resolve_checkpoint(args.checkpoint, models_dir=models_dir)
    pretrained = serving.resolve_pretrained(args.pretrained, models_dir=models_dir)
    frames, streams = serving.load_clip_frames(clip)

    engine = serving.ServingEngine(
        decode_variant=args.decode_variant,
        beam_size=args.beam_size,
        threads=args.threads,
        checkpoint=checkpoint,
        pretrained=pretrained,
        models_dir=models_dir,
        enable_cache=True,
        enable_zero_face=True,
        seed=args.seed,
    ).load()
    counter = Counter()
    counter.install(engine)

    baseline = doc.get("baseline")
    baseline_source = "receipt"
    same_settings = bool(
        baseline
        and baseline.get("decode_variant") == engine.decode_variant
        and baseline.get("beam_size") == engine.beam_size
        and baseline.get("seed") == engine.seed
        and baseline.get("torch_threads") == int(args.threads)
        and (baseline.get("checkpoint") or {}).get("sha256") == sha256_file(checkpoint)
        and (baseline.get("clip") or {}).get("lip88_official_sha256")
        == serving.array_sha256(frames)
    )
    if not same_settings:
        # Re-measure the baseline on the *same* loaded model (avoids a second
        # copy of the 2.1 GB checkpoint) and record it as measured inline.
        baseline = _baseline_payload(
            engine, counter, args, frames=frames, streams=streams, clip=clip,
            checkpoint=checkpoint, pretrained=pretrained,
            models_dir=models_dir, measured_inline=True)
        doc["baseline"] = baseline
        baseline_source = "measured_inline"
        engine.set_optimizations(cache=True, zero_face=True)
    else:
        baseline["measured_inline"] = False

    native_runs = [measure_native(engine, counter, frames)
                   for _ in range(args.runs)]
    turn_runs = [measure_turn(engine, counter, frames)
                 for _ in range(args.runs)]
    native = median_components(native_runs)
    native.pop("result", None)
    turn = median_components(turn_runs)

    # Text/token invariance against the same-variant pre-optimization decode.
    clips, selection = select_invariance_clips(clip, models_dir)
    clip_records = []
    for item in clips:
        item_frames, _item_streams = serving.load_clip_frames(item)
        engine.set_optimizations(cache=False, zero_face=False)
        engine.clear_decode_cache()
        base_result = engine.transcribe(item_frames)
        engine.set_optimizations(cache=True, zero_face=True)
        engine.clear_decode_cache()
        opt_result = engine.transcribe(item_frames)
        clip_records.append({
            "clip": serving.asset_ref(item, models_dir),
            "T": int(item_frames.shape[0]),
            "lip88_official_sha256": serving.array_sha256(item_frames),
            "text": opt_result["text"],
            "token_ids_sha256": opt_result["token_ids_sha256"],
            "text_same": opt_result["text"] == base_result["text"],
            "token_ids_same": (
                opt_result["token_ids_sha256"] == base_result["token_ids_sha256"]),
        })

    zero_face = run_zero_face(engine, args, baseline_section=baseline)
    invalidation = run_cache_key_invalidation(engine)
    counter.uninstall()

    turn_max = round(TURN_RATIO_MAX * float(baseline["turn_scope"]["wall_ms"]), 6)
    native_max = round(
        NATIVE_RATIO_MAX * float(baseline["native_scope"]["wall_ms"]), 6)
    det = engine.perf_counters()["determinism_self_check"] or {}

    payload = {
        "measured_inline_baseline": baseline_source == "measured_inline",
        "baseline_source": baseline_source,
        "interpreter": sys.executable,
        "torch_version": torch.__version__,
        "torch_threads": int(torch.get_num_threads()),
        "seed": int(args.seed),
        "decode_variant": engine.decode_variant,
        "decoder_version": engine.decoder_version,
        "beam_size": engine.beam_size,
        "len_penalty": engine.len_penalty,
        "checkpoint": {
            "ref": serving.asset_ref(checkpoint, models_dir),
            "sha256": sha256_file(checkpoint),
            "pinned_sha256": serving.PINNED_CHECKPOINT_SHA256,
            "sha_matches_pinned": (
                sha256_file(checkpoint) == serving.PINNED_CHECKPOINT_SHA256),
        },
        "clip": clip_meta(frames, streams, models_dir, clip),
        "n_runs": int(args.runs),
        "native_scope": native,
        "turn_scope": turn,
        "thresholds": {"turn_max_ms": turn_max, "native_max_ms": native_max},
        "threshold_formula": {
            "turn_max_ms": f"{TURN_RATIO_MAX} x baseline.turn_scope.wall_ms",
            "native_max_ms": f"{NATIVE_RATIO_MAX} x baseline.native_scope.wall_ms",
            "baseline_source": baseline_source,
        },
        "ratios": {
            "turn_vs_baseline": round(
                turn["wall_ms"] / float(baseline["turn_scope"]["wall_ms"]), 4),
            "native_vs_baseline": round(
                native["wall_ms"] / float(baseline["native_scope"]["wall_ms"]), 4),
        },
        "clips": clip_records,
        "clip_selection": selection,
        "has_clip_above_T120": any(
            c["T"] > REQUIRED_LONG_T for c in clip_records),
        "zero_face": zero_face,
        "cache_key_invalidation": invalidation,
        "determinism_self_check": det,
        "resource_gate": resource_gate(threads=args.threads),
    }

    zf = zero_face
    inv = invalidation
    ok = (
        turn["counts"].get("encode") == 1
        and turn["counts"].get("beam") == 1
        and turn["counts"].get("tf") == 1
        and native["counts"].get("encode") == 1
        and native["counts"].get("beam") == 1
        and float(turn["wall_ms"]) <= turn_max + FLOAT_TOLERANCE
        and float(native["wall_ms"]) <= native_max + FLOAT_TOLERANCE
        and len(clip_records) >= REQUIRED_CLIPS
        and any(c["T"] > REQUIRED_LONG_T for c in clip_records)
        and all(c["text_same"] and c["token_ids_same"] for c in clip_records)
        and zf["all_equal"] and zf["all_sha_equal"] and zf["fallback_nonzero"]
        and zf["encoder_ratio"] <= ENCODER_RATIO_MAX
        and bool(det.get("ok"))
        and len(set(det.get("token_ids_sha256") or [])) == 1
        and inv["hit_from_cache"] and inv["miss_on_input_change"]
        and inv["miss_on_beam_change"] and inv["miss_on_len_penalty_change"]
        and inv["miss_on_device_change"] and inv["miss_on_decoder_version_change"]
        and inv["input_sha_differs"] and inv["beam_size_differs"]
        and inv["len_penalty_differs"] and inv["device_differs"]
        and inv["decoder_version_differs"]
        and payload["checkpoint"]["sha_matches_pinned"]
        and payload["checkpoint"]["sha256"] == baseline["checkpoint"]["sha256"]
        and payload["decode_variant"] == baseline["decode_variant"]
    )
    return payload, ok


def run_routes(engine, args: argparse.Namespace) -> tuple[dict, bool]:
    """Sentence/span/K50/R0 share the same cache and perform one decode."""
    models_dir = serving.resolve_models_dir(args.models_dir)
    clip = serving.resolve_clip(args.clip, models_dir=models_dir)
    frames, _streams = serving.load_clip_frames(clip)
    counter = Counter()
    counter.install(engine)

    def k50_turn() -> dict:
        engine.clear_decode_cache()
        counter.reset()
        native = engine.transcribe(frames)
        k50 = engine.transcribe_k50(frames)
        counts, times = counter.snapshot()
        return {
            "counts": counts,
            "component_ms": times,
            "text": native["text"],
            "k50_text": k50["text"],
            "token_ids_sha256": native["token_ids_sha256"],
            "k50": k50["k50"],
        }

    engine.set_optimizations(cache=True, zero_face=True)
    sentence = k50_turn()
    span = copy.deepcopy(k50_turn())

    engine.clear_decode_cache()
    counter.reset()
    native_r0 = engine.transcribe(frames)
    confidence = engine.transcribe_with_confidence(frames)
    r0_counts, r0_times = counter.snapshot()
    r0 = {
        "counts": r0_counts,
        "component_ms": r0_times,
        "text": native_r0["text"],
        "confidence_text": confidence["text"],
        "token_ids_sha256": native_r0["token_ids_sha256"],
        "confidence_token_ids_sha256": confidence["token_ids_sha256"],
    }

    # Same-variant pre-optimization K50 for a bit-for-bit statistics check.
    engine.set_optimizations(cache=False, zero_face=False)
    engine.clear_decode_cache()
    base_k50 = engine.transcribe_k50(frames)["k50"]
    engine.set_optimizations(cache=True, zero_face=True)
    counter.uninstall()

    after_k50 = sentence["k50"]
    n = min(len(base_k50["hyps_scores"]), len(after_k50["hyps_scores"]))
    hyps_diff = max((abs(base_k50["hyps_scores"][i] - after_k50["hyps_scores"][i])
                     for i in range(n)), default=0.0)
    margin_diff = abs((base_k50["score_margin"] or 0.0)
                      - (after_k50["score_margin"] or 0.0))
    consensus_diff = abs(base_k50["consensus_top1_text_fraction"]
                         - after_k50["consensus_top1_text_fraction"])
    payload = {
        "clip": serving.asset_ref(clip, models_dir),
        "decode_variant": engine.decode_variant,
        "sentence": sentence,
        "span": span,
        "r0": r0,
        "k50_text_same": sentence["text"] == sentence["k50_text"],
        "r0_text_same": r0["text"] == r0["confidence_text"],
        "r0_token_ids_same": r0["token_ids_sha256"] == r0["confidence_token_ids_sha256"],
        "hyps_count_same": (
            len(base_k50["hyps_scores"]) == len(after_k50["hyps_scores"])),
        "hyps_scores_max_abs_diff": round(hyps_diff, 9),
        "score_margin_max_abs_diff": round(margin_diff, 9),
        "consensus_max_abs_diff": round(consensus_diff, 9),
        "baseline_k50": {
            "score_margin": base_k50["score_margin"],
            "consensus_top1_text_fraction":
                base_k50["consensus_top1_text_fraction"],
        },
        "float_tolerance": FLOAT_TOLERANCE,
    }
    expected = {"encode": 1, "beam": 1, "tf": 0}
    ok = (
        sentence["counts"] == expected
        and span["counts"] == expected
        and r0["counts"] == {"encode": 1, "beam": 1, "tf": 1}
        and payload["k50_text_same"] and payload["r0_text_same"]
        and payload["r0_token_ids_same"] and payload["hyps_count_same"]
        and payload["hyps_scores_max_abs_diff"] <= FLOAT_TOLERANCE
        and payload["score_margin_max_abs_diff"] <= FLOAT_TOLERANCE
        and payload["consensus_max_abs_diff"] <= FLOAT_TOLERANCE
    )
    return payload, ok


# --------------------------------------------------------------------------- #
# provenance
# --------------------------------------------------------------------------- #
def run_provenance(args: argparse.Namespace) -> tuple[dict, bool]:
    raw_root = args.falcon_root or os.environ.get("FLARE_FALCON_ROOT")
    if not raw_root:
        payload = {
            "ok": False,
            "error": "FLARE_FALCON_ROOT is not set; fail closed",
            "falcon_root": None,
            "files": [],
            "copied_into_repo": None,
        }
        return payload, False
    root = Path(raw_root).expanduser().resolve()
    files = []
    all_match = True
    for rel, expected in FALCON_FILES:
        path = root / rel
        record = {
            "ref": f"$FLARE_FALCON_ROOT/{rel}",
            "relative_path": rel,
            "expected_sha256": expected,
            "present": path.is_file(),
        }
        if path.is_file():
            actual = sha256_file(path)
            record.update({
                "sha256": actual,
                "bytes": path.stat().st_size,
                "match": actual == expected,
            })
            all_match = all_match and actual == expected
        else:
            record.update({"sha256": None, "bytes": None, "match": False})
            all_match = False
        files.append(record)
    copies = [rel for rel, _expected in FALCON_FILES if (REPO_ROOT / rel).exists()]
    payload = {
        "ok": bool(all_match and not copies),
        "falcon_root": "$FLARE_FALCON_ROOT",
        "falcon_root_source": ("--falcon-root" if args.falcon_root
                               else "FLARE_FALCON_ROOT"),
        "files": files,
        "all_sha_match": all_match,
        "copied_into_repo": copies,
        "copied_paths_checked": [rel for rel, _expected in FALCON_FILES],
        "reference_only": True,
        "note": ("falcon CPU-PERF artifacts are read through FLARE_FALCON_ROOT; "
                 "they are provenance references, never local measurements, and "
                 "no falcon artifact is copied into this repository"),
    }
    return payload, bool(payload["ok"])


# --------------------------------------------------------------------------- #
# selftest (one load; used by tests/test_cpu_perf.py)
# --------------------------------------------------------------------------- #
def run_selftest(args: argparse.Namespace) -> tuple[dict, bool]:
    models_dir = serving.resolve_models_dir(args.models_dir)
    main_clip = serving.resolve_clip(args.clip, models_dir=models_dir)
    engine, _models_dir = _build_engine(args, cache=True, zero_face=True)

    # Text/token invariance on a small real clip (cheap but real).
    small = main_clip.parent / "sent005"
    if not (small / "streams.npz").is_file():
        small = main_clip
    small_frames, _streams = serving.load_clip_frames(small)
    engine.set_optimizations(cache=False, zero_face=False)
    engine.clear_decode_cache()
    baseline_result = engine.transcribe(small_frames)
    engine.set_optimizations(cache=True, zero_face=True)
    engine.clear_decode_cache()
    optimized_result = engine.transcribe(small_frames)

    zero_face = run_zero_face(engine, args, baseline_section=None)
    invalidation = run_cache_key_invalidation(engine)

    counter = Counter()
    counter.install(engine)
    turn = measure_turn(engine, counter, small_frames)
    counter.uninstall()
    det = engine.perf_counters()["determinism_self_check"] or {}

    payload = {
        "decode_variant": engine.decode_variant,
        "default_decode_variant": serving.DEFAULT_DECODE_VARIANT,
        "decoder_version": engine.decoder_version,
        "seed": engine.seed,
        "torch_threads": engine.receipt.get("torch_num_threads"),
        "checkpoint_sha256": engine.receipt["runtime"]["checkpoint_file_sha256"],
        "clip": serving.asset_ref(small, models_dir),
        "zero_face": zero_face,
        "cache_key_invalidation": invalidation,
        "turn_counts": turn["counts"],
        "text_invariance": {
            "text_same": optimized_result["text"] == baseline_result["text"],
            "token_ids_same": (
                optimized_result["token_ids_sha256"]
                == baseline_result["token_ids_sha256"]),
            "text": optimized_result["text"],
            "token_ids_sha256": optimized_result["token_ids_sha256"],
        },
        "determinism_self_check": det,
    }
    ok = (
        zero_face["ok"]
        and invalidation["hit_from_cache"]
        and invalidation["miss_on_input_change"]
        and invalidation["miss_on_beam_change"]
        and invalidation["miss_on_len_penalty_change"]
        and invalidation["miss_on_device_change"]
        and invalidation["miss_on_decoder_version_change"]
        and invalidation["input_sha_differs"]
        and invalidation["beam_size_differs"]
        and invalidation["len_penalty_differs"]
        and invalidation["device_differs"]
        and invalidation["decoder_version_differs"]
        and turn["counts"] == {"encode": 1, "beam": 1, "tf": 1}
        and payload["text_invariance"]["text_same"]
        and payload["text_invariance"]["token_ids_same"]
        and bool(det.get("ok"))
        and len(set(det.get("token_ids_sha256") or [])) == 1
        and serving.DEFAULT_DECODE_VARIANT == "legacy"
    )
    return payload, ok


# --------------------------------------------------------------------------- #
# validators (pure; the mutation oracle)
# --------------------------------------------------------------------------- #
def validate_baseline(doc: dict) -> list[str]:
    bad: list[str] = []
    section = doc.get("baseline")
    if not isinstance(section, dict) or not section:
        return ["baseline section missing"]
    checkpoint = section.get("checkpoint") or {}
    if checkpoint.get("sha256") != serving.PINNED_CHECKPOINT_SHA256:
        bad.append("baseline checkpoint SHA is not the pinned SHA-256")
    if checkpoint.get("sha_matches_pinned") is not True:
        bad.append("baseline checkpoint SHA does not match the pin")
    if section.get("decode_variant") not in serving.DECODE_VARIANTS:
        bad.append(f"unknown decode variant {section.get('decode_variant')}")
    native = section.get("native_scope") or {}
    turn = section.get("turn_scope") or {}
    nc = native.get("counts") or {}
    tc = turn.get("counts") or {}
    if (nc.get("encode"), nc.get("beam"), nc.get("tf", 0)) != (1, 1, 0):
        bad.append(f"native counts must be encode=1,beam=1,tf=0; got {nc}")
    if (tc.get("encode"), tc.get("beam"), tc.get("tf")) != (3, 2, 1):
        bad.append(f"baseline turn counts must be encode=3,beam=2,tf=1; got {tc}")
    nw = float(native.get("wall_ms") or 0)
    tw = float(turn.get("wall_ms") or 0)
    if nw <= 0 or tw <= 0:
        bad.append("baseline medians must be positive")
    if not (tw > nw):
        bad.append("turn median must exceed native median (scope swap)")
    page = section.get("page_display_ms")
    serialize = section.get("serialize_median_ms")
    if page is None or serialize is None:
        bad.append("page_display_ms / serialize_median_ms missing")
    elif abs(float(page) - round(nw + float(serialize), 3)) > FLOAT_TOLERANCE:
        bad.append("page_display_ms does not match its recorded formula")
    clip = section.get("clip") or {}
    if not clip.get("lip88_official_sha256"):
        bad.append("clip SHA missing")
    if int(clip.get("T") or 0) < 8:
        bad.append("clip T invalid")
    if section.get("falcon_historical_values_used_as_local_baseline") is not False:
        bad.append("a falcon historical value was used as the local baseline")
    return bad


def validate_single_decode(doc: dict) -> list[str]:
    bad: list[str] = []
    section = doc.get("single_decode")
    baseline = doc.get("baseline")
    if not isinstance(section, dict) or not section:
        return ["single_decode section missing"]
    if not isinstance(baseline, dict) or not baseline:
        return ["baseline section missing"]
    for key in ("decode_variant", "beam_size", "seed"):
        if section.get(key) != baseline.get(key):
            bad.append(f"after {key} differs from baseline {key}")
    ack = section.get("checkpoint") or {}
    bck = baseline.get("checkpoint") or {}
    if ack.get("sha256") != bck.get("sha256"):
        bad.append("after checkpoint differs from the baseline checkpoint")
    if ack.get("sha256") != serving.PINNED_CHECKPOINT_SHA256:
        bad.append("after checkpoint SHA is not the pinned SHA-256")
    aclip = section.get("clip") or {}
    bclip = baseline.get("clip") or {}
    if aclip.get("lip88_official_sha256") != bclip.get("lip88_official_sha256"):
        bad.append("after base clip differs from the baseline clip")
    try:
        expected_turn = round(
            TURN_RATIO_MAX * float(baseline["turn_scope"]["wall_ms"]), 6)
        expected_native = round(
            NATIVE_RATIO_MAX * float(baseline["native_scope"]["wall_ms"]), 6)
    except (KeyError, TypeError, ValueError):
        return bad + ["baseline medians unreadable"]
    thresholds = section.get("thresholds") or {}
    if (thresholds.get("turn_max_ms") != expected_turn
            or thresholds.get("native_max_ms") != expected_native):
        bad.append("latency thresholds were altered (forged)")
    native = section.get("native_scope") or {}
    turn = section.get("turn_scope") or {}
    nc = native.get("counts") or {}
    tc = turn.get("counts") or {}
    if (nc.get("encode"), nc.get("beam"), nc.get("tf", 0)) != (1, 1, 0):
        bad.append(f"after native counts must be encode=1,beam=1; got {nc}")
    if (tc.get("encode"), tc.get("beam"), tc.get("tf")) != (1, 1, 1):
        bad.append(f"after turn counts must be encode=1,beam=1,tf=1; got {tc}")
    if float(turn.get("wall_ms") or 1e9) > expected_turn + FLOAT_TOLERANCE:
        bad.append(f"turn median {turn.get('wall_ms')} > {expected_turn}")
    if float(native.get("wall_ms") or 1e9) > expected_native + FLOAT_TOLERANCE:
        bad.append(f"native median {native.get('wall_ms')} > {expected_native}")
    clips = section.get("clips") or []
    if len(clips) < REQUIRED_CLIPS:
        bad.append(f"need >= {REQUIRED_CLIPS} real clips; got {len(clips)}")
    if not any(int(c.get("T") or 0) > REQUIRED_LONG_T for c in clips):
        bad.append(f"no clip with T > {REQUIRED_LONG_T}")
    for clip in clips:
        if not clip.get("text_same") or not clip.get("token_ids_same"):
            bad.append(f"clip {clip.get('clip')} changed text/token_ids")
    determinism = section.get("determinism_self_check") or {}
    if not determinism.get("ok") or len(
            set(determinism.get("token_ids_sha256") or [])) != 1:
        bad.append(f"startup determinism self-check not ok: {determinism}")
    zero_face = section.get("zero_face") or {}
    if not zero_face.get("all_equal") or not zero_face.get("all_sha_equal"):
        bad.append("zero-face encoder output is not bit-identical")
    if not zero_face.get("fallback_nonzero"):
        bad.append("non-zero face did not take the real branch (fallback)")
    if float(zero_face.get("encoder_ratio", 1e9)) > ENCODER_RATIO_MAX:
        bad.append(f"encoder ratio {zero_face.get('encoder_ratio')} > "
                   f"{ENCODER_RATIO_MAX}")
    invalidation = section.get("cache_key_invalidation") or {}
    for key in ("input_sha_differs", "beam_size_differs", "len_penalty_differs",
                "device_differs", "decoder_version_differs", "hit_from_cache",
                "miss_on_input_change", "miss_on_beam_change",
                "miss_on_len_penalty_change", "miss_on_device_change",
                "miss_on_decoder_version_change"):
        if not invalidation.get(key):
            bad.append(f"cache key component not exercised: {key}")
    return bad


VALIDATORS: dict[str, Callable[[dict], list[str]]] = {
    "baseline": validate_baseline,
    "single_decode": validate_single_decode,
}


# --------------------------------------------------------------------------- #
# mutations — every named mutation must make a validator exit non-zero
# --------------------------------------------------------------------------- #
def _mutate_doc(name: str, doc: dict) -> tuple[str, dict]:
    mutated = copy.deepcopy(doc)
    if name == "native_turn_scope_swap":
        baseline = mutated["baseline"]
        baseline["native_scope"]["wall_ms"], baseline["turn_scope"]["wall_ms"] = (
            baseline["turn_scope"]["wall_ms"],
            baseline["native_scope"]["wall_ms"],
        )
        return "baseline", mutated
    if name == "page_number_forged":
        mutated["baseline"]["page_display_ms"] = 2437.1
        return "baseline", mutated
    if name == "face_nonzero_uses_cache":
        mutated["single_decode"]["zero_face"]["fallback_nonzero"] = False
        return "single_decode", mutated
    if name == "cache_value_drift":
        mutated["single_decode"]["clips"][0]["token_ids_same"] = False
        mutated["single_decode"]["clips"][0]["text_same"] = False
        return "single_decode", mutated
    if name == "double_encode_remains":
        mutated["single_decode"]["turn_scope"]["counts"]["encode"] = 2
        return "single_decode", mutated
    if name == "native_text_rewritten":
        mutated["single_decode"]["clips"][0]["text_same"] = False
        return "single_decode", mutated
    if name == "latency_threshold_forged":
        mutated["single_decode"]["thresholds"]["turn_max_ms"] = 99999.0
        return "single_decode", mutated
    raise SystemExit(f"unknown mutation: {name}")


def run_mutations(args: argparse.Namespace) -> tuple[dict, bool]:
    doc = load_doc(args.out)
    if not doc.get("baseline") or not doc.get("single_decode"):
        payload = {
            "ok": False,
            "error": ("baseline and single-decode sections must exist in "
                      f"{args.out}; run --baseline and --single-decode first"),
            "mutations": [],
            "all_rejected": False,
        }
        return payload, False

    records = []
    with tempfile.TemporaryDirectory(prefix="fx09-mutations.") as tmp:
        for name in MUTATION_NAMES:
            phase, mutated = _mutate_doc(name, doc)
            path = Path(tmp) / f"{name}.json"
            path.write_text(json.dumps(mutated, ensure_ascii=False),
                            encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, "-I", str(Path(__file__).resolve()),
                 "--validate", phase, "--evidence", str(path)],
                capture_output=True, text=True,
            )
            try:
                payload = json.loads(proc.stdout.strip().splitlines()[-1])
            except (IndexError, json.JSONDecodeError):
                payload = {"violations": [
                    (proc.stderr.strip()[-400:] or "no output")]}
            violations = payload.get("violations") or []
            records.append({
                "name": name,
                "phase": phase,
                "rejected": proc.returncode != 0,
                "validation_exit_code": proc.returncode,
                "reason": violations[0] if violations else "NOT REJECTED",
            })
    payload = {
        "ok": all(record["rejected"] for record in records),
        "mutations": records,
        "all_rejected": all(record["rejected"] for record in records),
        "baseline_section_sha256": hashlib.sha256(
            json.dumps(doc["baseline"], sort_keys=True,
                       separators=(",", ":")).encode("utf-8")).hexdigest(),
        "single_decode_section_sha256": hashlib.sha256(
            json.dumps(doc["single_decode"], sort_keys=True,
                       separators=(",", ":")).encode("utf-8")).hexdigest(),
    }
    return payload, bool(payload["ok"])


# --------------------------------------------------------------------------- #
# SHA256SUMS
# --------------------------------------------------------------------------- #
def write_sums() -> dict:
    paths = [EVIDENCE_PATH] + [REPO_ROOT / rel for rel in ARTIFACT_FILES]
    lines = []
    for path in paths:
        if not path.is_file():
            raise SystemExit(f"cannot write sums: missing {path}")
        rel = path.relative_to(REPO_ROOT).as_posix()
        lines.append(f"{sha256_file(path)}  {rel}")
    SUMS_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMS_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"path": SUMS_PATH.relative_to(REPO_ROOT).as_posix(),
            "files": [p.relative_to(REPO_ROOT).as_posix() for p in paths]}


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="FX-09 CPU serving latency checker",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    for flag in ("provenance", "baseline", "zero-face", "single-decode",
                 "routes", "mutations", "selftest", "sums"):
        parser.add_argument(f"--{flag}", action="store_true")
    parser.add_argument("--out", default=str(EVIDENCE_PATH),
                        help="evidence document (default docs/evidence/FX-09.json)")
    parser.add_argument("--clip", default=None)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--pretrained", default=None)
    parser.add_argument("--models-dir", default=None)
    parser.add_argument("--falcon-root", default=None)
    parser.add_argument("--decode-variant",
                        choices=sorted(serving.DECODE_VARIANTS),
                        default=serving.DEFAULT_DECODE_VARIANT)
    parser.add_argument("--beam-size", type=int, default=50)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--runs", type=int, default=3,
                        help="repetitions per measured scope (median reported)")
    parser.add_argument("--validate", choices=sorted(VALIDATORS), default=None,
                        help="internal: validate an evidence document")
    parser.add_argument("--evidence", default=None,
                        help="internal: evidence path for --validate")
    return parser


def _selected_mode(args: argparse.Namespace) -> str | None:
    chosen = [name for name in MODES if getattr(args, name.replace("-", "_"), False)]
    if len(chosen) > 1:
        raise SystemExit(f"pick exactly one mode, got {chosen}")
    return chosen[0] if chosen else None


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.validate:
        if not args.evidence:
            parser.error("--validate requires --evidence <path>")
        violations = VALIDATORS[args.validate](load_doc(Path(args.evidence)))
        print(json.dumps({"validate": args.validate, "ok": not violations,
                          "violations": violations}, ensure_ascii=False))
        return 0 if not violations else 1

    mode = _selected_mode(args)
    if mode is None:
        parser.print_help()
        return 2

    if mode in TORCH_MODES:
        serving.ensure_torch_interpreter(__file__, sys.argv[1:])

    section = MODES[mode]
    doc = load_doc(Path(args.out))
    payload: dict[str, Any]
    ok: bool

    if mode == "sums":
        payload = {
            "path": SUMS_PATH.relative_to(REPO_ROOT).as_posix(),
            "files": [EVIDENCE_PATH.relative_to(REPO_ROOT).as_posix()]
            + ARTIFACT_FILES,
            "written_after_evidence_update": True,
        }
        ok = True
    elif mode == "provenance":
        payload, ok = run_provenance(args)
    elif mode == "baseline":
        payload, _engine, _frames = measure_baseline_section(args)
        violations = validate_baseline({"baseline": payload})
        payload["violations"] = violations
        ok = not violations
    elif mode == "zero-face":
        engine, _models_dir = _build_engine(args, cache=True, zero_face=True)
        payload = run_zero_face(engine, args,
                                baseline_section=doc.get("baseline"))
        ok = bool(payload["ok"])
    elif mode == "single-decode":
        payload, ok = run_single_decode(args, doc)
        doc[section] = payload
        violations = validate_single_decode(doc)
        payload["violations"] = violations
        ok = ok and not violations
    elif mode == "routes":
        engine, _models_dir = _build_engine(args, cache=True, zero_face=True)
        payload, ok = run_routes(engine, args)
    elif mode == "mutations":
        payload, ok = run_mutations(args)
    else:  # selftest
        payload, ok = run_selftest(args)

    doc[section] = payload
    update_meta(doc, args=args)
    record_run(doc, mode=mode, args=args, exit_code=0 if ok else 1, ok=ok)
    document_sha = write_json_atomic(Path(args.out), doc)
    if mode == "sums":
        write_sums()

    summary = {
        "mode": mode,
        "ok": bool(ok),
        "out": str(args.out),
        "evidence_sha256": document_sha,
        "interpreter": sys.executable,
    }
    if isinstance(payload, dict):
        for key in ("violations", "error", "encoder_ratio", "encoder_ratio_max",
                    "all_rejected", "default_decode_variant"):
            if key in payload:
                summary[key] = payload[key]
        if "turn_scope" in payload:
            summary["turn_counts"] = payload["turn_scope"].get("counts")
            summary["native_counts"] = payload["native_scope"].get("counts")
            summary["turn_median_ms"] = payload["turn_scope"].get("wall_ms")
            summary["native_median_ms"] = payload["native_scope"].get("wall_ms")
        if "thresholds" in payload:
            summary["thresholds"] = payload["thresholds"]
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
