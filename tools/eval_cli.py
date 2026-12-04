#!/usr/bin/env python3
"""FX-06 — dev-71 evaluation CLI for the pinned FLARE native decoder.

This is the executable evaluation surface for the task.  It evaluates the
*identical* Shofo dev-71 plane (71 clips / 7 videos / 322.8 s, manifest SHA-256
``89fd4178...``) with the two provenance-pinned decode variants:

``legacy``
    ``flare_ext.decode_legacy.beam_search`` (SHA-256 ``ffc156c0...``), the exact
    pre-fix behaviour preserved by FX-02/FX-04.
``fixed``
    ``flare_ext.decode.beam_search_fixed_v1`` (SHA-256 ``51101728...``), the
    complete ``FLARE_BEAM_REORDER_FIX_V1`` (scripting reorder + ``b2t`` encoder)
    that produced the FLARE-BEAM-03 A3 complete-fixed aggregate.

Both variants are decoded with the same SHA-verified official checkpoint
(``fe8c8ec...``), route A3 (zero face + official lip) by default, beam 50 and
len_penalty 1.0.  The legacy receipt is kept separate for attribution; the
fixed receipt is compared against the bound FLARE-BEAM-03 target
``CER=0.21268562798892524`` / ``WER=0.27631578947368424`` (evidence SHA-256
``9fec81b1...``) under a tolerance registered *before* execution (1e-9
absolute).  This file never copies a historical value: every reading is a real
beam decode of real weights on the real arrays, and a missing input fails
closed.

``--check`` re-derives the micro CER/WER from the recorded per-clip
references/hypotheses, verifies the target evidence file's SHA-256 and its
A3-complete aggregate, verifies both variants share the same plane and
parameters, and requires the two variants to be genuinely distinct.  It exits 0
only when every condition holds; a legacy-only receipt or a copied historical
value fails.

Resource envelope: a full-plane run is CPU-dense.  The default launches four
independent ``systemd-run --user --scope`` worker processes x 8 threads
(4 x 8 = 32 physical cores; workers are pinned to sampled-idle even CPUs),
which is the declared compliant envelope.  ``--shards 1`` is the lightweight
implementation smoke and is recorded as ``measured, not compliant``.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TOOLS = Path(__file__).resolve().parent
for _p in (str(ROOT), str(TOOLS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# The byte-pinned migrated native evaluation entry point (provenance SHA
# ``c990b234...``).  We reuse its sentencepiece detokeniser and hash helpers so
# the migrated evaluation semantics are the ones actually executed.
import eval_native as EN  # noqa: E402

SCHEMA = "flare-ext-eval-dev71/v1"
SCHEMA_PARTIAL = "flare-ext-eval-dev71-partial/v1"
TASK_ID = "FX-06"
PLANE = "shofo_dev71"

DEV_SPLIT = "dev"
DEV_N = 71
DEV_VIDEOS = 7
DEV_DURATION = 322.8
FPS = 25.0
DEV_CER_UNITS = 3973
DEV_WER_UNITS = 988

DEFAULT_ROUTE = "A3"
ROUTES = ("A2", "A3")
BEAM_SIZE = 50
LEN_PENALTY = 1.0
SEED = 20261123
THREADS = 8
DEFAULT_SHARDS = 4

DEV_MANIFEST_SHA256 = (
    "89fd417825f0f381b708fb14c89d0c68340481954c2d391db4e0c8c8dcabaa20")
CLIP_SET_SHA256 = (
    "a8e198af6457df3a07eacdb82517047bfa1e028538ee9b8ea33772baaa6cd874")
CHECKPOINT_SHA256 = (
    "fe8c8ecab633bd4e3e490924e2bc917420b4d18d7309a5cd612902ccc842853b")
PRETRAINED_SHA256 = (
    "887b76fe0c043fee2a86af6e9b3a1a977f82160b7d90f95e6949cc55ecd765da")

LEGACY_MODULE_REL = "flare_ext/decode_legacy.py"
LEGACY_MODULE_SHA256 = (
    "ffc156c0dc10906b2a4c88b2fa1014b84a039d701c0d85ebd7ede79318316686")
FIXED_MODULE_REL = "flare_ext/decode.py"
FIXED_MODULE_SHA256 = (
    "51101728ccb68a19428c8ee0f95775d1c6bdc8661cd35c07fca42600e67004b3")
FIXED_VERSION = "FLARE_BEAM_REORDER_FIX_V1"
EVAL_NATIVE_REL = "tools/eval_native.py"
EVAL_NATIVE_SHA256 = (
    "c990b23452a832c12bbcb7bccc10e69d08526ff8e56656cf5253230882d17b49")
EVAL_LEGACY_REL = "tools/eval_legacy.py"
EVAL_LEGACY_SHA256 = (
    "8bf065a6bcb591c36e395483dab324284b7666ccc94d4c26b59b9b803f78e328")

# Bound FLARE-BEAM-03 A3 complete-fixed aggregate and its evidence SHA.
TARGET_CER = 0.21268562798892524
TARGET_WER = 0.27631578947368424
TARGET_EVIDENCE_SHA256 = (
    "9fec81b11b8422ffa9daefebea408fa497872b0fe108f6e758b38e4a3e6ecd5f")
# Registered *before* execution: the target is a deterministic aggregate of the
# same 71-clip plane, so agreement must be exact up to float formatting noise.
TARGET_TOLERANCE = {"cer_abs": 1e-9, "wer_abs": 1e-9}
TARGET_EVIDENCE_REL = (
    "experiments_weak_voice/grid_h50_skill/evidence/"
    "FLARE_BEAM_03_PAIRED_EVAL.json")

# FLARE-NATIVE-02 latin anchors for the same plane (attribution only, never
# gating): the pinned legacy 1-best is compared and the drift is recorded.
LEGACY_ANCHOR = {
    "cer": 0.28744022149509185,
    "wer": 0.3684210526315789,
    "source": "FLARE-NATIVE-02 arms.shofo_dev.native_A3.micro (latin)",
}

HEX64 = re.compile(r"^[0-9a-f]{64}$")
DIGEST_FIELDS = ("evidence_sha256", "evidence_sha256_basis")


class EvalCliError(RuntimeError):
    """A fail-closed evaluation error (missing input or pinned hash drift)."""


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha_file(path: Path) -> str:
    return EN.sha256_file(Path(path))


def canonical_digest(payload: Dict[str, Any]) -> str:
    body = {k: v for k, v in payload.items() if k not in DIGEST_FIELDS}
    raw = json.dumps(body, sort_keys=True, separators=(",", ":"),
                     ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def seal(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Bind the receipt to its own content (self-excluding SHA-256)."""
    for field in DIGEST_FIELDS:
        payload.pop(field, None)
    payload["evidence_sha256"] = canonical_digest(payload)
    payload["evidence_sha256_basis"] = (
        "sha256(canonical-json-excluding-evidence_sha256-and-basis)")
    return payload


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True,
                              ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def verify_file(path: Path, expected: str, label: str) -> str:
    path = Path(path)
    if not path.is_file():
        raise EvalCliError(f"{label}-missing:{path}")
    actual = sha_file(path)
    if actual != expected:
        raise EvalCliError(f"{label}-sha256-mismatch:{actual}!={expected}")
    return actual


def private_root() -> Path:
    root = Path(os.environ.get("FLARE_MODELS_DIR",
                               str(Path.home() / "flare-models")))
    root = root.expanduser()
    if not root.is_dir():
        raise EvalCliError("private-root-missing:$FLARE_MODELS_DIR")
    return root


def asset_ref(path: Path) -> str:
    try:
        rel = Path(path).resolve().relative_to(private_root().resolve())
    except ValueError:
        try:
            rel = Path(path).resolve().relative_to(ROOT.resolve())
        except ValueError:
            return str(path)
        return "$REPO_ROOT/" + rel.as_posix()
    return "$FLARE_MODELS_DIR/" + rel.as_posix()


def load_json(path: Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_transcripts() -> tuple:
    """Reference transcripts from the pinned Shofo sentence materialisation."""
    root = private_root() / "shofo_yt" / "recrop_work"
    shards = sorted(glob.glob(str(root / "mat_shard_*.json")))
    if not shards:
        raise EvalCliError("transcript-shards-missing:$FLARE_MODELS_DIR/shofo_yt/recrop_work")
    out: Dict[str, str] = {}
    pins = []
    for shard in shards:
        pins.append({"ref": asset_ref(Path(shard)), "sha256": sha_file(Path(shard))})
        blob = load_json(Path(shard))
        for block in blob.get("rows") or []:
            for sent in block.get("sentences") or []:
                sid = str(sent["sentence_id"])
                text = sent.get("normalized_transcript")
                if text is None:
                    raise EvalCliError(f"transcript-field-missing:{sid}")
                out[sid] = str(text)
    if not out:
        raise EvalCliError("transcripts-empty")
    return out, pins


def load_plane(clips_path: Path, checkpoint_path: Path,
               route: str) -> Dict[str, Any]:
    """Resolve and verify the pinned dev-71 plane (fail closed on drift)."""
    clips_path = Path(clips_path).expanduser()
    checkpoint_path = Path(checkpoint_path).expanduser()
    manifest_sha = verify_file(clips_path, DEV_MANIFEST_SHA256, "dev-manifest")
    manifest = load_json(clips_path)
    if manifest.get("clip_set_sha256") != CLIP_SET_SHA256:
        raise EvalCliError("clip-set-sha256-mismatch:"
                           f"{manifest.get('clip_set_sha256')}")
    dev = [r for r in manifest.get("clips") or []
           if r.get("split") == DEV_SPLIT]
    if len(dev) != DEV_N:
        raise EvalCliError(f"dev-clip-count:{len(dev)}!={DEV_N}")
    videos = sorted({str(r["video_id"]) for r in dev})
    if len(videos) != DEV_VIDEOS:
        raise EvalCliError(f"dev-video-count:{len(videos)}!={DEV_VIDEOS}")
    duration = sum(int(r["Tv"]) for r in dev) / FPS
    if abs(duration - DEV_DURATION) > 1e-9:
        raise EvalCliError(f"dev-duration:{duration}!={DEV_DURATION}")

    transcripts, transcript_pins = load_transcripts()
    streams_root = private_root() / "shofo_dualflare_v1" / "streams" / "dual"
    rows = []
    for rec in sorted(dev, key=lambda r: str(r["sid"])):
        sid = str(rec["sid"])
        video, _sep, sent = sid.partition(":")
        clip_dir = streams_root / video / sent
        npz = clip_dir / "streams.npz"
        record_path = clip_dir / "record.json"
        if not npz.is_file() or not record_path.is_file():
            raise EvalCliError(f"dev-stream-missing:{sid}")
        record = load_json(record_path)
        if record.get("split") != DEV_SPLIT:
            raise EvalCliError(
                f"dev-stream-split:{sid}:{record.get('split')}")
        if record.get("status") != "ok":
            raise EvalCliError(
                f"dev-stream-status:{sid}:{record.get('status')}")
        reference = transcripts.get(sid)
        if reference is None:
            raise EvalCliError(f"dev-transcript-missing:{sid}")
        rows.append({
            "sid": sid,
            "video_id": video,
            "split": DEV_SPLIT,
            "clip_dir": clip_dir,
            "streams_npz": npz,
            "Tv": int(rec["Tv"]),
            "reference": reference,
            "reference_sha256": EN.sha_text(reference),
        })

    checkpoint_sha = verify_file(checkpoint_path, CHECKPOINT_SHA256,
                                 "official-checkpoint")
    ext = ROOT / "flare_ext"
    if not ext.is_dir():
        raise EvalCliError(f"repo-root-invalid:{ROOT}")
    return {
        "rows": rows,
        "plane": {
            "name": PLANE,
            "split": DEV_SPLIT,
            "n_clips": DEV_N,
            "n_videos": DEV_VIDEOS,
            "duration_seconds": DEV_DURATION,
            "duration_basis": "sum(manifest.clips[dev].Tv)/25.0",
            "route": route,
            "manifest": {"ref": asset_ref(clips_path),
                         "sha256": manifest_sha,
                         "clip_set_sha256": CLIP_SET_SHA256},
            "checkpoint": {"ref": asset_ref(checkpoint_path),
                           "sha256": checkpoint_sha},
            "transcript_shards": transcript_pins,
            "sealed_rows_read": False,
            "test_rows_read": False,
            "split_source": "manifest.clips[split=dev] only",
        },
    }


def normalised_units(reference: str, hypothesis: str) -> Dict[str, Any]:
    import flare_native_runtime as FNR  # migrated, provenance-pinned runtime

    rw = FNR.normalise_words(reference)
    hw = FNR.normalise_words(hypothesis)
    rc = "".join(rw)
    hc = "".join(hw)
    return {
        "cer_edits": _levenshtein(rc, hc),
        "cer_units": len(rc),
        "wer_edits": _levenshtein(rw, hw),
        "wer_units": len(rw),
        "normalised_reference_chars_sha256": EN.sha_text(rc),
        "normalised_hypothesis_chars_sha256": EN.sha_text(hc),
    }


def _levenshtein(a, b) -> int:
    previous = list(range(len(b) + 1))
    for i, left in enumerate(a, 1):
        current = [i]
        for j, right in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1,
                               previous[j - 1] + (left != right)))
        previous = current
    return previous[-1]


def score_pair(reference: str, hypothesis: str) -> Dict[str, Any]:
    return normalised_units(reference, hypothesis)


def micro(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    cer_edits = sum(int(r["cer_edits"]) for r in rows)
    cer_units = sum(int(r["cer_units"]) for r in rows)
    wer_edits = sum(int(r["wer_edits"]) for r in rows)
    wer_units = sum(int(r["wer_units"]) for r in rows)
    return {
        "cer": (cer_edits / cer_units) if cer_units else None,
        "wer": (wer_edits / wer_units) if wer_units else None,
        "cer_edits": cer_edits,
        "cer_units": cer_units,
        "wer_edits": wer_edits,
        "wer_units": wer_units,
    }


def variant_binding(variant: str) -> Dict[str, Any]:
    if variant == "legacy":
        import flare_ext.decode_legacy as module
        function = module.beam_search
        rel, expected = LEGACY_MODULE_REL, LEGACY_MODULE_SHA256
        entry = "flare_ext.decode_legacy.beam_search"
    elif variant == "fixed":
        import flare_ext.decode as module
        function = module.beam_search_fixed_v1
        rel, expected = FIXED_MODULE_REL, FIXED_MODULE_SHA256
        entry = "flare_ext.decode.beam_search_fixed_v1"
    else:
        raise EvalCliError(f"unknown-decode-variant:{variant}")
    actual = verify_file(ROOT / rel, expected, f"{variant}-module")
    binding = {
        "decode_variant": variant,
        "decode_entry": entry,
        "module_path": rel,
        "module_sha256": actual,
    }
    if variant == "fixed":
        binding["version_constant"] = FIXED_VERSION
    return {"function": function, "binding": binding}


# --------------------------------------------------------------------------- #
# worker shard: real encode + beam decode on the assigned clips
# --------------------------------------------------------------------------- #
def _worker(args: argparse.Namespace) -> int:
    import torch

    torch.set_num_threads(int(args.threads))
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    import flare_native_runtime as FNR

    FNR.OFFICIAL_CKPT = Path(args.checkpoint).expanduser()
    data = load_plane(Path(args.clips), Path(args.checkpoint), args.route)
    rows = data["rows"]
    assigned = rows[args.shard_index::args.n_shards]
    if not assigned:
        raise EvalCliError(f"empty-shard:{args.shard_index}/{args.n_shards}")

    enc_model, decoder, dictionary, _cfg, runtime_receipt = FNR._build_runtime()
    selection = variant_binding(args.decode_variant)
    function = selection["function"]

    started = time.time()
    cpu0 = resource.getrusage(resource.RUSAGE_SELF)
    predictions = []
    for row in assigned:
        streams = FNR._load_streams(row["clip_dir"])
        face_key = "zero" if args.route == "A3" else "face88"
        face, lip, frames = FNR._frontend_and_layout(
            streams, face_key, "lip88_official")
        source = {
            "audio": None,
            "video": (face, lip),
            "face_lip_mask": (torch.ones(1, dtype=torch.bool),
                              torch.ones(1, dtype=torch.bool)),
        }
        padding_mask = torch.zeros(1, frames, dtype=torch.bool)
        with torch.no_grad():
            enc_out, enc_pad = enc_model.extract_finetune(
                source, padding_mask=padding_mask, mask=False)
        enc_pack = {"encoder_out": enc_out, "padding_mask": enc_pad}
        with torch.no_grad():
            hyps = function(
                decoder, enc_pack, dictionary,
                beam_size=int(args.beam_size),
                max_len=int(frames),
                len_penalty=float(args.len_penalty),
            )
        if not hyps:
            raise EvalCliError(f"empty-hypotheses:{row['sid']}")
        best = sorted(hyps, key=lambda h: float(h["score"]), reverse=True)[0]
        token_ids = [int(t) for t in best["tokens"].tolist()]
        hypothesis = EN.detok_token_ids(token_ids)
        score = score_pair(row["reference"], hypothesis)
        predictions.append({
            "sid": row["sid"],
            "video_id": row["video_id"],
            "split": row["split"],
            "frames": int(frames),
            "tv": int(row["Tv"]),
            "route": args.route,
            "decode_variant": args.decode_variant,
            "beam_size": int(args.beam_size),
            "len_penalty": float(args.len_penalty),
            "token_ids": token_ids,
            "token_ids_sha256": EN.sha_array(
                np.asarray(token_ids, dtype=np.int64)),
            "n_tokens": len(token_ids),
            "reported_score": float(best["score"]),
            "hypothesis": hypothesis,
            "hypothesis_sha256": EN.sha_text(hypothesis),
            "reference": row["reference"],
            "reference_sha256": row["reference_sha256"],
            "input_tensor_sha256": EN.sha_array(lip.numpy()),
            "streams_npz": asset_ref(row["streams_npz"]),
            "empty_output": not hypothesis.strip(),
            **score,
        })

    cpu1 = resource.getrusage(resource.RUSAGE_SELF)
    partial = {
        "schema": SCHEMA_PARTIAL,
        "task": TASK_ID,
        "status": "complete",
        "decode_variant": args.decode_variant,
        "route": args.route,
        "beam_size": int(args.beam_size),
        "len_penalty": float(args.len_penalty),
        "seed": SEED,
        "threads": int(args.threads),
        "shard_index": int(args.shard_index),
        "n_shards": int(args.n_shards),
        "manifest_sha256": data["plane"]["manifest"]["sha256"],
        "checkpoint_sha256": data["plane"]["checkpoint"]["sha256"],
        "binding": selection["binding"],
        "runtime_receipt": {
            "torch_version": runtime_receipt.get("torch_version"),
            "python": runtime_receipt.get("python"),
            "encoder_strict_load": runtime_receipt.get("encoder_strict_load"),
            "decoder_strict_load": runtime_receipt.get("decoder_strict_load"),
        },
        "rows": predictions,
        "resource": {
            "shard_index": int(args.shard_index),
            "n_shards": int(args.n_shards),
            "threads": int(args.threads),
            "scope": args.scope,
            "scope_mode": args.scope_mode,
            "affinity": args.affinity,
            "wall_s": round(time.time() - started, 3),
            "cpu_seconds": round(
                (cpu1.ru_utime - cpu0.ru_utime)
                + (cpu1.ru_stime - cpu0.ru_stime), 3),
        },
    }
    write_json(Path(args.partial), partial)
    print(json.dumps({"shard": args.shard_index,
                      "rows": len(predictions),
                      "wall_s": partial["resource"]["wall_s"],
                      "partial": str(args.partial)}, sort_keys=True))
    return 0


# --------------------------------------------------------------------------- #
# compliant envelope: N independent systemd scopes x 8 threads
# --------------------------------------------------------------------------- #
def _cpu_snapshot() -> Dict[int, tuple]:
    stats: Dict[int, tuple] = {}
    with open("/proc/stat", "r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.split()
            if not parts or not parts[0].startswith("cpu") or parts[0] == "cpu":
                continue
            cpu = int(parts[0][3:])
            values = [int(v) for v in parts[1:]]
            idle = values[3] + (values[4] if len(values) > 4 else 0)
            stats[cpu] = (idle, sum(values))
    return stats


def choose_cpu_windows(n: int, sample_seconds: float = 0.5) -> List[Optional[List[int]]]:
    """Pick disjoint 8-even-CPU windows with the highest sampled idle share."""
    nproc = os.cpu_count() or 0
    if nproc < 16 * n:
        return [None] * n
    try:
        before = _cpu_snapshot()
        time.sleep(sample_seconds)
        after = _cpu_snapshot()
    except Exception:
        return [None] * n
    idle: Dict[int, float] = {}
    for cpu, (idle0, total0) in before.items():
        idle1, total1 = after.get(cpu, (idle0, total0))
        dt = total1 - total0
        idle[cpu] = (100.0 * (idle1 - idle0) / dt) if dt > 0 else 100.0
    candidates = []
    for start in range(0, nproc - 15, 16):
        even = [c for c in range(start, start + 16) if c % 2 == 0]
        candidates.append((sum(idle.get(c, 0.0) for c in even) / len(even), even))
    candidates.sort(key=lambda item: item[0], reverse=True)
    windows: List[Optional[List[int]]] = [even for _score, even in candidates[:n]]
    while len(windows) < n:
        windows.append(None)
    return windows


def _worker_command(args: argparse.Namespace, index: int, partial: Path,
                    scope_unit: str, affinity: str, scope_mode: str) -> List[str]:
    return [
        sys.executable, "-u", str(Path(__file__).resolve()),
        "--worker-shard",
        "--decode-variant", args.decode_variant,
        "--clips", str(Path(args.clips).expanduser()),
        "--checkpoint", str(Path(args.checkpoint).expanduser()),
        "--route", args.route,
        "--beam-size", str(args.beam_size),
        "--len-penalty", str(args.len_penalty),
        "--threads", str(args.threads),
        "--shard-index", str(index),
        "--n-shards", str(args.shards),
        "--partial", str(partial),
        "--scope", scope_unit,
        "--affinity", affinity,
        "--scope-mode", scope_mode,
    ]


def launch_shards(args: argparse.Namespace) -> Dict[str, Any]:
    """Run the full plane as N scoped processes; fall back honestly if needed."""
    n = int(args.shards)
    workdir = Path(tempfile.mkdtemp(prefix=f"fx06-{args.decode_variant}-"))
    windows = choose_cpu_windows(n)
    env = os.environ.copy()
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[key] = str(args.threads)
    env["PYTHONHASHSEED"] = "0"
    env["FLARE_MODELS_DIR"] = str(private_root())

    jobs = []
    for index in range(n):
        partial = workdir / f"shard{index}.json"
        log = workdir / f"shard{index}.log"
        cpus = windows[index]
        affinity = ",".join(str(c) for c in cpus) if cpus else ""
        unit = f"fx06-{args.decode_variant}-{index}-{os.getpid()}"
        base = _worker_command(args, index, partial, unit, affinity,
                               "systemd-run-scope" if cpus else "subprocess")
        if cpus:
            command = [
                "systemd-run", "--user", "--scope", "--quiet",
                "--property", "CPUQuota=800%",
                "--property", f"AllowedCPUs={affinity}",
                "--unit", unit,
                "env", f"OMP_NUM_THREADS={args.threads}",
                f"MKL_NUM_THREADS={args.threads}",
                f"OPENBLAS_NUM_THREADS={args.threads}",
                "taskset", "-c", affinity, *base,
            ]
        else:
            command = base
        handle = open(log, "w", encoding="utf-8")
        try:
            proc = subprocess.Popen(command, stdout=handle,
                                    stderr=subprocess.STDOUT, env=env)
        except FileNotFoundError:
            handle.close()
            affinity = ""
            command = _worker_command(args, index, partial, "", "",
                                      "subprocess")
            handle = open(log, "w", encoding="utf-8")
            proc = subprocess.Popen(command, stdout=handle,
                                    stderr=subprocess.STDOUT, env=env)
        jobs.append({"index": index, "partial": partial, "log": log,
                     "process": proc, "handle": handle, "unit": unit,
                     "affinity": affinity, "command": command})

    failures = []
    for job in jobs:
        rc = job["process"].wait()
        job["handle"].close()
        if rc != 0:
            failures.append((job, rc))

    # If a systemd scope could not start (not available / refused), retry that
    # shard as a plain CPU-pinned subprocess and record the degraded envelope.
    fallback_indices = []
    retry = []
    for job, rc in failures:
        if job["command"][0] == "systemd-run":
            fallback_indices.append(job["index"])
            job["partial"].unlink(missing_ok=True)
            affinity = job["affinity"]
            command = _worker_command(args, job["index"], job["partial"],
                                      "", affinity, "subprocess-fallback")
            if affinity:
                command = ["taskset", "-c", affinity, *command]
            handle = open(job["log"], "w", encoding="utf-8")
            proc = subprocess.Popen(command, stdout=handle,
                                    stderr=subprocess.STDOUT, env=env)
            retry.append({"job": job, "process": proc, "handle": handle})
        else:
            retry.append({"job": job, "process": None, "handle": None})
    for item in retry:
        if item["process"] is None:
            continue
        item["job"]["process"] = item["process"]
        item["job"]["handle"] = item["handle"]
        rc = item["process"].wait()
        item["handle"].close()
        if rc != 0:
            tail = item["job"]["log"].read_text(encoding="utf-8",
                                                errors="replace")[-4000:]
            raise EvalCliError(
                f"shard-{item['job']['index']}-failed(exit={rc}):{tail}")

    missing = [str(job["partial"]) for job in jobs
               if not job["partial"].is_file()]
    if missing:
        raise EvalCliError(f"shard-partials-missing:{missing}")
    modes = {("subprocess-fallback" if job["index"] in fallback_indices
              else ("systemd-run-scope" if job["affinity"] else "subprocess"))
             for job in jobs}
    return {"partials": [job["partial"] for job in jobs],
            "workdir": workdir,
            "mode": sorted(modes),
            "fallback_shards": fallback_indices,
            "jobs": [{k: job[k] for k in ("index", "unit", "affinity")}
                     for job in jobs]}


# --------------------------------------------------------------------------- #
# merge: independent recomputation, no trust in shard-reported sums
# --------------------------------------------------------------------------- #
def _target_evidence_path(explicit: Optional[Path]) -> Optional[Path]:
    if explicit is not None:
        return Path(explicit).expanduser()
    env_path = os.environ.get("FLARE_TARGET_EVIDENCE")
    if env_path:
        return Path(env_path).expanduser()
    anchor = os.environ.get("FLARE_ANCHOR_SOURCE_ROOT")
    if anchor:
        candidate = Path(anchor).expanduser() / TARGET_EVIDENCE_REL
        if candidate.is_file():
            return candidate
    return None


def target_binding(explicit: Optional[Path], *, require: bool) -> Dict[str, Any]:
    path = _target_evidence_path(explicit)
    if path is None or not path.is_file():
        if require:
            raise EvalCliError(
                "target-evidence-unresolvable: set $FLARE_TARGET_EVIDENCE or "
                "$FLARE_ANCHOR_SOURCE_ROOT")
        return {"ref": None, "sha256": None, "verified": False,
                "reason": "target evidence file not resolvable at run time",
                "target_cer": TARGET_CER, "target_wer": TARGET_WER,
                "expected_sha256": TARGET_EVIDENCE_SHA256}
    actual = sha_file(path)
    if actual != TARGET_EVIDENCE_SHA256:
        raise EvalCliError(
            f"target-evidence-sha256-mismatch:{actual}!={TARGET_EVIDENCE_SHA256}")
    payload = load_json(path)
    complete = (((payload.get("arms") or {}).get("A3") or {})
                .get("complete") or {})
    cer = complete.get("cer")
    wer = complete.get("wer")
    if cer != TARGET_CER or wer != TARGET_WER:
        raise EvalCliError(
            f"target-aggregate-mismatch:cer={cer},wer={wer}")
    anchor_root = os.environ.get("FLARE_ANCHOR_SOURCE_ROOT")
    ref = str(path)
    if anchor_root:
        try:
            rel = Path(path).resolve().relative_to(Path(anchor_root).resolve())
            ref = "$FLARE_ANCHOR_SOURCE_ROOT/" + rel.as_posix()
        except ValueError:
            pass
    return {"ref": ref, "sha256": actual, "verified": True,
            "schema": payload.get("schema"), "status": payload.get("status"),
            "target_cer": TARGET_CER, "target_wer": TARGET_WER,
            "expected_sha256": TARGET_EVIDENCE_SHA256}


def _recompute_row(row: Dict[str, Any]) -> Dict[str, Any]:
    score = score_pair(str(row["reference"]), str(row["hypothesis"]))
    errors = []
    for key, value in score.items():
        if row.get(key) != value:
            errors.append(f"{row.get('sid')}:{key}:{row.get(key)}!={value}")
    for key, text in (("hypothesis_sha256", row.get("hypothesis")),
                      ("reference_sha256", row.get("reference")),
                      ("token_ids_sha256", None)):
        if key == "token_ids_sha256":
            actual = EN.sha_array(np.asarray(row.get("token_ids"),
                                             dtype=np.int64))
        else:
            actual = EN.sha_text(str(text))
        if row.get(key) != actual:
            errors.append(f"{row.get('sid')}:{key}:sha-mismatch")
    return {"score": score, "errors": errors}


def merge_receipt(args: argparse.Namespace, launch: Dict[str, Any],
                  data: Dict[str, Any]) -> Dict[str, Any]:
    partials = [load_json(path) for path in launch["partials"]]
    expected_sids = [row["sid"] for row in data["rows"]]
    binding = None
    rows: List[Dict[str, Any]] = []
    runtime_receipt = None
    for partial in partials:
        if partial.get("schema") != SCHEMA_PARTIAL:
            raise EvalCliError("partial-schema-mismatch")
        if partial.get("decode_variant") != args.decode_variant:
            raise EvalCliError("partial-variant-mismatch")
        if partial.get("route") != args.route:
            raise EvalCliError("partial-route-mismatch")
        if partial.get("beam_size") != int(args.beam_size):
            raise EvalCliError("partial-beam-size-mismatch")
        if partial.get("len_penalty") != float(args.len_penalty):
            raise EvalCliError("partial-len-penalty-mismatch")
        if partial.get("manifest_sha256") != data["plane"]["manifest"]["sha256"]:
            raise EvalCliError("partial-manifest-mismatch")
        if partial.get("checkpoint_sha256") != CHECKPOINT_SHA256:
            raise EvalCliError("partial-checkpoint-mismatch")
        if binding is None:
            binding = partial["binding"]
            runtime_receipt = partial.get("runtime_receipt")
        elif partial["binding"] != binding:
            raise EvalCliError("partial-binding-mismatch")
        rows.extend(partial.get("rows") or [])

    sids = [row["sid"] for row in rows]
    if len(sids) != len(set(sids)):
        raise EvalCliError("duplicate-clip-rows")
    if sorted(sids) != sorted(expected_sids):
        raise EvalCliError(
            f"plane-coverage-mismatch:{len(sids)}!={len(expected_sids)}")
    rows.sort(key=lambda row: row["sid"])

    recompute_errors: List[str] = []
    for row in rows:
        recompute_errors.extend(_recompute_row(row)["errors"])
    if recompute_errors:
        raise EvalCliError(f"prediction-recompute-mismatch:{recompute_errors[:5]}")

    metrics = micro(rows)
    if metrics["cer_units"] != DEV_CER_UNITS or metrics["wer_units"] != DEV_WER_UNITS:
        raise EvalCliError(
            "plane-reference-units-mismatch:"
            f"{metrics['cer_units']}/{metrics['wer_units']}")

    keeps = [row for row in rows if row["token_ids"]]
    if len(keeps) != DEV_N:
        raise EvalCliError(f"empty-token-rows:{DEV_N - len(keeps)}")

    resource = {
        "processes": len(partials),
        "threads_per_process": int(args.threads),
        "cpu_quota_per_process": "800%",
        "mode": launch["mode"],
        "fallback_shards": launch["fallback_shards"],
        "shards": [p.get("resource") for p in partials],
        "total_cpu_seconds": round(
            sum(float((p.get("resource") or {}).get("cpu_seconds") or 0)
                for p in partials), 3),
        "max_wall_s": max(float((p.get("resource") or {}).get("wall_s") or 0)
                          for p in partials),
    }
    physical = int(args.threads) * len(partials)
    resource["peak_entitlement_physical_cores"] = physical
    if len(partials) == 1:
        resource["classification"] = (
            "single-process x 8 threads implementation smoke; measured, not "
            "compliant with the sustained >=32-core envelope")
    elif "systemd-run-scope" in launch["mode"] and not launch["fallback_shards"]:
        resource["classification"] = (
            f"{len(partials)} processes x {args.threads} threads in independent "
            "systemd-run --user --scope units pinned to sampled-idle even CPUs; "
            f"{physical} physical-core entitlement; measured")
    else:
        resource["classification"] = (
            f"{len(partials)} processes x {args.threads} threads; systemd scope "
            "not available for every shard; measured, not compliant")

    command = (
        f'python tools/eval_cli.py --decode-variant {args.decode_variant} '
        '--clips "$FLARE_DEV71_MANIFEST" --checkpoint "$FLARE_CHECKPOINT" '
        f'--out docs/evidence/'
        f'{"FX-06.json" if args.decode_variant == "fixed" else "FX-06-legacy.json"}')
    plane = dict(data["plane"])
    plane["env_aliases"] = {
        "clips": "$FLARE_DEV71_MANIFEST",
        "checkpoint": "$FLARE_CHECKPOINT",
        "cli_python": "$FLARE_PYTHON",
    }

    receipt: Dict[str, Any] = {
        "schema": SCHEMA,
        "task": TASK_ID,
        "status": "complete",
        "evaluation": "dev71_decode_variant",
        "decode_variant": args.decode_variant,
        "binding": binding,
        "plane": plane,
        "parameters": {
            "route": args.route,
            "beam_size": int(args.beam_size),
            "len_penalty": float(args.len_penalty),
            "max_len": "per-clip stream frame count",
            "seed": SEED,
            "threads": int(args.threads),
            "shards": len(partials),
        },
        "module_bindings": {
            "eval_cli.py": sha_file(Path(__file__).resolve()),
            EVAL_NATIVE_REL: verify_file(ROOT / EVAL_NATIVE_REL,
                                         EVAL_NATIVE_SHA256, "eval-native"),
            EVAL_LEGACY_REL: verify_file(ROOT / EVAL_LEGACY_REL,
                                         EVAL_LEGACY_SHA256, "eval-legacy"),
            "flare_ext/decode_layers.py": sha_file(
                ROOT / "flare_ext/decode_layers.py"),
            "tools/flare_native_runtime.py": sha_file(
                ROOT / "tools/flare_native_runtime.py"),
        },
        "runtime_receipt": runtime_receipt,
        "predictions": rows,
        "metrics": metrics,
        "guards": {
            "real_decode_performed": True,
            "historic_values_reused": False,
            "sealed_rows_read": False,
            "test_rows_read": False,
            "training_performed": False,
            "dev_tuning_performed": False,
        },
        "environment": {
            "python": "$FLARE_PYTHON",
            "python_version": sys.version.split()[0],
            "torch_version": (runtime_receipt or {}).get("torch_version"),
        },
        "resource_envelope": resource,
        "command": command,
        "generated_at_utc": _now(),
    }

    if args.decode_variant == "fixed":
        target = target_binding(
            Path(args.target_evidence) if args.target_evidence else None,
            require=False)
        cer_delta = abs(metrics["cer"] - TARGET_CER)
        wer_delta = abs(metrics["wer"] - TARGET_WER)
        receipt["target"] = {
            "provenance": target,
            "target_cer": TARGET_CER,
            "target_wer": TARGET_WER,
            "target_evidence_sha256": TARGET_EVIDENCE_SHA256,
            "tolerance": TARGET_TOLERANCE,
            "comparison": {
                "measured_cer": metrics["cer"],
                "measured_wer": metrics["wer"],
                "cer_abs_delta": cer_delta,
                "wer_abs_delta": wer_delta,
                "within_tolerance": bool(
                    cer_delta <= TARGET_TOLERANCE["cer_abs"]
                    and wer_delta <= TARGET_TOLERANCE["wer_abs"]),
            },
        }
    else:
        cer_delta = abs(metrics["cer"] - LEGACY_ANCHOR["cer"])
        wer_delta = abs(metrics["wer"] - LEGACY_ANCHOR["wer"])
        receipt["legacy_anchor"] = {
            "source": LEGACY_ANCHOR["source"],
            "anchor_cer": LEGACY_ANCHOR["cer"],
            "anchor_wer": LEGACY_ANCHOR["wer"],
            "measured_cer": metrics["cer"],
            "measured_wer": metrics["wer"],
            "cer_abs_delta": cer_delta,
            "wer_abs_delta": wer_delta,
            "within_anchor_abs_tolerance": bool(
                cer_delta <= 0.02 and wer_delta <= 0.02),
        }
    seal(receipt)
    return receipt


def run_variant(args: argparse.Namespace) -> Dict[str, Any]:
    if args.decode_variant not in ("legacy", "fixed"):
        raise EvalCliError("--decode-variant legacy|fixed is required")
    if not args.clips or not args.checkpoint or not args.out:
        raise EvalCliError("--clips/--checkpoint/--out are required")
    selection = variant_binding(args.decode_variant)
    data = load_plane(Path(args.clips), Path(args.checkpoint), args.route)
    if int(args.shards) < 1:
        raise EvalCliError("--shards must be >= 1")
    if int(args.shards) == 1:
        workdir = Path(tempfile.mkdtemp(prefix="fx06-single-"))
        partial = workdir / "shard0.json"
        worker_args = argparse.Namespace(**vars(args))
        worker_args.worker_shard = True
        worker_args.shard_index = 0
        worker_args.n_shards = 1
        worker_args.partial = partial
        worker_args.scope = ""
        worker_args.affinity = ""
        worker_args.scope_mode = "in-process"
        _worker(worker_args)
        launch = {"partials": [partial], "workdir": workdir,
                  "mode": ["in-process"], "fallback_shards": [],
                  "jobs": [{"index": 0, "unit": "", "affinity": ""}]}
    else:
        launch = launch_shards(args)
    receipt = merge_receipt(args, launch, data)
    receipt["selection"] = selection["binding"]
    summary = {
        "ok": True,
        "task": TASK_ID,
        "decode_variant": args.decode_variant,
        "route": args.route,
        "n_clips": receipt["plane"]["n_clips"],
        "n_videos": receipt["plane"]["n_videos"],
        "duration_seconds": receipt["plane"]["duration_seconds"],
        "metrics": receipt["metrics"],
        "module_sha256": receipt["binding"]["module_sha256"],
        "checkpoint_sha256": receipt["plane"]["checkpoint"]["sha256"],
        "manifest_sha256": receipt["plane"]["manifest"]["sha256"],
        "resource_envelope": receipt["resource_envelope"]["classification"],
        "out": str(args.out),
    }
    if args.decode_variant == "fixed":
        summary["target_evidence_sha256"] = TARGET_EVIDENCE_SHA256
        summary["target_comparison"] = receipt["target"]["comparison"]
    else:
        summary["legacy_anchor"] = receipt["legacy_anchor"]
    receipt["command_output"] = summary
    seal(receipt)
    write_json(Path(args.out), receipt)
    summary["evidence_sha256"] = receipt["evidence_sha256"]
    print(json.dumps(summary, sort_keys=True))
    return receipt


# --------------------------------------------------------------------------- #
# receipt validation / --check
# --------------------------------------------------------------------------- #
def _load_receipt(path: Path) -> Dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise EvalCliError(f"receipt-missing:{path}")
    payload = load_json(path)
    if not isinstance(payload, dict):
        raise EvalCliError(f"receipt-not-object:{path}")
    return payload


def validate_receipt(receipt: Dict[str, Any],
                     expected_variant: str) -> tuple:
    """Return ``(errors, recomputed_metrics)``; trust nothing self-reported."""
    errors: List[str] = []
    if receipt.get("schema") != SCHEMA:
        errors.append(f"schema-mismatch:{receipt.get('schema')}")
    if receipt.get("task") != TASK_ID:
        errors.append("task-mismatch")
    if receipt.get("status") != "complete":
        errors.append("status-not-complete")
    if receipt.get("decode_variant") != expected_variant:
        errors.append(
            f"decode-variant-mismatch:{receipt.get('decode_variant')}")

    binding = receipt.get("binding") or {}
    if expected_variant == "legacy":
        expected_rel, expected_sha = LEGACY_MODULE_REL, LEGACY_MODULE_SHA256
    else:
        expected_rel, expected_sha = FIXED_MODULE_REL, FIXED_MODULE_SHA256
    if binding.get("module_path") != expected_rel:
        errors.append("binding-module-path-mismatch")
    if binding.get("module_sha256") != expected_sha:
        errors.append("binding-module-sha256-mismatch")
    if expected_variant == "fixed" and binding.get("version_constant") != FIXED_VERSION:
        errors.append("binding-version-constant-mismatch")
    try:
        if sha_file(ROOT / expected_rel) != expected_sha:
            errors.append("current-module-sha256-drift")
    except OSError:
        errors.append("current-module-missing")

    plane = receipt.get("plane") or {}
    if plane.get("name") != PLANE:
        errors.append("plane-name-mismatch")
    if plane.get("split") != DEV_SPLIT:
        errors.append("plane-split-mismatch")
    if plane.get("n_clips") != DEV_N or plane.get("n_videos") != DEV_VIDEOS:
        errors.append("plane-shape-mismatch")
    if plane.get("duration_seconds") != DEV_DURATION:
        errors.append("plane-duration-mismatch")
    if (plane.get("manifest") or {}).get("sha256") != DEV_MANIFEST_SHA256:
        errors.append("plane-manifest-sha256-mismatch")
    if (plane.get("manifest") or {}).get("clip_set_sha256") != CLIP_SET_SHA256:
        errors.append("plane-clip-set-sha256-mismatch")
    if (plane.get("checkpoint") or {}).get("sha256") != CHECKPOINT_SHA256:
        errors.append("plane-checkpoint-sha256-mismatch")
    if plane.get("sealed_rows_read") is not False:
        errors.append("plane-sealed-rows-read")
    if plane.get("test_rows_read") is not False:
        errors.append("plane-test-rows-read")

    parameters = receipt.get("parameters") or {}
    if parameters.get("beam_size") != BEAM_SIZE:
        errors.append("parameters-beam-size-mismatch")
    if parameters.get("len_penalty") != LEN_PENALTY:
        errors.append("parameters-len-penalty-mismatch")
    if parameters.get("seed") != SEED:
        errors.append("parameters-seed-mismatch")
    if parameters.get("route") not in ROUTES:
        errors.append("parameters-route-mismatch")

    rows = receipt.get("predictions")
    if not isinstance(rows, list) or len(rows) != DEV_N:
        errors.append(f"predictions-count:{len(rows) if isinstance(rows, list) else 'missing'}")
        return errors, {}
    sids = [str(row.get("sid")) for row in rows]
    if len(set(sids)) != DEV_N:
        errors.append("predictions-duplicate-sids")
    videos = {str(row.get("video_id")) for row in rows}
    if len(videos) != DEV_VIDEOS:
        errors.append(f"predictions-video-count:{len(videos)}")
    for row in rows:
        if row.get("split") != DEV_SPLIT:
            errors.append(f"{row.get('sid')}:split-not-dev")
        if row.get("decode_variant") != expected_variant:
            errors.append(f"{row.get('sid')}:row-variant-mismatch")
        if row.get("route") != parameters.get("route"):
            errors.append(f"{row.get('sid')}:row-route-mismatch")
        if not row.get("token_ids"):
            errors.append(f"{row.get('sid')}:token-ids-empty")
        if not str(row.get("hypothesis") or "").strip():
            errors.append(f"{row.get('sid')}:hypothesis-empty")
        if not str(row.get("reference") or "").strip():
            errors.append(f"{row.get('sid')}:reference-empty")
        recompute = _recompute_row(row)
        errors.extend(recompute["errors"])
    if errors:
        return errors, {}

    metrics = micro(rows)
    if metrics != receipt.get("metrics"):
        errors.append("metrics-not-recomputed")
    if metrics["cer_units"] != DEV_CER_UNITS:
        errors.append(f"cer-units:{metrics['cer_units']}")
    if metrics["wer_units"] != DEV_WER_UNITS:
        errors.append(f"wer-units:{metrics['wer_units']}")

    modules = receipt.get("module_bindings") or {}
    if modules.get(EVAL_NATIVE_REL) != EVAL_NATIVE_SHA256:
        errors.append("eval-native-sha256-mismatch")
    if modules.get(EVAL_LEGACY_REL) != EVAL_LEGACY_SHA256:
        errors.append("eval-legacy-sha256-mismatch")
    try:
        if sha_file(ROOT / EVAL_NATIVE_REL) != EVAL_NATIVE_SHA256:
            errors.append("current-eval-native-drift")
        if sha_file(ROOT / EVAL_LEGACY_REL) != EVAL_LEGACY_SHA256:
            errors.append("current-eval-legacy-drift")
    except OSError:
        errors.append("current-eval-module-missing")

    guards = receipt.get("guards") or {}
    if guards.get("real_decode_performed") is not True:
        errors.append("guard-real-decode-missing")
    if guards.get("historic_values_reused") is not False:
        errors.append("guard-historic-values-flag")
    if guards.get("sealed_rows_read") is not False:
        errors.append("guard-sealed-rows-read")
    if guards.get("training_performed") is not False:
        errors.append("guard-training-performed")

    if expected_variant == "fixed":
        target = receipt.get("target") or {}
        if target.get("target_cer") != TARGET_CER:
            errors.append("target-cer-not-pre-registered")
        if target.get("target_wer") != TARGET_WER:
            errors.append("target-wer-not-pre-registered")
        if target.get("target_evidence_sha256") != TARGET_EVIDENCE_SHA256:
            errors.append("target-evidence-sha256-mismatch")
        if target.get("tolerance") != TARGET_TOLERANCE:
            errors.append("target-tolerance-not-pre-registered")
        comparison = target.get("comparison") or {}
        cer_delta = abs(metrics["cer"] - TARGET_CER)
        wer_delta = abs(metrics["wer"] - TARGET_WER)
        if comparison.get("cer_abs_delta") != cer_delta:
            errors.append("target-cer-delta-not-recomputed")
        if comparison.get("wer_abs_delta") != wer_delta:
            errors.append("target-wer-delta-not-recomputed")
        within = (cer_delta <= TARGET_TOLERANCE["cer_abs"]
                  and wer_delta <= TARGET_TOLERANCE["wer_abs"])
        if comparison.get("within_tolerance") is not within:
            errors.append("target-within-tolerance-not-recomputed")
    else:
        anchor = receipt.get("legacy_anchor") or {}
        if anchor.get("source") != LEGACY_ANCHOR["source"]:
            errors.append("legacy-anchor-source-mismatch")
        if anchor.get("measured_cer") != metrics["cer"]:
            errors.append("legacy-anchor-cer-not-recomputed")
        if anchor.get("measured_wer") != metrics["wer"]:
            errors.append("legacy-anchor-wer-not-recomputed")

    digest = canonical_digest(receipt)
    if receipt.get("evidence_sha256") != digest:
        errors.append("evidence-sha256-self-digest-mismatch")
    if receipt.get("evidence_sha256_basis") not in (
            "sha256(canonical-json-excluding-evidence_sha256-and-basis)", None):
        errors.append("evidence-sha256-basis-unknown")
    return errors, metrics


def check_receipts(args: argparse.Namespace) -> int:
    errors: List[str] = []
    fixed_receipt = _load_receipt(args.check)
    if not args.legacy:
        errors.append("legacy-receipt-not-supplied")
        legacy_receipt = {}
        legacy_metrics: Dict[str, Any] = {}
    else:
        legacy_receipt = _load_receipt(args.legacy)
        legacy_errors, legacy_metrics = validate_receipt(
            legacy_receipt, "legacy")
        errors.extend(f"legacy:{e}" for e in legacy_errors)

    if fixed_receipt.get("decode_variant") != "fixed":
        errors.append("fixed-receipt-is-not-the-fixed-variant")
    fixed_errors, fixed_metrics = validate_receipt(fixed_receipt, "fixed")
    errors.extend(f"fixed:{e}" for e in fixed_errors)

    if not errors:
        if fixed_receipt.get("plane") != legacy_receipt.get("plane"):
            errors.append("variants-plane-mismatch")
        if fixed_receipt.get("parameters") != legacy_receipt.get("parameters"):
            errors.append("variants-parameters-mismatch")
        fixed_sids = [row["sid"] for row in fixed_receipt["predictions"]]
        legacy_sids = [row["sid"] for row in legacy_receipt["predictions"]]
        if fixed_sids != legacy_sids:
            errors.append("variants-clip-set-mismatch")
        fixed_map = {row["sid"]: row for row in fixed_receipt["predictions"]}
        legacy_map = {row["sid"]: row for row in legacy_receipt["predictions"]}
        changed = [
            sid for sid in fixed_sids
            if fixed_map[sid]["token_ids"] != legacy_map[sid]["token_ids"]
            or fixed_map[sid]["hypothesis"] != legacy_map[sid]["hypothesis"]
        ]
        if not changed:
            errors.append("variants-not-distinct:legacy-and-fixed-identical")
        # A receipt that simply copies the historical target must not pass.
        legacy_matches_target = (
            abs((legacy_metrics.get("cer") or 0.0) - TARGET_CER)
            <= TARGET_TOLERANCE["cer_abs"]
            and abs((legacy_metrics.get("wer") or 0.0) - TARGET_WER)
            <= TARGET_TOLERANCE["wer_abs"])
        if legacy_matches_target:
            errors.append("legacy-receipt-reuses-the-target-value")

        if args.target_cer != TARGET_CER or args.target_wer != TARGET_WER:
            errors.append("target-values-not-pre-registered")
        if args.target_evidence_sha256 != TARGET_EVIDENCE_SHA256:
            errors.append("target-evidence-sha256-not-pre-registered")
        try:
            target = target_binding(
                Path(args.target_evidence) if args.target_evidence else None,
                require=True)
        except EvalCliError as exc:
            errors.append(str(exc))
            target = {}
        if target:
            if target.get("sha256") != args.target_evidence_sha256:
                errors.append("target-evidence-sha256-mismatch")
            if target.get("target_cer") != args.target_cer:
                errors.append("target-evidence-cer-mismatch")
            if target.get("target_wer") != args.target_wer:
                errors.append("target-evidence-wer-mismatch")

        cer_delta = abs(fixed_metrics["cer"] - args.target_cer)
        wer_delta = abs(fixed_metrics["wer"] - args.target_wer)
        if cer_delta > TARGET_TOLERANCE["cer_abs"]:
            errors.append(
                f"fixed-cer-outside-tolerance:{fixed_metrics['cer']}"
                f"!={args.target_cer}")
        if wer_delta > TARGET_TOLERANCE["wer_abs"]:
            errors.append(
                f"fixed-wer-outside-tolerance:{fixed_metrics['wer']}"
                f"!={args.target_wer}")

    result = {
        "ok": not errors,
        "errors": errors,
        "check": str(args.check),
        "legacy": str(args.legacy) if args.legacy else None,
        "fixed_metrics": fixed_metrics,
        "legacy_metrics": legacy_metrics,
        "target": {"cer": args.target_cer, "wer": args.target_wer,
                   "evidence_sha256": args.target_evidence_sha256,
                   "tolerance": TARGET_TOLERANCE},
        "variants_distinct": bool(errors) is False and not any(
            e.startswith("variants-not-distinct") for e in errors),
    }
    print(json.dumps(result, sort_keys=True))
    return 0 if not errors else 1


# --------------------------------------------------------------------------- #
# test-output recording (AC-1)
# --------------------------------------------------------------------------- #
def record_tests(args: argparse.Namespace) -> int:
    evidence_path = Path(args.evidence or (ROOT / "docs/evidence/FX-06.json"))
    payload = _load_receipt(evidence_path)
    output_path = Path(args.record_tests)
    if not output_path.is_file():
        raise EvalCliError(f"test-output-missing:{output_path}")
    output = output_path.read_text(encoding="utf-8", errors="replace")
    payload["tests"] = {
        "command": "python -m pytest tests/test_evaluation.py -q",
        "exit_code": int(args.exit_code),
        "stdout": output,
        "stdout_sha256": EN.sha_text(output),
        "recorded_at_utc": _now(),
    }
    seal(payload)
    write_json(evidence_path, payload)
    print(json.dumps({
        "ok": int(args.exit_code) == 0,
        "evidence": str(evidence_path),
        "evidence_sha256": payload["evidence_sha256"],
        "tests_exit_code": int(args.exit_code),
        "stdout_sha256": payload["tests"]["stdout_sha256"],
    }, sort_keys=True))
    return 0


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decode-variant", choices=("legacy", "fixed"))
    parser.add_argument("--clips", type=Path,
                        help="dev-71 bundle manifest ($FLARE_DEV71_MANIFEST)")
    parser.add_argument("--checkpoint", type=Path,
                        help="official checkpoint ($FLARE_CHECKPOINT)")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--route", choices=ROUTES, default=DEFAULT_ROUTE)
    parser.add_argument("--beam-size", type=int, default=BEAM_SIZE)
    parser.add_argument("--len-penalty", type=float, default=LEN_PENALTY)
    parser.add_argument("--threads", type=int, default=THREADS)
    parser.add_argument("--shards", type=int, default=DEFAULT_SHARDS)
    parser.add_argument("--check", type=Path, metavar="FIXED_RECEIPT")
    parser.add_argument("--legacy", type=Path, metavar="LEGACY_RECEIPT")
    parser.add_argument("--target-cer", type=float, default=TARGET_CER)
    parser.add_argument("--target-wer", type=float, default=TARGET_WER)
    parser.add_argument("--target-evidence-sha256",
                        default=TARGET_EVIDENCE_SHA256)
    parser.add_argument("--target-evidence", type=Path)
    parser.add_argument("--record-tests", type=Path, metavar="OUTPUT_FILE")
    parser.add_argument("--exit-code", type=int, default=0)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--worker-shard", action="store_true",
                        help=argparse.SUPPRESS)
    parser.add_argument("--shard-index", type=int, default=0,
                        help=argparse.SUPPRESS)
    parser.add_argument("--n-shards", type=int, default=1,
                        help=argparse.SUPPRESS)
    parser.add_argument("--partial", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--scope", default="", help=argparse.SUPPRESS)
    parser.add_argument("--affinity", default="", help=argparse.SUPPRESS)
    parser.add_argument("--scope-mode", default="", help=argparse.SUPPRESS)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.worker_shard:
            return _worker(args)
        if args.record_tests is not None:
            return record_tests(args)
        if args.check is not None:
            return check_receipts(args)
        run_variant(args)
        return 0
    except EvalCliError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, sort_keys=True))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
