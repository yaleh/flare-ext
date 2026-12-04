#!/usr/bin/env python3
"""Build the pinned FLARE model from this checkout and run one serving path.

This is the thin, explicit entry point for the FX-09 serving optimizations:

* it builds the encoder + decoder + dictionary from *this* checkout through
  ``tools/flare_native_runtime.py`` (strict loads, checkpoint SHA verified);
* it selects the decode variant explicitly (``legacy`` is the default, matching
  the pre-existing behaviour; ``fixed`` is ``FLARE_BEAM_REORDER_FIX_V1``);
* it exposes the pre-optimization path (``--mode baseline``) and the optimized
  path (``--mode optimized``) and records the variant used next to every
  reading, so a comparison always uses the same variant on both sides.

The command in the task's acceptance criteria is spelled ``python3 tools/...``;
torch lives in the project's private venv, so the script re-execs itself under
``FLARE_PYTHON`` when the current interpreter cannot import torch.

Examples::

    FLARE_PYTHON=... FLARE_MODELS_DIR=... python3 tools/serving_cli.py \
        --clip "$FLARE_CPU_PERF_CLIP" --checkpoint "$FLARE_CPU_PERF_CHECKPOINT" \
        --decode-variant fixed --mode optimized --route sentence
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from flare_ext import serving  # noqa: E402


def transcribe_route(engine, frames, route: str) -> dict:
    if route == "native":
        return engine.transcribe(frames)
    if route == "sentence":
        native = engine.transcribe(frames)
        k50 = engine.transcribe_k50(frames)
        return {
            "native": native,
            "k50_text": k50["text"],
            "k50_text_same": k50["text"] == native["text"],
            "k50": k50["k50"],
        }
    if route == "r0":
        native = engine.transcribe(frames)
        confidence = engine.transcribe_with_confidence(frames)
        return {
            "native": native,
            "confidence_text": confidence["text"],
            "confidence_text_same": confidence["text"] == native["text"],
            "confidence": confidence["confidence"],
        }
    raise SystemExit(f"unknown route: {route}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", default=None,
                        help="clip directory (defaults to $FLARE_CPU_PERF_CLIP)")
    parser.add_argument("--checkpoint", default=None,
                        help="official checkpoint (defaults to $FLARE_CPU_PERF_CHECKPOINT)")
    parser.add_argument("--pretrained", default=None)
    parser.add_argument("--models-dir", default=None)
    parser.add_argument("--decode-variant", choices=sorted(serving.DECODE_VARIANTS),
                        default=serving.DEFAULT_DECODE_VARIANT)
    parser.add_argument("--mode", choices=("baseline", "optimized"),
                        default="baseline",
                        help="baseline disables both optimizations; optimized enables both")
    parser.add_argument("--route", choices=("native", "sentence", "r0"),
                        default="native")
    parser.add_argument("--beam-size", type=int, default=50)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", action="store_true", help="print the receipt as JSON")
    args = parser.parse_args(argv)

    serving.ensure_torch_interpreter(__file__, sys.argv[1:])

    models_dir = serving.resolve_models_dir(args.models_dir)
    clip = serving.resolve_clip(args.clip, models_dir=models_dir)
    checkpoint = serving.resolve_checkpoint(args.checkpoint, models_dir=models_dir)
    frames, streams = serving.load_clip_frames(clip)

    engine = serving.ServingEngine(
        decode_variant=args.decode_variant,
        beam_size=args.beam_size,
        threads=args.threads,
        checkpoint=checkpoint,
        models_dir=models_dir,
        enable_cache=args.mode == "optimized",
        enable_zero_face=args.mode == "optimized",
        seed=args.seed,
    ).load()

    result = transcribe_route(engine, frames, args.route)
    payload = {
        "schema": "flare-ext-serving-cli/v1",
        "mode": args.mode,
        "route": args.route,
        "decode_variant": engine.decode_variant,
        "decoder_version": engine.decoder_version,
        "beam_size": engine.beam_size,
        "len_penalty": engine.len_penalty,
        "threads": engine.threads,
        "torch_num_threads": engine.receipt.get("torch_num_threads"),
        "seed": engine.seed,
        "interpreter": sys.executable,
        "torch_version": engine.receipt.get("torch_version"),
        "checkpoint": {
            "ref": serving.asset_ref(checkpoint, models_dir),
            "sha256": serving.sha256_file(checkpoint),
        },
        "clip": {
            "ref": serving.asset_ref(clip, models_dir),
            "T": int(frames.shape[0]),
            "lip88_official_sha256": serving.array_sha256(frames),
            "engine_input_sha256": engine.engine_input_sha256(frames),
        },
        "result": result,
        "perf": engine.perf_counters(),
    }
    print(json.dumps(payload, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
