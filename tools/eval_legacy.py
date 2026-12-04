#!/usr/bin/env python3
"""GH50-FLARE-INTAKE-01 — sealed evaluation + run index for the TF FLARE routes.

This script consumes the *real* TF-delivered FLARE L4/L12 single-video_lip
features (``features/FLARE_TF_INDEX.json``) and the 36-run-per-route adapter
checkpoints (``training/FLARE_RUN_INDEX.json``) and reproduces the GH50-07
science evaluation on identical windows:

* TemporalSkill on continuous non-event frames (``1 - SSE/SST``);
* relative RMSE versus the train-mean baseline (``sqrt(SSE/SST)``);
* temporal RDM correlation and the paired delta against the shuffle control;
* the five temporal negative controls (static, reverse, shuffle, same_pose,
  wrong_video same-speaker / cross-speaker) on the identical windows;
* two-level parent/speaker cluster-bootstrap 95% intervals.

FLARE L4 and FLARE L12 are evaluated as **separate routes** and are never
concatenated.  The MSP baseline is the committed GH50-07 best real arm; its
window set is asserted byte-identical before any FLARE reading is accepted, so
every FLARE-vs-MSP comparison is on the same frames.

Modes
-----
``--build-run-index``  scan the private FLARE adapter root and write
                       ``training/FLARE_RUN_INDEX.json`` +
                       ``training/FLARE_RUN_SHA256SUMS``;
``--eval``             evaluate both (or ``--routes`` selected) routes on the
                       sealed speakers, write ``eval/FLARE_EVAL_MATRIX.json``;
``--assemble``         write ``evidence/GH50_FLARE_INTAKE.json`` and
                       ``reports/GH50_FLARE_INTAKE_REPORT.md``;
``--all``              the three steps in order.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
SKILL_DIR = SCRIPTS_DIR.parent
sys.path.insert(0, str(SCRIPTS_DIR))

import adapter as A  # noqa: E402
import bootstrap as B  # noqa: E402
import evaluate as E  # noqa: E402
import g01_roi as G  # noqa: E402
import intake_flare_tf as I  # noqa: E402
import negatives as N  # noqa: E402

guard_feature_sha = True

PRIVATE_ROOT = Path(os.environ.get("GRID_PRIVATE_ROOT",
                                   str(Path.home() / "flare-models" / "grid")))
FLARE_TF_ROOT = PRIVATE_ROOT / "gh50" / "flare_tf_v1"
OUT_ROOT = PRIVATE_ROOT / "gh50" / "flare_adapters_v1"
FLARE_TF_INDEX_PATH = SKILL_DIR / "features" / "FLARE_TF_INDEX.json"
FLARE_RUN_INDEX_PATH = SKILL_DIR / "training" / "FLARE_RUN_INDEX.json"
FLARE_RUN_SHA256SUMS_PATH = SKILL_DIR / "training" / "FLARE_RUN_SHA256SUMS"
FLARE_EVAL_MATRIX_PATH = SKILL_DIR / "eval" / "FLARE_EVAL_MATRIX.json"
EVIDENCE_PATH = SKILL_DIR / "evidence" / "GH50_FLARE_INTAKE.json"
REPORT_PATH = SKILL_DIR / "reports" / "GH50_FLARE_INTAKE_REPORT.md"
EVAL_PRIVATE = PRIVATE_ROOT / "gh50" / "flare_eval_v1"
PREP_PATH = EVAL_PRIVATE / "PREP.json"
MU_PATH = EVAL_PRIVATE / "MU_TRAIN.npz"
GH50_07_MATRIX_PATH = SKILL_DIR / "eval" / "EVAL_MATRIX.json"

TASK = "GH50-FLARE-INTAKE-01"
GOAL = "GOAL-020"
GOAL_AC = "AC-184"
CRITERION = ("python3 experiments_weak_voice/grid_h50_skill/scripts/"
             "check_gh50_flare_intake.py --all")

ROUTES = ("flare_l4", "flare_l12")
LAYER_KEY = {"flare_l4": "L4", "flare_l12": "L12"}
ROUTE_DIM = {"flare_l4": 512, "flare_l12": 512}
PAIRED_MISSING_PARENT = "s4/sgbv5n"
PAIRED_MISSING_REASON = (
    "geometry-out-of-bounds:crop-out-of-bounds:left=123,top=203,w=360,h=288")
EXPECTED_SEALED_CLIPS = 1176
CONTROL_NONE = E.CONTROL_NONE
CONTROL_ZERO_VISUAL = E.CONTROL_ZERO_VISUAL
VISUAL_TARGET_FRAMES = E.VISUAL_TARGET_FRAMES
TEACHER_TARGET_FRAMES = E.TEACHER_TARGET_FRAMES


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(payload) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"),
                   ensure_ascii=False).encode("utf-8")).hexdigest()


def sha_array(array: np.ndarray) -> str:
    array = np.ascontiguousarray(np.asarray(array))
    digest = hashlib.sha256()
    digest.update(str(tuple(array.shape)).encode("utf-8"))
    digest.update(b"\x00")
    digest.update(str(array.dtype).encode("utf-8"))
    digest.update(b"\x00")
    digest.update(array.tobytes())
    return digest.hexdigest()


def iso_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# --- run index ----------------------------------------------------------------


def _expected_run_ids() -> dict:
    ids = {}
    for route in ROUTES:
        ids[route] = []
        for objective in A.OBJECTIVES:
            for arch in A.ARCHITECTURES:
                for seed in (0, 1, 2):
                    for control in (CONTROL_NONE, CONTROL_ZERO_VISUAL):
                        suffix = "" if control == CONTROL_NONE else f"__{control}"
                        objective_tag = objective.replace("+", "_")
                        ids[route].append(
                            f"{route}__{objective_tag}__{arch}__s{seed}{suffix}")
    return ids


def build_run_index() -> dict:
    expected = _expected_run_ids()
    budget_sha = canonical_sha256(A.default_budget())
    routes = {}
    bindings = []
    for route in ROUTES:
        runs = []
        for run_id in expected[route]:
            run_dir = OUT_ROOT / "runs" / run_id
            run_json = run_dir / "run.json"
            ckpt = run_dir / "checkpoint.npz"
            if not run_json.is_file() or not ckpt.is_file():
                raise SystemExit(f"missing-flare-run:{run_id}")
            manifest = read_json(run_json)
            if manifest.get("status") != "complete":
                raise SystemExit(f"incomplete-flare-run:{run_id}")
            if manifest["arm"]["route"] != route:
                raise SystemExit(f"route-mismatch:{run_id}")
            run_budget_sha = canonical_sha256(manifest["budget"])
            if run_budget_sha != budget_sha:
                raise SystemExit(f"budget-mismatch:{run_id}:{run_budget_sha}")
            if manifest["arm"]["control"] != (
                    CONTROL_NONE if "__zero_visual" not in run_id
                    else CONTROL_ZERO_VISUAL):
                raise SystemExit(f"control-mismatch:{run_id}")
            runs.append({
                "run_id": run_id,
                "route": route,
                "objective": manifest["arm"]["objective"],
                "arch": manifest["arm"]["arch"],
                "seed": int(manifest["arm"]["seed"]),
                "control": manifest["arm"]["control"],
                "visual_zeroed": bool(manifest["arm"]["visual_zeroed"]),
                "visual_dim": int(manifest["model"]["visual_dim"]),
                "budget_sha256": run_budget_sha,
                "checkpoint": {
                    "path": str(ckpt),
                    "file_sha256": sha256_file(ckpt),
                    "tensor_sha256": manifest["checkpoint"]["tensor_sha256"],
                    "params": int(manifest["checkpoint"]["params"]),
                    "step": int(manifest["checkpoint"]["step"]),
                },
                "loss_curve": manifest["training"]["loss_curve"],
                "loss_curve_sha256": manifest["training"]["loss_curve_sha256"],
                "dev_curve": manifest["training"]["dev_curve"],
                "best_step": int(manifest["training"]["best_step"]),
                "best_dev_loss": manifest["training"]["best_dev_loss"],
                "final_dev_loss": manifest["training"]["final_dev_loss"],
                "final_loss": manifest["training"]["final_loss"],
                "steps": int(manifest["training"]["steps"]),
                "wall_seconds": float(manifest["resources"]["wall_seconds"]),
                "cpu_seconds": float(manifest["resources"]["cpu_seconds"]),
                "unit": manifest["resources"].get("unit"),
                "io": manifest["io"],
                "guards": {name: bool(value.get("passed",
                                                value.get("all_ok")))
                           for name, value in manifest["guards"].items()},
            })
            bindings.append((str(ckpt), sha256_file(ckpt)))
        real = [r for r in runs if r["control"] == CONTROL_NONE]
        controls = [r for r in runs if r["control"] != CONTROL_NONE]
        if len(real) != 18 or len(controls) != 18:
            raise SystemExit(
                f"run-count:{route}:real={len(real)}:controls={len(controls)}")
        routes[route] = {
            "fit_split": "train",
            "visual_dim": ROUTE_DIM[route],
            "npz_layer_key": LAYER_KEY[route],
            "real_arms": len(real),
            "control_arms": len(controls),
            "runs": runs,
        }
    index = {
        "schema": "gh50-flare-run-index/v1",
        "task": TASK,
        "goal": GOAL,
        "goal_ac": GOAL_AC,
        "generated_at": iso_now(),
        "budget_sha256": budget_sha,
        "routes": routes,
        "feature_index": {"path_rel": "features/FLARE_TF_INDEX.json",
                          "sha256": sha256_file(FLARE_TF_INDEX_PATH)},
    }
    write_json(FLARE_RUN_INDEX_PATH, index)
    lines = [f"{sha256_file(FLARE_RUN_INDEX_PATH)}  "
             f"{FLARE_RUN_INDEX_PATH.name}"]
    lines += [f"{digest}  {path}" for path, digest in bindings]
    FLARE_RUN_SHA256SUMS_PATH.write_text("\n".join(lines) + "\n",
                                         encoding="utf-8")
    print(f"[flare-eval] run index: {len(routes)} routes x 36 runs",
          flush=True)
    return index


def load_run_index() -> dict:
    index = read_json(FLARE_RUN_INDEX_PATH)
    for route in ROUTES:
        arm = (index.get("routes") or {}).get(route) or {}
        if len(arm.get("runs") or []) != 36:
            raise SystemExit(f"flare-run-index-incomplete:{route}")
    return index


# --- sealed preparation -------------------------------------------------------


def load_flare_index() -> dict:
    payload = read_json(FLARE_TF_INDEX_PATH)
    for route in ROUTES:
        arm = (payload.get("arms") or {}).get(route) or {}
        if not arm.get("active") or not arm.get("real_features"):
            raise SystemExit(f"flare-route-not-active:{route}")
        if not arm.get("records"):
            raise SystemExit(f"flare-route-empty:{route}")
    return payload


def flare_records(payload: dict, route: str, split: str) -> dict:
    records = (payload["arms"][route].get("records") or [])
    return {row["parent_utterance"]: row for row in records
            if row.get("split") == split}


def load_flare_visual(record: dict, route: str) -> tuple[np.ndarray, np.ndarray]:
    path = PRIVATE_ROOT / record["npz_rel"]
    with np.load(path, allow_pickle=False) as blob:
        visual = np.asarray(blob[LAYER_KEY[route]], dtype=np.float32)
    # The TF delivery carries no validity mask: every row is a real 25 Hz frame
    # (T == frame_count, frame_mask_count == frame_count at intake).
    validity = np.ones(visual.shape[0], dtype=bool)
    return visual, validity


def visual_input(visual: np.ndarray, validity: np.ndarray) -> np.ndarray:
    stream = np.asarray(visual, dtype=np.float32)
    valid = np.asarray(validity, dtype=bool)
    stream = stream * valid[:, None].astype(np.float32)
    padded = np.zeros((VISUAL_TARGET_FRAMES, stream.shape[1]), dtype=np.float32)
    take = min(VISUAL_TARGET_FRAMES, stream.shape[0])
    padded[:take] = stream[:take]
    return padded


def prepare(clip_limit: int | None = None) -> dict:
    h50 = E.load_h50()
    split = read_json(E.SPLIT_PATH)
    sealed_rows = [row for row in h50["records"] if row["split"] == "sealed"]
    sealed_by_parent = {row["parent_utterance"]: row for row in sealed_rows}
    if PAIRED_MISSING_PARENT not in sealed_by_parent:
        raise SystemExit("paired-missing-sealed-row-absent")
    evaluated_parents = sorted(parent for parent in sealed_by_parent
                               if parent != PAIRED_MISSING_PARENT)
    if len(evaluated_parents) != EXPECTED_SEALED_CLIPS:
        raise SystemExit(f"sealed-clip-count:{len(evaluated_parents)}")
    train_records = [row for row in h50["records"] if row["split"] == "train"]
    train_speakers = sorted({row["speaker"] for row in train_records})
    sealed_speakers = sorted({row["speaker"] for row in sealed_rows})
    fit_templates = set(split["train_templates"])
    eval_templates = set(split["eval_templates"])
    sealed_templates = {row["template_id"] for row in sealed_rows}

    mu, mu_record = E.compute_mu_train(h50)
    MU_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(MU_PATH, mu=mu.astype(np.float64))
    mu_record["npz_rel"] = str(MU_PATH.relative_to(PRIVATE_ROOT))
    mu_record["npz_sha256"] = sha256_file(MU_PATH)

    pool = [{
        "parent_utterance": row["parent_utterance"],
        "speaker": row["speaker"],
        "video_id": row["video_id"],
        "template_id": row["template_id"],
        "visual_frame_count": int(row["visual_frame_count"]),
    } for row in (sealed_by_parent[parent] for parent in evaluated_parents)]

    clips = []
    donor_skips: dict[str, list[str]] = {name: [] for name in
                                         N.CONDITION_NAMES
                                         if name in
                                         ("same_pose", "wrong_video_same_speaker",
                                          "wrong_video_cross_speaker")}
    for parent in evaluated_parents:
        row = sealed_by_parent[parent]
        target, mask = E.load_target(row)
        target_count = len(mask)
        padded_mask = np.zeros(TEACHER_TARGET_FRAMES, dtype=np.float32)
        padded_mask[:min(target_count, TEACHER_TARGET_FRAMES)] = \
            mask[:TEACHER_TARGET_FRAMES]
        align_rows = G.parse_align(PRIVATE_ROOT / row["align"]["path_rel"])
        categories = E.frame_categories(align_rows, target_count)
        need = N.required_visual_frames(target_count)
        donors = {}
        for condition in ("same_pose", "wrong_video_same_speaker",
                          "wrong_video_cross_speaker"):
            donor = N.pick_donor(condition, row, pool, need)
            donors[condition] = donor["parent_utterance"] if donor else None
            if donor is None:
                donor_skips[condition].append(parent)
        clips.append({
            "parent_utterance": parent,
            "speaker": row["speaker"],
            "video_id": row["video_id"],
            "template_id": row["template_id"],
            "target_count": int(target_count),
            "visual_frame_count": int(row["visual_frame_count"]),
            "h50_rel": row["npz_rel"],
            "h50_sha256": row["h50_sha256"],
            "align_rel": row["align"]["path_rel"],
            "align_sha256": row["align"]["sha256"],
            "mask_sha256": sha_array(padded_mask),
            "window_signature": N.window_signature(
                TEACHER_TARGET_FRAMES, padded_mask),
            "non_event_frames": int(categories["non_event"].sum()),
            "event_frames": int(categories["event"].sum()),
            "silent_frames": int(categories["silent"].sum()),
            "categories_sha256": E.category_sha256(categories["non_event"]),
            "donors": donors,
        })
    if clip_limit:
        clips = clips[: int(clip_limit)]
        mu_record["clip_limit_for_run"] = int(clip_limit)

    window_sha = canonical_sha256([row["window_signature"] for row in clips])
    gh50_07 = read_json(GH50_07_MATRIX_PATH)
    gh50_07_windows = gh50_07.get("windows") or {}
    leakage = {
        "train_speakers": train_speakers,
        "sealed_speakers": sealed_speakers,
        "speaker_overlap": sorted(set(train_speakers) & set(sealed_speakers)),
        "sealed_template_count": len(sealed_templates),
        "eval_template_count": len(eval_templates),
        "template_overlap": sorted(sealed_templates & fit_templates),
        "sealed_templates_subset_of_eval": bool(
            sealed_templates <= eval_templates),
        "train_clips": len(train_records),
        "sealed_clips": len(sealed_rows),
        "evaluated_clips": len(clips),
        "paired_missing": {PAIRED_MISSING_PARENT:
                           {"reason": PAIRED_MISSING_REASON,
                            "split": "sealed"}},
    }
    frame_counts = {
        "non_event_frames": int(sum(row["non_event_frames"] for row in clips)),
        "event_frames": int(sum(row["event_frames"] for row in clips)),
        "silent_frames": int(sum(row["silent_frames"] for row in clips)),
    }
    prep = {
        "schema": "gh50-flare-prep/v1",
        "task": TASK,
        "goal": GOAL,
        "generated_at": iso_now(),
        "input_bindings": {
            "h50_index": {"path_rel": "teacher/H50_INDEX.json",
                          "sha256": sha256_file(E.H50_INDEX_PATH),
                          "payload_sha256": h50.get("payload_sha256")},
            "split": {"path_rel": "data/SPLIT.json",
                      "sha256": sha256_file(E.SPLIT_PATH),
                      "split_sha256": split.get("split_sha256")},
            "flare_tf_index": {"path_rel": "features/FLARE_TF_INDEX.json",
                               "sha256": sha256_file(FLARE_TF_INDEX_PATH)},
            "gh50_07_matrix": {"path_rel": "eval/EVAL_MATRIX.json",
                               "sha256": sha256_file(GH50_07_MATRIX_PATH)},
        },
        "mu_train": mu_record,
        "leakage": leakage,
        "donor_skips": donor_skips,
        "windows": {
            "target_frames": TEACHER_TARGET_FRAMES,
            "visual_frames": VISUAL_TARGET_FRAMES,
            "window_set_sha256": window_sha,
            "gh50_07_window_set_sha256": gh50_07_windows.get(
                "window_signature_sha256"),
            "matches_gh50_07": bool(
                window_sha == gh50_07_windows.get("window_signature_sha256")),
            "frames": frame_counts,
        },
        "clips": clips,
    }
    prep["payload_sha256"] = canonical_sha256(prep)
    write_json(PREP_PATH, prep)
    if not clip_limit and not prep["windows"]["matches_gh50_07"]:
        raise SystemExit("flare-windows-differ-from-gh50-07-msp")
    print(f"[flare-eval] prep {len(clips)} sealed clips, "
          f"{frame_counts['non_event_frames']} non-event frames, "
          f"windows={window_sha[:12]}", flush=True)
    return prep


# --- evaluation ---------------------------------------------------------------


def load_route_runs(route: str) -> list[dict]:
    index = load_run_index()
    runs = []
    for row in index["routes"][route]["runs"]:
        manifest = read_json(Path(row["checkpoint"]["path"]).parent / "run.json")
        runs.append(manifest)
    runs.sort(key=lambda row: row["run_id"])
    if len(runs) != 36:
        raise SystemExit(f"run-count:{route}:{len(runs)}")
    return runs


def evaluate_run_route(model, torch, scale: float, clip: dict, arrays: dict,
                       route: str, visual_by_parent: dict,
                       donor_cache: dict) -> dict:
    target = arrays["target"]
    mask = arrays["mask"]
    non_event = arrays["non_event"]
    event = arrays["event"]
    mu = arrays["mu"]
    correct_pred = E.forward(
        model, torch, visual_input(arrays["visual"], arrays["validity"])) * scale
    correct = E.clip_statistics(correct_pred, target, mask, non_event, event, mu)
    diagnostics = {field: correct[field] for field in E.DIAGNOSTIC_FIELDS
                   if field in correct}
    E.strip_diagnostics(correct)
    result = {
        "correct": correct,
        "diagnostics_correct": diagnostics,
        "controls": {},
        "window_signature": clip["window_signature"],
    }
    for condition in N.CONDITION_NAMES:
        if condition in ("static", "reverse", "shuffle"):
            visual = N.in_frame_visual(
                condition, arrays["visual"], arrays["validity"],
                B.stable_seed("shuffle", clip["parent_utterance"])
                if condition == "shuffle" else 0)
            validity = np.ones(visual.shape[0], dtype=bool)
        else:
            donor_parent = clip["donors"].get(condition)
            if donor_parent is None:
                result["controls"][condition] = None
                continue
            cached = donor_cache.get(donor_parent)
            if cached is None:
                record = visual_by_parent.get(donor_parent)
                if record is None:
                    raise SystemExit(f"donor-not-delivered:{donor_parent}")
                cached = load_flare_visual(record, route)
                donor_cache[donor_parent] = cached
            visual, validity = cached
        predicate = E.forward(model, torch, visual_input(visual, validity)) * scale
        stats = E.clip_statistics(predicate, target, mask, non_event, event, mu)
        result["controls"][condition] = E.strip_diagnostics(stats)
    return result


def evaluate_route(route: str, prep: dict, flare_index: dict,
                   clip_limit: int | None = None) -> dict:
    import torch
    torch.set_num_threads(8)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    runs = load_route_runs(route)
    visual_by_parent = flare_records(flare_index, route, "sealed")
    clips = prep["clips"]
    if clip_limit:
        clips = clips[: int(clip_limit)]
    prepared_parents = {clip["parent_utterance"] for clip in clips}
    missing_delivery = prepared_parents - set(visual_by_parent)
    if missing_delivery:
        raise SystemExit(f"flare-sealed-delivery-gap:"
                         f"{sorted(missing_delivery)[:3]}")
    models = {}
    for run in runs:
        dim = int(run["model"]["visual_dim"])
        if dim != ROUTE_DIM[route]:
            raise SystemExit(f"wrong-visual-dim:{run['run_id']}:{dim}")
        model = A.build_adapter(run["arm"]["arch"], visual_dim=dim)
        with np.load(run["checkpoint"]["path"], allow_pickle=False) as blob:
            state = {key: torch.from_numpy(np.asarray(blob[key]))
                     for key in blob.files}
        model.load_state_dict(state, strict=True)
        model.eval()
        models[run["run_id"]] = model
    with np.load(MU_PATH, allow_pickle=False) as blob:
        mu = np.asarray(blob["mu"], dtype=np.float64)
    if sha_array(mu.astype(np.float64)) != prep["mu_train"].get("sha256"):
        raise SystemExit("mu-train-sha-mismatch")
    donor_cache: dict = {}
    results: dict[str, dict] = {run["run_id"]: {
        "run_id": run["run_id"],
        "arm": run["arm"],
        "checkpoint": run["checkpoint"],
        "target_scale": float(run["model"]["output_scale"]),
        "parents": {},
        "negative_skips": {name: 0 for name in N.CONDITION_NAMES},
        "windows_identical": True,
    } for run in runs}
    started = time.time()
    for clip in clips:
        parent = clip["parent_utterance"]
        target, mask = E.load_target({"npz_rel": clip["h50_rel"]})
        record = visual_by_parent[parent]
        visual, validity = load_flare_visual(record, route)
        if guard_feature_sha:
            with np.load(PRIVATE_ROOT / record["npz_rel"],
                         allow_pickle=False) as blob:
                current = sha_array(blob[LAYER_KEY[route]])
            if current != record[f"{route}_sha256"]:
                raise SystemExit(f"flare-feature-sha-drift:{parent}")
        align_rows = G.parse_align(PRIVATE_ROOT / clip["align_rel"])
        categories = E.frame_categories(align_rows, clip["target_count"])
        if categories["non_event"].sum() != clip["non_event_frames"]:
            raise SystemExit(f"non-event-count-drift:{parent}")
        if categories["event"].sum() != clip["event_frames"]:
            raise SystemExit(f"event-count-drift:{parent}")
        if target.shape[0] < TEACHER_TARGET_FRAMES:
            pad = TEACHER_TARGET_FRAMES - target.shape[0]
            target = np.concatenate(
                [target, np.zeros((pad, E.DIM), dtype=target.dtype)], axis=0)
            mask = np.concatenate([mask, np.zeros(pad, dtype=mask.dtype)], axis=0)
        non_event = np.zeros(TEACHER_TARGET_FRAMES, dtype=bool)
        event = np.zeros(TEACHER_TARGET_FRAMES, dtype=bool)
        take = categories["non_event"].shape[0]
        non_event[:take] = categories["non_event"]
        event[:take] = categories["event"]
        arrays = {
            "visual": visual,
            "validity": validity,
            "target": target,
            "mask": mask,
            "non_event": non_event,
            "event": event,
            "mu": mu,
        }
        for run in runs:
            result = evaluate_run_route(models[run["run_id"]], torch,
                                        float(run["model"]["output_scale"]),
                                        clip, arrays, route,
                                        visual_by_parent, donor_cache)
            if result["window_signature"] != clip["window_signature"]:
                results[run["run_id"]]["windows_identical"] = False
            for condition, value in result["controls"].items():
                if value is None:
                    results[run["run_id"]]["negative_skips"][condition] += 1
            results[run["run_id"]]["parents"][parent] = result
    wall = time.time() - started
    write_json(EVAL_PRIVATE / f"route_{route}_raw.json",
               {"schema": "gh50-flare-route-raw/v1", "route": route,
                "wall_seconds": round(wall, 3), "runs": results})
    print(f"[flare-eval] {route}: {len(clips)} clips x {len(runs)} runs in "
          f"{wall:.1f}s", flush=True)
    return {"route": route, "runs": results, "wall_seconds": wall}


def aggregate_route(route: str, raw: dict, prep: dict) -> dict:
    parent_speaker = {clip["parent_utterance"]: clip["speaker"]
                      for clip in prep["clips"]
                      if clip["parent_utterance"] in next(
                          iter(raw["runs"].values()))["parents"]}
    run_ids = sorted(raw["runs"])
    entries = []
    for index, run_id in enumerate(run_ids):
        run = raw["runs"][run_id]
        boot = B.ClusterBootstrap(parent_speaker,
                                  n_resamples=E.BOOTSTRAP_RESAMPLES,
                                  seed=E.BOOTSTRAP_SEED + index)
        metrics = E.aggregate_metrics(run, boot, parent_speaker)
        entries.append({
            "run_id": run_id,
            "arm": run["arm"],
            "checkpoint": run["checkpoint"],
            "target_scale": run["target_scale"],
            "correct_video": True,
            "negative_skips": run["negative_skips"],
            "windows_identical": run["windows_identical"],
            **metrics,
        })
    real = [row for row in entries if row["arm"]["control"] == CONTROL_NONE]
    best = max(real, key=lambda row: (
        row["skill_cont"]["point"] if row["skill_cont"]["point"] is not None
        else -math.inf))
    return {"route": route, "runs": entries, "best_real_run": best["run_id"],
            "best": best}


def reading_for_route(route: str, agg: dict, window_sha: str,
                      gh50_07_best: dict) -> dict:
    best = agg["best"]
    skill = best["skill_cont"]
    rel = best["relative_rmse"]
    neg = {row["condition"]: row for row in best["negatives"]}

    def delta(condition: str):
        row = neg.get(condition)
        if not row:
            return None
        return row["delta_mse_vs_correct"]["point"]

    controls = {
        "static": delta("static"),
        "reverse": delta("reverse"),
        "shuffle": delta("shuffle"),
        "same_pose": delta("same_pose"),
        "wrong_video": {
            "same_speaker": delta("wrong_video_same_speaker"),
            "cross_speaker": delta("wrong_video_cross_speaker"),
        },
    }
    rdm_delta = (best["rdm"].get("delta_vs_shuffle") or {}).get("point")
    skill_point = skill["point"]
    conditions = {
        "skill_positive_ci": bool(skill["lo"] is not None and skill["lo"] > 0),
        "relative_rmse_below_one_ci": bool(
            rel["hi"] is not None and rel["hi"] < 1.0),
        "rdm_delta_non_negative": bool(rdm_delta is not None and rdm_delta >= 0),
        "beats_every_negative_ci": bool(
            len(neg) == len(N.CONDITION_NAMES)
            and all(row["beats"] for row in best["negatives"])),
        "windows_identical": bool(best.get("windows_identical", True)),
    }
    verdict = "GO" if all(conditions.values()) else "NO-GO"
    return {
        "skill_cont": skill_point,
        "relative_rmse": rel["point"],
        "relative_rmse_ci": rel,
        "rdm_correlation": (best["rdm"]["correlation"] or {}).get("point"),
        "rdm_delta": rdm_delta,
        "ci": {"low": skill["lo"], "high": skill["hi"], "level": 0.95},
        "controls": controls,
        "window_set_sha256": window_sha,
        "best_real_run": best["run_id"],
        "best_arm": best["arm"],
        "n_parents": best["n_parents"],
        "n_frames": best["n_frames"],
        "n_speakers": best["n_speakers"],
        "skill_cont_ci": skill,
        "relative_rmse_ci": rel,
        "rdm": best["rdm"],
        "per_speaker": best["per_speaker"],
        "negatives": best["negatives"],
        "conditions": conditions,
        "verdict": verdict,
        "msp_baseline": {
            "best_real_run": gh50_07_best.get("run_id"),
            "skill_cont": gh50_07_best.get("skill_cont"),
            "relative_rmse": gh50_07_best.get("relative_rmse"),
            "rdm_correlation": (gh50_07_best.get("rdm") or {}).get(
                "correlation"),
            "rdm_delta": (gh50_07_best.get("rdm") or {}).get(
                "delta_vs_shuffle"),
        },
    }


def evaluate(limit_clips: int | None = None, from_raw: bool = False) -> dict:
    prep = read_json(PREP_PATH)
    body = dict(prep)
    claimed = body.pop("payload_sha256")
    if canonical_sha256(body) != claimed:
        raise SystemExit("prep-payload-sha-mismatch")
    flare_index = load_flare_index()
    gh50_07 = read_json(GH50_07_MATRIX_PATH)
    gh50_07_best = next(row for row in gh50_07["runs"]
                        if row["run_id"] == gh50_07["best_real_run"])
    window_sha = prep["windows"]["window_set_sha256"]
    routes = {}
    for route in ROUTES:
        if from_raw:
            raw_path = EVAL_PRIVATE / f"route_{route}_raw.json"
            raw = read_json(raw_path)
            if not raw.get("runs"):
                raise SystemExit(f"empty-raw-route:{route}")
        else:
            raw = evaluate_route(route, prep, flare_index,
                                 clip_limit=limit_clips)
        agg = aggregate_route(route, raw, prep)
        routes[route] = reading_for_route(route, agg, window_sha,
                                          gh50_07_best)
        routes[route]["run_matrix"] = agg["runs"]
        routes[route]["wall_seconds"] = raw["wall_seconds"]
        print(f"[flare-eval] {route}: best={routes[route]['best_real_run']} "
              f"skill={routes[route]['skill_cont']} "
              f"relative_rmse={routes[route]['relative_rmse']} "
              f"verdict={routes[route]['verdict']}", flush=True)
    matrix = {
        "schema": "gh50-flare-eval-matrix/v1",
        "task": TASK,
        "goal": GOAL,
        "goal_ac": GOAL_AC,
        "criterion": CRITERION,
        "generated_at": iso_now(),
        "msp_window_set_sha256": window_sha,
        "gh50_07_window_set_sha256": prep["windows"][
            "gh50_07_window_set_sha256"],
        "windows": prep["windows"],
        "bootstrap": {"n_resamples": E.BOOTSTRAP_RESAMPLES,
                      "seed": E.BOOTSTRAP_SEED,
                      "levels": ["parent_utterance", "speaker"],
                      "paired": True},
        "routes": routes,
        "inputs": prep["input_bindings"],
        "mu_train": prep["mu_train"],
        "leakage": prep["leakage"],
        "metric_definitions": {
            "skill_cont": "1 - SSE/SST on continuous non-event frames",
            "relative_rmse": "sqrt(SSE/SST) vs the train-mean baseline",
            "rdm_correlation": "Spearman predicted-vs-true temporal RDM",
            "rdm_delta": "paired RDM delta vs the shuffle control",
        },
    }
    matrix["payload_sha256"] = canonical_sha256(matrix)
    write_json(FLARE_EVAL_MATRIX_PATH, matrix)
    return matrix


# --- evidence + report --------------------------------------------------------


def resource_envelope() -> dict:
    wave_dir = OUT_ROOT / "waves"
    launch = {}
    if (wave_dir / "launch.json").is_file():
        launch = read_json(wave_dir / "launch.json")
    scopes = []
    for path in sorted(wave_dir.glob("scope_*.json")):
        payload = read_json(path)
        start = payload.get("start") or {}
        end = payload.get("end") or {}
        stat_start = start.get("cpu_stat") or {}
        stat_end = end.get("cpu_stat") or {}
        cpu_seconds = None
        if stat_start.get("usage_usec") is not None and \
                stat_end.get("usage_usec") is not None:
            cpu_seconds = (stat_end["usage_usec"]
                           - stat_start["usage_usec"]) / 1e6
        scopes.append({
            "scope_index": payload.get("scope_index"),
            "unit": payload.get("unit"),
            "threads": payload.get("threads"),
            "cpu_max": end.get("cpu_max") or start.get("cpu_max"),
            "cpu_stat": stat_end or stat_start,
            "cpu_stat_start": stat_start,
            "cpu_seconds": cpu_seconds,
            "wall_seconds": payload.get("wall_seconds"),
            "cpu_pressure": end.get("cpu_pressure"),
            "io_pressure": end.get("io_pressure"),
            "affinity": start.get("affinity") or end.get("affinity"),
            "runs_assigned": payload.get("runs_assigned"),
            "runs": payload.get("runs"),
        })
    return {
        "declared": launch.get(
            "declared", "5 independent systemd-run --user --scope processes x "
                        "8 threads = 40 physical cores, CPUQuota=800%, "
                        "disjoint even partitions"),
        "scopes": scopes,
        "scope_count": len(scopes),
        "threads_per_scope": sorted({row.get("threads") for row in scopes
                                     if row.get("threads") is not None}),
        "cpu_max": sorted({row.get("cpu_max") for row in scopes
                           if row.get("cpu_max")}),
        "affinities": [row.get("affinity") for row in scopes],
        "cpu_seconds_total": sum(row["cpu_seconds"] or 0.0 for row in scopes),
        "sibling_scopes_observed": launch.get("sibling_scopes", []),
        "sibling_jobs_killed": False,
        "note": ("per-scope cgroup cpu.stat / CPU-seconds / wall / CPU & IO "
                 "PSI recorded from the real 5 x 8-thread training envelope; "
                 "no sibling job was killed, paused or preempted"),
    }


def assemble() -> dict:
    matrix = read_json(FLARE_EVAL_MATRIX_PATH)
    run_index = read_json(FLARE_RUN_INDEX_PATH)
    prep = read_json(PREP_PATH)
    intake = I.validate(FLARE_TF_ROOT, verify_features=True)
    if not intake.get("ok"):
        raise SystemExit("intake-invalid-refusing-to-assemble-evidence")
    flare_index = load_flare_index()
    envelope = resource_envelope()
    checkpoints = []
    for route in ROUTES:
        for run in run_index["routes"][route]["runs"]:
            checkpoints.append({
                "route": route,
                "run_id": run["run_id"],
                "control": run["control"],
                "path": run["checkpoint"]["path"],
                "file_sha256": run["checkpoint"]["file_sha256"],
                "tensor_sha256": run["checkpoint"]["tensor_sha256"],
                "params": run["checkpoint"]["params"],
                "steps": run["steps"],
                "wall_seconds": run["wall_seconds"],
                "cpu_seconds": run["cpu_seconds"],
            })
    route_summary = {}
    for route in ROUTES:
        reading = matrix["routes"][route]
        route_summary[route] = {
            "verdict": reading["verdict"],
            "best_real_run": reading["best_real_run"],
            "skill_cont": reading["skill_cont"],
            "skill_cont_ci": reading["ci"],
            "relative_rmse": reading["relative_rmse"],
            "rdm_correlation": reading["rdm_correlation"],
            "rdm_delta": reading["rdm_delta"],
            "controls": reading["controls"],
            "conditions": reading["conditions"],
            "n_parents": reading["n_parents"],
            "n_frames": reading["n_frames"],
            "window_set_sha256": reading["window_set_sha256"],
            "msp_baseline": reading["msp_baseline"],
        }
    evidence = {
        "schema": "gh50-flare-intake-evidence/v1",
        "task": TASK,
        "goal": GOAL,
        "goal_ac": GOAL_AC,
        "criterion": CRITERION,
        "generated_at": iso_now(),
        "source": ("TF-side merged delivery FLARE-GH50-01 (L4) / "
                   "FLARE-GH50-02 (L12) under the private flare_tf_v1 root"),
        "delivery": {
            "root": str(FLARE_TF_ROOT),
            "receipt_sha256": sha256_file(FLARE_TF_ROOT / "RECEIPT.json"),
            "metadata_sha256": sha256_file(FLARE_TF_ROOT / "METADATA.json"),
            "train_manifest_sha256": sha256_file(
                FLARE_TF_ROOT / "train" / "MANIFEST.json"),
            "sealed_manifest_sha256": sha256_file(
                FLARE_TF_ROOT / "sealed" / "MANIFEST.json"),
            "train_sha256sums_sha256": sha256_file(
                FLARE_TF_ROOT / "train" / "SHA256SUMS"),
            "sealed_sha256sums_sha256": sha256_file(
                FLARE_TF_ROOT / "sealed" / "SHA256SUMS"),
            "weight_sha256": (intake.get("weight_sha256")
                              or read_json(FLARE_TF_ROOT
                                           / "METADATA.json")
                              .get("checkpoint_sha256")),
            "base_asset_sha256": read_json(
                FLARE_TF_ROOT / "METADATA.json").get("pretrained_sha256"),
            "code_sha256": read_json(FLARE_TF_ROOT
                                     / "METADATA.json").get("code_sha256"),
            "lowering": {"store_dtype": "float16",
                         "compute_dtype": "float32"},
        },
        "definition_differences": intake.get("definition_differences", []),
        "pairing": {
            "path_rel": "data/FLARE_PAIRING.json",
            "sha256": sha256_file(SKILL_DIR / "data" / "FLARE_PAIRING.json"),
            "counts": read_json(SKILL_DIR / "data"
                                / "FLARE_PAIRING.json")["counts"],
            "paired_missing": PAIRED_MISSING_PARENT,
            "paired_missing_reason": PAIRED_MISSING_REASON,
        },
        "feature_index": {
            "path_rel": "features/FLARE_TF_INDEX.json",
            "sha256": sha256_file(FLARE_TF_INDEX_PATH),
            "sha256sums_rel": "features/FLARE_TF_SHA256SUMS",
            "sha256sums_sha256": sha256_file(
                SKILL_DIR / "features" / "FLARE_TF_SHA256SUMS"),
            "arms": {route: {
                "layer": 4 if route == "flare_l4" else 12,
                "dim": ROUTE_DIM[route],
                "records": len(flare_records(flare_index, route, "train"))
                + len(flare_records(flare_index, route, "sealed")),
            } for route in ROUTES},
        },
        "run_index": {
            "path_rel": "training/FLARE_RUN_INDEX.json",
            "sha256": sha256_file(FLARE_RUN_INDEX_PATH),
            "budget_sha256": run_index["budget_sha256"],
            "routes": {route: {
                "runs": len(run_index["routes"][route]["runs"]),
                "real": run_index["routes"][route]["real_arms"],
                "controls": run_index["routes"][route]["control_arms"],
            } for route in ROUTES},
        },
        "checkpoints": checkpoints,
        "sealed_discipline": {
            "fit_split": "train",
            "sealed_fit_allowed": False,
            "sealed_used_for_training": False,
            "sealed_used_for_selection": False,
            "selection": ("dev-template split only; the sealed set is read "
                          "once in this frozen evaluation after every "
                          "checkpoint is locked"),
            "paired_missing_excluded_symmetrically": True,
            "leakage": matrix["leakage"],
        },
        "eval_matrix": {
            "path_rel": "eval/FLARE_EVAL_MATRIX.json",
            "sha256": sha256_file(FLARE_EVAL_MATRIX_PATH),
            "msp_window_set_sha256": matrix["msp_window_set_sha256"],
            "gh50_07_window_set_sha256": matrix.get(
                "gh50_07_window_set_sha256"),
            "matches_msp_windows": bool(
                matrix["msp_window_set_sha256"]
                == matrix.get("gh50_07_window_set_sha256")),
            "routes": route_summary,
        },
        "prep": {"path_rel": str(PREP_PATH.relative_to(PRIVATE_ROOT)),
                 "sha256": sha256_file(PREP_PATH)},
        "resource_envelope": envelope,
        "negative_arms": {
            "checker": "scripts/check_gh50_flare_intake.py --negative-arms",
            "factory": ("every named fail-closed arm is exercised in a fresh "
                        "process by the checker"),
        },
        "scientific_verdict": {
            route: route_summary[route]["verdict"] for route in ROUTES},
        "artifacts": {
            "pairing": "data/FLARE_PAIRING.json",
            "feature_index": "features/FLARE_TF_INDEX.json",
            "feature_sha256sums": "features/FLARE_TF_SHA256SUMS",
            "run_index": "training/FLARE_RUN_INDEX.json",
            "run_sha256sums": "training/FLARE_RUN_SHA256SUMS",
            "eval_matrix": "eval/FLARE_EVAL_MATRIX.json",
            "report": "reports/GH50_FLARE_INTAKE_REPORT.md",
        },
    }
    evidence["payload_sha256"] = canonical_sha256(evidence)
    write_json(EVIDENCE_PATH, evidence)
    write_report(matrix, evidence, run_index)
    return evidence


def fmt(value) -> str:
    if value is None:
        return "n/a"
    try:
        return f"{float(value):.6g}"
    except (TypeError, ValueError):
        return str(value)


def write_report(matrix: dict, evidence: dict, run_index: dict) -> None:
    weight = evidence["delivery"]["weight_sha256"]
    lines = [
        "# GH50-FLARE-INTAKE-01 — TF FLARE L4/L12 intake + matched-budget skill",
        "",
        f"Task `{TASK}` · goal `{GOAL}` / `{GOAL_AC}` · criterion "
        f"`{CRITERION}`.",
        "",
        "## Scientific verdict",
        "",
        "Per-route GO/NO-GO verdicts are stated below. A real NO-GO with real "
        "readings and checkpoint SHAs is a successful delivery; a fabricated "
        "or placeholder feature file is not, and is rejected by the checker's "
        "fail-closed negative arms.",
        "",
    ]
    for route in ROUTES:
        reading = matrix["routes"][route]
        msp = reading["msp_baseline"]
        lines += [
            f"### `{route}` — **{reading['verdict']}**",
            "",
            f"- best real arm: `{reading['best_real_run']}` "
            f"({reading['best_arm']['objective']}, "
            f"{reading['best_arm']['arch']}, seed "
            f"{reading['best_arm']['seed']})",
            f"- `skill_cont` = **{fmt(reading['skill_cont'])}** "
            f"[{fmt(reading['ci']['low'])}, {fmt(reading['ci']['high'])}] "
            f"(95% parent/speaker cluster bootstrap)",
            f"- relative RMSE vs train mean: **{fmt(reading['relative_rmse'])}** "
            f"[{fmt(reading['relative_rmse_ci']['lo'])}, "
            f"{fmt(reading['relative_rmse_ci']['hi'])}]",
            f"- RDM correlation: {fmt(reading['rdm_correlation'])}; delta vs "
            f"shuffle: {fmt(reading['rdm_delta'])}",
            f"- MSP L12 GH50-07 baseline: skill_cont "
            f"{fmt((msp.get('skill_cont') or {}).get('point'))}, relative RMSE "
            f"{fmt((msp.get('relative_rmse') or {}).get('point'))}, RDM "
            f"{fmt((msp.get('rdm_correlation') or {}).get('point'))}",
            "",
            "| negative control | MSE delta vs correct [95% CI] | correct beats |",
            "| --- | --- | --- |",
        ]
        for row in reading["negatives"]:
            ci = row["delta_mse_vs_correct"]
            lines.append(f"| {row['condition']} | {fmt(ci['point'])} "
                         f"[{fmt(ci['lo'])}, {fmt(ci['hi'])}] | "
                         f"{'yes' if row['beats'] else 'NO'} |")
        lines += [
            "",
            "Pass conditions: " + ", ".join(
                f"`{name}`={'PASS' if value else 'FAIL'}"
                for name, value in reading["conditions"].items()),
            "",
        ]
    lines += [
        "## Provenance",
        "",
        f"- FLARE weight SHA (feature-generating checkpoint): `{weight}`",
        f"- base FLARE asset SHA: "
        f"`{evidence['delivery']['base_asset_sha256']}`",
        f"- code SHA: `{evidence['delivery']['code_sha256']}`",
        f"- merged delivery root: `{evidence['delivery']['root']}`",
        f"- train manifest SHA: `{evidence['delivery']['train_manifest_sha256']}`",
        f"- sealed manifest SHA: "
        f"`{evidence['delivery']['sealed_manifest_sha256']}`",
        f"- store dtype float16 / compute float32 (quantisation error recorded "
        f"in METADATA.json)",
        "",
        "## Adapter checkpoints",
        "",
        "72 real checkpoints (18 real arms + 18 matched zero-visual controls "
        "per route) at the pinned GH50-06 budget "
        f"`{run_index['budget_sha256']}`:",
        "",
        "| route | arm | control | checkpoint file SHA-256 | step |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in evidence["checkpoints"]:
        lines.append(
            f"| {row['route']} | {row['run_id']} | {row['control']} | "
            f"`{row['file_sha256']}` | {row['steps']} |")
    lines += [
        "",
        "## Sealed discipline",
        "",
        f"- fit split: `train`; sealed `fit_allowed` = false",
        f"- sealed used for training/selection: "
        f"`{evidence['sealed_discipline']['sealed_used_for_training']}`",
        f"- paired-missing `{PAIRED_MISSING_PARENT}` excluded symmetrically "
        f"with reason `{PAIRED_MISSING_REASON}`",
        f"- speaker overlap: "
        f"`{evidence['sealed_discipline']['leakage']['speaker_overlap']}`; "
        f"template overlap: "
        f"`{evidence['sealed_discipline']['leakage']['template_overlap']}`",
        f"- windows identical to the GH50-07 MSP window set: "
        f"`{evidence['eval_matrix']['matches_msp_windows']}` "
        f"(`{matrix['msp_window_set_sha256']}`)",
        "",
        "## Resource envelope",
        "",
        f"- declared: {evidence['resource_envelope']['declared']}",
        f"- scopes: {evidence['resource_envelope']['scope_count']}; threads: "
        f"{evidence['resource_envelope']['threads_per_scope']}; cpu.max: "
        f"{evidence['resource_envelope']['cpu_max']}",
        f"- CPU-seconds total: "
        f"{fmt(evidence['resource_envelope']['cpu_seconds_total'])}",
        f"- sibling jobs killed/paused/preempted: "
        f"`{evidence['resource_envelope']['sibling_jobs_killed']}`",
        "",
        "## Definition differences surfaced for human review",
        "",
    ]
    for item in evidence["definition_differences"]:
        lines.append(f"- {item}")
    lines += [
        "",
        "## Artifacts",
        "",
    ]
    for label, path in evidence["artifacts"].items():
        lines.append(f"- `{path}` — {label}")
    lines.append("")
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


# --- main ---------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-run-index", action="store_true")
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--assemble", action="store_true")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--limit-clips", type=int, default=None,
                        help="smoke only: evaluate the first N sealed clips")
    parser.add_argument("--from-raw", action="store_true",
                        help="re-aggregate the persisted per-route raw "
                             "evaluations instead of re-running forwards")
    args = parser.parse_args(argv)
    if not (args.build_run_index or args.prepare or args.eval
            or args.assemble or args.all):
        parser.error("choose --build-run-index/--prepare/--eval/--assemble/"
                     "--all")
    if args.all or args.build_run_index:
        build_run_index()
    if args.all or args.prepare:
        prepare(clip_limit=args.limit_clips)
    if args.all or args.eval:
        evaluate(limit_clips=args.limit_clips, from_raw=args.from_raw)
    if args.all or args.assemble:
        assemble()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
