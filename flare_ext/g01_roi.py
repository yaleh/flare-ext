#!/usr/bin/env python3
"""GH50-02 — G01 ROI contract (``gh50-g01-roi/v1``).

The G01 visual contract is *fixed* before any expanded extraction:

* **40 lip landmarks** (20 outer + 20 inner MediaPipe mesh indices) from the
  frozen landmark model — never a per-frame dynamically re-detected crop box;
* **static parent-sentence geometry**: ONE 88x88 crop rectangle per parent
  sentence, derived from the lip-landmark bounding box over *all* valid frames
  of that sentence (no frame may carry its own box);
* **deterministic center 88x88 crop** of the original RGB frame, converted to
  grayscale ``uint8`` (Rec.601 luma, float64, round-half-up) and resized to
  **96x96** with a pinned bilinear kernel (``align_corners=False``);
* **native 25 fps original PTS** — ``40000*k`` microseconds, never a resampled
  40 ms grid of some other decode, never a 16 kHz audio clock;
* **normalization constants are pinned in the manifest** (mean=0.421,
  std=0.165); the stored tensor is raw ``uint8`` and normalization is applied
  downstream, so any drift in the constants is a contract violation;
* **word spans come from the official GRID ``.align`` files**, whose time unit
  is 1/25000 s (40 microseconds = exactly one native video frame tick),
  verified against the real media duration — a proportional or invented span
  fails closed.

This module is pure ``numpy`` + ``ffmpeg``/``ffprobe`` so the acceptance
checker and the tests import it under the SYSTEM ``python3``.  The landmark
backends live elsewhere on purpose:

* primary  — ``g01_pilot.py`` (mediapipe 0.10.35 tasks ``FaceLandmarker`` with
  the vendored ``face_landmarker.task`` attention-mesh model, 478 points);
* reference — ``g01_roi_reference.py`` (mediapipe 0.10.14 legacy ``FaceMesh``
  with the bundled ``face_landmark.tflite`` model, 468 points) executed in a
  separate environment so the two backends cannot share state.

The pre-existing dynamic RGB ROI (``grid_roi_tf/extract_lip_roi_96.py`` with
per-frame ledger rectangles and ``[T,96,96,3]`` RGB) is **non-compliant** for
G01 and is accepted only as a diagnostic comparison, never as a substitute.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

# --- Pinned contract constants ---------------------------------------------

CONTRACT = "gh50-g01-roi/v1"
CLIP_SCHEMA = "gh50-g01-roi-clip/v1"

SIZE = 96                 # output tensor side
CROP = 88                 # deterministic center crop side (source pixels)
FPS_NUM = 25              # native GRID frame rate numerator
FPS_DEN = 1
FRAME_US = 40_000         # 1/25 s
NATIVE_FPS = 25.0

MEAN = 0.421              # pinned normalisation constants (applied downstream)
STD = 0.165
NORM_TOL = 1e-12          # any drift beyond this fails the checker

#: Official GRID ``.align`` time unit.  Empirically exact on every sampled clip:
#: ``last_end_ticks / video_duration_s == 25000`` and the last aligned word end
#: coincides with the container duration.  One tick is therefore 40 us, i.e.
#: exactly one native 25 fps frame.
ALIGN_TICKS_PER_SECOND = 25_000
ALIGN_TICK_US = 40

#: 40 lip landmarks = 20 outer contour + 20 inner contour.  Both the primary
#: (478-point attention mesh) and the reference (468-point legacy mesh) share
#: this topology, which is what makes a real 40-vs-40 landmark distance
#: measurable.  Ordering is fixed and hashed into the evidence.
OUTER_LIP_IDS = (
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375,
    291, 409, 270, 269, 267, 0, 37, 39, 40, 185,
)
INNER_LIP_IDS = (
    78, 95, 88, 178, 87, 14, 317, 402, 318, 324,
    308, 415, 310, 311, 312, 13, 82, 81, 80, 191,
)
LIP_LANDMARK_IDS = OUTER_LIP_IDS + INNER_LIP_IDS
LIP_LANDMARK_COUNT = len(LIP_LANDMARK_IDS)
assert LIP_LANDMARK_COUNT == 40


class ContractViolation(RuntimeError):
    """A reading contradicts the G01 contract; the caller must fail closed."""


# --- Hashing -----------------------------------------------------------------

def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_array(array: np.ndarray) -> str:
    """Deterministic SHA-256 over shape + dtype + C-order bytes."""
    array = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(tuple(array.shape)).encode("utf-8"))
    digest.update(b"\x00")
    digest.update(str(array.dtype).encode("utf-8"))
    digest.update(b"\x00")
    digest.update(array.tobytes())
    return digest.hexdigest()


def landmark_id_sha256() -> str:
    payload = json.dumps({"outer": list(OUTER_LIP_IDS),
                          "inner": list(INNER_LIP_IDS)},
                         separators=(",", ":")).encode("utf-8")
    return sha256_bytes(payload)


def normalization_manifest() -> dict:
    return {
        "mean": MEAN,
        "std": STD,
        "applied_in_storage": False,
        "applied_downstream": True,
        "tolerance": NORM_TOL,
        "note": "stored tensors are raw uint8; these constants are pinned and "
                "any drift beyond tolerance fails the checker",
    }


# --- Pure numpy pixel ops (shared by BOTH backends) --------------------------

def rec601_gray(frame_rgb: np.ndarray) -> np.ndarray:
    """Rec.601 luma in float64 (no rounding yet)."""
    frame = np.asarray(frame_rgb, dtype=np.float64)
    return (0.299 * frame[..., 0] + 0.587 * frame[..., 1]
            + 0.114 * frame[..., 2])


def round_half_up(values: np.ndarray) -> np.ndarray:
    return np.floor(np.asarray(values, dtype=np.float64) + 0.5)


def resize_bilinear_align_false(src: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Pinned bilinear resize (``align_corners=False``), float64 in/out.

    ``src`` is 2-D.  The sampling rule is written out explicitly so the same
    pixels are produced by any interpreter:
        sx = (dx + 0.5) * (src_w / out_w) - 0.5, clamped to [0, src_w - 1]
    """
    src = np.asarray(src, dtype=np.float64)
    src_h, src_w = src.shape
    dy = np.arange(out_h, dtype=np.float64)
    dx = np.arange(out_w, dtype=np.float64)
    sy = (dy + 0.5) * (src_h / out_h) - 0.5
    sx = (dx + 0.5) * (src_w / out_w) - 0.5
    sy0 = np.floor(np.clip(sy, 0.0, src_h - 1)).astype(np.int64)
    sx0 = np.floor(np.clip(sx, 0.0, src_w - 1)).astype(np.int64)
    sy1 = np.minimum(sy0 + 1, src_h - 1)
    sx1 = np.minimum(sx0 + 1, src_w - 1)
    wy = np.clip(sy, 0.0, src_h - 1) - sy0
    wx = np.clip(sx, 0.0, src_w - 1) - sx0
    top = (src[sy0][:, sx0] * (1.0 - wx)[None, :]
           + src[sy0][:, sx1] * wx[None, :])
    bottom = (src[sy1][:, sx0] * (1.0 - wx)[None, :]
              + src[sy1][:, sx1] * wx[None, :])
    return top * (1.0 - wy)[:, None] + bottom * wy[:, None]


def frame_to_g01(frame_rgb: np.ndarray, rect: dict) -> np.ndarray:
    """One native frame -> ``uint8 [96, 96]`` grayscale G01 tensor slice."""
    frame = np.asarray(frame_rgb)
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ContractViolation(f"frame-not-rgb:{frame.shape}")
    left, top, size = int(rect["left"]), int(rect["top"]), int(rect["size"])
    if size != CROP:
        raise ContractViolation(f"crop-size:{size}")
    h, w = frame.shape[:2]
    if left < 0 or top < 0 or left + size > w or top + size > h:
        raise ContractViolation(
            f"crop-out-of-bounds:left={left},top={top},w={w},h={h}")
    crop = frame[top:top + size, left:left + size]
    gray = rec601_gray(crop)
    resized = resize_bilinear_align_false(gray, SIZE, SIZE)
    return np.clip(round_half_up(resized), 0, 255).astype(np.uint8)


# --- Landmarks / static parent-sentence geometry -----------------------------

def select_lip_landmarks(landmarks_xy: np.ndarray) -> np.ndarray:
    """``[NUM_LANDMARKS,2]`` -> ``[40,2]`` in the pinned lip order."""
    arr = np.asarray(landmarks_xy, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ContractViolation(f"landmarks-shape:{arr.shape}")
    if arr.shape[0] <= max(LIP_LANDMARK_IDS):
        raise ContractViolation(f"landmarks-too-few:{arr.shape[0]}")
    return arr[list(LIP_LANDMARK_IDS), :]


def parent_sentence_geometry(lip_landmarks_px: np.ndarray,
                             valid_mask: np.ndarray,
                             width: int, height: int) -> dict:
    """ONE static 88x88 rect for the whole parent sentence.

    ``lip_landmarks_px`` is ``[T,40,2]``; only rows with ``valid_mask == True``
    contribute.  The rect is the deterministic center crop of the lip-landmark
    bounding box (min/max over every valid frame and every one of the 40
    points), never a per-frame box.
    """
    pts = np.asarray(lip_landmarks_px, dtype=np.float64)
    mask = np.asarray(valid_mask, dtype=bool)
    if pts.ndim != 3 or pts.shape[1] != LIP_LANDMARK_COUNT:
        raise ContractViolation(f"landmarks-shape:{pts.shape}")
    if mask.shape[0] != pts.shape[0]:
        raise ContractViolation("mask-length-mismatch")
    if not mask.any():
        raise ContractViolation("no-valid-frames")
    used = pts[mask].reshape(-1, 2)
    xmin, ymin = float(used[:, 0].min()), float(used[:, 1].min())
    xmax, ymax = float(used[:, 0].max()), float(used[:, 1].max())
    cx = int(round_half_up((xmin + xmax) / 2.0))
    cy = int(round_half_up((ymin + ymax) / 2.0))
    half = CROP // 2
    left, top = cx - half, cy - half
    if left < 0 or top < 0 or left + CROP > width or top + CROP > height:
        raise ContractViolation(
            f"crop-out-of-bounds:left={left},top={top},w={width},h={height}")
    return {
        "left": left,
        "top": top,
        "size": CROP,
        "center_x": cx,
        "center_y": cy,
        "bbox_px": [xmin, ymin, xmax, ymax],
        "geometry": "static_parent_sentence",
        "landmark_count": LIP_LANDMARK_COUNT,
        "landmark_ids_sha256": landmark_id_sha256(),
    }


def rect_is_static(rect: dict) -> bool:
    return rect.get("geometry") == "static_parent_sentence" and int(
        rect.get("size", -1)) == CROP


def landmark_distance(ref_px: np.ndarray, pri_px: np.ndarray,
                      mask: np.ndarray) -> dict:
    """Per-frame Euclidean landmark distance between the two backends."""
    ref = np.asarray(ref_px, dtype=np.float64)
    pri = np.asarray(pri_px, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    if ref.shape != pri.shape:
        raise ContractViolation(f"landmark-shape-mismatch:{ref.shape}!={pri.shape}")
    if ref.ndim != 3 or ref.shape[1] != LIP_LANDMARK_COUNT:
        raise ContractViolation(f"landmark-shape:{ref.shape}")
    dist = np.linalg.norm(ref - pri, axis=2)          # [T,40]
    per_frame = dist.mean(axis=1)
    valid = per_frame[mask] if mask.any() else per_frame
    return {
        "mean_px": float(valid.mean()),
        "max_px": float(valid.max()),
        "per_frame_mean_px": [float(x) for x in per_frame],
        "frame_count": int(valid.size),
        "masked_out_frames": int((~mask).sum()),
    }


# --- Media decode (original .mpg, native 25 fps, true PTS) --------------------

def ffprobe_json(source: str | Path, *args: str) -> dict:
    cmd = ["ffprobe", "-v", "error", *args, "-of", "json", str(source)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise ContractViolation(f"ffprobe-failed:{proc.stderr.strip()[:400]}")
    return json.loads(proc.stdout or "{}")


def probe_media(source: str | Path) -> dict:
    payload = ffprobe_json(source, "-show_streams", "-show_format")
    streams = payload.get("streams") or []
    video = [s for s in streams if s.get("codec_type") == "video"]
    audio = [s for s in streams if s.get("codec_type") == "audio"]
    if not video:
        raise ContractViolation("no-video-stream")
    if not audio:
        raise ContractViolation("no-audio-stream")
    return {
        "video_streams": len(video),
        "audio_streams": len(audio),
        "video_codec": video[0].get("codec_name"),
        "audio_codec": audio[0].get("codec_name"),
        "width": int(video[0]["width"]),
        "height": int(video[0]["height"]),
        "avg_frame_rate": video[0].get("avg_frame_rate"),
        "video_start_time": video[0].get("start_time"),
        "audio_start_time": audio[0].get("start_time"),
        "audio_sample_rate": int(audio[0].get("sample_rate") or 0),
        "audio_channels": int(audio[0].get("channels") or 0),
        "format_duration_s": payload.get("format", {}).get("duration"),
    }


def probe_frame_pts(source: str | Path) -> np.ndarray:
    """True per-frame PTS (microseconds) of the native 25 fps video stream."""
    payload = ffprobe_json(
        source, "-select_streams", "v:0",
        "-show_entries", "frame=best_effort_timestamp_time,pts_time")
    frames = payload.get("frames") or []
    if not frames:
        raise ContractViolation("no-frames")
    pts = []
    for entry in frames:
        value = entry.get("best_effort_timestamp_time") or entry.get("pts_time")
        if value in (None, "", "N/A"):
            raise ContractViolation(f"frame-without-pts:{entry}")
        pts.append(int(round(float(value) * 1_000_000)))
    return np.asarray(pts, dtype=np.int64)


def decode_rgb_frames(source: str | Path, width: int, height: int,
                      expected: int | None = None) -> np.ndarray:
    """Decode every native frame to ``uint8 [T,H,W,3]`` (no resampling)."""
    cmd = ["ffmpeg", "-v", "error", "-i", str(source),
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        raise ContractViolation(
            f"ffmpeg-decode-failed:{proc.stderr.decode('utf-8', 'replace')[:400]}")
    frame_bytes = width * height * 3
    total = len(proc.stdout)
    if total % frame_bytes:
        raise ContractViolation("partial-frame-decode")
    count = total // frame_bytes
    if expected is not None and count != expected:
        raise ContractViolation(f"frame-count:{count}!={expected}")
    frames = np.frombuffer(proc.stdout, dtype=np.uint8).reshape(
        count, height, width, 3)
    return frames


def check_native_pts(pts_us: np.ndarray) -> dict:
    """PTS must be strictly monotonic and land on the native 40 ms grid."""
    pts = np.asarray(pts_us, dtype=np.int64)
    if pts.size == 0:
        raise ContractViolation("empty-pts")
    deltas = np.diff(pts)
    if deltas.size and not np.all(deltas > 0):
        raise ContractViolation("pts-not-monotonic")
    if deltas.size and not np.all(deltas == FRAME_US):
        raise ContractViolation(f"pts-not-native-25fps:{sorted(set(deltas.tolist()))}")
    if pts[0] % FRAME_US or pts[-1] % FRAME_US:
        raise ContractViolation("pts-not-on-40ms-grid")
    offsets = [int(p) for p in (pts - FRAME_US * np.arange(pts.size))]
    if len(set(offsets)) != 1:
        raise ContractViolation("pts-phase-drift")
    return {
        "frame_count": int(pts.size),
        "first_pts_us": int(pts[0]),
        "last_pts_us": int(pts[-1]),
        "frame_us": FRAME_US,
        "monotonic": True,
        "native_25fps": True,
        "phase_us": offsets[0],
        "pts_sha256": sha256_array(pts),
    }


def av_sync_offset_us(media: dict, pts_us: np.ndarray) -> int:
    """Video first PTS minus the real audio stream start time, in microseconds."""
    audio_start = media.get("audio_start_time")
    if audio_start in (None, "", "N/A"):
        raise ContractViolation("audio-start-time-missing")
    return int(pts_us[0] - round(float(audio_start) * 1_000_000))


# --- Official .align spans -----------------------------------------------------

def parse_align(path: str | Path) -> list[dict]:
    """Parse an official GRID ``.align`` file into microsecond word spans."""
    text = Path(path).read_text(encoding="utf-8", errors="strict")
    rows = []
    for line in text.strip().splitlines():
        parts = line.split()
        if len(parts) != 3:
            raise ContractViolation(f"align-malformed:{line!r}")
        start_ticks, end_ticks = int(parts[0]), int(parts[1])
        word = parts[2]
        if end_ticks <= start_ticks:
            raise ContractViolation(f"align-empty-span:{line!r}")
        rows.append({
            "word": word,
            "start_ticks": start_ticks,
            "end_ticks": end_ticks,
            "start_us": start_ticks * ALIGN_TICK_US,
            "end_us": end_ticks * ALIGN_TICK_US,
        })
    if not rows:
        raise ContractViolation("align-empty")
    return rows


def align_duration_check(rows: list[dict], format_duration_s: float) -> dict:
    """The 1/25000 s unit is real only if the file covers the media duration."""
    if not rows:
        raise ContractViolation("align-empty")
    first = rows[0]["start_ticks"]
    last = rows[-1]["end_ticks"]
    if first != 0:
        raise ContractViolation(f"align-does-not-start-at-zero:{first}")
    duration_us = int(round(float(format_duration_s) * 1_000_000))
    implied = last * ALIGN_TICK_US
    if abs(implied - duration_us) > FRAME_US:
        raise ContractViolation(
            f"align-unit-mismatch:implied_end_us={implied},duration_us={duration_us}")
    return {
        "first_tick": first,
        "last_tick": last,
        "ticks_per_second": ALIGN_TICKS_PER_SECOND,
        "tick_us": ALIGN_TICK_US,
        "implied_end_us": implied,
        "media_duration_us": duration_us,
    }


def word_frame_spans(rows: list[dict], frame_count: int) -> list[dict]:
    """Map official word spans onto native frame indices (half-open)."""
    spans = []
    for row in rows:
        if row["word"] == "sil":
            continue
        start = int(row["start_us"] // FRAME_US)
        end = int(-(-row["end_us"] // FRAME_US))       # ceil
        start = max(0, min(start, frame_count))
        end = max(start, min(end, frame_count))
        spans.append({
            "word": row["word"],
            "start_us": row["start_us"],
            "end_us": row["end_us"],
            "start_frame": start,
            "end_frame": end,
            "frame_count": end - start,
        })
    if not spans:
        raise ContractViolation("align-has-no-words")
    return spans


def spans_sha256(spans: list[dict]) -> str:
    payload = json.dumps(
        [[s["word"], s["start_us"], s["end_us"], s["start_frame"], s["end_frame"]]
         for s in spans], separators=(",", ":")).encode("utf-8")
    return sha256_bytes(payload)


# --- Clip record validation (positive checks used by the checker) -------------

def validate_clip_record(record: dict, arrays: dict) -> None:
    """Fail closed unless this clip really is G01-compliant.

    ``arrays`` holds the per-clip NPZ payload (tensor / mask / pts /
    landmarks).  Both positive arms and the checker's negative arms call this.
    """
    # 1. tensor shape / dtype / gray-ness
    tensor = np.asarray(arrays["tensor"])
    if tensor.dtype != np.uint8:
        raise ContractViolation(f"tensor-dtype:{tensor.dtype}")
    if tensor.ndim != 3 or tensor.shape[1:] != (SIZE, SIZE):
        raise ContractViolation(f"tensor-shape:{tensor.shape}")
    if "channels" in record and int(record["channels"]) != 1:
        raise ContractViolation(f"tensor-channels:{record['channels']}")
    if record.get("color_space") != "gray":
        raise ContractViolation(f"color-space:{record.get('color_space')}")

    # 2. static parent-sentence geometry + deterministic center crop
    rect = record.get("geometry") or {}
    if not rect_is_static(rect):
        raise ContractViolation(f"geometry-not-static:{rect.get('geometry')}")
    if int(rect.get("size", 0)) != CROP:
        raise ContractViolation(f"crop-side:{rect.get('size')}")
    if record.get("crop_mode") != "center_static":
        raise ContractViolation(f"crop-mode:{record.get('crop_mode')}")
    if int(record.get("landmark_count", 0)) != LIP_LANDMARK_COUNT:
        raise ContractViolation(f"landmark-count:{record.get('landmark_count')}")
    if record.get("landmark_ids_sha256") != landmark_id_sha256():
        raise ContractViolation("landmark-id-drift")

    # 3. pinned normalisation constants
    norm = record.get("normalization") or {}
    if abs(float(norm.get("mean", 1e9)) - MEAN) > NORM_TOL:
        raise ContractViolation(f"norm-mean-drift:{norm.get('mean')}")
    if abs(float(norm.get("std", 1e9)) - STD) > NORM_TOL:
        raise ContractViolation(f"norm-std-drift:{norm.get('std')}")

    # 4. native 25 fps PTS + frame mask
    pts = np.asarray(arrays["frame_pts_us"], dtype=np.int64)
    if record.get("frame_rate_hz") != NATIVE_FPS:
        raise ContractViolation(f"fps:{record.get('frame_rate_hz')}")
    if record.get("resampled_40ms_grid") is not False:
        raise ContractViolation("resampled-40ms-grid-claimed")
    check_native_pts(pts)
    mask = np.asarray(arrays["validity_mask"], dtype=bool)
    if mask.shape[0] != tensor.shape[0] or mask.shape[0] != pts.shape[0]:
        raise ContractViolation("mask-length-mismatch")
    if record.get("mask_sha256") != sha256_array(mask):
        raise ContractViolation("mask-sha-mismatch")
    if record.get("pts_sha256") != sha256_array(pts):
        raise ContractViolation("pts-sha-mismatch")

    # 5. official .align word spans
    spans = record.get("word_spans") or []
    if not spans:
        raise ContractViolation("no-word-spans")
    if record.get("span_source") != "official_grid_align":
        raise ContractViolation(f"span-source:{record.get('span_source')}")
    if record.get("spans_sha256") != spans_sha256(spans):
        raise ContractViolation("spans-sha-mismatch")
    for span in spans:
        if span["start_us"] % ALIGN_TICK_US or span["end_us"] % ALIGN_TICK_US:
            raise ContractViolation("span-not-on-align-tick")
        if span["start_us"] >= span["end_us"]:
            raise ContractViolation("span-empty")

    # 6. independent reference backend actually ran
    ref = record.get("reference") or {}
    if ref.get("ran") is not True:
        raise ContractViolation("missing-reference-backend")
    if not ref.get("backend"):
        raise ContractViolation("reference-backend-unnamed")
    if not ref.get("model_sha256"):
        raise ContractViolation("reference-model-unnamed")
    if ref.get("model_sha256") == record.get("primary_model_sha256"):
        raise ContractViolation("reference-model-not-independent")
    for key in ("landmark_mean_px", "landmark_max_px",
                "crop_mean_abs_diff", "crop_max_abs_diff"):
        if ref.get(key) is None:
            raise ContractViolation(f"reference-reading-missing:{key}")

    # 7. tensor SHA is recorded and recomputable
    if record.get("tensor_sha256") != sha256_array(tensor):
        raise ContractViolation("tensor-sha-mismatch")


def crop_difference(primary: np.ndarray, reference: np.ndarray) -> dict:
    """Mean/max absolute difference between the two backends' uint8 tensors."""
    a = np.asarray(primary, dtype=np.int16)
    b = np.asarray(reference, dtype=np.int16)
    if a.shape != b.shape:
        raise ContractViolation(f"crop-shape-mismatch:{a.shape}!={b.shape}")
    diff = np.abs(a - b)
    per_frame = diff.reshape(diff.shape[0], -1).mean(axis=1)
    return {
        "mean_abs_diff": float(diff.mean()),
        "max_abs_diff": int(diff.max()) if diff.size else 0,
        "per_frame_mean_abs_diff": [float(x) for x in per_frame],
    }
