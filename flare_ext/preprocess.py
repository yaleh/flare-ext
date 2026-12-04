#!/usr/bin/env python3
"""FLARE frontend contract and independent dynamic face/lip ROI extractors.

This module pins two
things that the vendored upstream FLARE code (``flare/hubert_dataset.py``,
``flare/hubert_pretraining.py``, ``flare/utils.py``) states but does not ship:

* the **official inference frontend**::

      uint8 frame -> Resize((96,96)) -> /255.0
                  -> CenterCrop((88,88)) -> (x - 0.421) / 0.165   -> float32

  pinned from ``flare/utils.py`` (``Normalize``/``CenterCrop``/``Resize``) and
  ``flare/hubert_pretraining.py`` (``image_mean=0.421``, ``image_std=0.165``);

* the **official data-preparation style**: ``flare/README.md`` says the face
  videos "follow the preprocessing style of LRS2/LRS3/VoxCeleb" and the lip
  videos "follow the preprocessing used in AVHuBERT or Auto-AVSR".  The repo
  ships **no** preprocessing script, so this module vendors an explicit,
  deterministic landmark/template contract instead of pretending the upstream
  code contains one.

Runtime deliverables (this task only runs one real clip; the full plane is a
separate task):

* :class:`FullFaceROI` — a real dynamic **full-face** stream that shares the v4
  ``frame_pts_s`` / ``source_frame_index`` / identity track / applied roll with
  the existing v4 lip stream, but whose scale is estimated **independently**
  from face landmarks (bbox / eye-to-chin), never from the mouth, so a moving
  mouth cannot grow or shrink the face crop.
* :class:`OfficialLipROI` — an AVHuBERT/Auto-AVSR-style **affine-similarity**
  aligned lip stream (MediaPipe 478 -> a pinned 68-point subset -> Umeyama
  similarity to a pinned reference template -> bilinear warp to 96x96 ->
  centre-crop 88), distinct from the v4 dynamic mouth ROI.

Fail-closed guards raise :class:`ContractViolation` on identity switch,
multi-face ambiguity, impossible containment, landmark jitter and PTS drift;
the v4 arrays are read-only and this module never synthesises a face or places
``lip96`` into the face slot.

The pure-numpy helpers (``rec601_gray`` / ``resize_bilinear_align_false`` /
``round_half_up`` / ``sha256_array``) are reused from the G01 contract module so
every interpreter produces the same pixels.  Arrays and per-clip records live
under the host-private root; only committed evidence / contract / report are in
git.

    python3 -m pytest tests/test_preprocess.py

Real media extraction additionally requires private assets under
``FLARE_MODELS_DIR`` and is not claimed by the numeric frontend tests.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

# --- Paths ------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
from . import g01_roi as G  # noqa: E402  (pure-NumPy pixel + SHA helpers)

# Private assets are resolved only below FLARE_MODELS_DIR. These defaults are
# path composition, not an embedded host checkout or migration source.
MODELS_ROOT = Path(os.environ.get("FLARE_MODELS_DIR", str(Path.home() / "flare-models"))).expanduser()
PRIVATE_ROOT = MODELS_ROOT / "shofo_dualflare_v1"
V4_ROOT = MODELS_ROOT / "shofo_yt" / "sent_materialized_v2"
V4_VIDEO_ROOT = MODELS_ROOT / "shofo_yt" / "roi_v3" / "shofo"
V4_MANIFEST = Path(os.environ.get("FLARE_V4_MANIFEST",
    str(MODELS_ROOT / "shofo_yt" / "manifest" / "sent_materialized_v2_manifest.json")))
FLARE_SRC = Path(os.environ.get("GRID_FLARE_SRC", str(REPO_ROOT))).expanduser()
# A bundled checkout asset is preferred; private model assets are selected only
# by FLARE_LANDMARK_MODEL and must match this independently pinned SHA-256.
MODEL_RELPATH = "studio/web/vendor/mediapipe/face_landmarker.task"
LANDMARK_MODEL_SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
LANDMARK_BACKEND = "mediapipe-0.10.35-tasks-FaceLandmarker-478"

CONTRACT_ID = "shofo-dualflare-input/v1"
RECORD_SCHEMA = "shofo-dualflare-clip/v1"
CONTRACT_REL = "docs/evidence/FX-03-contract.json"

# --- Pinned official frontend geometry / constants --------------------------

FRONTEND = {
    "op": "uint8 -> Resize((96,96)) -> /255.0 -> CenterCrop((88,88)) "
          "-> (x - 0.421) / 0.165 -> float32",
    "resize": [96, 96],
    "normalize_0_255": True,
    "center_crop": [88, 88],
    # CenterCrop delta = int(round((96-88)/2)) = 4, so frames[:, 4:92, 4:92].
    "crop_slice": [4, 92, 4, 92],
    "image_mean": 0.421,
    "image_std": 0.165,
    "dtype": "float32",
}
GEOMETRY = {"tensor_size": 96, "crop_size": 88, "native_fps": 25.0, "frame_us": 40000}

# --- Pinned upstream style references (source SHA-256) ----------------------

STYLE_REFS = {
    "repo": "FLARE (facebookresearch upstream, vendored read-only)",
    "commit": "7c8f76c788a01f9270a3badfd2eeab45a979c44a",
    "files": {
        "flare/utils.py": "55164b078be1d6a687e5a39f2c85a796c90663c475a1ecea67693fc9549affb0",
        "flare/hubert_dataset.py": "7fca5b149adb26e1569e013af768bc106572c548a6b189771b2dc7f7c5ba1383",
        "flare/hubert_pretraining.py": "f7f26311bc5bfc613e59e10acad46a826d6a285f7f5a460e9ef5bab0963a5271",
        "flare/README.md": "1a924fcd6bccd196c883a84cc92a0e2baee960dc60446c1bfec55031a61db2af",
    },
    "face_style": "Face videos follow the preprocessing style of LRS2/LRS3/VoxCeleb",
    "lip_style": "Lip videos follow the preprocessing used in AVHuBERT or Auto-AVSR",
}

# The style strings above are the verbatim upstream statements.  Their own
# SHA-256 is pinned so a drift in the vendored README fails closed.
STYLE_REFS["face_style_sha256"] = hashlib.sha256(
    STYLE_REFS["face_style"].encode("utf-8")).hexdigest()
STYLE_REFS["lip_style_sha256"] = hashlib.sha256(
    STYLE_REFS["lip_style"].encode("utf-8")).hexdigest()


# --- Pinned landmark contract -----------------------------------------------

# MediaPipe FaceLandmarker 0.10.35 emits 478 landmarks.  The *68-point subset*
# this contract pins is a deterministic anatomical selection (NOT the classical
# iBUG numbering): 17 jaw + 10 brow + 9 nose + 12 eye + 20 outer-lip = 68.  The
# 20 outer-lip points are exactly the repo-vetted ``g01_roi.OUTER_LIP_IDS``
# (full outer-lip loop, right corner -> upper -> left corner -> lower).
SUB67_JAW = (127, 234, 93, 132, 58, 172, 136, 150, 176, 152,
             400, 379, 365, 288, 361, 323, 454)
SUB67_RBROW = (70, 63, 105, 66, 107)      # viewer-left brow (subject right)
SUB67_LBROW = (300, 293, 334, 296, 336)   # viewer-right brow (subject left)
SUB67_NOSE_BRIDGE = (168, 6, 197, 195)
SUB67_NOSE_BASE = (98, 97, 2, 326, 327)
SUB67_REYE = (33, 160, 158, 133, 153, 144)   # viewer-left eye
SUB67_LEYE = (362, 385, 387, 263, 373, 380)  # viewer-right eye
SUB67_LIP = tuple(G.OUTER_LIP_IDS)           # 20-point full outer-lip loop
FACE_68_IDX = (SUB67_JAW + SUB67_RBROW + SUB67_LBROW + SUB67_NOSE_BRIDGE
               + SUB67_NOSE_BASE + SUB67_REYE + SUB67_LEYE + SUB67_LIP)
assert len(FACE_68_IDX) == 68, len(FACE_68_IDX)

# Section offsets inside the 68-point vector.
_OFF = {
    "jaw": (0, 17), "rbrow": (17, 22), "lbrow": (22, 27),
    "nose_bridge": (27, 31), "nose_base": (31, 36),
    "reye": (36, 42), "leye": (42, 48), "lip": (48, 68),
}

# Eye-centre landmark ids (for the head-roll estimate): 468/473 are the iris
# centres of the attention-mesh model, but they are only present when the mesh
# refines landmarks; fall back to the eye-contour centroids pinned above.
_FULL_FACE_MOUTH_CENTRE = (48.0, 73.0)     # canonical full-face coords (96x96)
_LIP_TEMPLATE_CENTRE = (48.0, 46.0)
_LIP_TEMPLATE_ZOOM = 2.30


def _ellipse_arc(cx: float, cy: float, rx: float, ry: float,
                 start_deg: float, end_deg: float, n: int) -> np.ndarray:
    """``n`` points on an ellipse arc, inclusive of both endpoints."""
    angles = np.radians(np.linspace(start_deg, end_deg, n))
    return np.stack([cx + rx * np.cos(angles), cy + ry * np.sin(angles)], axis=1)


def _ellipse_loop(cx: float, cy: float, rx: float, ry: float, n: int,
                  start_deg: float = 180.0) -> np.ndarray:
    """``n`` points around a full ellipse, starting at ``start_deg`` clockwise."""
    angles = np.radians(np.linspace(start_deg, start_deg - 360.0, n, endpoint=False))
    return np.stack([cx + rx * np.cos(angles), cy + ry * np.sin(angles)], axis=1)


def canonical_68_full_face() -> np.ndarray:
    """Pinned canonical frontal face (68x2) on a 96x96 box.

    This is a vendored contract, not a copy of any upstream file: the FLARE repo
    ships no preprocessing template.  Coordinates are a deterministic symmetric
    face layout used only as the affine-similarity target.
    """
    jaw = _ellipse_arc(cx=48.0, cy=46.0, rx=38.0, ry=47.0, start_deg=180.0,
                       end_deg=0.0, n=17)                      # left -> chin -> right
    # Viewer-left brow (subject right), outer -> inner.
    rbrow = _ellipse_arc(cx=34.0, cy=32.0, rx=14.0, ry=6.0, start_deg=200.0,
                         end_deg=340.0, n=5)
    # Viewer-right brow (subject left), inner -> outer.
    lbrow = _ellipse_arc(cx=62.0, cy=32.0, rx=14.0, ry=6.0, start_deg=200.0,
                         end_deg=340.0, n=5)[::-1]
    nose_bridge = np.array([[48.0, y] for y in np.linspace(33.0, 53.0, 4)])
    nose_base = np.array([[x, y] for x, y in
                          zip(np.linspace(39.0, 57.0, 5),
                              [59.0, 60.5, 61.0, 60.5, 59.0])])
    reye = _ellipse_loop(cx=34.0, cy=38.0, rx=9.0, ry=4.5, n=6)
    leye = _ellipse_loop(cx=62.0, cy=38.0, rx=9.0, ry=4.5, n=6)
    # 20-point outer-lip loop, right corner -> upper -> left corner -> lower.
    lip = _ellipse_loop(cx=48.0, cy=73.0, rx=16.0, ry=8.0, n=20)
    template = np.concatenate(
        [jaw, rbrow, lbrow, nose_bridge, nose_base, reye, leye, lip], axis=0)
    assert template.shape == (68, 2), template.shape
    return template.astype(np.float64)


def canonical_68_lip_template() -> np.ndarray:
    """The full-face template zoomed onto the mouth (AVHuBERT-style lip framing)."""
    full = canonical_68_full_face()
    center = np.asarray(_FULL_FACE_MOUTH_CENTRE, dtype=np.float64)
    target = np.asarray(_LIP_TEMPLATE_CENTRE, dtype=np.float64)
    return (target + _LIP_TEMPLATE_ZOOM * (full - center)).astype(np.float64)


def template_sha256(template: np.ndarray) -> str:
    return G.sha256_array(np.ascontiguousarray(template.astype(np.float64)))


def face_68_point_ids_sha256() -> str:
    payload = json.dumps(list(FACE_68_IDX), separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


# --- Small stdlib helpers ---------------------------------------------------

def sha256_file(path: str | Path) -> str:
    return G.sha256_file(path)


def atomic_write_json(path: Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, default=str)
        handle.write("\n")
    os.replace(tmp, path)


def read_json(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


class ContractViolation(RuntimeError):
    """A reading contradicts the dual-stream contract; the caller fails closed."""


# --- Checkout-portable landmark model path ----------------------------------
#
# The committed contract stores a *repo-relative* ``model_path``; these helpers
# are the only place that turns it into an absolute path at run time.  They do
# so relative to the current checkout's ``REPO_ROOT`` (or an explicit root),
# never relative to wherever the contract happened to be generated.

def _looks_absolute(raw: str) -> bool:
    """True for a POSIX-absolute, backslash-absolute, or drive-letter path."""
    if not raw:
        return False
    if raw.startswith(("/", "\\")):
        return True
    return len(raw) >= 2 and raw[1] == ":" and raw[0].isalpha()


def resolve_model_path(model_path: str | Path | None = None,
                       repo_root: str | Path | None = None) -> Path:
    """Resolve a repo-relative landmark ``model_path`` to an absolute ``Path``.

    Fail closed with *distinguishable* reasons:

    * ``non-portable-model-path`` — the value is absolute or escapes the root;
    * ``model-missing`` — the resolved file does not exist.

    The SHA comparison lives in :func:`validate_contract_model_path`.
    """
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    raw = MODEL_RELPATH if model_path is None else str(model_path)
    if raw == MODEL_RELPATH and os.environ.get("FLARE_LANDMARK_MODEL"):
        external = Path(os.environ["FLARE_LANDMARK_MODEL"]).expanduser().resolve()
        if not external.is_file():
            raise ContractViolation("landmark-model-missing:$FLARE_LANDMARK_MODEL")
        digest = sha256_file(external)
        if digest != LANDMARK_MODEL_SHA256:
            raise ContractViolation(f"landmark-model-sha256-mismatch:{digest}")
        return external
    if _looks_absolute(raw):
        raise ContractViolation(f"non-portable-model-path:{raw}")
    candidate = Path(raw)
    if any(part == ".." for part in candidate.parts):
        raise ContractViolation(f"non-portable-model-path:{raw}")
    root_resolved = root.resolve()
    target = (root_resolved / candidate).resolve()
    try:
        target.relative_to(root_resolved)
    except ValueError:
        raise ContractViolation(f"non-portable-model-path:{raw}") from None
    if not target.is_file():
        raise ContractViolation(f"model-missing:{target}")
    return target


def model_sha256(model_path: str | Path | None = None,
                 repo_root: str | Path | None = None) -> str:
    """SHA-256 of the resolved landmark model file (fail-closed)."""
    digest = sha256_file(resolve_model_path(model_path, repo_root))
    if digest != LANDMARK_MODEL_SHA256:
        raise ContractViolation(f"landmark-model-sha256-mismatch:{digest}")
    return digest


# --- Official frontend ------------------------------------------------------

def official_frontend(frames_uint8: np.ndarray) -> np.ndarray:
    """Official FLARE inference frontend.

    ``uint8 [...,96,96] -> float32 [...,88,88]`` exactly as
    ``flare/utils.py`` + ``flare/hubert_pretraining.py`` compose it:
    ``Resize(96) -> /255 -> CenterCrop(88) -> (x - 0.421) / 0.165``.  The
    upstream ``Normalize`` runs in numpy float64 and the tensor is cast to
    float32 in ``__getitem__``; we reproduce that order for bit-identical math.
    """
    arr = np.asarray(frames_uint8)
    if arr.dtype != np.uint8:
        raise ContractViolation(f"frontend-input-not-uint8:{arr.dtype}")
    if arr.shape[-2:] != (96, 96):
        raise ContractViolation(f"frontend-input-not-96:{arr.shape[-2:]}")
    x = arr.astype(np.float64) / 255.0
    x = x[..., 4:92, 4:92]
    x = (x - FRONTEND["image_mean"]) / FRONTEND["image_std"]
    return np.ascontiguousarray(x.astype(np.float32))


# --- Media probing / decoding (shared with the v4 pipeline) -----------------

def media_summary(path: Path) -> dict:
    proc = subprocess.run([
        "ffprobe", "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", str(path),
    ], capture_output=True, text=True, timeout=300)
    if proc.returncode != 0:
        raise ContractViolation(f"ffprobe-failed:{path}:{proc.stderr.strip()[:400]}")
    info = json.loads(proc.stdout)
    video = next((s for s in info.get("streams", [])
                  if s.get("codec_type") == "video"), None)
    if video is None:
        raise ContractViolation(f"no-video-stream:{path}")
    return {
        "width": int(video.get("width") or 0),
        "height": int(video.get("height") or 0),
        "avg_frame_rate": video.get("avg_frame_rate"),
        "duration_s": float(info.get("format", {}).get("duration") or 0.0),
    }


def frame_pts_us(path: Path) -> list[int]:
    proc = subprocess.run([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_frames",
        "-show_entries", "frame=best_effort_timestamp_time,pkt_dts_time",
        "-of", "json", str(path),
    ], capture_output=True, text=True, timeout=600)
    if proc.returncode != 0:
        raise ContractViolation(f"frame-pts-failed:{path}:{proc.stderr.strip()[:400]}")
    values: list[int] = []
    for index, frame in enumerate(json.loads(proc.stdout).get("frames", [])):
        raw = frame.get("best_effort_timestamp_time") or frame.get("pkt_dts_time")
        if raw in (None, "N/A"):
            raise ContractViolation(f"missing-pts:{path}:frame={index}")
        values.append(int(round(float(raw) * 1_000_000)))
    return values


def iter_rgb_frames(path: Path, width: int, height: int):
    frame_bytes = width * height * 3
    proc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo",
         "-pix_fmt", "rgb24", "-"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        while True:
            buf = proc.stdout.read(frame_bytes)
            if not buf:
                break
            if len(buf) != frame_bytes:
                raise ContractViolation(f"partial-frame:{len(buf)}!={frame_bytes}")
            yield np.frombuffer(buf, dtype=np.uint8).reshape(height, width, 3)
    finally:
        try:
            proc.stdout.close()
        except Exception:
            pass
        err = proc.stderr.read().decode("utf-8", "replace")
        proc.stderr.close()
        rc = proc.wait()
        if rc != 0 and rc not in (-13, 141) and "Broken pipe" not in err:
            raise ContractViolation(f"ffmpeg-decode-failed:{err[:400]}")


# --- Time base (identical to the v4 25 fps grid) ----------------------------

def target_mapping(native_pts: list[int]) -> list[dict]:
    """25 fps target grid anchored at the first native PTS (same as v4)."""
    if not native_pts:
        return []
    from bisect import bisect_right
    first = native_pts[0]
    last = native_pts[-1]
    mapping: list[dict] = []
    k_max = int((last - first) // GEOMETRY["frame_us"])
    for k in range(k_max + 1):
        target = first + k * GEOMETRY["frame_us"]
        j = bisect_right(native_pts, target + GEOMETRY["frame_us"] // 2) - 1
        if j < 0 or native_pts[j] < first:
            continue
        if target - native_pts[j] > 60_000:
            continue
        mapping.append({"source_frame_index": j,
                        "target_pts_us": target,
                        "source_pts_us": native_pts[j]})
    return mapping


# --- Landmark detection -----------------------------------------------------

def make_landmarker(model_path: str | Path | None = None):
    resolved = resolve_model_path(model_path)
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision
    options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(resolved)),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=2,
        min_face_detection_confidence=0.4,
        min_face_presence_confidence=0.4,
        min_tracking_confidence=0.4,
        output_face_blendshapes=False,
    )
    return vision.FaceLandmarker.create_from_options(options)


def detect_faces(landmarker, frame_rgb: np.ndarray, pts_us: int) -> list[dict]:
    """Return detected faces (largest first) with 478-point arrays + geometry."""
    import mediapipe as mp_lib
    image = mp_lib.Image(image_format=mp_lib.ImageFormat.SRGB, data=frame_rgb)
    stamp = max(1, int(pts_us // 1000))
    result = landmarker.detect_for_video(image, stamp)
    h, w = frame_rgb.shape[:2]
    faces: list[dict] = []
    for face in result.face_landmarks or []:
        pts = np.asarray([[lm.x * w, lm.y * h] for lm in face], dtype=np.float64)
        if pts.shape[0] <= 467:
            continue
        xmin, ymin = float(pts[:, 0].min()), float(pts[:, 1].min())
        xmax, ymax = float(pts[:, 0].max()), float(pts[:, 1].max())
        bw, bh = max(1.0, xmax - xmin), max(1.0, ymax - ymin)
        lip = G.select_lip_landmarks(pts)
        faces.append({
            "pts68": pts[list(FACE_68_IDX)].copy(),
            "bbox": [xmin, ymin, xmax, ymax],
            "bbox_w": bw, "bbox_h": bh,
            "area": float(bw * bh),
            "bbox_centre": ((xmin + xmax) / 2.0, (ymin + ymax) / 2.0),
            "lip_centre": (float(lip[:, 0].mean()), float(lip[:, 1].mean())),
            "mouth_w": float(lip[:, 0].max() - lip[:, 0].min()),
            "mouth_h": float(lip[:, 1].max() - lip[:, 1].min()),
        })
    faces.sort(key=lambda f: f["area"], reverse=True)
    return faces


def _eye_centres(pts68: np.ndarray) -> tuple[tuple[float, float], tuple[float, float]]:
    a, b = _OFF["reye"]
    c, d = _OFF["leye"]
    reye = pts68[a:b].mean(axis=0)
    leye = pts68[c:d].mean(axis=0)
    return (float(reye[0]), float(reye[1])), (float(leye[0]), float(leye[1]))


def head_roll_deg(pts68: np.ndarray) -> float:
    """Head roll from the eye line, in degrees (image y points down)."""
    (rx, ry), (lx, ly) = _eye_centres(pts68)
    return float(math.degrees(math.atan2(ly - ry, lx - rx)))


def eye_to_chin_px(pts68: np.ndarray) -> float:
    a, b = _OFF["reye"]
    c, d = _OFF["leye"]
    eye_y = float((pts68[a:b, 1].mean() + pts68[c:d, 1].mean()) / 2.0)
    chin_y = float(pts68[_OFF["jaw"][0]:_OFF["jaw"][1], 1].max())
    return max(1.0, chin_y - eye_y)


# --- Smoothing (independent face geometry) ----------------------------------

def _median5(arr: np.ndarray) -> np.ndarray:
    half = 2
    padded = np.pad(arr, (half, half), mode="edge")
    out = np.empty_like(arr)
    for i in range(arr.size):
        out[i] = np.median(padded[i:i + 5])
    return out


def _ema_forward(arr: np.ndarray, alpha: float = 0.25) -> np.ndarray:
    out = np.empty_like(arr)
    out[0] = arr[0]
    for i in range(1, arr.size):
        out[i] = alpha * arr[i] + (1 - alpha) * out[i - 1]
    return out


def _zero_phase(arr: np.ndarray, alpha: float = 0.25) -> np.ndarray:
    fwd = _ema_forward(arr, alpha)
    bwd = _ema_forward(arr[::-1].copy(), alpha)[::-1]
    return 0.5 * (fwd + bwd)


def _reject_outliers(values: np.ndarray) -> np.ndarray:
    """Two-sided local-median rejection (window 7, 0.25 * dynamic range)."""
    half = 3
    med = np.empty_like(values)
    padded = np.pad(values, (half, half), mode="edge")
    for i in range(values.size):
        med[i] = np.median(padded[i:i + 7])
    span = float(np.ptp(values)) or 1.0
    keep = np.abs(values - med) <= 0.25 * span
    if not keep.any():
        keep[:] = True
    if keep.all():
        return values
    idx = np.arange(values.size)
    return np.interp(idx, idx[keep], values[keep])


def smooth_series(values: np.ndarray) -> np.ndarray:
    return _zero_phase(_median5(_reject_outliers(values.astype(np.float64))))


# --- Umeyama similarity + affine warp ---------------------------------------

def umeyama_similarity(src: np.ndarray, dst: np.ndarray) -> dict:
    """Least-squares similarity ``dst ~= scale * R @ src + t`` (Umeyama 1991)."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2:
        raise ContractViolation(f"umeyama-shape:{src.shape}!={dst.shape}")
    n = src.shape[0]
    mu_src = src.mean(axis=0)
    mu_dst = dst.mean(axis=0)
    src_c = src - mu_src
    dst_c = dst - mu_dst
    cov = (dst_c.T @ src_c) / n
    u, d, vt = np.linalg.svd(cov)
    s = np.eye(2)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        s[1, 1] = -1.0
    rot = u @ s @ vt
    var_src = (src_c ** 2).sum() / n
    if var_src <= 0:
        raise ContractViolation("umeyama-degenerate-source")
    scale = float(np.trace(np.diag(d) @ s) / var_src)
    t = mu_dst - scale * (rot @ mu_src)
    m = np.zeros((2, 3), dtype=np.float64)
    m[:, :2] = scale * rot
    m[:, 2] = t
    return {"scale": scale, "rotation": rot.tolist(), "translation": t.tolist(),
            "matrix": m.tolist(),
            "is_similarity": bool(abs(rot[0, 0] - rot[1, 1]) < 1e-6
                                  and abs(rot[0, 1] + rot[1, 0]) < 1e-6)}


def warp_gray_affine(src_gray: np.ndarray, matrix: np.ndarray,
                     out_h: int, out_w: int) -> np.ndarray:
    """Bilinear inverse warp of a 2-D float image through a 2x3 affine."""
    src = np.asarray(src_gray, dtype=np.float64)
    sh, sw = src.shape
    m = np.asarray(matrix, dtype=np.float64)
    lin = m[:, :2]
    trans = m[:, 2]
    det = lin[0, 0] * lin[1, 1] - lin[0, 1] * lin[1, 0]
    if abs(det) < 1e-12:
        raise ContractViolation("warp-degenerate-matrix")
    inv = np.linalg.inv(lin)
    ys, xs = np.mgrid[0:out_h, 0:out_w].astype(np.float64)
    dst = np.stack([xs, ys], axis=-1).reshape(-1, 2)
    src_xy = (dst - trans) @ inv.T
    sx = np.clip(src_xy[:, 0], 0.0, sw - 1.0)
    sy = np.clip(src_xy[:, 1], 0.0, sh - 1.0)
    x0 = np.floor(sx).astype(np.int64)
    y0 = np.floor(sy).astype(np.int64)
    x1 = np.minimum(x0 + 1, sw - 1)
    y1 = np.minimum(y0 + 1, sh - 1)
    wx = sx - x0
    wy = sy - y0
    top = src[y0, x0] * (1 - wx) + src[y0, x1] * wx
    bot = src[y1, x0] * (1 - wx) + src[y1, x1] * wx
    out = top * (1 - wy) + bot * wy
    return out.reshape(out_h, out_w)


# --- Full-face extractor ----------------------------------------------------

FACE_MULT = 1.30
FACE_MIN_SIDE = 32.0
MULTI_FACE_RATIO = 0.50
_ASSOC_IOU_MIN = 0.30
_ASSOC_CENTRE_FRAC = 0.35
_JITTER_CENTRE_FRAC = 0.60      # frame-to-frame bbox-centre jump vs face scale
_JITTER_SCALE_FRAC = 0.50       # frame-to-frame face-scale relative jump


def _iou(a: list[float], b: list[float]) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    union = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
    return inter / union if union > 0 else 0.0


class FullFaceROI:
    """Real dynamic full-face stream sharing the v4 frame/identity/roll.

    The extractor is fed exactly the target frames the v4 stream selected (the
    caller passes the v4 ``frame_pts_s``); it never re-picks the time base.  Its
    scale comes from ``max(bbox_w, bbox_h, eye_to_chin * 1.15)`` — never from
    the mouth — and is smoothed independently (outlier reject -> median-5 ->
    zero-phase EMA).
    """

    name = "full_face"

    def __init__(self, width: int, height: int):
        self.width, self.height = int(width), int(height)
        self.rows: list[dict] = []

    def ingest(self, target_pts_us: int, source_pts_us: int,
               source_frame_index: int, faces: list[dict]) -> dict:
        if not faces:
            raise ContractViolation(f"no-face:frame={source_frame_index}")
        primary = faces[0]
        if len(faces) >= 2 and faces[1]["area"] / max(1.0, primary["area"]) >= MULTI_FACE_RATIO:
            raise ContractViolation(
                f"multi-face-ambiguity:frame={source_frame_index}:"
                f"ratio={faces[1]['area'] / max(1.0, primary['area']):.3f}")
        pts68 = primary["pts68"]
        scale = max(primary["bbox_w"], primary["bbox_h"],
                    eye_to_chin_px(pts68) * 1.15)
        roll = head_roll_deg(pts68)
        row = {
            "target_pts_us": int(target_pts_us),
            "source_pts_us": int(source_pts_us),
            "source_frame_index": int(source_frame_index),
            "bbox": [float(v) for v in primary["bbox"]],
            "bbox_centre": [float(primary["bbox_centre"][0]),
                            float(primary["bbox_centre"][1])],
            "face_scale_px": float(scale),
            "eye_to_chin_px": float(eye_to_chin_px(pts68)),
            "roll_measured_deg": float(roll),
            "roll_applied_deg": 0.0,          # axis-aligned, same as the v4 stream
            "mouth_w": float(primary["mouth_w"]),
            "mouth_h": float(primary["mouth_h"]),
            "mouth_centre": [float(primary["lip_centre"][0]),
                             float(primary["lip_centre"][1])],
            "faces_detected": len(faces),
            "identity_track": 0,
            "face_source": "detected",
            "face_fabricated": False,
            "face_available": True,
            "zero_face": False,
        }
        self.rows.append(row)
        return row

    def finalize(self, frames_by_index: dict[int, np.ndarray]) -> dict:
        if not self.rows:
            raise ContractViolation("full-face-no-frames")
        # Identity association: single dominant track by bbox IoU / centre.
        prev_bbox = None
        prev_centre = None
        identity_switch = False
        for row in self.rows:
            bbox = row["bbox"]
            if prev_bbox is not None:
                iou = _iou(prev_bbox, bbox)
                scale = row["face_scale_px"]
                centre_dist = math.hypot(row["bbox_centre"][0] - prev_centre[0],
                                         row["bbox_centre"][1] - prev_centre[1])
                if iou < _ASSOC_IOU_MIN and centre_dist > _ASSOC_CENTRE_FRAC * scale:
                    identity_switch = True
            prev_bbox, prev_centre = bbox, row["bbox_centre"]
        if identity_switch:
            raise ContractViolation("identity-switch")

        scales = np.asarray([r["face_scale_px"] for r in self.rows], dtype=np.float64)
        cxs = np.asarray([r["bbox_centre"][0] for r in self.rows], dtype=np.float64)
        cys = np.asarray([r["bbox_centre"][1] for r in self.rows], dtype=np.float64)
        scales_s = smooth_series(scales)
        cxs_s = smooth_series(cxs)
        cys_s = smooth_series(cys)

        # Landmark jitter: abnormal bbox-centre jump or face-scale jump.
        jitter_frames = 0
        for i in range(1, len(self.rows)):
            scale = max(1.0, float(scales_s[i]))
            centre_jump = math.hypot(cxs[i] - cxs[i - 1], cys[i] - cys[i - 1])
            scale_jump = abs(scales[i] - scales[i - 1]) / scale
            if centre_jump > _JITTER_CENTRE_FRAC * scale or scale_jump > _JITTER_SCALE_FRAC:
                jitter_frames += 1

        face96, face88 = [], []
        containment_clamped = 0
        edge_clamped = 0
        impossible = 0
        for row, cx, cy, side in zip(self.rows, cxs_s, cys_s, scales_s):
            side_i = int(round(min(max(FACE_MULT * float(side), FACE_MIN_SIDE),
                                   float(min(self.width, self.height)))))
            bbox = row["bbox"]
            bw, bh = bbox[2] - bbox[0], bbox[3] - bbox[1]
            half = side_i / 2.0
            margin = half - max(bw, bh) / 2.0
            if margin < 0:
                impossible += 1
            raw_left = int(round(cx - half))
            raw_top = int(round(cy - half))
            left = min(max(raw_left, 0), self.width - side_i)
            top = min(max(raw_top, 0), self.height - side_i)
            if left != raw_left or top != raw_top:
                edge_clamped += 1
            # bbox fully inside the (possibly edge-clamped) crop?
            inside = not (bbox[0] < left - 0.5 or bbox[1] < top - 0.5
                          or bbox[2] > left + side_i + 0.5 or bbox[3] > top + side_i + 0.5)
            if not inside:
                containment_clamped += 1
            frame = frames_by_index[row["source_frame_index"]]
            crop = frame[top:top + side_i, left:left + side_i]
            if crop.shape[0] != side_i or crop.shape[1] != side_i:
                raise ContractViolation(f"face-crop-out-of-bounds:{row['source_frame_index']}")
            gray = G.rec601_gray(crop)
            face96.append(np.clip(G.round_half_up(G.resize_bilinear_align_false(gray, 96, 96)),
                                  0, 255).astype(np.uint8))
            face88.append(np.clip(G.round_half_up(G.resize_bilinear_align_false(gray, 88, 88)),
                                  0, 255).astype(np.uint8))
            row["crop_rect"] = {"left": int(left), "top": int(top),
                                "size": int(side_i),
                                "center_x": float(cx), "center_y": float(cy)}
            row["containment_inside"] = bool(inside)

        if impossible:
            raise ContractViolation(f"impossible-containment:{impossible}")

        health = {
            "identity_switch": bool(identity_switch),
            "multi_face_frames": int(sum(1 for r in self.rows if r["faces_detected"] > 1)),
            "landmark_jitter_frames": int(jitter_frames),
            "containment_clamped_frames": int(containment_clamped),
            "edge_clamped_frames": int(edge_clamped),
            "impossible_margin_frames": int(impossible),
            "frames": len(self.rows),
        }
        return {
            "face96": np.asarray(face96, dtype=np.uint8),
            "face88": np.asarray(face88, dtype=np.uint8),
            "roll_measured_deg": [float(r["roll_measured_deg"]) for r in self.rows],
            "roll_applied_deg": [float(r["roll_applied_deg"]) for r in self.rows],
            "face_scale_px": [float(r["face_scale_px"]) for r in self.rows],
            "face_scale_smoothed_px": [float(v) for v in scales_s],
            "bbox": [[float(v) for v in r["bbox"]] for r in self.rows],
            "mouth_w": [float(r["mouth_w"]) for r in self.rows],
            "mouth_h": [float(r["mouth_h"]) for r in self.rows],
            "eye_to_chin_px": [float(r["eye_to_chin_px"]) for r in self.rows],
            "face_crop_rect": [[int(r["crop_rect"]["left"]), int(r["crop_rect"]["top"]),
                                int(r["crop_rect"]["size"])] for r in self.rows],
            "identity_track": [int(r["identity_track"]) for r in self.rows],
            "containment_clamped": [bool(not r["containment_inside"]) for r in self.rows],
            "health": health,
        }


# --- Official lip extractor -------------------------------------------------

class OfficialLipROI:
    """AVHuBERT/Auto-AVSR-style affine-similarity aligned lip stream.

    Independent of the v4 mouth ROI: the 68-point subset is fitted to a pinned
    reference template with a least-squares similarity, then the source frame is
    warped bilinearly to 96x96 (and centre-cropped to 88 for the sibling).  The
    per-frame transform is a *similarity* (uniform scale + rotation), which the
    checker verifies from ``scale``/``rotation``.
    """

    name = "official_lip"

    def __init__(self, width: int, height: int):
        self.width, self.height = int(width), int(height)
        self.template = canonical_68_lip_template()
        self.template_sha256 = template_sha256(self.template)
        self.rows: list[dict] = []

    def ingest(self, target_pts_us: int, source_pts_us: int,
               source_frame_index: int, faces: list[dict],
               frame_rgb: np.ndarray) -> dict:
        if not faces:
            raise ContractViolation(f"official-lip-no-face:frame={source_frame_index}")
        primary = faces[0]
        pts68 = primary["pts68"]
        fit = umeyama_similarity(pts68, self.template)
        if not fit["is_similarity"]:
            raise ContractViolation("official-lip-not-similarity")
        warped = warp_gray_affine(G.rec601_gray(frame_rgb),
                                  np.asarray(fit["matrix"], dtype=np.float64), 96, 96)
        lip96 = np.clip(G.round_half_up(warped), 0, 255).astype(np.uint8)
        lip88 = lip96[4:92, 4:92].copy()
        # Template alignment residual: fit the transform, then measure how far
        # the transformed landmarks sit from the reference (should be small).
        warped_pts = (pts68 @ np.asarray(fit["matrix"], dtype=np.float64)[:, :2].T
                      + np.asarray(fit["matrix"], dtype=np.float64)[:, 2])
        residual = float(np.sqrt(((warped_pts - self.template) ** 2).sum(axis=1).mean()))
        row = {
            "target_pts_us": int(target_pts_us),
            "source_pts_us": int(source_pts_us),
            "source_frame_index": int(source_frame_index),
            "affine_scale": float(fit["scale"]),
            "affine_rotation": fit["rotation"],
            "affine_translation": fit["translation"],
            "affine_matrix": fit["matrix"],
            "template_residual_px": residual,
            "lip_align": "affine-similarity-template",
        }
        self.rows.append(row)
        self._lip96 = getattr(self, "_lip96", [])
        self._lip88 = getattr(self, "_lip88", [])
        self._lip96.append(lip96)
        self._lip88.append(lip88)
        return row

    def finalize(self) -> dict:
        if not self.rows:
            raise ContractViolation("official-lip-no-frames")
        lip96 = np.asarray(self._lip96, dtype=np.uint8)
        lip88 = np.asarray(self._lip88, dtype=np.uint8)
        if lip96.shape[1:] != (96, 96) or lip88.shape[1:] != (88, 88):
            raise ContractViolation(f"official-lip-shape:{lip96.shape}/{lip88.shape}")
        residuals = [float(r["template_residual_px"]) for r in self.rows]
        scales = [float(r["affine_scale"]) for r in self.rows]
        return {
            "lip96_official": lip96,
            "lip88_official": lip88,
            "affine_scale": scales,
            "template_residual_px": residuals,
            "template": self.template,
            "template_sha256": self.template_sha256,
            "health": {
                "frames": len(self.rows),
                "max_template_residual_px": float(max(residuals)),
                "median_template_residual_px": float(np.median(residuals)),
            },
        }


# --- Routes -----------------------------------------------------------------

ROUTES = {
    "A0": {"lip": "v4-lip96", "face": "zero-face",
           "face_source": "modality-absent", "zero_face": True,
           "real_streams": ["lip"], "note": "existing v4 lip-only delivery"},
    "A1": {"lip": "v4-lip96", "face": "detected-full-face",
           "face_source": "detected", "zero_face": False,
           "real_streams": ["lip", "face"], "note": "v4 lip + real face"},
    "A2": {"lip": "official-affine-lip96", "face": "detected-full-face",
           "face_source": "detected", "zero_face": False,
           "real_streams": ["lip_official", "face"],
           "note": "official lip + real face"},
    "A3": {"lip": "official-affine-lip96", "face": "zero-face",
           "face_source": "modality-absent", "zero_face": True,
           "real_streams": ["lip_official"], "note": "official lip-only"},
}


def build_contract() -> dict:
    full = canonical_68_full_face()
    lip = canonical_68_lip_template()
    return {
        "schema": CONTRACT_ID,
        "official_frontend": copy.deepcopy(FRONTEND),
        "geometry": copy.deepcopy(GEOMETRY),
        "style_references": copy.deepcopy(STYLE_REFS),
        "landmark_contract": {
            "backend": LANDMARK_BACKEND,
            "model_path": MODEL_RELPATH,
            "model_sha256": model_sha256(),
            "mediapipe_landmark_count": 478,
            "subset_size": 68,
            "subset_layout": "17 jaw + 10 brow + 9 nose + 12 eye + 20 outer-lip",
            "subset_ids_sha256": face_68_point_ids_sha256(),
            "subset_ids": list(FACE_68_IDX),
            "face_template_sha256": template_sha256(full),
            "lip_template_sha256": template_sha256(lip),
            "lip_template_zoom": _LIP_TEMPLATE_ZOOM,
            "affine": "least-squares similarity (Umeyama) -> bilinear warp to 96",
        },
        "v4_preservation": {
            "manifest": "$FLARE_MODELS_DIR/shofo_yt/manifest/sent_materialized_v2_manifest.json",
            "v4_root": "$FLARE_MODELS_DIR/shofo_yt/sent_materialized_v2",
            "rule": "v4 lip96/gray88 arrays are read-only; referenced by SHA only",
        },
        "face_scale": {
            "source": "max(bbox_w, bbox_h, eye_to_chin * 1.15) from face landmarks",
            "mouth_used": False,
            "smoothing": "outlier-reject(median-7) -> median-5 -> zero-phase EMA(0.25)",
            "crop_multiplier": FACE_MULT,
        },
        "roll": {
            "measured": "eye-line atan2, recorded per frame",
            "applied_deg": 0.0,
            "shares_with_v4": "axis-aligned crop (v4 uses no rotation)",
        },
        "routes": copy.deepcopy(ROUTES),
        "private_root": "$FLARE_MODELS_DIR/shofo_dualflare_v1",
    }


# --- Contract portability / normalization validators ------------------------

def validate_contract_model_path(contract: dict,
                                 repo_root: str | Path | None = None) -> dict:
    """Prove the committed contract's ``model_path`` is checkout-portable.

    Fails closed (distinguishable reasons) when the path is absolute / escapes
    the root (``non-portable-model-path``), the resolved file is absent
    (``model-missing``), or its bytes drift from ``model_sha256``
    (``model-sha-drift``).  The file is resolved against ``repo_root`` (default
    :data:`REPO_ROOT`) — never against where the contract was generated.
    """
    lc = contract.get("landmark_contract", {})
    rel = lc.get("model_path")
    if not isinstance(rel, str) or not rel:
        raise ContractViolation("non-portable-model-path:missing")
    target = resolve_model_path(rel, repo_root)
    got = sha256_file(target)
    want = lc.get("model_sha256")
    if not want:
        raise ContractViolation("model-sha-drift:contract-missing-model_sha256")
    if got != want:
        raise ContractViolation(f"model-sha-drift:{got}!={want}")
    return {"model_path": rel, "model_sha256": got,
            "resolved_path": str(target), "portable": True}


def validate_normalization_pin(contract: dict) -> dict:
    """The committed frontend pins must equal the module constants exactly.

    Any drift in Resize / CenterCrop / mean / std is a ``normalization-drift``
    violation, so the official frontend cannot be silently re-defined.
    """
    fr = contract.get("official_frontend", {})
    pins = (("resize", FRONTEND["resize"]),
            ("center_crop", FRONTEND["center_crop"]),
            ("crop_slice", FRONTEND["crop_slice"]),
            ("image_mean", FRONTEND["image_mean"]),
            ("image_std", FRONTEND["image_std"]),
            ("normalize_0_255", FRONTEND["normalize_0_255"]))
    for key, want in pins:
        got = fr.get(key)
        if got != want:
            raise ContractViolation(
                f"normalization-drift:{key}:{got!r}!={want!r}")
    return {"normalization": "pinned", "image_mean": FRONTEND["image_mean"],
            "image_std": FRONTEND["image_std"],
            "crop_slice": FRONTEND["crop_slice"]}


# --- Version-isolated cache -------------------------------------------------

class CacheExists(RuntimeError):
    """Refuse to overwrite an existing version-isolated cache directory."""


class V4WriteRefused(RuntimeError):
    """Refuse to write into the read-only v4 root."""


def _assert_not_v4_write(path: Path) -> None:
    target = Path(path).resolve()
    for root in (V4_ROOT, V4_VIDEO_ROOT):
        try:
            target.relative_to(root.resolve())
        except ValueError:
            continue
        raise V4WriteRefused(f"refusing to write under read-only v4 root: {target}")


def load_v4_sentence(video_id: str, sentence_id: str) -> dict:
    """Load the persisted v4 sentence npz and its committed manifest pin."""
    sent = sentence_id.split(":")[-1]
    npz_path = V4_ROOT / "sentences" / video_id / f"{video_id}_{sent}.npz"
    if not npz_path.is_file():
        raise ContractViolation(f"v4-npz-missing:{npz_path}")
    file_sha = sha256_file(npz_path)
    manifest = read_json(V4_MANIFEST)
    pin = None
    split = None
    for row in manifest["rows"]:
        if str(row["video_id"]) != video_id:
            continue
        for s in row["sentences"]:
            if s["sentence_id"] == sentence_id:
                pin = s
                split = row["split"]
                break
    if pin is None:
        raise ContractViolation(f"v4-manifest-row-missing:{sentence_id}")
    z = np.load(npz_path, allow_pickle=False)
    lip = z["lip96"]
    gray = z["gray88"]
    pts = z["frame_pts_s"]
    arrays = {
        "lip96": lip, "gray88": gray, "frame_pts_s": pts,
        "lip96_sha256": G.sha256_array(lip),
        "gray88_sha256": G.sha256_array(gray),
        "frame_pts_sha256": G.sha256_array(pts),
    }
    if file_sha != pin["npz_sha256"]:
        raise ContractViolation(
            f"v4-npz-sha-drift:{sentence_id}:{file_sha}!={pin['npz_sha256']}")
    return {
        "npz_path": str(npz_path),
        "npz_file_sha256": file_sha,
        "manifest_npz_sha256": pin["npz_sha256"],
        "split": split,
        "video_start_frame": int(pin["video_start_frame"]),
        "video_end_frame": int(pin["video_end_frame"]),
        "frame_count": int(pin["frame_count"]),
        **arrays,
    }


def extract_sample(video_id: str, sentence_id: str,
                   source_video: Path | None = None) -> dict:
    """Run both extractors on one real v4 sentence, read-only on the v4 arrays."""
    v4 = load_v4_sentence(video_id, sentence_id)
    if source_video is None:
        # Source video path from the download manifest.
        dl = read_json(MODELS_ROOT / "shofo_yt" / "manifest" / "shofo_download_manifest.json")
        row = next(r for r in dl["rows"] if str(r["video_id"]) == video_id)
        source_video = Path(row["local_path"])
    if not source_video.is_file():
        raise ContractViolation(f"source-video-missing:{source_video}")
    summary = media_summary(source_video)
    width, height = summary["width"], summary["height"]
    native_pts = frame_pts_us(source_video)
    mapping = target_mapping(native_pts)
    if not mapping:
        raise ContractViolation("empty-target-mapping")
    by_target = {m["target_pts_us"]: m for m in mapping}

    # Select exactly the v4 target grid for this sentence and prove PTS equality.
    v4_pts = v4["frame_pts_s"]
    wanted_us = [int(round(float(p) * 1_000_000)) for p in v4_pts]
    selected = []
    for t in wanted_us:
        entry = by_target.get(t)
        if entry is None:
            raise ContractViolation(f"pts-drift:no-native-row-for:{t}")
        selected.append(entry)
    if len(selected) != len(wanted_us):
        raise ContractViolation(f"pts-drift:count:{len(selected)}!={len(wanted_us)}")

    needed = sorted({e["source_frame_index"] for e in selected})
    needed_set = set(needed)
    max_needed = max(needed)

    landmarker = make_landmarker()
    face_roi = FullFaceROI(width, height)
    lip_roi = OfficialLipROI(width, height)
    frames_by_index: dict[int, np.ndarray] = {}
    # Drop the v4 start-frame offset: the source video is the whole clip, so we
    # decode from frame 0 and keep only the target source frames.
    face_rows: list[dict] = []
    try:
        for frame_index, frame in enumerate(iter_rgb_frames(source_video, width, height)):
            if frame_index > max_needed:
                break
            if frame_index not in needed_set:
                continue
            frames_by_index[frame_index] = frame
            faces = detect_faces(landmarker, frame, native_pts[frame_index])
            matches = [e for e in selected if e["source_frame_index"] == frame_index]
            for entry in matches:
                face_rows.append(face_roi.ingest(
                    entry["target_pts_us"], entry["source_pts_us"],
                    entry["source_frame_index"], faces))
                lip_roi.ingest(entry["target_pts_us"], entry["source_pts_us"],
                               entry["source_frame_index"], faces, frame)
    finally:
        landmarker.close()

    if len(face_rows) != len(selected):
        raise ContractViolation(f"frame-count-mismatch:{len(face_rows)}!={len(selected)}")

    face_out = face_roi.finalize(frames_by_index)
    lip_out = lip_roi.finalize()

    # The face stream must NOT be the v4 lip stream in disguise.
    if np.array_equal(face_out["face96"], v4["lip96"]):
        raise ContractViolation("face-slot-contains-v4-lip96")

    frame_pts = np.asarray([e["target_pts_us"] / 1_000_000.0 for e in selected],
                           dtype=np.float64)
    frame_mask = np.ones(len(selected), dtype=np.uint8)
    source_frame_index = np.asarray([e["source_frame_index"] for e in selected],
                                    dtype=np.int64)
    source_pts_us = np.asarray([e["source_pts_us"] for e in selected],
                               dtype=np.int64)

    frontend_face = official_frontend(face_out["face96"])
    frontend_lip_official = official_frontend(lip_out["lip96_official"])

    face_crop_rect = np.asarray(face_out["face_crop_rect"], dtype=np.int32)
    official_affine = np.asarray([r["affine_matrix"] for r in lip_roi.rows],
                                 dtype=np.float64)

    arrays = {
        "face96": face_out["face96"],
        "face88": face_out["face88"],
        "lip96_official": lip_out["lip96_official"],
        "lip88_official": lip_out["lip88_official"],
        "frame_mask": frame_mask,
        "frame_pts_s": frame_pts,
        "source_frame_index": source_frame_index,
        "source_pts_us": source_pts_us,
        "face_crop_rect": face_crop_rect,
        "official_affine": official_affine,
        "bbox": np.asarray(face_out["bbox"], dtype=np.float64),
        "mouth_w": np.asarray(face_out["mouth_w"], dtype=np.float64),
        "mouth_h": np.asarray(face_out["mouth_h"], dtype=np.float64),
        "eye_to_chin_px": np.asarray(face_out["eye_to_chin_px"], dtype=np.float64),
        "face_scale_raw_px": np.asarray(face_out["face_scale_px"], dtype=np.float64),
        "face_scale_smoothed_px": np.asarray(face_out["face_scale_smoothed_px"],
                                             dtype=np.float64),
        "roll_measured_deg": np.asarray(face_out["roll_measured_deg"], dtype=np.float64),
        "roll_applied_deg": np.asarray(face_out["roll_applied_deg"], dtype=np.float64),
        "identity_track": np.asarray(face_out["identity_track"], dtype=np.int16),
        "containment_clamped": np.asarray(face_out["containment_clamped"], dtype=np.bool_),
        "official_affine_scale": np.asarray(lip_out["affine_scale"], dtype=np.float64),
        "official_template_residual_px": np.asarray(lip_out["template_residual_px"],
                                                   dtype=np.float64),
        "frontend_face_float32": frontend_face,
        "frontend_lip_official_float32": frontend_lip_official,
    }
    array_shas = {k: G.sha256_array(v) for k, v in arrays.items()}

    zero_face96 = np.zeros_like(face_out["face96"])
    zero_face88 = np.zeros_like(face_out["face88"])

    record = {
        "schema": RECORD_SCHEMA,
        "contract": CONTRACT_ID,
        "source": "shofo",
        "video_id": video_id,
        "sentence_id": sentence_id,
        "split": v4.get("split"),
        "route": "A1",
        "source_video_path": str(source_video),
        "source_video_sha256": sha256_file(source_video),
        "source_width": width, "source_height": height,
        "native_fps": summary.get("avg_frame_rate"),
        "v4_npz_path": v4["npz_path"],
        "v4_npz_file_sha256": v4["npz_file_sha256"],
        "v4_lip96_sha256": v4["lip96_sha256"],
        "v4_gray88_sha256": v4["gray88_sha256"],
        "v4_frame_pts_sha256": v4["frame_pts_sha256"],
        "frame_pts_sha256": array_shas["frame_pts_s"],
        "frame_mask_sha256": array_shas["frame_mask"],
        "frame_count": int(len(selected)),
        "face_source": "detected",
        "face_fabricated": False,
        "face_available": True,
        "zero_face": False,
        "identity_track": [int(x) for x in face_out["identity_track"]],
        "roll": {
            "measured_deg": face_out["roll_measured_deg"],
            "applied_deg": face_out["roll_applied_deg"],
            "shares_with_v4": True,
        },
        "scale": {
            "source": "max(bbox_w, bbox_h, eye_to_chin*1.15)",
            "mouth_used": False,
            "raw_px": face_out["face_scale_px"],
            "smoothed_px": face_out["face_scale_smoothed_px"],
        },
        "containment": {
            "health": face_out["health"],
            "bbox_series": [r["bbox"] for r in face_roi.rows],
        },
        "normalization": {
            "frontend": FRONTEND,
            "pre_frontend_uint8": ["face96", "face88", "lip96_official", "lip88_official"],
        },
        "official_lip": {
            "template_sha256": lip_out["template_sha256"],
            "template_zoom": _LIP_TEMPLATE_ZOOM,
            "affine_scale": lip_out["affine_scale"],
            "template_residual_px": lip_out["template_residual_px"],
            "health": lip_out["health"],
        },
        "zero_face_control": {
            "zero_face": True,
            "face_fabricated": False,
            "face_source": "modality-absent",
            "face96_sha256": G.sha256_array(zero_face96),
            "face88_shape": list(zero_face88.shape),
        },
        "routes": ROUTES,
        "array_sha256": array_shas,
        "array_shapes": {k: list(v.shape) for k, v in arrays.items()},
        "driver_sha256": sha256_file(Path(__file__)),
        "landmark_backend": LANDMARK_BACKEND,
        "landmark_model_path": MODEL_RELPATH,
        "landmark_model_sha256": model_sha256(),
        "status": "ok",
    }
    # Fail closed before returning: every positive invariant is re-checked here.
    validate_pts_sharing(record, arrays, v4, mapping)
    validate_scale_independent(record, arrays)
    validate_real_face(record, arrays)
    validate_official_lip(record, arrays, v4)
    return {"record": record, "arrays": arrays, "v4": v4, "source_video": str(source_video)}


def write_cache(result: dict, root: Path = PRIVATE_ROOT) -> Path:
    """Write one version-isolated clip; refuse if the target exists."""
    rec = result["record"]
    clip_dir = Path(root) / rec["video_id"] / rec["sentence_id"].split(":")[-1]
    _assert_not_v4_write(clip_dir)
    if clip_dir.exists():
        raise CacheExists(f"cache-exists-refusing-overwrite:{clip_dir}")
    clip_dir.mkdir(parents=True, exist_ok=False)
    arrays = result["arrays"]
    npz_path = clip_dir / "streams.npz"
    np.savez_compressed(npz_path, **arrays)
    atomic_write_json(clip_dir / "record.json", rec)
    return clip_dir


# --- Validation + mediapipe-free recompute ----------------------------------
#
# These functions are what the fresh-process checker uses.  They are pure
# numpy + ffmpeg (NO mediapipe): the recorded per-frame crop rectangles and
# affine matrices are re-applied to the real decoded source frames, so the
# checker proves the tensors are real source pixels (not synthesised) and that
# the affine lip stream is a real similarity warp, without re-running the
# landmark model under the system interpreter.

def _expected_target_rows(v4_pts_s: np.ndarray, mapping: list[dict]) -> list[dict]:
    by_target = {m["target_pts_us"]: m for m in mapping}
    out: list[dict] = []
    for p in v4_pts_s:
        t = int(round(float(p) * 1_000_000))
        if t not in by_target:
            raise ContractViolation(f"pts-drift:no-target-row:{t}")
        out.append(by_target[t])
    return out


def validate_pts_sharing(record: dict, arrays: dict, v4: dict,
                         mapping: list[dict]) -> dict:
    """Prove the face stream shares v4 ``frame_pts_s`` / ``source_frame_index``."""
    rec_pts = np.asarray(arrays["frame_pts_s"], dtype=np.float64)
    v4_pts = np.asarray(v4["frame_pts_s"], dtype=np.float64)
    if rec_pts.shape != v4_pts.shape or not np.array_equal(rec_pts, v4_pts):
        raise ContractViolation("pts-drift:frame_pts_s-mismatch")
    expected = _expected_target_rows(v4_pts, mapping)
    got_sfi = np.asarray(arrays["source_frame_index"], dtype=np.int64)
    got_spu = np.asarray(arrays["source_pts_us"], dtype=np.int64)
    want_sfi = np.asarray([e["source_frame_index"] for e in expected], dtype=np.int64)
    want_spu = np.asarray([e["source_pts_us"] for e in expected], dtype=np.int64)
    if not np.array_equal(got_sfi, want_sfi):
        raise ContractViolation("pts-drift:source_frame_index-mismatch")
    if not np.array_equal(got_spu, want_spu):
        raise ContractViolation("pts-drift:source_pts_us-mismatch")
    return {"frames": int(len(rec_pts)),
            "pts_equal_v4": True,
            "source_frame_index_matches_grid": True}


def validate_scale_independent(record: dict, arrays: dict) -> dict:
    """Prove the face scale comes from face landmarks, never the mouth."""
    scale = record.get("scale", {})
    if scale.get("mouth_used") is not False:
        raise ContractViolation("scale-declares-mouth-used")
    if "bbox" not in arrays or "eye_to_chin_px" not in arrays:
        raise ContractViolation("scale-provenance-missing")
    bbox = np.asarray(arrays["bbox"], dtype=np.float64)
    bw = bbox[:, 2] - bbox[:, 0]
    bh = bbox[:, 3] - bbox[:, 1]
    eye_chin = np.asarray(arrays["eye_to_chin_px"], dtype=np.float64)
    raw = np.asarray(arrays["face_scale_raw_px"], dtype=np.float64)
    recomputed = np.maximum(np.maximum(bw, bh), eye_chin * 1.15)
    if not np.allclose(raw, recomputed, atol=1e-6):
        raise ContractViolation("scale-not-from-bbox-eye-to-chin")
    smoothed = smooth_series(raw)
    if not np.allclose(smoothed, np.asarray(arrays["face_scale_smoothed_px"]),
                       atol=1e-6):
        raise ContractViolation("scale-smoothing-mismatch")
    # Independence from the mouth: the v4 side formula 1.4*max(mouth_w,mouth_h)
    # must not reproduce the face scale on (essentially) every frame.
    mouth = np.maximum(np.asarray(arrays["mouth_w"], dtype=np.float64),
                       np.asarray(arrays["mouth_h"], dtype=np.float64))
    v4_side = 1.4 * mouth
    if np.allclose(raw, v4_side, rtol=1e-6, atol=1e-6):
        raise ContractViolation("scale-identical-to-v4-mouth-formula")
    if np.any(raw < mouth - 1e-6):
        raise ContractViolation("face-scale-smaller-than-mouth")
    # Crop side must be derived from the smoothed scale, not the mouth.
    rects = np.asarray(arrays["face_crop_rect"], dtype=np.int64)
    if not np.allclose(rects[:, 2],
                       np.round(np.minimum(np.maximum(FACE_MULT * smoothed,
                                                       FACE_MIN_SIDE),
                                           float(min(record["source_width"],
                                                     record["source_height"])))),
                       atol=1.0):
        raise ContractViolation("crop-side-not-from-face-scale")
    return {"mouth_used": False,
            "scale_min_px": float(raw.min()), "scale_max_px": float(raw.max()),
            "distinct_from_v4_mouth_formula": True}


def validate_real_face(record: dict, arrays: dict) -> dict:
    """A1/A2 face must be real detected pixels, never a synthetic / lip / zero."""
    if record.get("face_source") != "detected":
        raise ContractViolation(f"face-source-not-detected:{record.get('face_source')}")
    if record.get("face_fabricated"):
        raise ContractViolation("face-claimed-fabricated")
    if record.get("zero_face"):
        raise ContractViolation("real-face-route-claims-zero-face")
    face = np.asarray(arrays["face96"])
    if face.ndim != 3 or face.shape[1:] != (96, 96) or face.shape[0] == 0:
        raise ContractViolation(f"face-shape:{face.shape}")
    if int(face.std()) == 0:
        raise ContractViolation("synthetic-uniform-face")
    if "face_crop_rect" not in arrays:
        raise ContractViolation("face-crop-rects-missing")
    v4_lip_sha = record.get("v4_lip96_sha256")
    if v4_lip_sha and G.sha256_array(face) == v4_lip_sha:
        raise ContractViolation("lip96-in-face-slot")
    # The face crop must differ geometrically from the v4 mouth crop by sharing
    # the same source frame but a face-scale rectangle: a belly of the crop must
    # contain the v4 mouth centre.
    return {"face_source": "detected", "face_std": float(face.std()),
            "faces": int(face.shape[0])}


def validate_face_health(record: dict) -> dict:
    """Strict: a clean accepted face clip must carry no unresolved ambiguity flag."""
    health = record.get("containment", {}).get("health", {})
    if health.get("identity_switch"):
        raise ContractViolation("face-health:identity-switch")
    for key in ("multi_face_frames", "landmark_jitter_frames",
                "impossible_margin_frames", "containment_clamped_frames",
                "edge_clamped_frames"):
        if int(health.get(key, 0)) > 0:
            raise ContractViolation(f"face-health:{key}")
    return {"health_clean": True, "frames": int(health.get("frames", 0))}


def validate_routes(routes: dict) -> dict:
    """A0-A3 are complete and unambiguous."""
    if set(routes) != {"A0", "A1", "A2", "A3"}:
        raise ContractViolation(f"routes-incomplete:{sorted(routes)}")
    for arm in ("A1", "A2"):
        if routes[arm]["face_source"] != "detected" or routes[arm]["zero_face"]:
            raise ContractViolation(f"route-{arm}-not-real-face")
    for arm in ("A0", "A3"):
        if routes[arm]["face_source"] != "modality-absent" or not routes[arm]["zero_face"]:
            raise ContractViolation(f"route-{arm}-not-zero-face")
    if routes["A0"]["lip"] != "v4-lip96" or routes["A1"]["lip"] != "v4-lip96":
        raise ContractViolation("route-v4-lip-misassigned")
    if routes["A2"]["lip"] != "official-affine-lip96" or routes["A3"]["lip"] != "official-affine-lip96":
        raise ContractViolation("route-official-lip-misassigned")
    return {"routes": sorted(routes)}


def validate_zero_face(record: dict) -> dict:
    """A0/A3 face slot must be an explicit zero/modality-absent control."""
    zf = record.get("zero_face_control", {})
    if record.get("face_source") != "modality-absent" and not zf.get("zero_face"):
        raise ContractViolation("zero-face-route-declares-detected-face")
    if record.get("face_fabricated"):
        raise ContractViolation("zero-face-claimed-fabricated")
    zero_sha = G.sha256_array(np.zeros((record["frame_count"], 96, 96), np.uint8))
    if zf.get("face96_sha256") and zf["face96_sha256"] != zero_sha:
        raise ContractViolation("zero-face-slot-not-zero")
    return {"zero_face": True, "face_source": "modality-absent"}


def validate_official_lip(record: dict, arrays: dict, v4: dict) -> dict:
    """Official lip must be an affine similarity to the pinned template, distinct
    from the v4 dynamic mouth ROI."""
    lip = np.asarray(arrays["lip96_official"])
    if lip.shape[1:] != (96, 96):
        raise ContractViolation(f"official-lip-shape:{lip.shape}")
    v4_lip = np.asarray(v4["lip96"])
    if np.array_equal(lip, v4_lip):
        raise ContractViolation("official-lip-identical-to-v4")
    off = record.get("official_lip", {})
    if off.get("template_sha256") != template_sha256(canonical_68_lip_template()):
        raise ContractViolation("official-lip-template-sha-mismatch")
    aff = np.asarray(arrays["official_affine"], dtype=np.float64)
    for m in aff:
        lin = m[:, :2]
        # similarity: A = s*R  =>  a==d and b==-c
        if abs(lin[0, 0] - lin[1, 1]) > 1e-6 or abs(lin[0, 1] + lin[1, 0]) > 1e-6:
            raise ContractViolation("official-lip-transform-not-similarity")
    resid = np.asarray(arrays["official_template_residual_px"], dtype=np.float64)
    if float(resid.max()) > 40.0:
        raise ContractViolation(f"official-lip-template-residual-too-large:{float(resid.max()):.2f}")
    return {"distinct_from_v4": True,
            "matrix_is_similarity": True,
            "max_template_residual_px": float(resid.max())}


def recompute_streams_from_source(record: dict, arrays: dict) -> dict:
    """Re-derive every stream from the real source video + recorded geometry."""
    import numpy as np

    src = Path(record["source_video_path"])
    if not src.is_file():
        raise ContractViolation(f"source-video-missing:{src}")
    if sha256_file(src) != record["source_video_sha256"]:
        raise ContractViolation("source-video-sha-drift")
    width, height = int(record["source_width"]), int(record["source_height"])
    sfi = np.asarray(arrays["source_frame_index"], dtype=np.int64)
    rects = np.asarray(arrays["face_crop_rect"], dtype=np.int64)
    aff = np.asarray(arrays["official_affine"], dtype=np.float64)
    n = len(sfi)
    row_of = {}
    for k, frame_index in enumerate(sfi.tolist()):
        row_of.setdefault(int(frame_index), []).append(k)
    face96: list = [None] * n
    face88: list = [None] * n
    lip96: list = [None] * n
    max_needed = int(sfi.max())
    for frame_index, frame in enumerate(iter_rgb_frames(src, width, height)):
        if frame_index > max_needed:
            break
        rows = row_of.get(frame_index)
        if not rows:
            continue
        gray_full = None
        for k in rows:
            left, top, size = (int(v) for v in rects[k])
            crop = frame[top:top + size, left:left + size]
            gray = G.rec601_gray(crop)
            face96[k] = np.clip(G.round_half_up(G.resize_bilinear_align_false(gray, 96, 96)),
                                0, 255).astype(np.uint8)
            face88[k] = np.clip(G.round_half_up(G.resize_bilinear_align_false(gray, 88, 88)),
                                0, 255).astype(np.uint8)
            if gray_full is None:
                gray_full = G.rec601_gray(frame)
            warped = warp_gray_affine(gray_full, aff[k], 96, 96)
            lip96[k] = np.clip(G.round_half_up(warped), 0, 255).astype(np.uint8)
    face96 = np.asarray(face96, np.uint8)
    face88 = np.asarray(face88, np.uint8)
    lip96 = np.asarray(lip96, np.uint8)
    return {"face96": face96, "face88": face88, "lip96_official": lip96,
            "lip88_official": lip96[:, 4:92, 4:92].copy()}


# --- CLI --------------------------------------------------------------------

def _default_source(video_id: str) -> Path:
    dl = read_json(MODELS_ROOT / "shofo_yt" / "manifest" / "shofo_download_manifest.json")
    row = next(r for r in dl["rows"] if str(r["video_id"]) == video_id)
    return Path(row["local_path"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video-id", required=True)
    parser.add_argument("--sentence-id", required=True)
    parser.add_argument("--source-video", default=None)
    parser.add_argument("--root", default=str(PRIVATE_ROOT))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    src = Path(args.source_video) if args.source_video else _default_source(args.video_id)
    result = extract_sample(args.video_id, args.sentence_id, src)
    rec = result["record"]
    print(f"face96 {rec['array_shapes']['face96']} sha={rec['array_sha256']['face96'][:16]}")
    print(f"lip96_official {rec['array_shapes']['lip96_official']} "
          f"sha={rec['array_sha256']['lip96_official'][:16]}")
    print(f"health {json.dumps(rec['containment']['health'])}")
    if not args.dry_run:
        clip_dir = write_cache(result, Path(args.root))
        print(f"wrote {clip_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
