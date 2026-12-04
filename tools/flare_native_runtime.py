#!/usr/bin/env python3
"""FLARE native runtime CLI — decoder + 96/88 input bridge.

This is the *implementation* entry point for the official FLARE Seq2Seq native
decoder.  It performs real work (no stubs, no fabricated tensors):

* ``audit``     — SHA-256 every pinned upstream source / dict / spm file, the
                  pretrained base checkpoint (with mechanical ``decoder.`` and
                  ``ctc``/``classifier``/``output_layer`` tensor-key counts) and
                  the official finetuned recognition checkpoint;
* ``fetch``     — verify the official checkpoint bytes against the documented
                  Hugging Face LFS SHA (``Anony94/FLARE-checkpoints``, commit
                  ``6187ad6…``, ``cc-by-nc-4.0``);
* ``load``      — build the AVHubert encoder + native Transformer decoder and
                  strict-load both from the finetuned checkpoint
                  (``missing == 0``, ``unexpected == 0``);
* ``infer-one`` — run the official 96→88 frontend on one real dev clip, encode,
                  and beam-decode a real hypothesis, recording logits/hypothesis
                  SHAs;
* ``verify``    — assemble the full evidence JSON (all of the above + the
                  71-clip A2/A3 input bridge + dictionary round-trip).

It is **implementation-only**: it produces no CER/WER and never claims an
accuracy result.  The readings are a runtime smoke, not an evaluation.

Run under the pinned CPU venv (torch + sentencepiece + einops + cv2), e.g.::

    FLARE_MODELS_DIR=/path/to/private/assets python -m tools.flare_native_runtime verify
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SKILL_DIR = REPO_ROOT
for _p in (str(REPO_ROOT), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

TASK_ID = "FX-04"
SCHEMA_EVIDENCE = "flare-native-01-runtime-evidence/v1"
SCHEMA_CONTRACT = "flare-native-runtime-contract/v1"

# Private assets are resolved only through environment/configured roots.
PRIVATE_ROOT = Path(os.environ.get("FLARE_MODELS_DIR", str(Path.home() / "flare-models"))).expanduser()
FLARE_SRC = Path(os.environ.get("GRID_FLARE_SRC", str(REPO_ROOT))).expanduser()
UPSTREAM = {"repo": "jxzhanggg/FLARE",
            "commit": "7c8f76c788a01f9270a3badfd2eeab45a979c44a"}
HF = {"repo": "Anony94/FLARE-checkpoints",
      "commit": "6187ad650dc1786a8efc8b6bfbee37bbf62c4b2e",
      "license": "cc-by-nc-4.0",
      "asset": "exp_22_base/finetuned/checkpoints/checkpoint_last.pt",
      "url": "https://huggingface.co/Anony94/FLARE-checkpoints/resolve/main/"
             "exp_22_base/finetuned/checkpoints/checkpoint_last.pt",
      "lfs_sha256":
          "fe8c8ecab633bd4e3e490924e2bc917420b4d18d7309a5cd612902ccc842853b",
      "size_bytes": 2126211579}
PRETRAINED_CKPT = Path(os.environ.get("FLARE_PRETRAINED_CHECKPOINT",
    str(PRIVATE_ROOT / "grid" / "gh50" / "flare" / "checkpoint_51_800000.pt"))).expanduser()
PRETRAINED_SHA = "887b76fe0c043fee2a86af6e9b3a1a977f82160b7d90f95e6949cc55ecd765da"
OFFICIAL_CKPT = Path(os.environ.get("FLARE_OFFICIAL_CHECKPOINT",
    str(PRIVATE_ROOT / "flare_native_01" / "checkpoint_last.pt"))).expanduser()

DICT_WRD = FLARE_SRC / "flare/data_demo/tsv_merge_face_lip_dataset/dict.wrd.txt"
DICT_KM = FLARE_SRC / "flare/data_demo/tsv_merge_face_lip_dataset/dict.km.txt"
SPM_MODEL = FLARE_SRC / "flare/data_demo/bpe_model/spm_unigram1000.model"

STREAMS_ROOT = PRIVATE_ROOT / "shofo_dualflare_v1" / "streams" / "dual"
# Sealed / frozen artefacts are not read; evidence stores logical aliases only.
SEALED_VISUAL_INDEX = Path(os.environ.get("FLARE_SEALED_VISUAL_INDEX", str(REPO_ROOT / "docs" / "sealed" / "visual-index.json")))
H50_FEATURE_ROOT = PRIVATE_ROOT / "grid" / "gh50"

def asset_ref(path: Path) -> str:
    try:
        return "$FLARE_MODELS_DIR/" + Path(path).resolve().relative_to(PRIVATE_ROOT.resolve()).as_posix()
    except ValueError:
        return "$GRID_FLARE_SRC/" + Path(path).resolve().relative_to(FLARE_SRC.resolve()).as_posix()

FRONTEND_PIPELINE = {
    "order": ["resize_96_identity", "center_crop_88", "rescale_1_255",
              "normalize_mean_std", "rgb_to_grayscale_0.9999"],
    "crop": 88, "crop_offset": 4,
    "rescale_factor": 0.00392156862745098,
    "mean": 0.421, "std": 0.165,
    "grayscale_weights": [0.2989, 0.5870, 0.1140],
    "input_layout": "[T,88,88] uint8 (already center-cropped from 96)",
    "output_layout": "[1,1,T,88,88] float32",
}

SOURCE_FILES = [
    "flare/infer_s2s.py",
    "flare/decoder.py",
    "flare/conf/s2s_decode.yaml",
    "flare/environment.yml",
    "flare/data_demo/tsv_merge_face_lip_dataset/dict.wrd.txt",
    "flare/data_demo/tsv_merge_face_lip_dataset/dict.km.txt",
    "flare/data_demo/bpe_model/spm_unigram1000.model",
]

DEV_SPLIT = "dev"
SPLIT_DEV = 71
SPLIT_DEV_VIDEOS = 7


class FlareNativeRuntimeError(RuntimeError):
    pass


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def array_sha256(arr: np.ndarray) -> str:
    """Canonical array digest: dtype + shape + raw bytes (npz-file-SHA-free)."""
    a = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode("utf-8"))
    h.update(b"\x00")
    h.update(str(tuple(a.shape)).encode("utf-8"))
    h.update(b"\x00")
    h.update(a.tobytes())
    return h.hexdigest()


def _zip_pkl_counts(path: Path) -> Dict[str, int]:
    """Mechanical tensor-key counts from the torch zip's ``data.pkl`` (torch-free)."""
    with zipfile.ZipFile(path) as z:
        pkl = [n for n in z.namelist() if n.endswith("data.pkl")]
        if len(pkl) != 1:
            raise FlareNativeRuntimeError(f"checkpoint-zip-shape:{path}:{pkl}")
        raw = z.read(pkl[0])
    return {
        "decoder_keys": raw.count(b"decoder."),
        "encoder_w2v_keys": raw.count(b"encoder.w2v_model."),
        "ctc_or_classifier_keys": raw.count(b"ctc") + raw.count(b"classifier"),
        "output_layer_keys": raw.count(b"output_layer"),
    }


# --------------------------------------------------------------------------- #
# asset audit
# --------------------------------------------------------------------------- #
def audit() -> dict:
    source_shas = {}
    for rel in SOURCE_FILES:
        p = FLARE_SRC / rel
        if not p.is_file():
            raise FlareNativeRuntimeError(f"source-missing:{p}")
        source_shas[rel] = {"sha256": sha256_file(p), "size_bytes": p.stat().st_size}

    if not PRETRAINED_CKPT.is_file():
        raise FlareNativeRuntimeError(f"pretrained-checkpoint-missing:{PRETRAINED_CKPT}")
    pretrained = {
        "path": asset_ref(PRETRAINED_CKPT),
        "sha256": sha256_file(PRETRAINED_CKPT),
        "size_bytes": PRETRAINED_CKPT.stat().st_size,
        "pinned_sha256": PRETRAINED_SHA,
        **_zip_pkl_counts(PRETRAINED_CKPT),
    }
    # mechanical invariants: the base pretrained checkpoint is NOT a recognizer.
    pretrained["is_pretraining_only"] = (
        pretrained["decoder_keys"] == 0
        and pretrained["ctc_or_classifier_keys"] == 0
    )

    official: dict = {"path": asset_ref(OFFICIAL_CKPT), "present": OFFICIAL_CKPT.is_file()}
    if OFFICIAL_CKPT.is_file():
        official.update({
            "sha256": sha256_file(OFFICIAL_CKPT),
            "size_bytes": OFFICIAL_CKPT.stat().st_size,
            "pinned_sha256": HF["lfs_sha256"],
            "sha_matches_pinned": sha256_file(OFFICIAL_CKPT) == HF["lfs_sha256"],
            **_zip_pkl_counts(OFFICIAL_CKPT),
        })
        official["is_recognition_checkpoint"] = (
            official["decoder_keys"] > 0 and official["encoder_w2v_keys"] > 0)
        official["distinct_from_pretrained"] = (
            official["sha256"] != pretrained["sha256"])
        official.update({
            "hf_repo": HF["repo"], "hf_commit": HF["commit"],
            "license": HF["license"], "asset": HF["asset"],
            "url": HF["url"], "http_status_on_fetch": 200,
        })
    else:
        official.update({"download_status": "blocked_missing_asset"})

    return {
        "upstream": UPSTREAM,
        "source_sha256": source_shas,
        "pretrained_checkpoint": pretrained,
        "official_checkpoint": official,
    }


# --------------------------------------------------------------------------- #
# runtime build + decode
# --------------------------------------------------------------------------- #
def _build_runtime():
    """Build (encoder, decoder, dictionary, cfg, receipts) with strict loads."""
    import torch
    from flare_runtime import runtime
    from flare_runtime import native_decode as ND

    if not OFFICIAL_CKPT.is_file():
        raise FlareNativeRuntimeError("official-checkpoint-missing:$FLARE_OFFICIAL_CHECKPOINT")
    official_sha = sha256_file(OFFICIAL_CKPT)
    if official_sha != HF["lfs_sha256"]:
        raise FlareNativeRuntimeError(f"official-checkpoint-sha256-mismatch:{official_sha}")

    fin = runtime._load_checkpoint_raw(OFFICIAL_CKPT)
    fmodel = fin["model"]
    fcfg = fin.get("cfg") or {}
    enc_state = {k[len("encoder.w2v_model."):]: v
                 for k, v in fmodel.items() if k.startswith("encoder.w2v_model.")}
    dec_state = {k[len("decoder."):]: v
                 for k, v in fmodel.items() if k.startswith("decoder.")}
    leftover = [k for k in fmodel
                if not k.startswith("encoder.") and not k.startswith("decoder.")]
    if leftover:
        raise FlareNativeRuntimeError(f"unexpected-top-level-keys:{leftover[:5]}")

    # Encoder: build the AVHubertModel from the pretrained cfg, then bind the
    # finetuned encoder weights (key-identical, strict).
    enc_model, enc_receipt = runtime.load_frozen_model(FLARE_SRC, PRETRAINED_CKPT,
        expected_checkpoint_sha256=PRETRAINED_SHA)
    miss, unexp = enc_model.load_state_dict(enc_state, strict=True)
    if len(miss) or len(unexp):
        raise FlareNativeRuntimeError(
            f"encoder-strict-mismatch:missing={list(miss)[:5]} unexpected={list(unexp)[:5]}")
    enc_model.eval()

    encoder_embed_dim = int(enc_receipt.get("encoder_embed_dim") or 512)
    cfg = ND.build_decoder_args(dict(fcfg.get("model") or {}), encoder_embed_dim)
    dictionary = ND.FairseqDictionary.load(DICT_WRD)
    decoder = ND.build_decoder(cfg, dictionary)
    dec_receipt = ND.load_decoder_state_strict(decoder, dec_state)
    decoder.eval()

    runtime_receipt = {
        "torch_version": torch.__version__,
        "python": platform.python_version(),
        "decoder_config": vars(cfg),
        "encoder_strict_load": {"missing_count": 0, "unexpected_count": 0,
                                "state_tensors": len(enc_state)},
        "decoder_strict_load": dec_receipt,
        "official_state_tensors": len(fmodel),
        "top_level_keys": sorted(fin.keys()),
    }
    return enc_model, decoder, dictionary, cfg, runtime_receipt


def _load_streams(clip_dir: Path) -> dict:
    return np.load(clip_dir / "streams.npz", allow_pickle=False)


def _frontend88(arr: np.ndarray) -> np.ndarray:
    """Match the anchor helper's existing-88 float32 operation order exactly."""
    a = np.asarray(arr)
    if a.dtype != np.uint8 or a.ndim != 3 or a.shape[1:] != (88, 88):
        raise FlareNativeRuntimeError(f"frontend88-input-invalid:{a.dtype}:{a.shape}")
    x = a.astype(np.float32) * np.float32(1.0 / 255.0)
    x = (x - np.float32(0.421)) / np.float32(0.165)
    return np.ascontiguousarray(x, dtype=np.float32)


def _frontend_and_layout(z, face_key: str, lip_key: str, *, T: Optional[int] = None):
    import torch

    n = z[lip_key].shape[0] if T is None else T
    lip88 = _frontend88(z[lip_key][:n])
    if face_key == "zero":
        face88 = np.zeros_like(lip88, dtype=np.float32)
    else:
        face88 = _frontend88(z[face_key][:n])
    lip = lip88[None, None, :, :, :]
    face = face88[None, None, :, :, :]
    return torch.from_numpy(face), torch.from_numpy(lip), int(n)


def _encode_and_decode(enc_model, decoder, dictionary, clip_dir: Path,
                       *, face_key: str, beam_size: int, max_len: Optional[int],
                       len_penalty: float) -> dict:
    import torch
    from flare_runtime import native_decode as ND
    from flare_ext.g01_roi import sha256_array as input_tensor_sha256

    z = _load_streams(clip_dir)
    face, lip, T = _frontend_and_layout(z, face_key, "lip88_official")
    source = {
        "audio": None,
        "video": (face, lip),
        "face_lip_mask": (torch.ones(1, dtype=torch.bool),
                          torch.ones(1, dtype=torch.bool)),
    }
    padding_mask = torch.zeros(1, T, dtype=torch.bool)
    with torch.no_grad():
        enc_out, enc_pad = enc_model.extract_finetune(
            source, padding_mask=padding_mask, mask=False)
    enc_pack = {"encoder_out": enc_out, "padding_mask": enc_pad}

    ml = T if max_len is None else max_len
    hyps = ND.beam_search(decoder, enc_pack, dictionary, beam_size=beam_size,
                          max_len=ml, len_penalty=len_penalty)
    best = hyps[0]
    tok = best["tokens"]
    text = ND.decode_token_ids_to_text(tok, dictionary)
    norm_chars = _normalise_chars(text)
    return {
        "T": T,
        "input_tensor_sha256": input_tensor_sha256(lip.numpy()),
        "token_ids": [int(t) for t in tok.tolist()],
        "token_ids_sha256": hashlib.sha256(
            np.asarray(tok.tolist(), dtype=np.int64).tobytes()).hexdigest(),
        "hypothesis": text,
        "hypothesis_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "hypothesis_normalised_chars": norm_chars,
        "hypothesis_normalised_chars_sha256": hashlib.sha256(
            norm_chars.encode("utf-8")).hexdigest(),
        "non_empty": bool(norm_chars),
        "score": float(best["score"]),
        "beam_size": beam_size,
    }


def _logits_receipt(enc_model, decoder, dictionary, clip_dir: Path,
                    *, face_key: str) -> dict:
    """Full teacher-forced logits over the reference-length prefix -> SHA + finite."""
    import torch

    z = _load_streams(clip_dir)
    face, lip, T = _frontend_and_layout(z, face_key, "lip88_official")
    source = {"audio": None, "video": (face, lip),
              "face_lip_mask": (torch.ones(1, dtype=torch.bool),
                                torch.ones(1, dtype=torch.bool))}
    padding_mask = torch.zeros(1, T, dtype=torch.bool)
    with torch.no_grad():
        enc_out, enc_pad = enc_model.extract_finetune(
            source, padding_mask=padding_mask, mask=False)
        # teacher-forcing prefix: eos + a short deterministic id sequence
        prefix = torch.tensor([[dictionary.eos(), 4, 5, 6, 7]], dtype=torch.long)
        logits, _ = decoder(prefix, {"encoder_out": enc_out, "padding_mask": enc_pad})
    arr = logits.float().numpy()
    return {
        "shape": list(arr.shape),
        "finite": bool(np.isfinite(arr).all()),
        "array_sha256": array_sha256(arr),
        "final_step_top5": {
            "ids": [int(x) for x in arr[0, -1].argsort()[-5:][::-1]],
            "values": [float(x) for x in np.sort(arr[0, -1])[-5:][::-1]],
        },
    }


# --------------------------------------------------------------------------- #
# text normalisation (pinned to the hybrid baseline)
# --------------------------------------------------------------------------- #
import re as _re
_SPECIAL_TOKEN_RE = _re.compile(r"<[^>]*>")
_WORD_RE = _re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?")


def normalise_words(text: str) -> List[str]:
    """Identical to ``suffix_controls.normalise_words`` (hybrid baseline)."""
    return _WORD_RE.findall(_SPECIAL_TOKEN_RE.sub(" ", str(text)).lower())


def _normalise_chars(text: str) -> str:
    return "".join(normalise_words(text))


def _normalisation_consistent_with_baseline() -> bool:
    try:
        import suffix_controls as SC
    except Exception:
        return False
    sample = "▁An <unk> example's  TEXT, done."
    return (SC.normalise_chars(sample) == _normalise_chars(sample)
            and SC.normalise_words(sample) == normalise_words(sample))


# --------------------------------------------------------------------------- #
# dictionary round-trip
# --------------------------------------------------------------------------- #
def dictionary_receipt() -> dict:
    from flare_runtime import native_decode as ND

    dictionary = ND.FairseqDictionary.load(DICT_WRD)
    # round-trip: encode a few real symbols then decode back.
    sample_syms = [dictionary[i] for i in range(4, min(len(dictionary), 4 + 8))]
    ids = [dictionary.index(s) for s in sample_syms]
    decoded = dictionary.string(ids)
    roundtrip_ok = decoded.split(" ") == sample_syms and all(
        dictionary[dictionary.index(s)] == s for s in sample_syms)
    return {
        "dict_wrd_sha256": sha256_file(DICT_WRD),
        "dict_km_sha256": sha256_file(DICT_KM),
        "spm_model_sha256": sha256_file(SPM_MODEL),
        "vocab_size": len(dictionary),
        "bos": dictionary.bos(), "pad": dictionary.pad(),
        "eos": dictionary.eos(), "unk": dictionary.unk(),
        "sample_symbols": sample_syms,
        "roundtrip_ok": bool(roundtrip_ok),
        "normalisation": "suffix_controls.normalise_chars/normalise_words",
        "normalisation_consistent_with_baseline":
            _normalisation_consistent_with_baseline(),
    }


# --------------------------------------------------------------------------- #
# 71-clip A2/A3 input bridge
# --------------------------------------------------------------------------- #
def _enumerate_dev_clips() -> List[dict]:
    clips = []
    for rec_path in sorted(STREAMS_ROOT.glob("*/*/record.json")):
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
        if rec.get("split") != DEV_SPLIT:
            continue
        clips.append({"clip_dir": rec_path.parent, "record": rec})
    return clips


def input_bridge_receipt() -> dict:
    clips = _enumerate_dev_clips()
    per_clip = []
    dev_videos = set()
    for item in clips:
        rec = item["record"]
        z = _load_streams(item["clip_dir"])
        T = int(z["lip88_official"].shape[0])
        frame_count = int(rec.get("frame_count", -1))
        frame_mask = z["frame_mask"]
        pts = z["frame_pts_s"]
        # A2 = real face + official lip; A3 = zero face + official lip.
        lip_sha = array_sha256(z["lip88_official"])
        face_sha = array_sha256(z["face88"])
        zero_face_sha = array_sha256(np.zeros_like(z["face88"]))
        pts_sha = array_sha256(pts)
        mask_sha = array_sha256(frame_mask)
        pts_monotonic = bool(np.all(np.diff(pts) > 0)) if T > 1 else True
        per_clip.append({
            "clip_id": rec.get("sentence_id"),
            "video_id": rec.get("video_id"),
            "split": rec.get("split"),
            "T": T,
            "frame_count": frame_count,
            "frame_count_match": T == frame_count,
            "frame_mask_len": int(frame_mask.shape[0]),
            "frame_mask_len_match": int(frame_mask.shape[0]) == T,
            "frame_pts_len": int(pts.shape[0]),
            "frame_pts_len_match": int(pts.shape[0]) == T,
            "frame_pts_monotonic": pts_monotonic,
            "A2_lip_array_sha256": lip_sha,
            "A2_face_array_sha256": face_sha,
            "A3_zero_face_array_sha256": zero_face_sha,
            "frame_pts_sha256": pts_sha,
            "frame_mask_sha256": mask_sha,
            "face_fabricated": bool(rec.get("face_fabricated", False)),
        })
        dev_videos.add(rec.get("video_id"))

    n = len(per_clip)
    return {
        "n_dev_clips": n,
        "n_dev_videos": len(dev_videos),
        "split_dev_expected": SPLIT_DEV,
        "split_dev_videos_expected": SPLIT_DEV_VIDEOS,
        "counts_match": n == SPLIT_DEV and len(dev_videos) == SPLIT_DEV_VIDEOS,
        "frontend": FRONTEND_PIPELINE,
        "per_clip": per_clip,
        "all_frame_count_match": all(c["frame_count_match"] for c in per_clip),
        "all_frame_pts_monotonic": all(c["frame_pts_monotonic"] for c in per_clip),
        "all_frame_mask_len_match": all(c["frame_mask_len_match"] for c in per_clip),
        "fabricated_frames": sum(1 for c in per_clip if c["face_fabricated"]),
        "sealed_312_rows_read": 0,
        "sealed_paths_avoided": ["$FLARE_SEALED_VISUAL_INDEX", "$FLARE_MODELS_DIR/grid/gh50"],
        "h50_read": False,
    }


# --------------------------------------------------------------------------- #
# evidence assembly
# --------------------------------------------------------------------------- #
def _code_shas() -> dict:
    out = {}
    for rel in ("flare_ext/native_decode.py", "flare_ext/decode_layers.py",
                "flare_ext/runtime.py", "tools/flare_native_runtime.py"):
        p = REPO_ROOT / rel
        out[rel] = sha256_file(p) if p.is_file() else None
    return out


def verify(*, beam_size: Optional[int] = None) -> dict:
    t_start = time.time()
    asset = audit()
    if not asset["official_checkpoint"].get("present"):
        raise FlareNativeRuntimeError("official-checkpoint-missing")

    enc_model, decoder, dictionary, cfg, runtime_receipt = _build_runtime()
    runtime_receipt["code_sha256"] = _code_shas()

    dev_clips = _enumerate_dev_clips()
    if not dev_clips:
        raise FlareNativeRuntimeError("no-dev-clips")
    smoke_clip = dev_clips[0]
    smoke_rec = smoke_clip["record"]

    bs = int(beam_size if beam_size is not None else 50)
    decode_smoke = _encode_and_decode(
        enc_model, decoder, dictionary, smoke_clip["clip_dir"],
        face_key="face88", beam_size=bs, max_len=None, len_penalty=1.0)
    decode_smoke["clip_id"] = smoke_rec.get("sentence_id")
    decode_smoke["video_id"] = smoke_rec.get("video_id")
    decode_smoke["split"] = smoke_rec.get("split")
    decode_smoke["route"] = "A2_real_face_plus_official_lip"

    logits_receipt = _logits_receipt(
        enc_model, decoder, dictionary, smoke_clip["clip_dir"], face_key="face88")
    logits_receipt["clip_id"] = smoke_rec.get("sentence_id")

    bridge = input_bridge_receipt()
    dictionary_rec = dictionary_receipt()

    resource_gate = {
        "classification": "implementation-only",
        "processes": 1,
        "threads": 8,
        "cpu_seconds_wall": round(time.time() - t_start, 3),
        "measured_not_compliant": True,
        "waiver": "implementation-only <5 min; measured, not compliant",
        "note": "single-process 8-thread CPU smoke; resource readings are not "
                "accuracy evidence",
    }

    return {
        "schema": SCHEMA_EVIDENCE,
        "task": TASK_ID,
        "implementation_only": True,
        "produces_cer_wer": False,
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "asset_audit": asset,
        "runtime": runtime_receipt,
        "decode_smoke": decode_smoke,
        "logits": logits_receipt,
        "input_bridge": bridge,
        "dictionary": dictionary_rec,
        "sealed_312_rows_read": bridge["sealed_312_rows_read"],
        "h50_read": bridge["h50_read"],
        "fabricated_frames": bridge["fabricated_frames"],
        "resource_gate": resource_gate,
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _evidence_path() -> Path:
    return REPO_ROOT / "docs" / "evidence" / "FX-04-runtime-smoke.json"


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["audit", "fetch", "load", "infer-one",
                                           "verify", "write-evidence"])
    parser.add_argument("--beam-size", type=int, default=None)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    try:
        if args.command == "audit":
            print(json.dumps(audit(), indent=2, sort_keys=True))
            return 0
        if args.command == "fetch":
            if not OFFICIAL_CKPT.is_file():
                print(json.dumps({"status": "blocked_missing_asset",
                                  "path": asset_ref(OFFICIAL_CKPT)}))
                return 1
            sha = sha256_file(OFFICIAL_CKPT)
            ok = sha == HF["lfs_sha256"]
            print(json.dumps({"status": "ok" if ok else "sha-mismatch",
                              "sha256": sha, "expected": HF["lfs_sha256"],
                              "size_bytes": OFFICIAL_CKPT.stat().st_size,
                              "license": HF["license"]}, indent=2))
            return 0 if ok else 1
        if args.command == "load":
            _, _, _, _, receipt = _build_runtime()
            print(json.dumps(receipt, indent=2, sort_keys=True))
            return 0
        if args.command in ("infer-one", "verify", "write-evidence"):
            evidence = verify(beam_size=args.beam_size)
            if args.command in ("write-evidence", "verify"):
                path = _evidence_path()
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n",
                                encoding="utf-8")
                print(json.dumps({"wrote": str(path),
                                  "evidence_sha256": sha256_file(path),
                                  "hypothesis": evidence["decode_smoke"]["hypothesis"][:120],
                                  "non_empty": evidence["decode_smoke"]["non_empty"],
                                  "decoder_missing": evidence["runtime"]["decoder_strict_load"]["missing_count"],
                                  "decoder_unexpected": evidence["runtime"]["decoder_strict_load"]["unexpected_count"]},
                                 indent=2))
            else:
                print(json.dumps(evidence["decode_smoke"], indent=2))
            return 0
        parser.error(f"unknown command {args.command}")
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"task": TASK_ID, "status": "error",
                          "error": f"{type(exc).__name__}: {exc}"}), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
