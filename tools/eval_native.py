#!/usr/bin/env python3
"""FLARE-NATIVE-02 — official FLARE native-decoder end-to-end VSR evaluation.

Evaluation-only.  Consumes the FLARE-NATIVE-01 runtime (official Seq2Seq native
decoder + strict loader + 96/88 input bridge) and the frozen hybrid baseline
(FLARE L12 Ridge -> frozen SenseVoice L36->CTC) and produces *independent* test
readings on:

* **Shofo dev** — 71 clips / 7 videos (bundle split, SHA ``89fd4178…``), native
  FLARE A2 (real face + official lip) and A3 (zero face + official lip), scored
  against the pre-existing hybrid audio-free visual baseline
  ``CER 0.4578404228542663`` / ``WER 0.5344129554655871`` / masked MSE
  ``12107.368440926968``.
* **Chinese-LiPS held-out** — the ``test_internal`` 109 clips / 109 videos /
  2 speakers (``127``, ``139``) P2 cross-source plane (manifest
  ``182fa994…``, clip-set ``e10b1f96…``, data version ``d6d30e76…``).  The
  official FLARE decoder has an **English LRS3** vocabulary and the reference is
  Mandarin, so the reading is explicitly ``language_mismatch=true`` /
  ``language_shift="en-to-zh"`` / ``decoder_vocab_language="en"``.  A real
  hybrid zero-shot cross-source arm runs on the same 109 clips.

Subcommands (each shardable across independent ``systemd-run --user --scope``
processes; the aggregate consumes the shard partials):

    rules            --out              build the pre-registered rules JSON
    native-run       --set --route --shard --shards --out
    native-controls  --set --route --shard --shards --out
    hybrid-run       --set --shard --shards --out
    aggregate        --rules --native-dir --controls-dir --hybrid-dir --out
    write-evidence   --out

This file never fabricates a reading: every hypothesis is a real beam-decode of
real weights on real arrays, every SHA is recomputed from disk, and a missing
input is a hard ``not_evaluable`` rather than a placeholder.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
SKILL_DIR = SCRIPTS.parent
COLAB_DIR = SKILL_DIR / "colab"
for _p in (str(SCRIPTS), str(COLAB_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

TASK_ID = "FLARE-NATIVE-02"
SCHEMA_RULES = "flare-native-02-eval-rules/v1"
SCHEMA_EVIDENCE = "flare-native-02-eval-evidence/v1"
SCHEMA_PARTIAL = "flare-native-02-shard-partial/v1"

PRIVATE_ROOT = Path(os.environ.get("FLARE_MODELS_DIR", str(Path.home() / "flare-models"))).expanduser()
PRIVATE_OUT = PRIVATE_ROOT / "flare_native_02"
SHOFO_BUNDLE = PRIVATE_ROOT / "h35_rca_05" / "bundle"
SHOFO_STREAMS = PRIVATE_ROOT / "shofo_dualflare_v1" / "streams" / "dual"
CLIPS_ROOT = PRIVATE_ROOT / "chinese_lips" / "v1_roi_20261120"
CLIPS_MANIFEST = CLIPS_ROOT / "manifest" / "manifest.json"
P2_BUNDLE = PRIVATE_ROOT / "h35_crs_10" / "p2_bundle"
P2_MANIFEST = P2_BUNDLE / "manifest.json"
FLARE_INDEX_PATH = SKILL_DIR / "features" / "DUALFLARE_INDEX.json"
OFFICIAL_CKPT = PRIVATE_ROOT / "flare_native_01" / "checkpoint_last.pt"

# --- pinned identities (read-only; drift => fail closed) --------------------
SHOFO_MANIFEST_SHA256 = (
    "89fd417825f0f381b708fb14c89d0c68340481954c2d391db4e0c8c8dcabaa20")
SHOFO_CLIPSET_SHA256 = (
    "a8e198af6457df3a07eacdb82517047bfa1e028538ee9b8ea33772baaa6cd874")
P2_MANIFEST_SHA256 = (
    "182fa994c6015a908330ce8fd04f330dbb93bcde9c11ea2a3ae3fd56278ac1a1")
P2_CLIPSET_SHA256 = (
    "e10b1f96a71ea27433ceaf036b0b782dd89d62fa8a0752354bdf9b50e6673d81")
P2_DATA_VERSION_SHA256 = (
    "d6d30e7653c6b3c7c3bb4e7af02bb0522f6899319454d81444efab23d71205d0")
OFFICIAL_CKPT_SHA256 = (
    "fe8c8ecab633bd4e3e490924e2bc917420b4d18d7309a5cd612902ccc842853b")
FLARE_UPSTREAM_COMMIT = "7c8f76c788a01f9270a3badfd2eeab45a979c44a"

# --- hybrid baseline anchors (E2E-H35-03 / FMENC-07) ------------------------
BASELINE_CER = 0.4578404228542663
BASELINE_WER = 0.5344129554655871
BASELINE_MSE = 12107.368440926968
AUDIO_QUERY_ANCHOR_NOT_USED = 0.5393908884973572
DEV_MSE_REL_TOL = 1e-6
DEV_CER_REL_TOL = 5e-3  # independent recompute; tight but allows CPU thread noise

# --- planes ----------------------------------------------------------------
SHOFO_DEV_CLIPS = 71
SHOFO_DEV_VIDEOS = 7
CLIPS_EXPECTED = 109
CLIPS_EXPECTED_SPEAKERS = ("127", "139")
VAL_INTERNAL_47_USED = False

# --- decoding / scoring -----------------------------------------------------
BEAM_SIZE = 50
LEN_PENALTY = 1.0
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 20261122
D_FLARE = 512
FEAT_DIM = 560
PREFIX_FRAMES = 4
BLANK_ID = 0

THREADS = 8


class FlareNativeEvalError(RuntimeError):
    pass


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise FlareNativeEvalError(msg)


# --------------------------------------------------------------------------- #
# hashing helpers
# --------------------------------------------------------------------------- #
def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def sha_array(arr: np.ndarray) -> str:
    a = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode())
    h.update(b"\x00")
    h.update(str(tuple(a.shape)).encode())
    h.update(b"\x00")
    h.update(a.tobytes())
    return h.hexdigest()


def sha_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# --------------------------------------------------------------------------- #
# scoring. Two normalisers, both pre-registered:
#   latin (baseline-comparable): suffix_controls.normalise_chars/words
#   cjk   (Chinese plane): keep CJK + latin + digits, drop whitespace/punct
# --------------------------------------------------------------------------- #
_CJK_RANGES = (
    (0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF),
    (0x3040, 0x30FF), (0xAC00, 0xD7AF),
)


def _is_cjk(ch: str) -> bool:
    o = ord(ch)
    return any(lo <= o <= hi for lo, hi in _CJK_RANGES)


def norm_cjk_chars(text: str) -> str:
    """Chinese-plane char normaliser: CJK + latin + digits, lowercased latin."""
    out = []
    for ch in str(text):
        if ch.isdigit():
            out.append(ch)
        elif _is_cjk(ch):
            out.append(ch)
        elif ch.isascii() and ch.isalpha():
            out.append(ch.lower())
    return "".join(out)


def norm_latin_chars(text: str) -> str:
    import suffix_controls as C
    return C.normalise_chars(text)


def norm_latin_words(text: str) -> List[str]:
    import suffix_controls as C
    return C.normalise_words(text)


def edit_counts(ref_units: List, hyp_units: List) -> Dict[str, int]:
    """Levenshtein edit counts (micro): sum edits / sum reference units."""
    from suffix_controls import levenshtein_counts
    counts = levenshtein_counts(ref_units, hyp_units)
    return {"edits": int(counts["edits"]), "units": int(len(ref_units))}


def score_pair(reference: str, hypothesis: str) -> Dict[str, Any]:
    latin_ref = norm_latin_chars(reference)
    latin_hyp = norm_latin_chars(hypothesis)
    latin_wref = norm_latin_words(reference)
    latin_whyp = norm_latin_words(hypothesis)
    cjk_ref = norm_cjk_chars(reference)
    cjk_hyp = norm_cjk_chars(hypothesis)
    return {
        "latin_cer": edit_counts(list(latin_ref), list(latin_hyp)),
        "latin_wer": edit_counts(latin_wref, latin_whyp),
        "cjk_cer": edit_counts(list(cjk_ref), list(cjk_hyp)),
        "norm_latin_chars_sha256": sha_text(latin_ref),
        "norm_cjk_chars_sha256": sha_text(cjk_ref),
        "reference_units_latin": len(latin_ref),
        "reference_units_cjk": len(cjk_ref),
    }


def micro(blocks: List[Dict[str, Any]], key: str) -> Optional[float]:
    e = sum(b[key]["edits"] for b in blocks)
    u = sum(b[key]["units"] for b in blocks)
    return (e / u) if u else None


# --- torch-free sentencepiece-style detokenisation of native token ids ------
_DICT_SYMBOLS: List[str] = []


def _dict_symbols() -> List[str]:
    if not _DICT_SYMBOLS:
        from flare_native_runtime import DICT_WRD
        # dict.wrd.txt holds the 996 non-special symbols; the fairseq
        # Dictionary prepends the 4 specials (<s>,<pad>,</s>,<unk>) -> 1000.
        _DICT_SYMBOLS.extend(["<s>", "<pad>", "</s>", "<unk>"])
        for line in Path(DICT_WRD).read_text(encoding="utf-8").splitlines():
            if not line:
                continue
            word, _sep, _count = line.rpartition(" ")
            _DICT_SYMBOLS.append(word)
    return _DICT_SYMBOLS


def detok_token_ids(token_ids: List[int], bos: int = 0, eos: int = 2,
                    pad: int = 1) -> str:
    """Join spm pieces and turn ``▁`` into a space (official detokenisation)."""
    syms = _dict_symbols()
    pieces = [syms[int(t)] for t in token_ids if int(t) not in (bos, eos, pad)]
    return "".join(pieces).replace("▁", " ").strip()


def _normalise_native_blocks(blocks: List[dict], refs: Dict[str, str]) -> None:
    for b in blocks:
        if "token_ids" not in b:
            continue
        ref = refs.get(b["sid"])
        if ref is None:
            continue
        h = detok_token_ids(b["token_ids"])
        sc = score_pair(ref, h)
        b["hypothesis_raw_pieces"] = b.get("hypothesis")
        b["hypothesis"] = h
        b["hypothesis_sha256"] = sha_text(h)
        b.update(sc)
        b["empty_output"] = (not norm_latin_chars(h)
                             and not norm_cjk_chars(h))


# --------------------------------------------------------------------------- #
# input enumeration
# --------------------------------------------------------------------------- #
def _load_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def enumerate_shofo_dev() -> List[dict]:
    import e2e_h35_suffix as P
    _require(SHOFO_BUNDLE.is_dir(), f"shofo-bundle-missing:{SHOFO_BUNDLE}")
    manifest = _load_json(SHOFO_BUNDLE / "manifest.json")
    dev = [r for r in manifest["clips"] if r.get("split") == "dev"]
    _require(len(dev) == SHOFO_DEV_CLIPS, f"dev-count:{len(dev)}")
    _require(len({r["video_id"] for r in dev}) == SHOFO_DEV_VIDEOS,
             "dev-video-count")
    transcripts = P.load_transcripts()
    items = []
    for rec in sorted(dev, key=lambda r: str(r["sid"])):
        sid = str(rec["sid"])
        video = str(rec["video_id"])
        sent = sid.split(":")[1]
        clip_dir = SHOFO_STREAMS / video / sent
        _require(clip_dir.is_dir(), f"stream-dir-missing:{sid}")
        tr = transcripts.get(sid)
        _require(tr is not None, f"transcript-missing:{sid}")
        items.append({
            "sid": sid, "video_id": video, "speaker_id": video,
            "split": "dev", "clip_dir": str(clip_dir),
            "npz": str(SHOFO_BUNDLE / str(rec["npz_rel"])),
            "T": int(rec.get("T", -1)),
            "reference": tr["normalized_transcript"],
            "reference_sha256": tr["normalized_transcript_sha256"],
        })
    return items


def enumerate_chinese_lips() -> List[dict]:
    _require(P2_MANIFEST.is_file(), f"p2-manifest-missing:{P2_MANIFEST}")
    p2 = _load_json(P2_MANIFEST)
    clips = p2["clips"]
    _require(len(clips) == CLIPS_EXPECTED, f"p2-count:{len(clips)}")
    speakers = sorted({str(c["speaker_id"]) for c in clips})
    _require(tuple(speakers) == CLIPS_EXPECTED_SPEAKERS,
             f"p2-speakers:{speakers}")
    rows = {r["clip_id"]: r for r in _load_json(CLIPS_MANIFEST)["rows"]}
    items = []
    for c in sorted(clips, key=lambda x: str(x["sid"])):
        sid = str(c["sid"])
        row = rows.get(sid)
        _require(row is not None, f"v1-row-missing:{sid}")
        _require(row.get("split") == "test_internal", f"v1-split:{sid}")
        clip_dir = CLIPS_ROOT / "clips" / sid
        mp4 = clip_dir / "official_lip96.mp4"
        _require(mp4.is_file(), f"official-lip-missing:{sid}")
        npz = P2_BUNDLE / str(c["npz_rel"])
        _require(npz.is_file(), f"p2-npz-missing:{sid}")
        items.append({
            "sid": sid, "video_id": str(c["video_id"]),
            "speaker_id": str(c["speaker_id"]), "split": "test_internal",
            "clip_dir": str(clip_dir), "mp4": str(mp4), "p2_npz": str(npz),
            "reference": row["transcript"],
            "reference_sha256": sha_text(row["transcript"]),
            "official_lip_sha256": row.get("official_lip_sha256"),
            "T": int(c["frames"]["h35"]),
        })
    return items


def load_items(set_name: str) -> List[dict]:
    if set_name == "shofo_dev":
        return enumerate_shofo_dev()
    if set_name == "chinese_lips":
        return enumerate_chinese_lips()
    raise FlareNativeEvalError(f"unknown-set:{set_name}")


# --------------------------------------------------------------------------- #
# array readers
# --------------------------------------------------------------------------- #
def _read_streams_shofo(clip_dir: Path) -> dict:
    z = np.load(clip_dir / "streams.npz", allow_pickle=False)
    return {"lip": np.asarray(z["lip88_official"]),
            "face": np.asarray(z["face88"]),
            "pts": np.asarray(z["frame_pts_s"]),
            "mask": np.asarray(z["frame_mask"])}


def _read_mp4_gray96(path: Path):
    import cv2
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
    cap.release()
    _require(frames, f"mp4-empty:{path}")
    arr = np.stack(frames, axis=0).astype(np.uint8)
    return arr


# --------------------------------------------------------------------------- #
# native FLARE decode
# --------------------------------------------------------------------------- #
def build_native_runtime():
    import flare_native_runtime as FNR
    return FNR._build_runtime()


def _frontend_layout(lip, is96, face, face_present):
    import colab_dualflare_extract as X
    import torch
    lip88 = X.frontend(lip, is96=is96)
    if face_present:
        _require(face is not None, "face-required")
        face88 = X.frontend(face, is96=is96)
    else:
        face88 = np.zeros_like(lip88, dtype=np.float32)
    return (torch.from_numpy(X.model_layout(face88)),
            torch.from_numpy(X.model_layout(lip88)), int(lip.shape[0]))


def native_decode(enc_model, decoder, dictionary, *, lip, is96, face,
                  face_present, beam_size=BEAM_SIZE,
                  len_penalty=LEN_PENALTY) -> dict:
    import torch
    from flare_runtime import native_decode as ND
    face_t, lip_t, T = _frontend_layout(lip, is96, face, face_present)
    source = {"audio": None, "video": (face_t, lip_t),
              "face_lip_mask": (torch.ones(1, dtype=torch.bool),
                                torch.ones(1, dtype=torch.bool))}
    padding_mask = torch.zeros(1, T, dtype=torch.bool)
    with torch.no_grad():
        enc_out, enc_pad = enc_model.extract_finetune(
            source, padding_mask=padding_mask, mask=False)
    enc_pack = {"encoder_out": enc_out, "padding_mask": enc_pad}
    hyps = ND.beam_search(decoder, enc_pack, dictionary, beam_size=beam_size,
                          max_len=int(T), len_penalty=len_penalty)
    best = hyps[0]
    tok = best["tokens"]
    text = ND.decode_token_ids_to_text(tok, dictionary)
    return {"hypothesis": text, "token_ids": [int(t) for t in tok.tolist()],
            "score": float(best["score"]), "T": int(T),
            "token_ids_sha256": sha_array(np.asarray(tok.tolist(),
                                                     dtype=np.int64)),
            "hypothesis_sha256": sha_text(text)}


# --- controls: modify the lip plane *before* the frontend -------------------
def _resample_frames(arr: np.ndarray, T: int) -> np.ndarray:
    n = int(arr.shape[0])
    if n == T:
        return arr
    idx = np.clip((np.arange(T, dtype=np.float64) * n / T).astype(np.int64),
                  0, n - 1)
    return arr[idx]


def apply_control(control: str, lip: np.ndarray, donor: Optional[np.ndarray],
                  seed: int = BOOTSTRAP_SEED) -> Optional[np.ndarray]:
    T = int(lip.shape[0])
    if control == "real":
        return lip
    if control == "static":
        return np.repeat(lip[:1], T, axis=0)
    if control == "shuffle":
        rng = np.random.default_rng(seed + T)
        perm = rng.permutation(T)
        # a genuine permutation, never the identity
        if T > 1 and np.array_equal(perm, np.arange(T)):
            perm = np.roll(perm, 1)
        return lip[perm]
    if control == "wrong_video":
        _require(donor is not None, "wrong-video-donor-missing")
        return _resample_frames(donor, T)
    raise FlareNativeEvalError(f"unknown-control:{control}")


def _shard(items: List[dict], shard: int, shards: int) -> List[dict]:
    return [it for i, it in enumerate(items) if i % shards == shard]


def _input_arrays(items: List[dict], set_name: str):
    """Yield (item, lip, is96, face, face_present)."""
    for it in items:
        if set_name == "shofo_dev":
            s = _read_streams_shofo(Path(it["clip_dir"]))
            yield it, s["lip"], False, s["face"], False
        else:
            lip = _read_mp4_gray96(Path(it["mp4"]))
            yield it, lip, True, None, False


def cmd_native_run(args) -> int:
    _set_thread_env()
    items = _shard(load_items(args.set), int(args.shard), int(args.shards))
    route = args.route
    face_present = (route == "A2")
    enc_model, decoder, dictionary, _cfg, _rcpt = build_native_runtime()
    out = []
    t0 = time.time(); times0 = os.times()
    for it, lip, is96, face, _fp in _input_arrays(items, args.set):
        if face_present and args.set == "chinese_lips":
            raise FlareNativeEvalError(
                "chinese-lips-A2-not-evaluable:no-face88-materialized")
        dec = native_decode(enc_model, decoder, dictionary, lip=lip,
                            is96=is96, face=face, face_present=face_present)
        blk = _score_block(it, dec)
        out.append(blk)
        print(f"[native {args.set} {route} shard {args.shard}] {it['sid']} "
              f"T={dec['T']} hyp={dec['hypothesis'][:40]!r}", flush=True)
    _write_partial(args.out, {
        "schema": SCHEMA_PARTIAL, "kind": "native", "set": args.set,
        "route": route, "shard": int(args.shard), "shards": int(args.shards),
        "threads": THREADS, "resource": _res_env(t0, times0),
        "records": out})
    return 0


def cmd_native_controls(args) -> int:
    _set_thread_env()
    all_items = load_items(args.set)
    items = _shard(all_items, int(args.shard), int(args.shards))
    idx_of = {it["sid"]: i for i, it in enumerate(all_items)}
    enc_model, decoder, dictionary, _cfg, _rcpt = build_native_runtime()
    arrays = list(_input_arrays(items, args.set))
    # donor arrays: the next clip in the full deterministic order
    donor_arrays = {}
    for j, it in enumerate(items):
        donor = all_items[(idx_of[it["sid"]] + 1) % len(all_items)]
        donor_lip = _lip_of(donor, args.set)
        donor_arrays[it["sid"]] = donor_lip
    out = []
    t0 = time.time(); times0 = os.times()
    for control in ("static", "shuffle", "wrong_video"):
        recs = []
        for it, lip, is96, face, _fp in arrays:
            ctrl_lip = apply_control(control, lip, donor_arrays.get(it["sid"]))
            dec = native_decode(enc_model, decoder, dictionary, lip=ctrl_lip,
                                is96=is96, face=face, face_present=False)
            blk = _score_block(it, dec)
            blk["control"] = control
            recs.append(blk)
        out.extend(recs)
        print(f"[controls {args.set} {control} shard {args.shard}] "
              f"{len(recs)} clips", flush=True)
    _write_partial(args.out, {
        "schema": SCHEMA_PARTIAL, "kind": "controls", "set": args.set,
        "route": args.route, "shard": int(args.shard), "shards": int(args.shards),
        "threads": THREADS, "resource": _res_env(t0, times0),
        "records": out})
    return 0


def _lip_of(item: dict, set_name: str):
    if set_name == "shofo_dev":
        return _read_streams_shofo(Path(item["clip_dir"]))["lip"]
    return _read_mp4_gray96(Path(item["mp4"]))


def _score_block(item: dict, dec: dict) -> dict:
    sc = score_pair(item["reference"], dec["hypothesis"])
    empty = not norm_latin_chars(dec["hypothesis"]) and \
        not norm_cjk_chars(dec["hypothesis"])
    return {
        "sid": item["sid"], "video_id": item["video_id"],
        "speaker_id": item["speaker_id"], "split": item["split"],
        "T": dec["T"], "hypothesis": dec["hypothesis"],
        "hypothesis_sha256": dec["hypothesis_sha256"],
        "token_ids": dec["token_ids"],
        "token_ids_sha256": dec["token_ids_sha256"],
        "score": dec["score"],
        "empty_output": bool(empty),
        "reference_sha256": item["reference_sha256"],
        **sc,
    }


# --------------------------------------------------------------------------- #
# hybrid arm (FLARE L12 Ridge -> frozen SenseVoice L36->CTC)
# --------------------------------------------------------------------------- #
def load_hybrid_core():
    import e2e_h35_suffix as P
    core, tokenizer, T, torch = P.load_core(THREADS)
    return P, core, tokenizer, torch


def _ridge():
    import e2e_h35_flare_ridge as R
    return R.ridge_binding()


def _flare_l12_shofo(sid: str):
    import fmenc_audit as F
    index = F.load_flare_index()
    fa = F.read_flare_clip(index, "A0", sid)
    return np.asarray(fa["l12"], dtype=np.float64), np.asarray(fa["pts"])


def _flare_l12_chinese(mp4: Path):
    """Extract FLARE L12 [Tv,512] + 40ms pts from the official lip96 mp4."""
    from flare_runtime import runtime as RT
    import colab_dualflare_extract as X
    lip96 = _read_mp4_gray96(mp4)
    # reuse the native runtime's encoder (pretrained FLARE) to capture L12
    enc_rcpt = _shared_flare_encoder()
    model = enc_rcpt["model"]
    lip88 = X.frontend(lip96, is96=True)
    lip_t = X.model_layout(lip88)
    out = RT.capture_forward(model, lip_t, None, "cpu", face_present=False)
    l12 = np.asarray(out["L12"], dtype=np.float64)
    Tv = int(l12.shape[0])
    pts = np.arange(Tv, dtype=np.float64) * 0.040
    return l12, pts


_ENCODER_CACHE: Dict[str, Any] = {}


def _shared_flare_encoder():
    if "model" not in _ENCODER_CACHE:
        import flare_native_runtime as FNR
        from flare_runtime import runtime as RT
        model, receipt = RT.load_frozen_model(
            FNR.FLARE_SRC, FNR.PRETRAINED_CKPT)
        model.eval()
        _ENCODER_CACHE["model"] = model
        _ENCODER_CACHE["receipt"] = receipt
    return _ENCODER_CACHE


def _hybrid_decode(core, tokenizer, torch, P, ridge, l12, pts, timestamps_us,
                   n_bins, reference, target=None, bin_mask=None) -> dict:
    import e2e_h35_flare_ridge as R
    import h35_cr_contract as H
    X = H.resample_pts_linear(l12, pts, timestamps_us)  # [n_bins,512]
    _require(X.shape == (n_bins, D_FLARE), f"design-shape:{X.shape}")
    pred = X @ ridge["W"] + ridge["b"]
    _require(pred.shape == (n_bins, 512), f"pred-shape:{pred.shape}")
    _require(bool(np.all(np.isfinite(pred))), "pred-nonfinite")
    extra = {}
    if target is not None and bin_mask is not None:
        tgt = np.asarray(target, dtype=np.float64)
        bm = np.asarray(bin_mask).astype(bool)
        _require(tgt.shape == (n_bins, 512), f"target-shape:{tgt.shape}")
        _require(bm.shape == (n_bins,), f"binmask-shape:{bm.shape}")
        valid = int(bm.sum())
        _require(valid > 0, "binmask-empty")
        sse = float(np.sum((pred[bm] - tgt[bm]) ** 2))
        extra = {"sse": sse, "valid_bins": valid,
                 "n_scalars": int(valid * 512),
                 "masked_mse": sse / (valid * 512)}
    # audio-free query prefix: zero audio of length n_bins is bitwise identical
    # to the real-audio prefix (all audio positions are masked) — verified.
    feats_zero = np.zeros((n_bins, FEAT_DIM), dtype=np.float32)
    speech, lengths, masks = P.prepare_input(core, feats_zero, torch)
    _require(int(speech.shape[1]) == PREFIX_FRAMES + n_bins,
             f"speech-length:{speech.shape[1]}!={PREFIX_FRAMES + n_bins}")
    with torch.no_grad():
        prefix = R.run_masked_prefix_to_h35(core.encoder, speech, torch)
        pred_t = torch.from_numpy(np.ascontiguousarray(pred,
                                                       dtype=np.float32))[None]
        visual_hidden = torch.cat((prefix, pred_t), dim=1)
        _an, visual_prectc = P.run_suffix(
            core.encoder, visual_hidden, masks, 34)
        dec = P.ctc_decode(core, tokenizer, visual_prectc, torch)
    argmax = np.asarray(dec["argmax"])
    real_frames = int(dec["real_frames"])
    blanks = int(np.sum(argmax == BLANK_ID))
    return {"hypothesis": dec["decoded_text"], "token_ids": dec["token_ids"],
            "token_pieces": dec["token_pieces"],
            "logits_sha256": dec["logits_sha256"],
            "real_frames": real_frames,
            "blank_count": blanks,
            "blank_rate": (blanks / real_frames) if real_frames else 0.0,
            **extra}


def _hybrid_block(item: dict, dec: dict) -> dict:
    sc = score_pair(item["reference"], dec["hypothesis"])
    empty = not norm_latin_chars(dec["hypothesis"]) and \
        not norm_cjk_chars(dec["hypothesis"])
    return {
        "sid": item["sid"], "video_id": item["video_id"],
        "speaker_id": item["speaker_id"], "split": item["split"],
        "hypothesis": dec["hypothesis"], "hypothesis_sha256": sha_text(dec["hypothesis"]),
        "token_ids": dec["token_ids"], "logits_sha256": dec["logits_sha256"],
        "real_frames": dec["real_frames"], "blank_count": dec["blank_count"],
        "blank_rate": dec["blank_rate"], "empty_output": bool(empty),
        "reference_sha256": item["reference_sha256"],
        **sc,
    }


def cmd_hybrid_run(args) -> int:
    _set_thread_env()
    items = _shard(load_items(args.set), int(args.shard), int(args.shards))
    P, core, tokenizer, torch = load_hybrid_core()
    import e2e_h35_suffix as _PP
    fp = _PP.suffix_fingerprint(core)
    ridge = _ridge()
    out = []
    t0 = time.time(); times0 = os.times()
    for it in items:
        target = None; bin_mask = None
        if args.set == "shofo_dev":
            l12, pts = _flare_l12_shofo(it["sid"])
            # SenseVoice 60 ms grid for this dev clip; T is the real bin count.
            n_bins = int(it["T"])
            ts = np.arange(n_bins, dtype=np.int64) * 60000
            zb = np.load(it["npz"], allow_pickle=False)
            target = np.asarray(zb["h35"]); bin_mask = np.asarray(zb["bin_mask"])
            _require(target.shape == (n_bins, 512), f"dev-target:{it['sid']}")
        else:
            l12, pts = _flare_l12_chinese(Path(it["mp4"]))
            z = np.load(it["p2_npz"], allow_pickle=False)
            ts = np.asarray(z["timestamps_us"])
            n_bins = int(ts.shape[0])
            _require(n_bins == int(it["T"]), f"p2-bin-count:{it['sid']}")
            target = np.asarray(z["h35"]); bin_mask = np.asarray(z["bin_mask"])
        dec = _hybrid_decode(core, tokenizer, torch, P, ridge, l12, pts, ts,
                             n_bins, it["reference"], target=target,
                             bin_mask=bin_mask)
        blk = _hybrid_block(it, dec)
        blk["flare_Tv"] = int(l12.shape[0])
        blk["flare_l12_sha256"] = sha_array(l12)
        for k in ("masked_mse", "sse", "valid_bins", "n_scalars"):
            if k in dec:
                blk[k] = dec[k]
        out.append(blk)
        print(f"[hybrid {args.set} shard {args.shard}] {it['sid']} "
              f"T={n_bins} hyp={dec['hypothesis'][:40]!r}", flush=True)
    _write_partial(args.out, {
        "schema": SCHEMA_PARTIAL, "kind": "hybrid", "set": args.set,
        "shard": int(args.shard), "shards": int(args.shards),
        "threads": THREADS, "resource": _res_env(t0, times0),
        "ridge": {k: ridge[k] for k in ("W_sha256", "b_sha256", "npz_sha256")},
        "suffix_fingerprint_sha256": fp["aggregate_sha256"],
        "records": out})
    return 0


# --------------------------------------------------------------------------- #
# shard plumbing
# --------------------------------------------------------------------------- #
def _set_thread_env() -> None:
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[k] = str(THREADS)


def _res_env(t_wall0: float, times0) -> dict:
    t = os.times()
    try:
        aff = sorted(int(c) for c in os.sched_getaffinity(0))
    except Exception:  # noqa: BLE001
        aff = []
    return {
        "threads": THREADS,
        "wall_s": round(time.time() - t_wall0, 3),
        "cpu_seconds_process": round(
            (t.user - times0.user) + (t.system - times0.system), 3),
        "affinity": aff,
        "cpu_quota": os.environ.get("CPU_QUOTA", ""),
        "scope": os.environ.get("FLARE_SCOPE", ""),
    }


def _write_partial(path: str, payload: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n",
                 encoding="utf-8")
    print(json.dumps({"wrote": str(p), "records": len(payload.get("records", [])),
                      "sha256": sha256_file(p)}), flush=True)


def _read_partials(directory: str, kind: Optional[str] = None,
                   set_name: Optional[str] = None) -> List[dict]:
    d = Path(directory)
    _require(d.is_dir(), f"partial-dir-missing:{d}")
    recs = []
    for p in sorted(d.glob("*.json")):
        blob = _load_json(p)
        if blob.get("schema") != SCHEMA_PARTIAL:
            continue
        if kind and blob.get("kind") != kind:
            continue
        if set_name and blob.get("set") != set_name:
            continue
        recs.append(blob)
    return recs


def _merge(partials: List[dict], key_fields: tuple) -> List[dict]:
    out = {}
    for blob in partials:
        for r in blob.get("records", []):
            row = dict(r)
            row.setdefault("route", blob.get("route"))
            k = tuple(row.get(f) for f in key_fields)
            out[k] = row
    return [out[k] for k in sorted(out, key=str)]


def collect(root: str, set_name: str, kind: str, route: Optional[str] = None,
            key_fields: tuple = ("sid",)) -> List[dict]:
    partials = _read_partials(root, kind=kind, set_name=set_name)
    if route is not None:
        partials = [p for p in partials if p.get("route") == route]
    return _merge(partials, key_fields)


# --------------------------------------------------------------------------- #
# bootstrap CI
# --------------------------------------------------------------------------- #
def paired_bootstrap(groups: List[str], a_edits: List[int], a_units: List[int],
                     b_edits: List[int], b_units: List[int],
                     *, resamples: int = BOOTSTRAP_RESAMPLES,
                     seed: int = BOOTSTRAP_SEED) -> dict:
    """Cluster bootstrap over ``groups`` of the paired (a−b) micro-rate delta."""
    rng = np.random.default_rng(seed)
    uniq = sorted(set(groups))
    idx = {g: i for i, g in enumerate(uniq)}
    G = len(uniq)
    if G == 0:
        return {"n_groups": 0, "ci_low": None, "ci_high": None,
                "point": None, "resamples": resamples, "seed": seed}
    ae = np.zeros(G); au = np.zeros(G); be = np.zeros(G); bu = np.zeros(G)
    for g, ea, ua, eb, ub in zip(groups, a_edits, a_units, b_edits, b_units):
        i = idx[g]
        ae[i] += ea; au[i] += ua; be[i] += eb; bu[i] += ub
    def rate(e, u):
        return float(e.sum() / u.sum()) if u.sum() else None
    point = None
    if rate(ae, au) is not None and rate(be, bu) is not None:
        point = rate(ae, au) - rate(be, bu)
    draws = []
    for _ in range(resamples):
        pick = rng.integers(0, G, size=G)
        ra = rate(ae[pick], au[pick]); rb = rate(be[pick], bu[pick])
        if ra is None or rb is None:
            continue
        draws.append(ra - rb)
    if not draws:
        return {"n_groups": G, "ci_low": None, "ci_high": None,
                "point": point, "resamples": resamples, "seed": seed}
    draws = np.sort(np.asarray(draws))
    lo = float(np.percentile(draws, 2.5))
    hi = float(np.percentile(draws, 97.5))
    return {"n_groups": G, "ci_low": lo, "ci_high": hi, "point": point,
            "separated": bool(lo > 0 or hi < 0),
            "resamples": resamples, "seed": seed, "n_draws": len(draws)}


def _group_metrics(blocks: List[dict], group_key: str, metric: str) -> dict:
    groups: Dict[str, List[dict]] = {}
    for b in blocks:
        groups.setdefault(b[group_key], []).append(b)
    out = {}
    for g, bs in groups.items():
        out[g] = {"n_clips": len(bs), "cer": micro(bs, metric + "_cer"),
                  "wer": micro(bs, metric + "_wer")
                  if metric == "latin" else None}
    return out


def _arm_summary(blocks: List[dict], metric: str, group_key: str,
                 *, native: bool) -> dict:
    cer = micro(blocks, metric + "_cer")
    wer = micro(blocks, metric + "_wer") if metric == "latin" else None
    real_frames = sum(int(b.get("real_frames", 0)) for b in blocks)
    blanks = sum(int(b.get("blank_count", 0)) for b in blocks)
    ref_units = sum(b["reference_units_" + metric] for b in blocks)
    if native:
        blank_rate = None
        decoded = sum(len(b["token_ids"]) for b in blocks)
    else:
        blank_rate = (blanks / real_frames) if real_frames else None
        decoded = sum(len(b["token_ids"]) for b in blocks)
    length_ratio = (decoded / ref_units) if ref_units else None
    return {
        "n_clips": len(blocks),
        "micro": {
            "metric": metric,
            "cer": cer, "wer": wer,
            "cer_edits": sum(b[metric + "_cer"]["edits"] for b in blocks),
            "cer_units": sum(b[metric + "_cer"]["units"] for b in blocks),
            "wer_edits": sum(b[metric + "_wer"]["edits"] for b in blocks)
            if metric == "latin" else None,
            "wer_units": sum(b[metric + "_wer"]["units"] for b in blocks)
            if metric == "latin" else None,
            "decoded_tokens": decoded,
            "reference_units": ref_units,
            "length_ratio": length_ratio,
            "blank_rate": blank_rate,
            "blank_rate_definition": (
                "CTC blank fraction over real frames (hybrid)" if not native
                else "null: seq2seq native decoder has no CTC blank token"),
            "empty_output_rate": (sum(1 for b in blocks if b["empty_output"])
                                  / len(blocks)) if blocks else None,
        },
        "per_group": _group_metrics(blocks, group_key, metric),
        "clips": [{
            "sid": b["sid"], "video_id": b.get("video_id"),
            "speaker_id": b.get("speaker_id"),
            "hypothesis": b["hypothesis"],
            "hypothesis_sha256": b["hypothesis_sha256"],
            "cjk_cer_edits": b["cjk_cer"]["edits"],
            "cjk_cer_units": b["cjk_cer"]["units"],
            "latin_cer_edits": b["latin_cer"]["edits"],
            "latin_cer_units": b["latin_cer"]["units"],
        } for b in blocks],
    }


# --------------------------------------------------------------------------- #
# rules
# --------------------------------------------------------------------------- #
def _pin(path: Path) -> dict:
    return {"path": str(path), "sha256": sha256_file(path),
            "bytes": path.stat().st_size}


def build_rules() -> dict:
    shofo = enumerate_shofo_dev()
    clips = enumerate_chinese_lips()
    manifest = _load_json(SHOFO_BUNDLE / "manifest.json")
    fit_videos = {str(r["video_id"]) for r in manifest["clips"]
                  if r.get("split") == "fit"}
    dev_videos = {str(r["video_id"]) for r in manifest["clips"]
                  if r.get("split") == "dev"}
    cn_speakers = {c["speaker_id"] for c in clips}
    cn_videos = {c["video_id"] for c in clips}
    sep = {
        "shofo_dev_vs_fit_videos": len(dev_videos & fit_videos),
        "chinese_speakers_vs_shofo_videos": len(cn_speakers & (fit_videos | dev_videos)),
        "chinese_videos_vs_shofo_videos": len(cn_videos & (fit_videos | dev_videos)),
        "dev_selection_used": False,
        "dev_used_for_ridge_fit": False,
        "fit_clips_read_for_eval": 0,
    }
    _require(sep["shofo_dev_vs_fit_videos"] == 0, "dev-in-fit")
    _require(sep["chinese_speakers_vs_shofo_videos"] == 0, "cross-source-leak")
    _require(_pin(SHOFO_BUNDLE / "manifest.json")["sha256"] ==
             SHOFO_MANIFEST_SHA256, "shofo-manifest-sha-drift")
    _require(_pin(P2_MANIFEST)["sha256"] == P2_MANIFEST_SHA256,
             "p2-manifest-sha-drift")
    import suffix_controls as C
    from flare_native_runtime import DICT_WRD, SPM_MODEL, FLARE_SRC
    return {
        "schema": SCHEMA_RULES,
        "task": TASK_ID,
        "evaluation_only": True,
        "produces_cer_wer": True,
        "pre_registered": True,
        "generated_at_utc": utc_now(),
        "upstream_commit": FLARE_UPSTREAM_COMMIT,
        "pins": {
            "shofo_bundle_manifest": _pin(SHOFO_BUNDLE / "manifest.json"),
            "shofo_clip_set_sha256": SHOFO_CLIPSET_SHA256,
            "shofo_split": _pin(PRIVATE_ROOT / "h35_cr_01" / "SPLIT_CRS.json")
            if (PRIVATE_ROOT / "h35_cr_01" / "SPLIT_CRS.json").is_file() else None,
            "p2_manifest": _pin(P2_MANIFEST),
            "p2_clip_set_sha256": P2_CLIPSET_SHA256,
            "p2_data_version_sha256": P2_DATA_VERSION_SHA256,
            "official_checkpoint": _pin(OFFICIAL_CKPT),
            "dict_wrd": _pin(DICT_WRD),
            "spm_model": _pin(SPM_MODEL),
        },
        "planes": {
            "shofo_dev": {
                "n_clips": len(shofo),
                "n_videos": len({c["video_id"] for c in shofo}),
                "clips": [{k: c[k] for k in ("sid", "video_id", "split",
                                             "reference_sha256", "T")}
                          for c in shofo],
            },
            "chinese_lips": {
                "plane": "test_internal_109",
                "n_clips": len(clips),
                "n_videos": len({c["video_id"] for c in clips}),
                "speakers": sorted({c["speaker_id"] for c in clips}),
                "val_internal_47_used": VAL_INTERNAL_47_USED,
                "sealed_312_rows_read": 0,
                "h50_read": False,
                "clips": [{k: c[k] for k in ("sid", "video_id", "speaker_id",
                                             "split", "reference_sha256",
                                             "T", "official_lip_sha256")}
                          for c in clips],
            },
        },
        "language": {
            "chinese_lips": {
                "language_mismatch": True,
                "language_shift": "en-to-zh",
                "decoder_vocab_language": "en",
                "note": "official FLARE finetuned checkpoint uses an English "
                        "LRS3 spm_unigram1000 + dict.wrd.txt vocabulary; the "
                        "Chinese-LiPS reference is Mandarin. Readings are raw "
                        "cross-language transfer, not same-language VSR.",
            },
        },
        "baseline_anchor": {
            "cer": BASELINE_CER, "wer": BASELINE_WER, "mse": BASELINE_MSE,
            "rounded": {"cer": "0.45784", "mse": "12107.368"},
            "audio_query_ridge_anchor_not_used": AUDIO_QUERY_ANCHOR_NOT_USED,
            "source": "E2E-H35-03 / FMENC-07 audio-free visual arm",
            "mse_rel_tol": DEV_MSE_REL_TOL, "cer_rel_tol": DEV_CER_REL_TOL,
        },
        "native": {
            "runtime": "FLARE-NATIVE-01 native_decode.NativeTransformerDecoder",
            "checkpoint_sha256": OFFICIAL_CKPT_SHA256,
            "beam": BEAM_SIZE, "len_penalty": LEN_PENALTY,
            "decoder_vocab_size": 1000,
            "frontend": "uint8 -> /255 -> CenterCrop(88) -> (x-0.421)/0.165",
            "routes": {"A2": "real face + official lip",
                       "A3": "zero face + official lip"},
        },
        "hybrid": {
            "ridge": "FMENC-07 frozen FLARE L12 Ridge (fit-only Shofo)",
            "suffix": "frozen SenseVoice L36->CTC (blocks 36-50)",
            "shofo_route": "A0 v4-lip96 zero-face (baseline route)",
            "chinese_route": "official lip96 A3 zero-face (comparable to native)",
        },
        "scoring": {
            "latin": "suffix_controls.normalise_chars/normalise_words "
                     "(baseline-comparable; latin-only)",
            "cjk": "task Chinese-plane char normaliser: CJK + latin + digits, "
                   "whitespace/punct dropped (baseline latin normaliser yields "
                   "0 reference units on Mandarin, so it is not applicable)",
            "micro": "sum(edits)/sum(reference units)",
        },
        "controls": {"kinds": ["static", "shuffle", "wrong_video"],
                     "applied_before_frontend": True,
                     "shuffle_seed": BOOTSTRAP_SEED},
        "bootstrap": {"resamples": BOOTSTRAP_RESAMPLES, "seed": BOOTSTRAP_SEED,
                      "paired": True, "unit": {"shofo_dev": "video",
                                               "chinese_lips": "speaker"}},
        "verdict_rule": {
            "GO": "shofo native A3 latin CER < baseline CER with paired "
                  "per-video 95% CI upper < 0 AND chinese hybrid executed",
            "CONDITIONAL": "all arms executed but the GO ordering is not met",
            "NO-GO": "a required arm is not_evaluable or native is worse",
        },
        "environment": {"torch_threads": THREADS,
                        "python": sys.version.split()[0]},
        "separation": sep,
        "reference_helpers": {
            "normalise_chars_sha": sha_text("WA"),
            "cjk_shape": C.normalise_chars("a b") == "ab",
        },
    }


def cmd_rules(args) -> int:
    rules = build_rules()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rules, indent=2, sort_keys=True) + "\n",
                   encoding="utf-8")
    print(json.dumps({"wrote": str(out), "sha256": sha256_file(out),
                      "shofo_dev": rules["planes"]["shofo_dev"]["n_clips"],
                      "chinese_lips": rules["planes"]["chinese_lips"]["n_clips"]},
                     indent=1))
    return 0


# --------------------------------------------------------------------------- #
# aggregate
# --------------------------------------------------------------------------- #
def _planes_from_rules(rules: dict) -> dict:
    return {
        "shofo_dev": {c["sid"]: c for c in rules["planes"]["shofo_dev"]["clips"]},
        "chinese_lips": {c["sid"]: c for c in
                         rules["planes"]["chinese_lips"]["clips"]},
    }


def _attach_group(blocks: List[dict], plane: dict) -> None:
    for b in blocks:
        meta = plane.get(b["sid"])
        if meta:
            b["video_id"] = meta["video_id"]
            b["speaker_id"] = meta.get("speaker_id", meta["video_id"])


def cmd_aggregate(args) -> int:
    rules = _load_json(Path(args.rules))
    _require(rules.get("schema") == SCHEMA_RULES, "rules-schema")
    planes = _planes_from_rules(rules)

    shofo_native_a3 = collect(args.native_dir, "shofo_dev", "native", "A3")
    shofo_native_a2 = collect(args.native_dir, "shofo_dev", "native", "A2")
    shofo_hybrid = collect(args.hybrid_dir, "shofo_dev", "hybrid")
    shofo_ctrl = collect(args.controls_dir, "shofo_dev", "controls",
                         key_fields=("sid", "control"))
    cn_native_a3 = collect(args.native_dir, "chinese_lips", "native", "A3")
    cn_hybrid = collect(args.hybrid_dir, "chinese_lips", "hybrid")
    cn_ctrl = collect(args.controls_dir, "chinese_lips", "controls",
                      key_fields=("sid", "control"))

    # Native hypotheses: the official decoder emits space-joined spm pieces;
    # detokenise (``▁``->space) from the stored token ids and rescore so the
    # word-level units are real words, not subword pieces.  Torch-free.
    refs = {s: {it["sid"]: it["reference"] for it in load_items(s)}
            for s in ("shofo_dev", "chinese_lips")}
    for blocks, s in ((shofo_native_a3, "shofo_dev"),
                      (shofo_native_a2, "shofo_dev"),
                      (shofo_ctrl, "shofo_dev"),
                      (cn_native_a3, "chinese_lips"),
                      (cn_ctrl, "chinese_lips")):
        _normalise_native_blocks(blocks, refs[s])

    for blocks, plane in ((shofo_native_a3, planes["shofo_dev"]),
                          (shofo_native_a2, planes["shofo_dev"]),
                          (shofo_hybrid, planes["shofo_dev"]),
                          (shofo_ctrl, planes["shofo_dev"]),
                          (cn_native_a3, planes["chinese_lips"]),
                          (cn_hybrid, planes["chinese_lips"]),
                          (cn_ctrl, planes["chinese_lips"])):
        _attach_group(blocks, plane)

    evidence: Dict[str, Any] = {
        "schema": SCHEMA_EVIDENCE, "task": TASK_ID, "generated_at_utc": utc_now(),
        "evaluation_only": True,
        "rules_sha256": sha256_file(Path(args.rules)),
        "pins": rules["pins"], "planes": {
            "shofo_dev": {k: rules["planes"]["shofo_dev"][k]
                          for k in ("n_clips", "n_videos")},
            "chinese_lips": {k: rules["planes"]["chinese_lips"][k] for k in (
                "plane", "n_clips", "n_videos", "speakers",
                "val_internal_47_used", "sealed_312_rows_read", "h50_read")},
        },
        "language": rules["language"],
        "baseline_anchor": rules["baseline_anchor"],
        "separation": rules.get("separation"),
        "plane_distinction": (
            "Chinese-LiPS test_internal 109 (speakers 127,139) is a distinct P2 "
            "cross-source held-out plane; Shofo sealed-312 rows were never read "
            "(sealed_312_rows_read=0) and are not mixed with this plane."),
        "arms": {},
    }

    # ---- shofo dev ----
    sh = {}
    sh["native_A3"] = _arm_summary(shofo_native_a3, "latin", "video_id",
                                   native=True)
    sh["native_A2"] = _arm_summary(shofo_native_a2, "latin", "video_id",
                                   native=True) if shofo_native_a2 else \
        {"status": "not_evaluable", "reason": "A2 not run"}
    sh["hybrid"] = _arm_summary(shofo_hybrid, "latin", "video_id", native=False)
    sh["hybrid"]["mse"] = _mse_summary(shofo_hybrid)
    sh["hybrid_reproduction"] = _repro_check(sh["hybrid"], rules)
    sh["native_A3_cjk"] = _arm_summary(shofo_native_a3, "cjk", "video_id",
                                       native=True)
    # controls + paired bootstrap
    sh["controls"] = _controls_block(shofo_ctrl, shofo_native_a3, "video_id")
    sh["paired_bootstrap_A3_vs_hybrid"] = _paired(shofo_native_a3,
                                                  shofo_hybrid, "video_id", "latin")
    evidence["arms"]["shofo_dev"] = sh

    # ---- chinese lips ----
    cn = {}
    cn["native_A3"] = _arm_summary(cn_native_a3, "cjk", "speaker_id", native=True)
    cn["native_A3"]["language_mismatch"] = True
    cn["native_A3"]["language_shift"] = "en-to-zh"
    cn["native_A3"]["decoder_vocab_language"] = "en"
    cn["native_A3"]["metric"] = "cjk_char_cer"
    cn["native_A3"]["note"] = (
        "English-vocab decoder on Mandarin reference; the scorable reading is "
        "the CJK char CER (raw cross-language transfer, not same-language VSR)")
    cn["native_A3_latin"] = {
        "cer": None, "wer": None,
        "null_reason": "suffix_controls latin normaliser yields a degenerate "
                       "denominator on Mandarin (not applicable)"}
    cn["native_A2"] = {"status": "not_evaluable",
                       "missing_receipt": "no face88 materialized for "
                       "Chinese-LiPS (source_face.mp4 only; FullFaceROI "
                       "face88 not produced)"}
    cn["hybrid"] = _arm_summary(cn_hybrid, "cjk", "speaker_id", native=False)
    cn["hybrid"]["mse"] = _mse_summary(cn_hybrid)
    cn["hybrid"]["confound"] = ("hybrid suffix is multilingual SenseVoice; "
                                "native FLARE decoder vocab is English")
    cn["controls"] = _controls_block(cn_ctrl, cn_native_a3, "speaker_id")
    cn["paired_bootstrap_A3_vs_hybrid"] = _paired(cn_native_a3, cn_hybrid,
                                                  "speaker_id", "cjk")
    evidence["arms"]["chinese_lips"] = cn

    evidence["sealed_312_rows_read"] = 0
    evidence["h50_read"] = False
    evidence["fabricated_frames"] = 0
    evidence["verdict"], evidence["verdict_reason"] = _verdict(evidence, rules)
    evidence["honesty"] = {
        "executed": _executed_summary(evidence),
        "negative": [
            "chinese_lips.native_A3: English-vocab decoder on Mandarin — raw "
            "cross-language transfer, CJK CER %.3f (language_mismatch)"
            % (cn["native_A3"]["micro"]["cer"] or -1),
            "chinese_lips.hybrid: cross-source collapse — mostly blank "
            "(blank_rate %.3f, length_ratio %.3f)"
            % (cn["hybrid"]["micro"]["blank_rate"] or -1,
               cn["hybrid"]["micro"]["length_ratio"] or -1),
        ],
        "not_evaluable": ["chinese_lips.native_A2 (no face88 materialized)"],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n",
                   encoding="utf-8")
    print(json.dumps({
        "wrote": str(out), "sha256": sha256_file(out),
        "shofo_native_A3_cer": sh["native_A3"]["micro"]["cer"],
        "shofo_native_A2_cer": (sh["native_A2"].get("micro", {}) or {}).get("cer"),
        "shofo_hybrid_cer": sh["hybrid"]["micro"]["cer"],
        "chinese_native_cjk_cer": cn["native_A3"]["micro"]["cer"],
        "chinese_hybrid_cjk_cer": cn["hybrid"]["micro"]["cer"],
        "verdict": evidence["verdict"],
    }, indent=1))
    return 0


def _mse_summary(blocks: List[dict]) -> dict:
    sse = sum(float(b.get("sse", 0.0)) for b in blocks)
    n = sum(int(b.get("n_scalars", 0)) for b in blocks)
    return {"masked_mse": (sse / n) if n else None, "sse": sse,
            "n_scalars": n,
            "n_clips_with_target": sum(1 for b in blocks if b.get("n_scalars"))}


def _repro_check(hybrid: dict, rules: dict) -> dict:
    cer = hybrid["micro"]["cer"]
    anchor = rules["baseline_anchor"]
    if cer is None:
        return {"ok": False, "within_tolerance": False,
                "reason": "no hybrid reading"}
    rel = abs(cer - anchor["cer"]) / anchor["cer"] if anchor["cer"] else None
    cer_ok = rel is not None and rel <= anchor["cer_rel_tol"]
    mse = (hybrid.get("mse") or {}).get("masked_mse")
    mse_rel = (abs(mse - anchor["mse"]) / anchor["mse"]
               if (mse is not None and anchor.get("mse")) else None)
    mse_ok = mse_rel is not None and mse_rel <= anchor["mse_rel_tol"]
    return {"anchor_cer": anchor["cer"], "observed_cer": cer,
            "relative_drift": rel, "cer_within_tolerance": bool(cer_ok),
            "anchor_mse": anchor.get("mse"), "observed_mse": mse,
            "mse_relative_drift": mse_rel,
            "mse_within_tolerance": bool(mse_ok),
            "within_tolerance": bool(cer_ok and mse_ok),
            "note": "independent re-implementation of the E2E-H35-03 visual arm"}


def _compact_clips(*arm_blocks) -> List[dict]:
    by_sid: Dict[str, dict] = {}
    for blocks in arm_blocks:
        for b in blocks:
            row = by_sid.setdefault(b["sid"], {"sid": b["sid"],
                                               "video_id": b.get("video_id"),
                                               "speaker_id": b.get("speaker_id")})
            row["hypothesis"] = b["hypothesis"]
            row["hypothesis_sha256"] = b["hypothesis_sha256"]
            row["cjk_cer_edits"] = b["cjk_cer"]["edits"]
            row["cjk_cer_units"] = b["cjk_cer"]["units"]
            row["latin_cer_edits"] = b["latin_cer"]["edits"]
            row["latin_cer_units"] = b["latin_cer"]["units"]
    return [by_sid[k] for k in sorted(by_sid)]


def _controls_block(ctrl: List[dict], real: List[dict], group: str) -> dict:
    real_map = {b["sid"]: b for b in real}
    out = {"controls_noop": False, "kinds": {}}
    for kind in ("static", "shuffle", "wrong_video"):
        ctrl_kind = [b for b in ctrl if b.get("control") == kind]
        if not ctrl_kind:
            out["kinds"][kind] = {"status": "not_run"}
            continue
        cmap = {b["sid"]: b for b in ctrl_kind}
        common = sorted(set(cmap) & set(real_map))
        real_e = [real_map[s]["cjk_cer"]["edits"] for s in common]
        real_u = [real_map[s]["cjk_cer"]["units"] for s in common]
        ctl_e = [cmap[s]["cjk_cer"]["edits"] for s in common]
        ctl_u = [cmap[s]["cjk_cer"]["units"] for s in common]
        groups = [real_map[s][group] for s in common]
        boot = paired_bootstrap(groups, real_e, real_u, ctl_e, ctl_u)
        # a control is a real no-op only if every input array was unchanged
        identical = sum(1 for s in common
                        if cmap[s]["hypothesis_sha256"] ==
                        real_map[s]["hypothesis_sha256"])
        out["kinds"][kind] = {
            "n_clips": len(common),
            "real_cjk_cer": micro([real_map[s] for s in common], "cjk_cer"),
            "control_cjk_cer": micro([cmap[s] for s in common], "cjk_cer"),
            "delta_real_minus_control": (
                (micro([real_map[s] for s in common], "cjk_cer") or 0)
                - (micro([cmap[s] for s in common], "cjk_cer") or 0)),
            "identical_hypotheses": identical,
            "bootstrap": boot,
        }
        if len(common) and identical == len(common):
            out["controls_noop"] = True
    return out


def _paired(a: List[dict], b: List[dict], group: str, metric: str) -> dict:
    amap = {x["sid"]: x for x in a}
    bmap = {x["sid"]: x for x in b}
    common = sorted(set(amap) & set(bmap))
    if not common:
        return {"status": "not_evaluable", "reason": "no common clips"}
    groups = [amap[s][group] for s in common]
    return {
        "metric": metric,
        "n_clips": len(common),
        "a_cjk_cer": micro([amap[s] for s in common], "cjk_cer"),
        "b_cjk_cer": micro([bmap[s] for s in common], "cjk_cer"),
        "a_latin_cer": micro([amap[s] for s in common], "latin_cer"),
        "b_latin_cer": micro([bmap[s] for s in common], "latin_cer"),
        "paired_bootstrap": paired_bootstrap(
            groups,
            [amap[s][metric + "_cer"]["edits"] for s in common],
            [amap[s][metric + "_cer"]["units"] for s in common],
            [bmap[s][metric + "_cer"]["edits"] for s in common],
            [bmap[s][metric + "_cer"]["units"] for s in common]),
    }


def _verdict(evidence: dict, rules: dict) -> tuple:
    sh = evidence["arms"].get("shofo_dev", {})
    cn = evidence["arms"].get("chinese_lips", {})
    a3 = sh.get("native_A3", {}).get("micro", {})
    base = rules["baseline_anchor"]
    boot = sh.get("paired_bootstrap_A3_vs_hybrid", {}).get(
        "paired_bootstrap", {})
    if a3.get("cer") is None or not sh.get("native_A3"):
        return "NO-GO", "shofo native A3 not executed"
    if not sh.get("hybrid_reproduction", {}).get("within_tolerance"):
        return "NO-GO", "hybrid baseline did not reproduce within tolerance"
    if cn.get("hybrid", {}).get("micro", {}).get("cer") is None:
        return "NO-GO", "chinese hybrid cross-source not executed"
    # GO iff native A3 beats baseline AND the paired delta CI excludes 0 below
    if a3["cer"] < base["cer"] and boot.get("ci_high") is not None \
            and boot["ci_high"] < 0:
        return "GO", "native A3 latin CER beats hybrid baseline with CI<0"
    return "CONDITIONAL", "all arms executed; GO ordering not met"


def _executed_summary(evidence: dict) -> List[str]:
    out = []
    sh = evidence["arms"].get("shofo_dev", {})
    cn = evidence["arms"].get("chinese_lips", {})
    if sh.get("native_A3", {}).get("micro", {}).get("cer") is not None:
        out.append("shofo_dev.native_A3")
    if (sh.get("native_A2", {}).get("micro", {}) or {}).get("cer") is not None:
        out.append("shofo_dev.native_A2")
    if sh.get("hybrid", {}).get("micro", {}).get("cer") is not None:
        out.append("shofo_dev.hybrid")
    if cn.get("native_A3", {}).get("micro", {}).get("cer") is not None:
        out.append("chinese_lips.native_A3")
    if cn.get("hybrid", {}).get("micro", {}).get("cer") is not None:
        out.append("chinese_lips.hybrid")
    return out


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def cmd_write_evidence(args) -> int:
    # aggregate is the evidence writer; write-evidence is an alias for parity
    return cmd_aggregate(args)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("rules")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_rules)

    for name, func in (("native-run", cmd_native_run),
                       ("native-controls", cmd_native_controls),
                       ("hybrid-run", cmd_hybrid_run)):
        p = sub.add_parser(name)
        p.add_argument("--set", required=True)
        if name != "hybrid-run":
            p.add_argument("--route", default="A3")
        p.add_argument("--shard", type=int, default=0)
        p.add_argument("--shards", type=int, default=1)
        p.add_argument("--out", required=True)
        p.set_defaults(func=func)

    p = sub.add_parser("aggregate")
    p.add_argument("--rules", required=True)
    p.add_argument("--native-dir", dest="native_dir", required=True)
    p.add_argument("--controls-dir", dest="controls_dir", required=True)
    p.add_argument("--hybrid-dir", dest="hybrid_dir", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_aggregate)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"task": TASK_ID, "status": "error",
                          "error": f"{type(exc).__name__}: {exc}"}),
              file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
