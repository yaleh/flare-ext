"""FLARE-BEAM-02 — additive, versioned fix for the two native beam-search defects.

The pinned FLARE native runtime ``flare_runtime/native_decode.py`` is **byte
identical** to its FLARE-NATIVE-01 pin
``ffc156c0dc10906b2a4c88b2fa1014b84a039d701c0d85ebd7ede79318316686`` and stays
the official legacy control.  This module is **additive**: it imports the legacy
pieces (:class:`~flare_runtime.native_decode.NativeTransformerDecoder`,
``FairseqDictionary``, ``decoder_log_probs_last``, the legacy ``beam_search`` and
the constants) and re-implements ``beam_search`` with two opt-in keyword
options, leaving the legacy default behaviour available in both modules.

FLARE-BEAM-01 measured two coupled defects of ``native_decode.beam_search`` for
``beam >= 2``:

1. it reorders the per-row K/V caches through the fairseq
   ``FairseqIncrementalDecoder`` base **no-op** ``reorder_incremental_state``
   instead of the official ``SequenceGenerator.reorder_incremental_state``,
   which calls ``model.decoder.reorder_incremental_state_scripting`` and walks
   every ``MultiheadAttention`` module to permute ``prev_key`` / ``prev_value``;
2. it broadcasts the encoder output with ``repeat(1, K, 1)`` assuming fairseq
   ``[T, B, C]``, but ``AVHubert.extract_finetune`` returns ``[B, T, C]``; for
   ``K > 1`` the flattened ``[1, K*T, C]`` is reinterpreted across heads/beams
   and garbles cross-attention.

This module offers both corrections as explicit options:

* ``incremental_reorder="legacy"`` (default) — the exact base no-op call;
  ``"scripting"`` — ``decoder.reorder_incremental_state_scripting(...)``;
* ``encoder_layout="legacy"`` (default) — the exact ``repeat(1, K, 1)``;
  ``"b2t"`` — transpose ``[B, T, C] -> [T, B, C]`` before the K broadcast.

The **complete fixed variant** is both set to the corrected values, bound under
:data:`FLARE_BEAM_REORDER_FIX_V1`; :func:`beam_search_fixed_v1` forces it.
Unknown modes fail closed with :class:`flare_runtime.native_decode.FlareNativeError`.

For ``K == 1`` the ``[B=1, T, C] -> [T, 1, C]`` transpose is the same row-major
flatten, so K=1 legacy and fixed outputs are identical (the pinned 1-best anchors
stay valid).  Nothing here claims CER/WER: implementation-only.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import torch

from .native_decode import (  # noqa: F401 - re-exported for callers
    BOS_IDX,
    EOS_IDX,
    PAD_IDX,
    SPECIALS,
    UNK_IDX,
    FairseqDictionary,
    FlareNativeError,
    NativeTransformerDecoder,
    beam_search as legacy_beam_search,
    decoder_log_probs_last,
)

__all__ = [
    "FLARE_BEAM_REORDER_FIX_V1",
    "FLARE_BEAM_REORDER_FIX_V1_KWARGS",
    "INCREMENTAL_REORDER_MODES",
    "ENCODER_LAYOUT_MODES",
    "broadcast_encoder_for_beams",
    "beam_search",
    "beam_search_fixed_v1",
    "legacy_beam_search",
    "FlareNativeError",
]

#: Version tag of the *complete* fixed variant (scripting reorder + b2t encoder).
FLARE_BEAM_REORDER_FIX_V1 = "FLARE_BEAM_REORDER_FIX_V1"
#: The complete fixed variant as ``beam_search`` keyword arguments.
FLARE_BEAM_REORDER_FIX_V1_KWARGS = {
    "incremental_reorder": "scripting",
    "encoder_layout": "b2t",
}
#: Accepted reorder modes. ``legacy`` is the exact pre-fix base no-op call.
INCREMENTAL_REORDER_MODES = ("legacy", "scripting")
#: Accepted encoder layouts. ``legacy`` is the exact pre-fix ``repeat(1,K,1)``.
ENCODER_LAYOUT_MODES = ("legacy", "b2t")


def broadcast_encoder_for_beams(
    encoder_out: Dict[str, torch.Tensor],
    beam_size: int,
    *,
    encoder_layout: str = "legacy",
) -> Dict[str, torch.Tensor]:
    """Broadcast a ``bsz == 1`` encoder output across ``beam_size`` beams.

    ``encoder_layout="legacy"`` reproduces ``native_decode.beam_search`` exactly:
    ``encoder_out["encoder_out"].repeat(1, K, 1)`` on the caller tensor (assumes
    fairseq ``[T, B, C]``).  ``"b2t"`` first transposes the runtime's
    ``[B, T, C]`` (``AVHubert.extract_finetune``) to ``[T, B, C]`` so the repeat
    duplicates the *single* encoder row instead of concatenating frames across
    beams.  For ``B == 1`` and ``K == 1`` the two flattenings coincide.
    """
    if encoder_layout not in ENCODER_LAYOUT_MODES:
        raise FlareNativeError(
            "unknown-encoder-layout:"
            f"{encoder_layout!r} (allowed: {'|'.join(ENCODER_LAYOUT_MODES)})"
        )
    eo = encoder_out["encoder_out"]
    if encoder_layout == "b2t":
        # [B, T, C] -> [T, B, C]; B == 1 on the native decode path.
        eo = eo.transpose(0, 1)
    return {
        "encoder_out": eo.repeat(1, beam_size, 1),
        # padding_mask is [B, T] -> repeat each row across the K beams ([K, T]).
        "padding_mask": encoder_out["padding_mask"].repeat(beam_size, 1),
    }


@torch.no_grad()
def beam_search(
    decoder: NativeTransformerDecoder,
    encoder_out: Dict[str, torch.Tensor],
    dictionary: FairseqDictionary,
    *,
    beam_size: int = 5,
    max_len: int,
    len_penalty: float = 1.0,
    unk_penalty: float = 0.0,
    normalize_scores: bool = True,
    min_len: int = 0,
    incremental_reorder: str = "legacy",
    encoder_layout: str = "legacy",
) -> List[dict]:
    """Beam search with true incremental decoding (fairseq v0.10.2, bsz=1).

    A faithful copy of ``native_decode.beam_search`` + the two FLARE-BEAM-02
    options.  Both default to the exact pre-fix behaviour, so the legacy control
    is byte-identical; see :func:`beam_search_fixed_v1` for the complete fixed
    variant.  Unknown ``incremental_reorder`` / ``encoder_layout`` values fail
    closed with :class:`FlareNativeError`.
    """
    if max_len < 1:
        raise FlareNativeError(f"max_len-must-be-positive:{max_len}")
    if incremental_reorder not in INCREMENTAL_REORDER_MODES:
        raise FlareNativeError(
            "unknown-incremental-reorder:"
            f"{incremental_reorder!r} (allowed: {'|'.join(INCREMENTAL_REORDER_MODES)})"
        )
    if encoder_layout not in ENCODER_LAYOUT_MODES:
        raise FlareNativeError(
            "unknown-encoder-layout:"
            f"{encoder_layout!r} (allowed: {'|'.join(ENCODER_LAYOUT_MODES)})"
        )
    device = encoder_out["encoder_out"].device
    pad, eos, unk = dictionary.pad(), dictionary.eos(), dictionary.unk()
    vocab = len(dictionary)

    K = int(beam_size)
    # Broadcast the single encoder output across the K beams (fairseq
    # reorder_encoder_out with new_order=[0]*K).  Legacy repeats the caller
    # tensor; "b2t" first normalises [B, T, C] -> [T, B, C].
    enc = broadcast_encoder_for_beams(encoder_out, K, encoder_layout=encoder_layout)

    decoder.eval()
    incremental_states: List[Dict] = [{}]

    scores = torch.zeros(K, max_len + 1, device=device)
    tokens = torch.full((K, max_len + 2), pad, dtype=torch.long, device=device)
    tokens[:, 0] = eos

    cands_to_ignore = torch.zeros(1, K, dtype=torch.bool, device=device)
    cand_size = 2 * K
    cand_offsets = torch.arange(cand_size, device=device)

    finalized: List[dict] = []
    reorder_state: Optional[torch.Tensor] = None
    step = -1

    for step in range(max_len + 1):
        if reorder_state is not None:
            if incremental_reorder == "legacy":
                # exact pre-fix call: FairseqIncrementalDecoder base no-op.
                decoder.reorder_incremental_state(incremental_states, reorder_state)
            else:
                # official path: permute every MultiheadAttention K/V cache.
                decoder.reorder_incremental_state_scripting(
                    incremental_states[0], reorder_state
                )

        lprobs = decoder_log_probs_last(
            decoder, tokens[:, : step + 1], enc, incremental_states[0]
        )
        lprobs[lprobs != lprobs] = float("-inf")
        lprobs[:, pad] = float("-inf")
        lprobs[:, unk] -= unk_penalty
        if step >= max_len:
            lprobs[:, :eos] = float("-inf")
            lprobs[:, eos + 1:] = float("-inf")
        if step < min_len:
            lprobs[:, eos] = float("-inf")

        lv = lprobs.view(1, K, vocab)
        if step == 0:
            lv = lv[:, ::K, :].contiguous()
        else:
            lv = lv + scores[:, step - 1].unsqueeze(0).unsqueeze(-1)

        flat = lv.view(1, -1)
        kk = min(cand_size, flat.size(1) - 1)
        topv, topi = flat.topk(kk, dim=1)
        cand_scores = topv
        cand_beams = topi // vocab
        cand_indices = topi.fmod(vocab)
        cand_bbsz_idx = cand_beams  # + 0 (bsz offset)

        eos_mask = (cand_indices == eos) & (cand_scores != float("-inf"))
        eos_mask[:, :K] = eos_mask[:, :K] & (~cands_to_ignore)

        eos_bbsz_idx = cand_bbsz_idx[:, :K][eos_mask[:, :K]]
        if eos_bbsz_idx.numel() > 0:
            eos_scores = cand_scores[:, :K][eos_mask[:, :K]]
            for i in range(eos_bbsz_idx.numel()):
                idx = int(eos_bbsz_idx[i].item())
                tok_clone = tokens[idx, 1: step + 2].clone()
                tok_clone[step] = eos
                score = float(eos_scores[i].item())
                if normalize_scores:
                    score = score / (step + 1) ** len_penalty
                finalized.append({"tokens": tok_clone, "score": score})
            if len(finalized) >= K:
                break

        if step >= max_len:
            break

        # Choose the K active (non-finalized) candidates to continue.
        active_mask = eos_mask.long() * cand_size + cand_offsets[: eos_mask.size(1)]
        new_cands_to_ignore, active_hypos = active_mask.topk(K, dim=1, largest=False)
        cands_to_ignore = new_cands_to_ignore >= cand_size
        cands_to_ignore = cands_to_ignore[:, :K]

        active_bbsz_idx = cand_bbsz_idx.gather(1, active_hypos).view(-1)
        tokens[:, : step + 1] = tokens[:, : step + 1].index_select(0, active_bbsz_idx)
        tokens.view(1, K, -1)[:, :, step + 1] = cand_indices.gather(1, active_hypos)
        if step > 0:
            scores[:, :step] = scores[:, :step].index_select(0, active_bbsz_idx)
        scores.view(1, K, -1)[:, :, step] = cand_scores.gather(1, active_hypos)
        reorder_state = active_bbsz_idx

    if not finalized:
        # max_len reached with no EOS: fall back to the best live beam.
        last = min(step, max_len)
        live_scores = scores[:, last] if last > 0 else torch.zeros(K, device=device)
        best = int(live_scores.argmax().item())
        tok = tokens[best, 1: last + 1].clone()
        score = float(live_scores[best].item())
        if normalize_scores:
            score = score / (last + 1) ** len_penalty
        finalized.append({"tokens": tok, "score": score})

    finalized.sort(key=lambda d: d["score"], reverse=True)
    return finalized


@torch.no_grad()
def beam_search_fixed_v1(
    decoder: NativeTransformerDecoder,
    encoder_out: Dict[str, torch.Tensor],
    dictionary: FairseqDictionary,
    **kwargs,
) -> List[dict]:
    """Run :func:`beam_search` with the complete :data:`FLARE_BEAM_REORDER_FIX_V1`.

    Both defects are corrected together (``scripting`` reorder + ``b2t`` encoder
    broadcast).  The two fix options are forced here so a caller cannot get a
    half-fixed variant through this entry point.
    """
    kwargs.pop("incremental_reorder", None)
    kwargs.pop("encoder_layout", None)
    return beam_search(
        decoder,
        encoder_out,
        dictionary,
        incremental_reorder=FLARE_BEAM_REORDER_FIX_V1_KWARGS["incremental_reorder"],
        encoder_layout=FLARE_BEAM_REORDER_FIX_V1_KWARGS["encoder_layout"],
        **kwargs,
    )
