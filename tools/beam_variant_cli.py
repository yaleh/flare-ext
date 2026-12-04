#!/usr/bin/env python3
"""Explicit ``legacy|fixed`` selector for the pinned FLARE native beam search.

The repository carries two byte-identical migration targets (FX-02):

* ``flare_ext/decode_legacy.py`` — the pinned legacy ``native_decode.py``
  (SHA-256 ``ffc156c0…``), whose ``beam_search`` reorders incremental state
  through the fairseq base *no-op* and broadcasts a ``[B, T, C]`` encoder with
  ``repeat(1, K, 1)``;
* ``flare_ext/decode.py`` — the versioned additive fix ``FLARE_BEAM_REORDER_FIX_V1``
  (SHA-256 ``51101728…``), exposing ``beam_search_fixed_v1`` (scripting reorder +
  ``b2t`` encoder layout).

This CLI makes the choice explicit and fail-closed:

* ``--decode-variant legacy`` (default) dispatches to the pinned legacy call;
* ``--decode-variant fixed`` dispatches to ``beam_search_fixed_v1``;
* any other value is rejected by argparse with exit 2 *before* torch imports.

Every receipt records the selected variant, the selected callable, and the
``variant_source_sha256`` of the module that implements it.  The default tiny
decode is deterministic and CPU-only; it exists so dispatch is executable
without the private checkpoint.  Implementation-only: no accuracy claim.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

#: Only these two variants are selectable; anything else fails closed.
VARIANTS = ("legacy", "fixed")
#: The pinned legacy behaviour stays the default (no silent behaviour change).
DEFAULT_VARIANT = "legacy"

#: SHA-256 of the two provenance-pinned modules (see docs/PROVENANCE.json).
EXPECTED_SOURCE_SHA256 = {
    "legacy": "ffc156c0dc10906b2a4c88b2fa1014b84a039d701c0d85ebd7ede79318316686",
    "fixed": "51101728ccb68a19428c8ee0f95775d1c6bdc8661cd35c07fca42600e67004b3",
}


class VariantSelectionError(RuntimeError):
    """The requested decode variant cannot be selected fail-closed."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _repo_relative(path: Path) -> str:
    return Path(path).resolve().relative_to(REPO_ROOT).as_posix()


def select_beam_search(variant: str) -> dict:
    """Resolve ``variant`` to its callable + pinned source identity.

    Raises :class:`VariantSelectionError` for an unknown variant or if the
    module bytes no longer match the provenance pin — a half-migrated or edited
    module must never be silently selected.
    """
    if variant not in VARIANTS:
        raise VariantSelectionError(
            "unknown-decode-variant:"
            f"{variant!r} (allowed: {'|'.join(VARIANTS)})"
        )
    # Lazy imports: ``--decode-variant bogus`` must fail without importing torch.
    if variant == "legacy":
        from flare_ext import native_decode as imported_module

        function = imported_module.beam_search
    else:
        from flare_ext import decode as imported_module

        function = imported_module.beam_search_fixed_v1

    # Pin the SHA of the module that *implements* the callable, not of a shim:
    # ``flare_ext.native_decode`` re-exports ``decode_legacy.beam_search``, whose
    # ``__module__`` is ``flare_ext.decode_legacy`` (the pinned legacy file).
    callable_name = f"{function.__module__}.{function.__name__}"
    module = sys.modules[function.__module__]
    source_path = Path(module.__file__).resolve()
    actual_sha = sha256_file(source_path)
    expected_sha = EXPECTED_SOURCE_SHA256[variant]
    if actual_sha != expected_sha:
        raise VariantSelectionError(
            f"variant-source-sha256-mismatch:{variant}:{actual_sha}!={expected_sha}"
        )
    return {
        "variant": variant,
        "function": function,
        "callable": callable_name,
        "module": module.__name__,
        "imported_via": imported_module.__name__,
        "source_path": _repo_relative(source_path),
        "variant_source_sha256": actual_sha,
        "expected_variant_source_sha256": expected_sha,
    }


def _tiny_decoder(seed: int = 1234):
    """Deterministic from-scratch decoder + runtime-layout ``[B, T, C]`` encoder.

    The architecture is deliberately small so the sweep is seconds, but it is
    *not* degenerate: a separate (scaled) output projection makes the next-token
    distribution depend strongly on the prefix and the encoder, so beam
    reordering and encoder broadcast differences actually change the top
    hypothesis.  ``decoder_normalize_before=False`` plus a strongly scaled
    ``[B, T, C]`` encoder keeps the two defects observable at beam >= 5.
    """
    import torch
    from types import SimpleNamespace

    from flare_ext import native_decode as ND

    torch.manual_seed(seed)
    dictionary = ND.FairseqDictionary(
        list(ND.SPECIALS) + [f"w{i}" for i in range(60)]
    )
    cfg = SimpleNamespace(
        decoder_embed_dim=8,
        decoder_ffn_embed_dim=16,
        decoder_layers=2,
        decoder_attention_heads=2,
        decoder_layerdrop=0.0,
        decoder_dropout=0.0,
        decoder_attention_dropout=0.0,
        decoder_activation_dropout=0.0,
        decoder_learned_pos=False,
        decoder_normalize_before=False,
        no_token_positional_embeddings=False,
        share_decoder_input_output_embed=False,
        no_scale_embedding=False,
        max_target_positions=64,
        encoder_embed_dim=16,
        activation_fn="relu",
    )
    decoder = ND.build_decoder(cfg, dictionary)
    with torch.no_grad():
        # Keep EOS from dominating the random-init distribution, and scale the
        # separate output projection so predictions depend on the prefix.
        decoder.embed_out[ND.EOS_IDX] *= 0.1
        decoder.embed_out.mul_(8.0)
        decoder.embed_tokens.weight[ND.PAD_IDX] = 0.0
    decoder.eval()
    generator = torch.Generator().manual_seed(seed + 1)
    encoder_out = {
        "encoder_out": torch.randn(1, 12, 16, generator=generator) * 256.0,
        "padding_mask": torch.zeros(1, 12, dtype=torch.bool),
    }
    return dictionary, decoder, encoder_out


def decode_with_variant(
    variant: str, *, beam_size: int = 5, max_len: int = 12, seed: int = 1234
) -> dict:
    """Run one deterministic tiny decode through the explicitly selected callable."""
    selection = select_beam_search(variant)
    dictionary, decoder, encoder_out = _tiny_decoder(seed)
    hypotheses = selection["function"](
        decoder, encoder_out, dictionary, beam_size=beam_size, max_len=max_len
    )
    top = hypotheses[0]
    token_ids = [int(token) for token in top["tokens"].tolist()]
    return {
        "n_hypotheses": len(hypotheses),
        "token_ids": token_ids,
        "token_ids_sha256": hashlib.sha256(
            json.dumps(token_ids).encode("utf-8")
        ).hexdigest(),
        "score": float(top["score"]),
        "hypothesis": dictionary.string(top["tokens"]),
    }


def build_receipt(variant: str, args: argparse.Namespace) -> dict:
    try:
        selection = select_beam_search(variant)
    except VariantSelectionError as exc:
        raise SystemExit(f"beam_variant_cli: {exc}") from exc
    receipt = {
        "schema": "flare-ext-beam-variant-cli/v1",
        "task": "FX-08",
        "variant": variant,
        "default_variant": DEFAULT_VARIANT,
        "default_is_legacy": DEFAULT_VARIANT == "legacy",
        "selected_callable": selection["callable"],
        "selected_module": selection["module"],
        "variant_source_path": selection["source_path"],
        "variant_source_sha256": selection["variant_source_sha256"],
        "expected_variant_source_sha256": selection[
            "expected_variant_source_sha256"
        ],
        "beam_size": args.beam_size,
        "max_len": args.max_len,
        "seed": args.seed,
        "decode": None,
    }
    if not args.dispatch_report:
        receipt["decode"] = decode_with_variant(
            variant,
            beam_size=args.beam_size,
            max_len=args.max_len,
            seed=args.seed,
        )
        receipt["decode"]["restores_selected_variant"] = (
            receipt["decode"]["n_hypotheses"] > 0
        )
    return receipt


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--decode-variant",
        choices=VARIANTS,
        default=DEFAULT_VARIANT,
        help="legacy (pinned, default) or fixed (FLARE_BEAM_REORDER_FIX_V1)",
    )
    parser.add_argument("--beam-size", type=int, default=5)
    parser.add_argument("--max-len", type=int, default=12)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument(
        "--dispatch-report",
        action="store_true",
        help="resolve the dispatch target only; do not decode",
    )
    parser.add_argument("--out", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.beam_size < 1 or args.max_len < 1:
        print("beam_variant_cli: beam-size and max-len must be positive", file=sys.stderr)
        return 2
    receipt = build_receipt(args.decode_variant, args)
    text = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
