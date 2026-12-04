# flare-ext — inference and tooling extensions for FLARE

This repository is a fork of [`jxzhanggg/FLARE`](https://github.com/jxzhanggg/FLARE)
pinned at commit `7c8f76c788a01f9270a3badfd2eeab45a979c44a`. The upstream tree
(`flare/`, `flare_llm/`) is kept as-is. The extension layer adds:

- a fairseq-free FLARE inference runtime and canonical 96→88 frontend;
- a native decoder with an explicit, versioned fix for two beam-search defects;
- ONNX export/parity tools and a dev-71 evaluation CLI;
- CPU serving-path latency optimizations (zero-face constant and single decode);
- synthetic and real-asset regression tests for the fixed decoder.

The upstream FLARE code and this extension are MIT licensed. The upstream pin,
upgrade procedure and upstream invariants are documented in
[`docs/UPSTREAM.md`](docs/UPSTREAM.md).

## The two native beam-search defects

The pinned legacy native decoder (`flare_ext/decode_legacy.py`, byte-identical to
the original `native_decode.py`) has two coupled defects for `beam_size > 1`:

### 1. KV-cache reorder used the fairseq base no-op

At every beam reorder the legacy implementation calls
`decoder.reorder_incremental_state(incremental_states, reorder_state)`. That is
the `FairseqIncrementalDecoder` base **no-op**, not the official
`SequenceGenerator.reorder_incremental_state`, which calls
`decoder.reorder_incremental_state_scripting(...)` and walks every
`MultiheadAttention` module to permute the per-layer self-attention
`prev_key` / `prev_value` caches.

Consequently, for `beam_size >= 2` the token rows are permuted but the K/V
caches are not. The next-step log-probabilities mix another beam's prefix. The
effect grows with beam size: on a real A3 clip the legacy reported score differs
from a cache-free teacher-forced score by `4.62e-3` at K=2, `0.2614` at K=5 and
`0.2452` at K=50, while the complete fixed variant stays below `1.2e-7`.

### 2. Encoder broadcast assumed `[T, B, C]` instead of `[B, T, C]`

The legacy code broadcasts the encoder output with
`encoder_out.repeat(1, K, 1)`, which assumes a fairseq `[T, B, C]` tensor. Every
torch-native caller passes the `[B=1, T, C]` tensor returned by
`AVHubert.extract_finetune`. For K=1 the flattening is benign; for K>1 the
flattened `[1, K*T, C]` is reinterpreted across beams/heads and garbles the
cross-attention K/V.

The fix transposes `[B, T, C] -> [T, B, C]` **before** the beam broadcast
(`encoder_layout="b2t"`). A reorder-only fix is insufficient: measured on the
same clip, reorder-only retains a `1.98e-1` residual at K=50 and
encoder-only retains `1.17e-1`.

### The versioned complete fix

`flare_ext/decode.py` exposes:

- `FLARE_BEAM_REORDER_FIX_V1` — the version constant for the complete fix;
- `broadcast_encoder_for_beams(..., encoder_layout="b2t")` — the corrected
  encoder broadcast;
- `beam_search(..., incremental_reorder="scripting", encoder_layout="b2t")` —
  both corrections as explicit options;
- `beam_search_fixed_v1(...)` — forces both corrections together, so a caller
  cannot accidentally run a half-fixed variant.

`flare_ext/decode_legacy.py` remains the byte-identical legacy control.
`FLARE_BEAM_REORDER_FIX_V1` is an explicit opt-in; the legacy behaviour remains
the default for compatibility.

## Measured impact

Falcon's paired dev-71 evaluation (FLARE-BEAM-03) measured legacy versus the
complete fixed variant on the same clips, checkpoint, decode parameters and
seed. The table is **dev-71 only**, with **beam=50**, and the evaluation is
**not an independent or sealed test** (`unbiased_test=false`). It is evidence of
the paired change on dev, not a claim of generalization.

| Arm | Legacy CER | Fixed CER | Δ CER | Legacy WER | Fixed WER | Δ WER |
|---|---:|---:|---:|---:|---:|---:|
| A2 (real face + lip) | 0.272338 | 0.187264 | −0.085074 | 0.354251 | 0.241903 | −0.112348 |
| A3 (zero face + lip) | 0.287440 | 0.212686 | −0.074755 | 0.368421 | 0.276316 | −0.092105 |

- Plane: 71 clips / 7 videos / 322.8 s; `beam_size=50`, `len_penalty=1.0`.
- Checkpoint: `fe8c8ecab633bd4e3e490924e2bc917420b4d18d7309a5cd612902ccc842853b`.
- Source evidence: `FLARE_BEAM_03_PAIRED_EVAL.json`, SHA-256
  `9fec81b11b8422ffa9daefebea408fa497872b0fe108f6e758b38e4a3e6ecd5f`.
- The source project's migrated A3 fixed evaluation reproduces
  `0.21268562798892524` CER and `0.27631578947368424` WER on the same plane.

The paired change improves both A2 and A3 on dev-71, but per-clip behaviour is
mixed (83 of 142 paired records changed; 52 improved, 24 degraded, 7 tied).
Read this as a dev measurement of the two defects, not as an unbiased test-set
result.

## Selecting the fixed variant

The legacy behaviour is the default. Select the complete fixed variant
explicitly:

```python
from flare_ext.decode import FLARE_BEAM_REORDER_FIX_V1, beam_search_fixed_v1

hyps = beam_search_fixed_v1(
    decoder,
    encoder_out,          # [B, T, C] from AVHubert.extract_finetune
    dictionary,
    beam_size=50,
    len_penalty=1.0,
)
```

Or use the explicit variant CLI (it runs a deterministic tiny decode by
default; `--dispatch-report` only resolves the target):

```bash
python3 tools/beam_variant_cli.py --decode-variant fixed
python3 tools/beam_variant_cli.py --decode-variant legacy
```

The CLI rejects unknown variants before importing torch. Every receipt records
the selected variant, the selected callable and the `variant_source_sha256` of
the implementing module. The default remains `legacy`; nothing silently changes
behaviour.

## Regression tests

Self-contained regression tests (no model weights required):

```bash
python3 -m pytest tests/ -q
python3 tools/check_beam_fix.py --tiny
python3 tools/check_beam_fix.py --mutations
```

`--tiny` builds a deterministic decoder, runs K=1,2,5,15,50 for legacy,
reorder-only, encoder-only and complete, and teacher-forces every top
hypothesis with a cache-free full-prefix forward. `--mutations` verifies that
the seven named forgeries are rejected, including:

- `native_turn_scope_swap`
- `page_number_forged`
- `face_nonzero_uses_cache`
- `cache_value_drift`
- `double_encode_remains`
- `native_text_rewritten`
- `latency_threshold_forged`

Real-asset checks are gated on environment variables and fail closed when an
asset is missing:

```bash
export FLARE_MODELS_DIR=/path/to/flare-models
export FLARE_PYTHON=/path/to/python-with-torch
export FLARE_BEAM_CHECKPOINT="$FLARE_MODELS_DIR/flare_native_01/checkpoint_last.pt"
export FLARE_BEAM_CLIP="$FLARE_MODELS_DIR/shofo_dualflare_v1/streams/dual/6876448689582279941/sent000"
export FLARE_FALCON_ROOT=/path/to/falcon-source   # only for --provenance

python3 tools/check_beam_fix.py --real \
  --clip "$FLARE_BEAM_CLIP" --checkpoint "$FLARE_BEAM_CHECKPOINT"
```

The real arm verifies the checkpoint SHA, runs the K sweep on the real clip,
requires legacy to retain a `>1e-3` residual at K≥5, and requires the complete
fixed variant to stay `<=1e-4` while K=1 is identical.

The public snapshot includes the synthetic parity comparator test
(`tests/test_parity.py`) and the frontend tests (`tests/test_preprocess.py`).
The private-asset dev-71 evaluation suite remains in the source workspace; it
requires the SHA-verified checkpoint and dev-71 manifest and does not fabricate
readings when assets are absent.

## Install

```bash
python3 -m pip install -e .
# or, for inference/test dependencies:
python3 -m pip install -e '.[inference,test]'
```

The pinned upstream sources are imported from this repository's `flare/`
directory. Model checkpoints and media are not included in this repository.
Set `FLARE_MODELS_DIR` to the directory containing the SHA-verified assets.
`FLARE_PYTHON` selects the torch-capable interpreter for the real-asset tools.

## Repository layout

| path | purpose |
|---|---|
| `flare/`, `flare_llm/` | upstream FLARE sources, pinned and unmodified |
| `flare_ext/` | fairseq-free runtime, decode variants, frontend, ONNX export, CPU serving path |
| `flare_runtime/` | compatibility shims for the pinned package |
| `tools/` | decode-variant CLI, beam-fix checker, ONNX/eval/diagnostic tools |
| `tests/` | synthetic and env-gated real-asset tests |
| `docs/UPSTREAM.md` | upstream pin, invariants, upgrade procedure |
| `docs/FRONTEND_CONTRACT.md` | canonical 96→88 frontend contract |

## Scope and limitations

- This is an inference/tooling extension, not a retraining or model-quality
  claim.
- The A2/A3 table is a dev-71 paired measurement with `beam=50`; it is not an
  independent or sealed test and does not establish generalization.
- Model weights, checkpoints and media are not redistributed. Their licenses
  and terms are separate from this repository's MIT-licensed code.
- The public snapshot contains the distributable source and tests. Internal
  task-store, evidence receipts and host-specific automation are not included.

## License

MIT. Upstream FLARE is MIT (Copyright (c) 2026 Jing-Xuan Zhang); see
[`LICENSE`](LICENSE).
