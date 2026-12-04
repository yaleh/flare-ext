# FLARE frontend and ROI contract

## Scope and evidence status

This document records the pinned FLARE input transform and the migrated ROI implementation. Numeric frontend tests are executable and pass. They do not establish a real media extraction, landmark-model run, complete ROI contract, or 71-clip materialization. Those require the external landmark model and video assets and remain unverified here.

## Pinned upstream frontend

The pinned repository is `jxzhanggg/FLARE` at `7c8f76c788a01f9270a3badfd2eeab45a979c44a`; the implementation imports this checkout's unchanged `flare/` sources. In the `image_aug=False` transform, upstream composes:

```text
Resize((96, 96))
Normalize(0.0, 255.0)
CenterCrop((88, 88))
Normalize(image_mean=0.421, image_std=0.165)
```

`CenterCrop` uses offset 4; normalization uses float64 intermediates and casts to float32 after normalization. The resulting contract is:

```text
uint8 [...,96,96] -> /255.0 -> [...,4:92,4:92]
                 -> (x - 0.421) / 0.165 -> contiguous float32 [...,88,88]
```

Implementation: `flare_ext/preprocess.py::official_frontend`. Test: `tests/test_preprocess.py`, including an independent flat-grey numeric probe, a nonuniform probe, and fail-closed dtype/shape cases.

## Geometry and ROI implementation

The migrated `FullFaceROI` and `OfficialLipROI` classes live in `flare_ext/preprocess.py`; their pure-NumPy pixel/landmark helper is `flare_ext/g01_roi.py`. The latter was added to `docs/PROVENANCE.json` because it is a required transitive source omitted from the original file list. The migration receipt records source and destination SHA-256 values and intentional adaptation notes.

- Input geometry: 96×96, centre crop 88×88 at offset 4; the source contract uses a 25 fps grid (40,000 μs).
- Full-face scale is estimated from face bounding box and eye-to-chin distance, not mouth geometry; identity ambiguity and invalid geometry raise `ContractViolation`.
- Official lip ROI aligns the 68-point selection to a canonical template using a least-squares similarity transform, warps to 96×96, then crops 88×88.
- The 68-point selection and canonical templates are deterministic and hashable.

This code does not claim that a clip was decoded or that a face-landmark model was operated. `build_contract()` validates the repo-relative model path or an explicit `FLARE_LANDMARK_MODEL` override, requiring SHA-256 `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff`. The pinned model is available under the private asset root and its hash was verified; it is never committed. Real extraction evidence still requires running on an authorized source clip and is not claimed by the frontend tests.

## Asset and path policy

Private datasets and outputs resolve below `FLARE_MODELS_DIR`; an explicit `FLARE_V4_MANIFEST` can select the input manifest. `GRID_FLARE_SRC` is an explicit pinned-source override and otherwise resolves to this checkout. No Falcon task/goal/evidence ledger is migrated. Private media, weights, and model assets are not committed.

## Verification

The frontend acceptance test is `python3 -m pytest tests/test_preprocess.py -q`. Its actual measured result and the contract SHA-256 are recorded in `docs/evidence/FX-03.json`. It is an implementation/numeric test only, not real ROI extraction or end-to-end media parity evidence.
