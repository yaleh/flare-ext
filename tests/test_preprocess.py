import hashlib
import numpy as np
import pytest

from flare_ext import preprocess


def test_flat_grey_96_to_88_numeric_parity_against_documented_formula():
    frame = np.full((1, 96, 96), 128, dtype=np.uint8)
    actual = preprocess.official_frontend(frame)
    expected = np.full((1, 88, 88),
        (np.float64(128) / 255.0 - 0.421) / 0.165, dtype=np.float32)
    assert actual.shape == (1, 88, 88)
    assert actual.dtype == np.float32
    np.testing.assert_array_equal(actual, expected)


def test_nonuniform_pixels_match_independent_float64_formula():
    frame = np.arange(96 * 96, dtype=np.uint32).reshape(1, 96, 96).astype(np.uint8)
    actual = preprocess.official_frontend(frame)
    expected = ((frame.astype(np.float64) / 255.0)[:, 4:92, 4:92] - 0.421) / 0.165
    np.testing.assert_array_equal(actual, expected.astype(np.float32))


def test_frontend_rejects_non_uint8_and_wrong_dimensions():
    with pytest.raises(preprocess.ContractViolation, match='frontend-input-not-uint8'):
        preprocess.official_frontend(np.zeros((96, 96), dtype=np.float32))
    with pytest.raises(preprocess.ContractViolation, match='frontend-input-not-96'):
        preprocess.official_frontend(np.zeros((1, 88, 88), dtype=np.uint8))


def test_landmark_model_override_must_match_pinned_sha(tmp_path, monkeypatch):
    model = tmp_path / 'fake-landmark.task'
    model.write_bytes(b'not-the-pinned-model')
    monkeypatch.setenv('FLARE_LANDMARK_MODEL', str(model))
    with pytest.raises(preprocess.ContractViolation, match='landmark-model-sha256-mismatch'):
        preprocess.resolve_model_path()


def test_frontend_contract_is_reproducible_and_does_not_claim_real_media(tmp_path):
    import json
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    out = tmp_path / 'contract.json'
    proc = subprocess.run([sys.executable, str(root / 'tools/build_frontend_contract.py'),
        '--root', str(root), '--out', str(out)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    contract = json.loads(out.read_text())
    assert contract['frontend']['crop_offset'] == 4
    assert contract['frontend']['normalize'] == '(x - 0.421) / 0.165'
    assert contract['roi']['real_media_extraction_verified'] is False
    assert contract['source_sha256']['flare_ext/preprocess.py'] == hashlib.sha256((root / 'flare_ext/preprocess.py').read_bytes()).hexdigest()
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    second = tmp_path / 'contract-second.json'
    rerun = subprocess.run([sys.executable, str(root / 'tools/build_frontend_contract.py'),
        '--root', str(root), '--out', str(second)], capture_output=True, text=True)
    assert rerun.returncode == 0, rerun.stderr
    assert hashlib.sha256(second.read_bytes()).hexdigest() == digest


def test_lip_roi_template_and_identity_similarity_are_stable():
    extractor = preprocess.OfficialLipROI(96, 96)
    assert extractor.template.shape == (68, 2)
    assert extractor.template.dtype == np.float64
    fit = preprocess.umeyama_similarity(extractor.template, extractor.template)
    assert fit['is_similarity'] is True
    assert fit['scale'] == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(fit['matrix'], [[1, 0, 0], [0, 1, 0]], atol=1e-12)
    assert len(extractor.template_sha256) == 64
    assert preprocess.FullFaceROI(96, 96).name == 'full_face'


def _synthetic_face():
    """A deterministic 68-point face on a 96x96 frame (no private media)."""
    return {
        'pts68': preprocess.canonical_68_full_face(),
        'area': 76.0 * 76.0,
        'bbox': [10.0, 10.0, 86.0, 86.0],
        'bbox_w': 76.0,
        'bbox_h': 76.0,
        'bbox_centre': [48.0, 48.0],
        'mouth_w': 20.0,
        'mouth_h': 8.0,
        'lip_centre': [48.0, 73.0],
    }


def test_roi_geometry_and_invalid_input_are_rejected():
    face = _synthetic_face()
    frame = np.full((96, 96, 3), 128, dtype=np.uint8)

    full = preprocess.FullFaceROI(96, 96)
    row = full.ingest(target_pts_us=0, source_pts_us=0,
                      source_frame_index=0, faces=[face])
    out = full.finalize({0: frame})
    assert out['face96'].shape == (1, 96, 96)
    assert out['face88'].shape == (1, 88, 88)
    left, top, side = out['face_crop_rect'][0]
    expected_side = int(round(min(
        max(preprocess.FACE_MULT * row['face_scale_px'], preprocess.FACE_MIN_SIDE),
        96.0)))
    assert side == expected_side
    assert 0 <= left <= 96 - side and 0 <= top <= 96 - side
    # The 88 crop is the same 4-pixel centre-crop as the frontend contract.
    assert out['face88'][0].shape == (88, 88)

    lip = preprocess.OfficialLipROI(96, 96)
    lip.ingest(target_pts_us=0, source_pts_us=0, source_frame_index=0,
               faces=[face], frame_rgb=frame)
    lip_out = lip.finalize()
    assert lip_out['lip96_official'].shape == (1, 96, 96)
    assert lip_out['lip88_official'].shape == (1, 88, 88)
    np.testing.assert_array_equal(lip_out['lip88_official'][0],
                                  lip_out['lip96_official'][0][4:92, 4:92])

    with pytest.raises(preprocess.ContractViolation, match='no-face'):
        preprocess.FullFaceROI(96, 96).ingest(0, 0, 0, [])
    with pytest.raises(preprocess.ContractViolation, match='official-lip-no-face'):
        preprocess.OfficialLipROI(96, 96).ingest(0, 0, 0, [], frame)
    with pytest.raises(preprocess.ContractViolation, match='full-face-no-frames'):
        preprocess.FullFaceROI(96, 96).finalize({})
    with pytest.raises(preprocess.ContractViolation, match='official-lip-no-frames'):
        preprocess.OfficialLipROI(96, 96).finalize()
