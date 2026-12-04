"""Unit checks for the FX-04 native parity comparator and receipt validator.

The heavy real-decode runs are exercised by the documented CLI commands; these
tests pin the fail-closed comparison dimensions and the receipt gate so that a
legacy-only receipt, a fixed-module SHA mismatch or a missing fixed anchor can
never be reported as a valid parity result.
"""
import copy
import json

from tools.compare_native_parity import (
    ANCHOR_RUNTIME_REL,
    CHECKPOINT_SHA,
    FALCON_BUGFIX_SHA,
    FIXED_MODULE_SHA,
    FIXED_VERSION,
    MIGRATED_LEGACY_MODULES,
    ROOT,
    compare,
    main,
    sha256_tree,
    validate_receipt,
)


def readings():
    return {
        "decode": {
            "T": 2,
            "token_ids": [11, 2],
            "token_ids_sha256": "a" * 64,
            "hypothesis": "sample text",
            "hypothesis_sha256": "b" * 64,
            "hypothesis_normalised_chars_sha256": "c" * 64,
            "clip_id": "clip:sent000",
            "route": "A2_real_face_plus_official_lip",
        },
        "input_tensor_sha256": "d" * 64,
        "logits": {"shape": [1, 2, 10], "array_sha256": "e" * 64},
        "strict": {
            "encoder": {"missing_count": 0, "unexpected_count": 0},
            "decoder": {"missing_count": 0, "unexpected_count": 0},
        },
    }


def variant_section(name):
    return {
        "decode_variant": name,
        "clip_id": "clip:sent000",
        "route": "A2_real_face_plus_official_lip",
        "frames": 2,
        "beam_size": 50,
        "checkpoint_sha256": CHECKPOINT_SHA,
        "input_tensor_sha256": "d" * 64,
        "token_ids": [11, 2],
        "token_ids_sha256": "a" * 64,
        "text": "sample text",
        "text_sha256": "b" * 64,
        "tensor_sha256": "e" * 64,
        "comparison": {"identical": True, "reasons": []},
        "identical": True,
    }


def complete_receipt():
    legacy = variant_section("legacy")
    legacy["anchor"] = {
        "source_root": "$FLARE_ANCHOR_SOURCE_ROOT",
        "source_sha256": {
            "runtime": "1" * 64,
            "native_decode": "2" * 64,
            "frontend_helper": "3" * 64,
        },
    }
    legacy["migrated"] = {
        "source_root": "$REPO_ROOT",
        "source_sha256": sha256_tree(ROOT, MIGRATED_LEGACY_MODULES),
    }
    fixed = variant_section("fixed")
    fixed["fixed_module_sha256"] = FIXED_MODULE_SHA
    fixed["version_constant"] = FIXED_VERSION
    fixed["falcon_evidence_sha256"] = FALCON_BUGFIX_SHA
    fixed["anchor"] = {
        "source_root": "$FLARE_ANCHOR_SOURCE_ROOT",
        "fixed_module_sha256": FIXED_MODULE_SHA,
        "version_constant": FIXED_VERSION,
        "falcon_evidence_sha256": FALCON_BUGFIX_SHA,
        "anchor_present": True,
    }
    fixed["migrated"] = {
        "source_root": "$REPO_ROOT",
        "fixed_module_sha256": FIXED_MODULE_SHA,
        "version_constant": FIXED_VERSION,
    }
    return {
        "schema": "flare-ext-native-parity/v2",
        "task": "FX-04",
        "upstream_pin": "7c8f76c788a01f9270a3badfd2eeab45a979c44a",
        "checkpoint_sha256": CHECKPOINT_SHA,
        "variants": {"legacy": legacy, "fixed": fixed},
    }


def test_identical_native_outputs_pass():
    assert compare(readings(), readings()) == {"identical": True, "reasons": []}


def test_each_parity_dimension_is_fail_closed():
    anchor, migrated = readings(), readings()
    migrated["input_tensor_sha256"] = "0" * 64
    migrated["decode"]["token_ids"] = [11, 3]
    migrated["decode"]["hypothesis"] = "different"
    migrated["logits"]["array_sha256"] = "1" * 64
    migrated["strict"]["encoder"]["missing_count"] = 1
    result = compare(anchor, migrated)
    assert result["identical"] is False
    assert set(result["reasons"]) == {
        "input-tensor-sha256-mismatch",
        "decode-token_ids-mismatch",
        "decode-hypothesis-mismatch",
        "logits-sha256-mismatch",
        "strict-load-counts-mismatch",
    }


def test_complete_receipt_validates():
    assert validate_receipt(complete_receipt()) == []


def test_legacy_only_receipt_is_rejected():
    receipt = complete_receipt()
    del receipt["variants"]["fixed"]
    assert "missing-variant:fixed" in validate_receipt(receipt)


def test_fixed_only_receipt_is_rejected():
    receipt = complete_receipt()
    del receipt["variants"]["legacy"]
    assert "missing-variant:legacy" in validate_receipt(receipt)


def test_fixed_module_sha_mismatch_is_rejected():
    receipt = complete_receipt()
    receipt["variants"]["fixed"]["migrated"]["fixed_module_sha256"] = "0" * 64
    assert "fixed:migrated-fixed-module-sha-mismatch" in validate_receipt(receipt)

    receipt = complete_receipt()
    receipt["variants"]["fixed"]["anchor"]["fixed_module_sha256"] = "0" * 64
    assert "fixed:anchor-fixed-module-sha-mismatch" in validate_receipt(receipt)


def test_missing_fixed_anchor_is_rejected():
    receipt = complete_receipt()
    receipt["variants"]["fixed"]["anchor"]["anchor_present"] = False
    assert "fixed:anchor-missing" in validate_receipt(receipt)

    receipt = complete_receipt()
    del receipt["variants"]["fixed"]["anchor"]
    errors = validate_receipt(receipt)
    assert "fixed:anchor-missing" in errors


def test_missing_falcon_evidence_binding_is_rejected():
    receipt = complete_receipt()
    receipt["variants"]["fixed"]["anchor"]["falcon_evidence_sha256"] = None
    assert "fixed:falcon-evidence-sha-mismatch" in validate_receipt(receipt)


def test_fixed_version_constant_is_required():
    receipt = complete_receipt()
    receipt["variants"]["fixed"]["migrated"]["version_constant"] = "something-else"
    assert ("fixed:migrated-version-constant-mismatch"
            in validate_receipt(receipt))


def test_legacy_must_bind_its_own_sources():
    receipt = complete_receipt()
    receipt["variants"]["legacy"]["anchor"]["source_sha256"] = {}
    receipt["variants"]["legacy"]["migrated"]["source_sha256"] = {}
    errors = validate_receipt(receipt)
    assert "legacy:missing-anchor-runtime-binding" in errors
    assert "legacy:missing-anchor-legacy-module-binding" in errors
    assert "legacy:missing-migrated-source-binding" in errors


def test_tampered_readings_are_rejected():
    receipt = complete_receipt()
    receipt["variants"]["legacy"]["token_ids"] = []
    receipt["variants"]["fixed"]["identical"] = False
    errors = validate_receipt(receipt)
    assert "legacy:token-ids-missing" in errors
    assert "fixed:not-identical" in errors


def test_check_cli_exit_codes(tmp_path):
    good = tmp_path / "good.json"
    good.write_text(json.dumps(complete_receipt()), encoding="utf-8")
    assert main(["--check", str(good)]) == 0

    bad = tmp_path / "legacy-only.json"
    receipt = copy.deepcopy(complete_receipt())
    del receipt["variants"]["fixed"]
    bad.write_text(json.dumps(receipt), encoding="utf-8")
    assert main(["--check", str(bad)]) == 1

    missing = tmp_path / "missing.json"
    assert main(["--check", str(missing)]) == 1


def test_anchor_runtime_relative_path_is_pinned():
    assert ANCHOR_RUNTIME_REL == (
        "experiments_weak_voice/grid_h50_skill/scripts/flare_native_runtime.py")
