"""FX-08 -- executable coverage for the two native beam-search defects.

The test process itself runs under plain ``python3`` (no torch).  Every arm
that needs torch is executed through ``tools/check_beam_fix.py``, which
re-execs itself under a torch-capable interpreter; the CLI dispatch tests use
the interpreter reported by ``--print-interpreter``.

Covered here (AC4): the tiny sweep, variant dispatch (legacy/fixed/default),
unknown-mode fail-closed behaviour, and all seven named mutations.  The real
arm is env-gated: its fail-closed path always runs; its positive path runs
only when the private clip/checkpoint env is supplied.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CHECK = ROOT / "tools" / "check_beam_fix.py"
CLI = ROOT / "tools" / "beam_variant_cli.py"
EVIDENCE = ROOT / "docs" / "evidence" / "FX-08.json"
EVIDENCE_SUMS = ROOT / "docs" / "evidence" / "FX-08_SHA256SUMS"

PRIVATE_ENV = ("FLARE_FALCON_ROOT", "FLARE_PYTHON", "FLARE_MODELS_DIR",
               "FLARE_BEAM_CLIP", "FLARE_BEAM_CHECKPOINT")


def run_tool(script: Path, args, *, env=None, timeout=900):
    merged = os.environ.copy()
    for name in PRIVATE_ENV:
        merged.pop(name, None)
    if env:
        merged.update(env)
    return subprocess.run([sys.executable, str(script), *args],
                          cwd=ROOT, env=merged, text=True,
                          capture_output=True, timeout=timeout)


@pytest.fixture(scope="module")
def torch_python():
    proc = run_tool(CHECK, ["--print-interpreter"], timeout=300)
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)["torch_python"]


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    out = tmp_path_factory.mktemp("fx08-tiny") / "tiny.json"
    proc = run_tool(CHECK, ["--tiny", "--out", str(out)])
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return json.loads(out.read_text())["tiny"]


@pytest.fixture(scope="module")
def mutations():
    proc = run_tool(CHECK, ["--mutations"])
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return json.loads(proc.stdout)


def test_tiny_arm_thresholds_and_conventions(tiny):
    variants = tiny["variants"]
    assert set(variants) == {"legacy", "reorder_only", "encoder_only", "complete"}
    assert tiny["variants"]["legacy"]["incremental_reorder"] == "legacy"
    assert tiny["variants"]["complete"]["encoder_layout"] == "b2t"
    assert sorted(int(k) for k in variants["legacy"]["residuals"]) == [1, 2, 5, 15, 50]

    legacy = {int(k): v for k, v in variants["legacy"]["residuals"].items()}
    complete = {int(k): v for k, v in variants["complete"]["residuals"].items()}
    assert all(legacy[k] > 1e-3 for k in (5, 15, 50)), legacy
    assert all(complete[k] <= 1e-4 for k in (1, 2, 5, 15, 50)), complete
    assert tiny["k1_identical"] is True

    # Single-defect controls: the encoder-only (legacy reorder) and
    # reorder-only (legacy encoder) arms still show their residual at K >= 5.
    for name in ("reorder_only", "encoder_only"):
        residuals = {int(k): v for k, v in variants[name]["residuals"].items()}
        assert any(residuals[k] > 1e-3 for k in (5, 15, 50)), (name, residuals)

    direct = tiny["direct_reorder"]
    assert direct["identity_noop"] is True
    assert direct["permutation_changed"] is True
    assert direct["inverse_restores"] is True
    assert direct["legacy_noop"] is True

    modes = tiny["unknown_modes"]
    assert modes["incremental_reorder"]["raised"] is True
    assert modes["encoder_layout"]["raised"] is True
    assert modes["cli_bogus_exit_code"] != 0


def test_tiny_decoder_is_deterministic(tiny, tmp_path):
    assert tiny["decoder_state_sha256"] == tiny["decoder_state_sha256_second_build"]
    out = tmp_path / "second-tiny.json"
    second = run_tool(CHECK, ["--tiny", "--out", str(out)])
    assert second.returncode == 0, second.stdout + second.stderr
    again = json.loads(out.read_text())["tiny"]
    assert again["decoder_state_sha256"] == tiny["decoder_state_sha256"]
    assert again["variants"]["legacy"]["residuals"] == tiny["variants"]["legacy"]["residuals"]


def test_variant_dispatch_selects_the_pinned_callable(torch_python):
    expected = {
        "legacy": ("flare_ext.decode_legacy.beam_search",
                   "flare_ext/decode_legacy.py",
                   "ffc156c0dc10906b2a4c88b2fa1014b84a039d701c0d85ebd7ede79318316686"),
        "fixed": ("flare_ext.decode.beam_search_fixed_v1",
                  "flare_ext/decode.py",
                  "51101728ccb68a19428c8ee0f95775d1c6bdc8661cd35c07fca42600e67004b3"),
    }
    for variant, (callable_name, path, sha) in expected.items():
        proc = subprocess.run(
            [torch_python, str(CLI), "--decode-variant", variant, "--dispatch-report"],
            cwd=ROOT, text=True, capture_output=True, timeout=300,
            env={k: v for k, v in os.environ.items() if k not in PRIVATE_ENV})
        assert proc.returncode == 0, proc.stderr
        receipt = json.loads(proc.stdout)
        assert receipt["variant"] == variant
        assert receipt["selected_callable"] == callable_name
        assert receipt["variant_source_path"] == path
        assert receipt["variant_source_sha256"] == sha

    default = subprocess.run(
        [torch_python, str(CLI), "--dispatch-report"],
        cwd=ROOT, text=True, capture_output=True, timeout=300,
        env={k: v for k, v in os.environ.items() if k not in PRIVATE_ENV})
    assert default.returncode == 0, default.stderr
    receipt = json.loads(default.stdout)
    assert receipt["variant"] == "legacy"
    assert receipt["default_is_legacy"] is True
    assert receipt["variant_source_sha256"].startswith("ffc156c0")


def test_unknown_variant_fails_closed():
    proc = run_tool(CLI, ["--decode-variant", "bogus"], timeout=120)
    assert proc.returncode != 0
    assert "invalid choice" in proc.stderr or "unknown-decode-variant" in proc.stderr


def test_every_named_mutation_is_rejected(mutations):
    assert mutations["ok"] is True
    names = {m["name"] for m in mutations["mutations"]}
    assert names == {
        "legacy-equals-fixed forgery",
        "missing b2t layout",
        "missing scripting reorder",
        "K=1 token change",
        "reorder-only labelled complete",
        "encoder-only labelled complete",
        "forged evidence SHA",
    }
    assert all(m["rejected"] is True for m in mutations["mutations"])
    forged = next(m for m in mutations["mutations"] if m["name"] == "forged evidence SHA")
    assert forged["positive_control_reasons"] == []


def test_provenance_fails_closed_without_falcon_root():
    proc = run_tool(CHECK, ["--provenance"], timeout=120)
    assert proc.returncode != 0
    assert "FLARE_FALCON_ROOT" in proc.stderr


@pytest.mark.skipif(not os.environ.get("FLARE_FALCON_ROOT"),
                    reason="FLARE_FALCON_ROOT not set (provenance positive path)")
def test_provenance_verifies_pins():
    proc = run_tool(CHECK, ["--provenance"],
                    env={"FLARE_FALCON_ROOT": os.environ["FLARE_FALCON_ROOT"]},
                    timeout=300)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    summary = json.loads(proc.stdout)
    assert summary["ok"] is True
    assert summary["no_falcon_artifact_copied"] is True


def test_real_arm_fails_closed_without_assets():
    proc = run_tool(CHECK, ["--real"], timeout=300)
    assert proc.returncode != 0
    assert "missing-FLARE_BEAM_CLIP" in proc.stdout
    assert "missing-FLARE_BEAM_CHECKPOINT" in proc.stdout


@pytest.mark.skipif(not (os.environ.get("FLARE_BEAM_CLIP")
                         and os.environ.get("FLARE_BEAM_CHECKPOINT")
                         and os.environ.get("FLARE_PYTHON")),
                    reason="real clip/checkpoint env not supplied")
def test_real_arm_readings():
    env = {name: os.environ[name] for name in
           ("FLARE_BEAM_CLIP", "FLARE_BEAM_CHECKPOINT", "FLARE_PYTHON")}
    if os.environ.get("FLARE_MODELS_DIR"):
        env["FLARE_MODELS_DIR"] = os.environ["FLARE_MODELS_DIR"]
    proc = run_tool(CHECK, ["--real"], env=env, timeout=3600)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    summary = json.loads(proc.stdout)
    assert summary["T"] == 185
    assert summary["thresholds"]["legacy_gt_1e-3_k_ge_5"] is True
    assert summary["thresholds"]["complete_le_1e-4_all_k"] is True


def test_committed_evidence_checksums_verify():
    if not EVIDENCE.is_file() or not EVIDENCE_SUMS.is_file():
        pytest.skip("internal evidence receipt is not part of the public source snapshot")
    proc = subprocess.run(["sha256sum", "-c", str(EVIDENCE_SUMS)],
                          cwd=ROOT, text=True, capture_output=True, timeout=300)
    assert proc.returncode == 0, proc.stdout + proc.stderr
