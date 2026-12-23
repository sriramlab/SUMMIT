from __future__ import annotations

import json
from pathlib import Path

import pytest

from summit.ldscore.generalized_gxe_reference_v1 import (
    write_generalized_gxe_variant_reference_v1,
)
from summit.ldscore.generalized_gxe_variant_cli import build_parser, main
from test_generalized_gxe_reference_v1 import _artifact


def _plan_arguments() -> list[str]:
    return [
        "plan",
        "--samples",
        "200",
        "--variants",
        "1000",
        "--basis",
        "3",
        "--annotations",
        "2",
        "--nvecs",
        "16",
        "--memory-gib",
        "2",
        "--genotype-format",
        "bed",
        "--num-threads",
        "2",
        "--omit-per-variant-panel",
    ]


def test_help_names_variant_probe_two_pass_estimator() -> None:
    help_text = " ".join(build_parser().format_help().split())
    assert "summit reference" in help_text
    assert "variant-probe" in help_text
    assert "exactly-two-pass" in help_text
    assert "sample-probe contextual action estimator" in help_text


def test_dry_run_reports_exact_two_passes_and_no_estimator_jackknife(
    capsys,
) -> None:
    assert main(_plan_arguments()) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["dry_run"] is True
    assert result["probe_axis"] == "variant"
    assert result["planned_reference_genotype_passes"] == 2
    assert result["work_plan"]["descriptor"]["planned_complete_passes"] == 2
    assert result["reference_estimation_jackknife"] == "none"


def test_inspect_validates_and_summarizes_closed_artifact(
    tmp_path: Path, capsys
) -> None:
    path = write_generalized_gxe_variant_reference_v1(
        _artifact(omit_panel=True), tmp_path / "reference"
    )
    assert main(["inspect", str(path)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["valid"] is True
    assert result["kind"] == (
        "summit.generalized_gxe.variant_ldscore_reference"
    )
    assert result["dimensions"] == {
        "N": 7,
        "M": 5,
        "Q": 3,
        "P": 6,
        "K": 2,
        "C": 12,
        "J": 2,
        "B": 11,
    }
    assert result["pass_ledger"]["observed_reference_genotype_passes"] == 2
    assert result["per_variant_panel"]["storage"] == "omitted"


def test_plan_covers_gpus_and_names_the_panel_that_does_not_fit(capsys) -> None:
    # 490,000 people, ten million variants, ten contexts and four SNP classes on one 45 GiB GPU.
    size = ["plan", "--samples", "490000", "--variants", "10000000", "--basis", "10", "--annotations", "4",
            "--nvecs", "128", "--memory-gib", "200", "--genotype-format", "pgen", "--num-threads", "8"]
    assert main([*size, "--device-count", "1", "--device-memory-gib", "45"]) == 0
    work = json.loads(capsys.readouterr().out)["work_plan"]
    assert work["tiling"]["device_count"] == 1 and work["output_size_bytes"] < 2e9
    with pytest.raises(ValueError, match="go together"):
        main([*size, "--device-count", "1"])
    with pytest.raises(MemoryError, match="alone take 968 GB"):
        main([*size, "--mode", "composable"])
