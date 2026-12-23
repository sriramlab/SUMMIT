"""Planning and inspection CLI for generalized per-variant GxE LD scores."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from summit.cli_options import ArgumentParser, gib_bytes

from summit.context.spec import canonical_json
from summit.ldscore.generalized_gxe_reference_v1 import (
    load_generalized_gxe_variant_reference_v1,
)
from summit.ldscore.generalized_gxe_variant import (
    DEFAULT_FP32_TARGET_PERSON_CHUNK,
    DEFAULT_VARIANT_LAYER_STRATA,
    GENERALIZED_GXE_VARIANT_SCIENTIFIC_CONTRACT,
    GeneralizedGxEPlanInputs,
    plan_generalized_gxe_variant_work,
)


def build_parser() -> argparse.ArgumentParser:
    parser = ArgumentParser(
        prog="summit reference",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            "Plan or inspect the generalized per-variant SUMMIT-GxE LD-score "
            "reference. This is the variant-probe, exactly-two-pass estimator; "
            "it is not the sample-probe contextual action estimator."
        ),
        epilog="For cross-trait reference Z moments, use summit reference zpass --help.",
    )
    subcommands = parser.add_subparsers(dest="command", required=True)
    plan = subcommands.add_parser(
        "plan", help="dry-run the exact two-pass work and memory plan"
    )
    for option, destination in (
        ("--samples", "num_samples"),
        ("--variants", "num_variants"),
        ("--basis", "num_basis"),
        ("--annotations", "num_annotations"),
    ):
        plan.add_argument(option, dest=destination, type=int, required=True)
    plan.add_argument("--nvecs", dest="num_probes", type=int, required=True,
                      help="Number of variant-axis random probes.")
    plan.add_argument("--memory-gib", required=True, dest="memory_limit_bytes", type=gib_bytes,
                        help="Reference work-plan budget in GiB.")
    plan.add_argument("--genotype-format", choices=("bed", "pgen"), required=True)
    plan.add_argument("--num-threads", dest="threads", type=int, default=1)
    plan.add_argument("--fixed-effect-rank", type=int, default=0)
    plan.add_argument("--block-size", dest="variant_block_width", type=int, default=None,
                      help="SNPs read and processed together; default 4096, or on GPUs what their memory holds.")
    plan.add_argument("--device-count", type=int, default=0,
                      help="GPUs the run would use (default 0, the processor).")
    plan.add_argument("--device-memory-gib", dest="device_memory_bytes", type=gib_bytes, default=0,
                      help="Free memory of each GPU in GiB, needed with --device-count.")
    plan.add_argument(
        "--component-diagonal-sample-tile-width", type=int, default=1024
    )
    plan.add_argument("--rhs-tile-columns", type=int)
    plan.add_argument(
        "--target-layout", choices=("symmetric", "ordered"),
        default="symmetric",
        help=("Pass-2 target layout to budget: 'symmetric' is the native "
              "executor's layout (one product per distinct context product "
              "plus a rank-R correction); 'ordered' is the Python reference "
              "layout with Q^2 products."),
    )
    plan.add_argument(
        "--target-family-count", type=int,
        help=("Distinct nonzero context products phi_a*phi_c (symmetric "
              "layout); defaults to the upper bound Q(Q+1)/2."),
    )
    plan.add_argument(
        "--target-precision", choices=("fp32", "fp64"), default=None,
        help=("Arithmetic of the pass-2 target product: 'fp32' with FP64 "
              "accumulation across person chunks (default for the symmetric "
              "layout when the native build has it, which needs OpenBLAS) or "
              "'fp64' (the only choice for the ordered layout)."),
    )
    plan.add_argument(
        "--target-person-chunk", type=int,
        help=("People per FP32 SGEMM call (FP32 only); defaults to "
              f"{DEFAULT_FP32_TARGET_PERSON_CHUNK}."),
    )
    plan.add_argument(
        "--probe-column-diagnostic", action=argparse.BooleanOptionalAction,
        default=None,
        help=("Budget the per-probe-column numerators (B x C x C, summed over "
              "SNPs) from which the fit estimates the variance the random "
              "vectors add; on by default for the symmetric layout."),
    )
    plan.add_argument(
        "--rhs-policy", choices=("auto", "precompute", "tiled"), default="auto"
    )
    panel = plan.add_mutually_exclusive_group()
    panel.add_argument(
        "--per-variant-panel", action="store_true",
        help=("Budget the per-SNP directional LD scores (M x P x C, about "
              "44 GB for 450,000 SNPs, 10 basis columns and 4 SNP classes). "
              "By default the reference keeps only their sums within the "
              "--njack jackknife blocks, which is all the fit needs. "
              "--mode composable always keeps them."),
    )
    # The panel is omitted by default; the old opt-out is accepted unchanged.
    panel.add_argument(
        "--omit-per-variant-panel", action="store_true", help=argparse.SUPPRESS
    )
    plan.add_argument(
        "--njack", dest="num_inference_blocks", type=_block_count, default=200,
        help=("Jackknife blocks whose sums of the per-SNP scores the "
              "reference keeps (J x C x C); default 200."),
    )
    plan.add_argument(
        "--variant-layer", action=argparse.BooleanOptionalAction, default=True,
        help=("Budget the variant layer, a small per-SNP table with which a "
              "fit can leave out SNPs that a study lacks or that the analysis "
              "excludes (--no-variant-layer to omit it)."),
    )
    plan.add_argument(
        "--variant-strata", type=_strata_count, default=DEFAULT_VARIANT_LAYER_STRATA,
        help=("Minor-allele-frequency strata of the variant layer per "
              f"chromosome and SNP class; default {DEFAULT_VARIANT_LAYER_STRATA}."),
    )
    plan.add_argument(
        "--chromosomes", dest="num_chromosomes", type=int, default=22,
        help="Chromosomes among the SNPs (variant layer); default 22.",
    )
    plan.add_argument(
        "--same-person-control-variate", action=argparse.BooleanOptionalAction, default=None,
        help=("Subtract from every random-vector numerator its same-person part and add back its exact mean; on by "
              "default with the symmetric target layout (--no-same-person-control-variate for references as built "
              "before 21 December 2026)."),
    )
    plan.add_argument(
        "--third-moments", action="store_true",
        help=("Budget the third-moment sketches of the optional normalization term (needs the variant layer and at "
              "least 4 random vectors)."),
    )
    plan.add_argument(
        "--mode", choices=("summary", "composable"), default="summary"
    )

    inspect = subcommands.add_parser(
        "inspect", help="validate and summarize a closed V1 reference artifact"
    )
    inspect.add_argument("artifact", type=Path)
    return parser


def _block_count(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        number = 0
    if number < 2:
        raise argparse.ArgumentTypeError("--njack takes a number of blocks, 2 or more")
    return number


def _strata_count(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        number = 0
    if not 1 <= number <= 255:
        raise argparse.ArgumentTypeError("--variant-strata takes a number from 1 to 255")
    return number


def _plan(args: argparse.Namespace) -> dict:
    panel = args.per_variant_panel or args.mode == "composable"
    if (args.device_count > 0) != (args.device_memory_bytes > 0):
        raise ValueError("--device-count and --device-memory-gib go together")
    work = plan_generalized_gxe_variant_work(
        GeneralizedGxEPlanInputs(
            num_samples=args.num_samples,
            num_variants=args.num_variants,
            num_basis=args.num_basis,
            num_annotations=args.num_annotations,
            num_probes=args.num_probes,
            memory_limit_bytes=args.memory_limit_bytes,
            genotype_format=args.genotype_format,
            fixed_effect_rank=args.fixed_effect_rank,
            threads=args.threads,
            preferred_variant_block_width=args.variant_block_width,
            preferred_rhs_tile_columns=args.rhs_tile_columns,
            target_layout=args.target_layout,
            target_family_count=args.target_family_count,
            rhs_policy=args.rhs_policy,
            write_directional_panel=panel,
            num_inference_blocks=args.num_inference_blocks,
            component_diagonal_sample_tile_width=(
                args.component_diagonal_sample_tile_width
            ),
            write_composable_payload=args.mode == "composable",
            target_precision=args.target_precision,
            target_person_chunk=args.target_person_chunk,
            probe_column_diagnostic=args.probe_column_diagnostic,
            variant_layer_strata=args.variant_strata if args.variant_layer else 0,
            num_variant_partitions=args.num_chromosomes if args.variant_layer else 0,
            same_person_control_variate=args.same_person_control_variate,
            third_moments=bool(args.third_moments),
            device_count=args.device_count,
            device_memory_bytes=args.device_memory_bytes,
        )
    )
    return {
        "command": "generalized-gxe-variant-ldscore-plan",
        "dry_run": True,
        "scientific_contract": GENERALIZED_GXE_VARIANT_SCIENTIFIC_CONTRACT,
        "probe_axis": "variant",
        "reference_estimation_jackknife": "none",
        "publication_mode": args.mode,
        "privacy_warning": (
            "composable output is sample-aligned and should not be publicly shared"
            if args.mode == "composable"
            else None
        ),
        "planned_reference_genotype_passes": 2,
        "per_variant_panel": "stored" if panel else "omitted",
        "variant_layer": "stored" if args.variant_layer else "omitted",
        "work_plan": work.to_dict(),
    }


def _inspect(path: Path) -> dict:
    artifact = load_generalized_gxe_variant_reference_v1(path)
    axes = artifact.manifest["axes"]
    return {
        "command": "generalized-gxe-variant-ldscore-inspect",
        "valid": True,
        "kind": artifact.manifest["kind"],
        "scientific_contract": artifact.manifest["scientific_contract"],
        "probe_axis": artifact.manifest["probe_axis"],
        "jackknife_method": artifact.manifest["jackknife_method"],
        "same_person_jackknife": artifact.manifest["same_person_jackknife"],
        "same_person_method": artifact.manifest["same_person_method"],
        "publication_mode": artifact.publication_mode,
        "dimensions": {
            "N": axes["samples"]["count"],
            "M": axes["variants"]["count"],
            "Q": len(axes["basis"]["names"]),
            "P": len(axes["pairs"]["table"]),
            "K": len(axes["annotations"]["names"]),
            "C": len(axes["components"]["table"]),
            "J": len(artifact.block_labels),
            "B": artifact.manifest["randomization"]["probe_count"],
        },
        "reference_build": artifact.reference_build,
        "probe_noise_diagnostic_available": (
            artifact.probe_directed_numerator is not None
        ),
        "context_fourth_moments_standardized": dict(
            artifact.manifest["diagnostics"].get(
                "context_fourth_moments_standardized", {}
            )
        ) or None,
        "pass_ledger": dict(artifact.manifest["pass_ledger"]),
        "performance_ledger": dict(artifact.manifest["performance_ledger"]),
        "per_variant_panel": dict(artifact.manifest["per_variant_panel"]),
        "variant_layer": _layer_summary(artifact),
        "target_restriction": _restriction_summary(artifact),
    }


def _layer_summary(artifact) -> dict | None:
    if not artifact.has_variant_layer:
        return None
    record = artifact.manifest["variant_layer"]
    return {
        "chromosomes": list(record["partitions"]["labels"]),
        "strata_per_chromosome_and_annotation": record["strata"]["per_partition_and_annotation"],
    }


def _restriction_summary(artifact) -> dict | None:
    record = artifact.target_restriction
    if record is None:
        return None
    return {
        "kept_variants": record["kept_variants"],
        "dropped_variants": record["dropped_variants"],
        "kept_weight_fraction": dict(record["kept_weight_fraction"]),
        "largest_approximated_share": record["largest_approximated_share"],
        "emptied_blocks": list(record["emptied_blocks"]),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "plan":
        result = _plan(args)
    elif args.command == "inspect":
        result = _inspect(args.artifact)
    else:
        parser.error("unsupported command")
    print(canonical_json(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
