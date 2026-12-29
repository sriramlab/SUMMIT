"""Select a command before its thread/NUMA bootstrap or numerical imports."""
from __future__ import annotations

import sys


def overview() -> str:
    """The text of summit --help, from the declared commands and keywords."""
    from .commands import registry

    lines = ["usage: summit COMMAND [KEYWORD ...] [options]", "", "commands:"]
    lines += [f"  {c.name:<11} {c.summary}" for c in registry.commands().values()]
    lines += ["", f"keywords (after the command): {', '.join(registry.keywords())}", "",
              "summit relatives find lists the related people of a sample, for the option --pairs of these commands.",
              "summit COMMAND --help lists the keywords, steps and options of a command; summit --version prints the "
              "version.",
              "summit --help-flags lists the options of the previous, flag-based form (summit --h2, summit --rg, ...), "
              "which still",
              "works."]
    return "\n".join(lines)


def main(argv=None):
    tokens = list(sys.argv[1:] if argv is None else argv)
    if tokens == ["--version"]:
        from . import __version__
        print(f"summit {__version__}")
        return 0
    if tokens in ([], ["-h"], ["--help"]):
        print(overview())
        return 0
    if tokens[:1] == ["--help-flags"]:
        tokens = ["--help"]          # the options of the previous, flag-based form
    if tokens and not tokens[0].startswith("-"):
        from .commands import registry
        command = registry.commands().get(tokens[0])
        if command is not None and not command.is_legacy(tokens[1:]):
            return command.run(tokens[1:])
    if tokens[:1] == ["pcgc-cross"]:
        from .pcgc.cross_gxe_cli import main as cross_main
        return cross_main(tokens[1:])
    if tokens[:1] == ["epistasis"]:
        from .epistasis.cli import main as epistasis_main
        return epistasis_main(tokens[1:])
    if tokens[:1] == ["local-ancestry"]:
        from .local_ancestry.__main__ import main as local_ancestry_main
        return local_ancestry_main(tokens[1:])
    if tokens[:1] == ["admixed-ld"]:
        from .admixed_ld.__main__ import main as admixed_ld_main
        return admixed_ld_main(tokens[1:])
    if tokens[:1] == ["relatives"]:
        from .relatives.__main__ import main as relatives_main
        return relatives_main(tokens[1:])
    if tokens[:1] == ["quantile"]:
        from .quantile.cli import main as quantile_main
        return quantile_main(tokens[1:])
    if tokens[:1] == ["longitudinal"]:
        from .longitudinal.cli import main as longitudinal_main
        return longitudinal_main(tokens[1:])
    if tokens[:1] == ["genes"]:
        from .genes.cli import main as genes_main
        return genes_main(tokens[1:])
    if tokens[:1] == ["survival"]:
        from .gwas.survival_results import main as survival_main
        return survival_main(tokens[1:])
    if tokens[:1] == ["local"]:
        from .local.cli import main as local_main
        return local_main(tokens[1:])
    if tokens[:1] == ["factor"]:
        from .factor.cli import main as factor_main
        return factor_main(tokens[1:])
    if tokens[:1] == ["propagate"]:
        from .propagate.cli import main as propagate_main
        return propagate_main(tokens[1:])
    if tokens[:1] == ["loco"]:
        from .loco.cli import main as loco_main
        return loco_main(tokens[1:])
    if tokens[:1] == ["mixed"]:
        from .sumstats.mixed import main as mixed_main
        return mixed_main(tokens[1:])
    if tokens[:1] == ["pgs"]:
        from .prediction.cli import main as pgs_main
        return pgs_main(tokens[1:])
    if tokens[:1] == ["reference"] and tokens[1:2] != ["zpass"]:
        from .ldscore.generalized_gxe_variant_cli import main as reference_main
        return reference_main(tokens[1:])
    # The legacy CLI reads argv during import to establish its runtime. Keep
    # that ordering, and retain it for the existing reference zpass command.
    original = sys.argv
    try:
        sys.argv = [original[0], *tokens]
        from .cli import main as legacy_main
        return legacy_main()
    finally:
        sys.argv = original


if __name__ == "__main__":
    raise SystemExit(main())
