"""Select a command before its thread/NUMA bootstrap or numerical imports."""
from __future__ import annotations

import sys


OVERVIEW = """usage: summit COMMAND [KEYWORD ...] [options]

commands:
  sumstats    GWAS summary statistics from genotypes and phenotypes
  ldscore     LD scores from genotypes (reference or in-sample)
  ldmatrix    regional LD matrices
  fit         heritability, genetic correlation and the models named by the keywords
  propagate   genetic covariance implied for derived phenotypes
  pgs         polygenic-score weights and scores
  epistasis   tests of gene-by-gene interaction
  report      a readable description and check of a SUMMIT output

keywords (after the command): gxe, nxe, quantile, binary, relatives, direct, ancestry, admixed

summit COMMAND --help lists the keywords, steps and options of a command; summit --version prints the version.
summit --help-flags lists the options of the previous, flag-based form (summit --h2, summit --rg, ...), which still
works."""


def main(argv=None):
    tokens = list(sys.argv[1:] if argv is None else argv)
    if tokens == ["--version"]:
        from . import __version__
        print(f"summit {__version__}")
        return 0
    if tokens in ([], ["-h"], ["--help"]):
        print(OVERVIEW)
        return 0
    if tokens[:1] == ["--help-flags"]:
        tokens = ["--help"]          # the options of the previous, flag-based form
    if tokens[:1] == ["sumstats"]:
        from .commands.sumstats import main as sumstats_main
        return sumstats_main(tokens[1:])
    if tokens[:1] == ["report"]:
        from .commands.report import main as report_main
        return report_main(tokens[1:])
    if tokens[:1] in (["ldscore"], ["ldmatrix"], ["fit"]):
        from .commands.translate import main as translate_main
        return translate_main(tokens[0], tokens[1:])
    if tokens[:1] in (["propagate"], ["pgs"], ["epistasis"]):
        from .commands.translate import is_legacy
        if not is_legacy(tokens[0], tokens[1:]):
            from .commands.translate import main as translate_main
            return translate_main(tokens[0], tokens[1:])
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
    if tokens[:1] == ["propagate"]:
        from .propagate.cli import main as propagate_main
        return propagate_main(tokens[1:])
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
