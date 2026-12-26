"""`summit pgs loco`: read the inputs, fit the traits, write PREFIX.loco/."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Sequence

import numpy as np

from ..core import io as core_io
from ..core import kinship
from ..core import tables as core_tables
from ..core.genotype import read_samples
from ..core.log import RunLog
from ..core.loco import create_scores, finish_store, store_path
from ..core.relatives import read_relatives
from ..core.runtime import memory_budget
from ..gwas.run import genotype_entry
from ..gwas.setup import prepare
from .fit import Options, fit, memory_needed


def run_loco(*, geno: str, pheno: str, out: str, traits: Sequence[str] | None = None, covar: str | None = None,
             covariates: Sequence[str] | None = None, categorical: Sequence[str] = (), keep: str | None = None,
             variants: str | None = None, pairs: str | None = None, options: Options | None = None, overwrite: bool = False,
             missing: Sequence[str] = core_tables.DEFAULT_MISSING, memory_gib: float | None = None, argv: Sequence[str] = (),
             quiet: bool = False) -> Path:
    """`pairs`: a table of the related people (see summit.core.relatives.read_relatives), whose trait values are then left out of each
    other's predictions."""
    final, options = store_path(out), options or Options()
    if final.exists() and not overwrite:
        raise FileExistsError(f"{final} already exists; pass --overwrite to replace it")
    log = RunLog(str(final), command="pgs loco", argv=argv, quiet=quiet)
    try:
        setup = prepare(geno, pheno, traits, covar, covariates, categorical, keep, None, missing, log=log)
        chosen = None if variants is None else _listed(variants, setup.bim, log)
        fid, iid = read_samples(setup.files)
        relatives = None if pairs is None else read_relatives(pairs, fid, iid, log=log)
        related = 0
        if relatives is not None:
            near = relatives.among(setup.rows)
            related = near.people.size
            log.info(f"{near.pairs} pair(s) of related people among those analysed, {related} people; no one's prediction uses the "
                     "trait values of the person's relatives")
        else:
            kinship.look(setup.files, setup.rows, None, log)
        needed = memory_needed(setup.n, setup.P, len(setup.bim) if chosen is None else chosen.size, options, related)
        free = memory_budget(memory_gib)
        if needed > free:
            raise MemoryError(f"the fit needs about {needed / 2 ** 30:.1f} GiB and may use {free / 2 ** 30:.1f}; give more memory, "
                              "or fewer traits at a time with --trait, or fewer variants with --variants")
        with core_io.staged_directory(final, overwrite=overwrite) as stage:
            with TemporaryDirectory(dir=stage, ignore_cleanup_errors=True) as scratch:      # predictions with the other priors
                held = []

                def create(chromosomes):
                    held.append(create_scores(Path(scratch) if held else stage, setup.P, len(chromosomes), setup.n, len(held)))
                    return held[-1]

                found = fit(setup, options, create, log, chosen, relatives)
                del held[1:]
            finish_store(stage, held.pop(), [dict(name=d.name, people=int(d.n), explained=float(found.explained[t]),
                                                  heritability=float(found.heritability[t]),
                                                  combined=[round(float(g), 6) for g in found.combined[:, t]],
                                                  own=[round(float(h), 6) for h in found.own[:, :, t].sum(axis=1)])
                                             for t, d in enumerate(setup.designs)],
                         found.chromosomes, fid[found.people], iid[found.people],
                         None if relatives is None else relatives.among(found.people), variants=found.variants, method=asdict(options),
                         passes=len(found.history), genotypes=genotype_entry(setup, len(setup.bim)), covariates=list(setup.cov_names))
        for t, design in enumerate(setup.designs[:20]):
            log.info(f"{design.name}: n = {design.n}, heritability {found.heritability[t]:.3f}, "
                     f"{100 * found.explained[t]:.2f}% of the variance predicted out of sample")
        log.info(f"wrote {final} (one value per person, trait and chromosome: participant-level data)")
        log.record.update({"output": str(final), "traits": setup.P, "people": setup.n, "variants": found.variants})
        log.close("done")
    except BaseException as error:
        log.close("failed", error=f"{type(error).__name__}: {error}")
        raise
    return final


def _listed(path: str, bim, log) -> np.ndarray:
    """Rows of the variants whose IDs the file lists, one per line (first column)."""
    with open(path, encoding="utf-8") as handle:
        wanted = {line.split()[0] for line in handle if line.strip()}
    rows = np.flatnonzero(bim["SNP"].isin(wanted).to_numpy())
    if not rows.size:
        raise core_tables.TableError(f"--variants {path}: none of its {len(wanted)} IDs is in the genotype files")
    log.info(f"{rows.size} of {len(bim)} variants are listed in {path}")
    return rows
