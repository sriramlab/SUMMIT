"""`summit sumstats genes`: read the inputs, form the burdens, test them, sum over pairs of carriers, write PREFIX.genes/."""
from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter
from typing import Sequence

import numpy as np

from ..core import io as core_io
from ..core import kinship
from ..core import tables as core_tables
from ..core.carriers import read_carriers
from ..core.genotype import open_genotypes, read_samples
from ..core.log import RunLog
from ..core.relatives import read_relatives
from ..gwas.bundle import write_text
from ..gwas.engine import Options, Outputs, run as run_pass
from ..gwas.related import Related
from ..gwas.run import genotype_entry, overlap_covariance, score_entries
from ..gwas.setup import prepare
from .burden import BurdenBlocks, burdens, make_sets
from .pairs import designs_of, pair_sums
from .sets import read_annotations, read_masks
from .store import KIND, SCHEMA, GeneStore, genes_path, set_names
from .variance import set_tests

BLOCK = 256                              # sets per block of the genotype pass


def run_genes(*, geno: str, pheno: str, out: str, annotations: str, masks: str | None = None,
              max_af: Sequence[float] = (0.01, 0.001), traits: Sequence[str] | None = None, covar: str | None = None,
              covariates: Sequence[str] | None = None, categorical: Sequence[str] = (), keep: str | None = None,
              binary: bool | Sequence[str] = False, relatives: str | None = None, options: Options | None = None, text: bool = False,
              overwrite: bool = False,
              missing: Sequence[str] = core_tables.DEFAULT_MISSING, keywords: Sequence[str] = ("genes",),
              status: str = "experimental", warnings: Sequence[str] = (), argv: Sequence[str] = (), quiet: bool = False) -> Path:
    """`relatives`: a table of the related people (summit.core.relatives.read_relatives). The tests are then corrected for them,
    and the pairs of carriers that the table lists take no part in the sums over pairs."""
    final = genes_path(out)
    if final.exists() and not overwrite:
        raise FileExistsError(f"{final} already exists; pass --overwrite to replace it")
    opts = replace(options or Options(), block=BLOCK)
    log = RunLog(out + ".genes", command="sumstats", argv=argv, quiet=quiet)
    for warning in warnings:
        log.warn(warning)
    try:
        setup = prepare(geno, pheno, traits, covar, covariates, categorical, keep, binary, missing, log=log)
        related = None
        if relatives is not None:
            related = Related(setup, read_relatives(relatives, *read_samples(setup.files), log=log), opts.threads, log)
        else:
            kinship.look(setup.files, setup.rows, opts.threads, log)
        genes = read_annotations(annotations, setup.bim, log)
        chosen = read_masks(masks, genes.classes)
        variants = np.unique(genes.variant)
        log.info(f"{len(genes.name)} genes, {variants.size} annotated variants, {len(chosen)} mask(s): {', '.join(chosen)}")
        files = open_genotypes(setup.files, setup.n_fam, len(setup.bim))
        carriers = read_carriers(files, setup.rows, variants, max(max_af), opts.threads)
        files.require_unchanged()
        files.close()
        frequent = int(((np.diff(carriers.ptr) == 0) & (carriers.minor > 0)).sum())
        log.info(f"{int((np.diff(carriers.ptr) > 0).sum())} variants at or below a frequency of {max(max_af):g} have carriers "
                 f"({carriers.ptr[-1]} in all, {carriers.ptr[-1] / setup.n:.0f} per person); {frequent} are more frequent and "
                 f"{int((carriers.minor == 0).sum())} have no carrier among the people analysed")
        sets = make_sets(genes, chosen, sorted(set(max_af), reverse=True), carriers)
        burden = burdens(sets, carriers, setup.n)
        sets.table.insert(7, "CARRIERS", np.diff(burden.indptr))
        log.info(f"{len(sets)} sets of variants (gene, mask, frequency limit) with carriers")
        tested = replace(setup, bim=sets.table.assign(SNP=set_names(sets.table)))
        with core_io.staged_directory(final, overwrite=overwrite) as stage:
            def alloc(name, shape, dtype):
                return np.lib.format.open_memmap(stage / f"{name}.npy", mode="w+", dtype=dtype, shape=shape)

            outputs = Outputs(setup.P, len(sets), alloc, [(m.family.name, m.T) for m in setup.score])
            summary = run_pass(tested, opts, outputs, log=log, source=BurdenBlocks(setup, burden, opts.threads))
            if related is not None:
                related.correct(outputs, setup)
            outputs.flush()
            for models in setup.score:
                models.family.write_refits(stage, outputs.refits[models.family.name], tested, models, 0)
            designs = designs_of(setup)
            clock = [perf_counter()]
            listed = None if related is None else related.relatives
            pairs = pair_sums(setup, sets, burden, carriers, designs, opts.threads, listed)
            clock.append(perf_counter())
            tests = set_tests(setup, sets, carriers, designs, opts.threads, listed)
            clock.append(perf_counter())
            for name, p in (("burden_p", tests.burden), ("skat_p", tests.skat), ("variants_p", tests.variants)):
                np.save(stage / f"{name}.npy", p.T)
            np.save(stage / "pair_products.npy", pairs.products.T.astype(np.float32))
            np.save(stage / "pair_coefficient.npy", pairs.coefficient.T.astype(np.float32))
            np.save(stage / "variation.npy", pairs.variation.T.astype(np.float32))
            np.save(stage / "explained.npy", pairs.explained)
            for name, values in zip(("overlap_c", "overlap_n"), overlap_covariance(setup)):
                np.save(stage / f"{name}.npy", values)
            sets.table.to_csv(stage / "sets.tsv", sep="\t", index=False)
            core_io.write_json(stage / "manifest.json", core_io.make_header(
                KIND, SCHEMA, command="sumstats", content=core_io.SHAREABLE, keywords=list(keywords), status=status,
                genotypes=genotype_entry(setup, len(setup.bim)), people_analysed=setup.n, covariates=list(setup.cov_names),
                masks={name: list(classes) for name, classes in chosen.items()}, max_af=sorted(set(map(float, max_af)), reverse=True),
                kinds=[[mask, float(limit)] for mask, limit in sets.kinds], block_genes=pairs.genes.tolist(),
                genes=len(genes.name), sets=len(sets), designs=int(designs.design.max()) + 1,
                missing_calls="no copy of the minor allele", **score_entries(setup, opts),
                **({} if related is None else {"relatives": related.entry()}),
                traits=[{**asdict(d), "design": int(k)} for d, k in zip(setup.designs, designs.design)],
                options=asdict(opts), summary={k: v for k, v in summary.items() if k != "timing"}))
        for name, seconds in {**summary["timing"], "pairs": clock[1] - clock[0], "tests": clock[2] - clock[1]}.items():
            log.time(name, seconds)
        if text:
            store = GeneStore(final)
            for name in store.traits:
                write_text(store, name, final / "text")
        log.info(f"wrote {final}")
        log.record.update({"output": str(final), "traits": setup.P, "sets": len(sets), "people": setup.n})
        log.close("done")
    except BaseException as error:
        log.close("failed", error=f"{type(error).__name__}: {error}")
        raise
    return final
