"""`summit sumstats` from genotypes: read the inputs, run the genotype pass, write PREFIX.sumstats/."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import asdict, replace
from pathlib import Path
from typing import Sequence

import numpy as np

from ..core import genotype as core_genotype
from ..core import io as core_io
from ..core import kinship
from ..core import loco as core_loco
from ..core import tables as core_tables
from ..core import variants as core_variants
from ..core.devices import choose_devices
from ..core.log import RunLog
from ..core.relatives import read_relatives
from . import bundle as bundle_mod
from . import loco as loco_mod
from . import parts as parts_mod
from . import related as related_mod
from .engine import Options, Outputs, run as run_pass
from .setup import prepare


def run_sumstats(*, geno: str, pheno: str, out: str, traits: Sequence[str] | None = None, covar: str | None = None,
                 covariates: Sequence[str] | None = None, categorical: Sequence[str] = (), keep: str | None = None,
                 binary: bool | Sequence[str] = False, options: Options | None = None, text: bool = False,
                 overwrite: bool = False, missing: Sequence[str] = core_tables.DEFAULT_MISSING,
                 anchor_min: int = 512, keywords: Sequence[str] = (), status: str = "validated",
                 warnings: Sequence[str] = (), argv: Sequence[str] = (), quiet: bool = False,
                 part: tuple[int, int] | None = None, families: dict | None = None, made_by: dict | None = None,
                 predictors: str | None = None, pairs: str | None = None, family_options: dict | None = None) -> Path:
    """Summary statistics of every trait from genotypes, written to OUT.sumstats/. Returns that path.

    ``binary`` selects the traits with the logistic score test (see setup.prepare); ``families`` = {family name: trait
    names} gives traits to other registered score-test families (summit.gwas.families), and ``family_options`` = {family
    name: {option: value}} their options. ``made_by``: the aggregate record of the step that made the traits, kept in the
    manifest for the fits that read it.

    ``predictors``: the output of summit pgs loco. The statistics on the residuals of the other chromosomes' predictors then
    go to OUT.loco.sumstats/, with the score tests (see summit.gwas.loco), and OUT.sumstats/ has the least-squares ones.

    ``pairs``: a table of the related people (see summit.core.relatives.read_relatives), for whom the statistics are then corrected.
    Predictors made with such a table bring it along.

    ``part`` = (K, N): only the K-th of N contiguous ranges of the variants, written to OUT.part-K-of-N.sumstats/ with its
    log and run record beside it (see summit.gwas.parts)."""
    opts = options or Options()
    if part is not None:
        part = (int(part[0]), int(part[1]))
        if not 1 <= part[0] <= part[1]:
            raise parts_mod.PartError(f"part {part[0]}/{part[1]}: K must be between 1 and N")
        out_loco = parts_mod.part_prefix(bundle_mod.loco_prefix(out), *part)
        out = parts_mod.part_prefix(out, *part)
    else:
        out_loco = bundle_mod.loco_prefix(out)
    final, final_loco = bundle_mod.bundle_path(out), bundle_mod.bundle_path(out_loco)
    for path in [final] if predictors is None else [final, final_loco]:
        if path.exists() and not overwrite:
            raise FileExistsError(f"{path} already exists; pass --overwrite to replace it")
    log = RunLog(out, command="sumstats", argv=argv, quiet=quiet)
    for warning in warnings:
        log.warn(warning)
    try:
        devices = choose_devices(opts.device, (), log.info)
        setup = prepare(geno, pheno, traits, covar, covariates, categorical, keep, binary, missing,
                        anchor_min=anchor_min, log=log, families=families, family_options=family_options, threads=opts.threads)
        if setup.derived and (predictors is not None or pairs is not None):
            raise core_tables.TableError(f"{'--loco' if predictors is not None else '--pairs'} is not available yet for event-time "
                                         "traits; run them without it")
        if made_by:
            _check_made_by(setup, made_by)
        P, T, M_all = setup.P, setup.log_index.size, len(setup.bim)
        first, stop = (0, M_all) if part is None else parts_mod.part_range(M_all, *part)
        M = stop - first
        log.info(f"{M_all} variants, {P} trait(s) ({T} with the logistic model), {setup.n} people, "
                 f"{setup.Z.shape[1]} covariate columns including the intercept")
        for models in setup.score:
            if models.family.name != "logistic":
                log.info(f"{models.T} trait(s) with the {models.family.name} model")
        if part is not None:
            log.info(f"part {part[0]} of {part[1]}: variants {first + 1} to {stop} of {M_all} in .bim order")
        related = loco = relatives = None
        if pairs is not None:
            relatives = read_relatives(pairs, *core_genotype.read_samples(setup.files), log=log)
        if predictors is not None:
            loco = loco_mod.prepare(setup, predictors, *core_genotype.read_samples(setup.files), opts.threads)
            log.info(f"predictors of {loco.store.path}: {len(loco.store.chromosomes)} chromosome(s), {P} trait(s)")
            relatives = loco.scores.relatives(setup.rows, setup.n_fam, relatives)
        if relatives is not None:
            related = related_mod.Related(setup, relatives, opts.threads, log)
            if loco is not None:
                loco.allow_for(related.relatives)
        elif part is None or part[0] == 1:
            kinship.look(setup.files, setup.rows, opts.threads, log)
        if devices:
            from . import device as device_pass
            if loco is None:
                inputs = device_pass.Inputs(setup, opts, devices, pairs=related is not None and related.products is not None)
                opts = inputs.opts
        elif not opts.block:
            opts = replace(opts, block=choose_block(setup.n))
        plain = setup
        if loco is not None:
            # The score tests go with the predictor. Without it every trait has the linear model only.
            plain = replace(setup, score=[], designs=[replace(design, model="linear") for design in setup.designs])
        with core_io.staged_directory(final, overwrite=overwrite) as stage, \
                (core_io.staged_directory(final_loco, overwrite=overwrite) if loco is not None else nullcontext()) as stage_loco:
            outputs = _outputs(stage, plain, M)
            collect = None if related is None else related.products
            if loco is None:
                summary = (device_pass.run(inputs, outputs, devices, log=log, variants=(first, stop), pairs=collect) if devices
                           else run_pass(setup, opts, outputs, log=log, variants=(first, stop), pairs=collect))
            else:
                outputs_loco = _outputs(stage_loco, setup, M)
                summary, opts = _run_loco(loco, opts, devices, outputs, outputs_loco, first, stop, log, collect)
            if related is not None:
                related.correct(outputs, setup if loco is None else plain)
            variants = setup.bim[list(core_variants.COLUMNS)].iloc[first:stop]
            fingerprint = core_variants.fingerprint(variants)

            def write(directory, of, filled, **fields):
                filled.flush()
                for models in of.score:
                    models.family.write_refits(directory, filled.refits[models.family.name], of, models, first)
                variants.to_csv(directory / "variants.tsv", sep="\t", index=False)
                core_io.write_json(directory / "manifest.json", core_io.make_header(
                    bundle_mod.KIND, bundle_mod.SCHEMA, command="sumstats", content=core_io.SHAREABLE,
                    keywords=list(keywords), status=status,
                    genotypes=genotype_entry(of, M_all),
                    variants_sha256=fingerprint,
                    **({"part": parts_mod.part_entry(of, part[0], part[1], first, stop)} if part is not None else {}),
                    people_analysed=of.n,
                    effect_allele=("A1 (.pvar ALT)" if core_genotype.data_files(of.files)[0].endswith(".pgen")
                                   else "A1 (.bim column 5)"),
                    linear={"missing_calls": "dropped per variant (as plink2 --glm)", "vif_max": opts.vif,
                            "precision": opts.precision},
                    **score_entries(of, opts),
                    **({"made_by": made_by} if made_by else {}),
                    covariates=list(of.cov_names),
                    **fields,
                    traits=[{**asdict(d)} for d in of.designs],
                    options={k: v for k, v in asdict(opts).items()},
                    summary={k: v for k, v in summary.items() if k != "timing"},
                ))

            overlap_c, overlap_n = overlap_covariance(setup)
            for directory in [stage] if loco is None else [stage, stage_loco]:
                np.save(directory / "overlap_c.npy", overlap_c)
                np.save(directory / "overlap_n.npy", overlap_n)
            overlap = {"arrays": ["overlap_c", "overlap_n"],
                       "definition": "for traits s and t, c = <r_s, r_t> / sqrt(<r_s, r_s> <r_t, r_t>), where r is the "
                                     "phenotype residual after the trait's covariates within its own people (zero "
                                     "elsewhere); the overlapping covariance in HE scale that genetic correlation "
                                     "needs. overlap_n counts the people with both traits."}
            if related is not None:
                np.save(stage / "related_c.npy", related.cross_terms())
            write(stage, plain, outputs,
                  overlap=overlap,
                  **({} if related is None else {"relatives": related.entry(log)}))
            if loco is not None:
                entry = loco.entry()
                np.save(stage_loco / "overlap_left.npy", loco.overlaps())
                overlap = {"arrays": [*overlap["arrays"], "overlap_left"], "definition": overlap["definition"] + " overlap_left has, for "
                           "each chromosome of the predictor and then for a chromosome that it lacks, <l_s, (I + S) l_t> / sqrt(<r_s, r_s> "
                           "<r_t, r_t>), where l is what the predictors of the other chromosomes leave of r and S the relatedness of "
                           "the pairs of --pairs (0 without them)."}
                write(stage_loco, setup, outputs_loco, predictor=entry, overlap=overlap,
                      **({} if related is None else {"relatives": related.entry(None, least_squares=False)}))
        for name, seconds in summary["timing"].items():
            log.time(name, seconds)
        how = (f"{summary['variants']} variants in blocks of {opts.block}" if devices else
               f"variants on the dense path {summary['dense']}, carrier path {summary['sparse']}")
        log.info(f"{how}; missing-call corrections {summary['downdates']}")
        for models in setup.score:
            message = models.family.summary_message(summary)
            if message:
                log.info(message)
        for path in [final, final_loco][: 1 if loco is None else 2] if text else ():
            b = bundle_mod.Bundle(path)
            for name in b.traits:
                bundle_mod.write_text(b, name, path / "text")
            log.info(f"text tables written to {path / 'text'}")
        log.record.update({"output": str(final), "traits": P, "variants": M, "people": setup.n,
                           "variants_sha256": fingerprint, **({"output_loco": str(final_loco)} if loco is not None else {})})
        if part is not None:
            log.record["part"] = {"k": part[0], "n": part[1], "first_variant": first, "last_variant": stop - 1}
        log.close("done")
    except BaseException as error:
        log.close("failed", error=f"{type(error).__name__}: {error}")
        raise
    return final


def _outputs(directory: Path, setup, variants: int) -> Outputs:
    """The arrays of an output directory, to be filled in place."""
    return Outputs(setup.P, variants,
                   lambda name, shape, dtype: np.lib.format.open_memmap(directory / f"{name}.npy", mode="w+", dtype=dtype,
                                                                        shape=shape),
                   [(models.family.name, models.T) for models in setup.score])


def _run_loco(loco, opts: Options, devices, outputs: Outputs, outputs_loco: Outputs, first: int, stop: int, log, pairs=None) -> tuple:
    """The pass with predictors, one run of variants of a chromosome after the other. Returns the summary and options."""
    from . import device as device_pass

    total = None
    for chromosome, a, b in ((c, first + a, first + b) for c, a, b in core_loco.runs(loco.single.bim["CHR"].iloc[first:stop])):
        setup = loco.setup(chromosome, log)
        split = loco_mod.SplitOutputs(outputs, outputs_loco, a - first, b - a)
        if devices:
            inputs = device_pass.Inputs(setup, opts, devices, pairs=pairs is not None)
            opts = inputs.opts                                            # the width of the first run's blocks serves them all
            summary = device_pass.run(inputs, split, devices, log=log, variants=(a, b), pairs=pairs)
        else:
            summary = run_pass(setup, opts, split, log=log, variants=(a, b), pairs=pairs)
        loco.correct(outputs_loco, setup, chromosome, slice(a - first, b - first))
        if total is None:
            total = summary
            continue
        for key, value in summary.pop("timing").items():
            total["timing"][key] = total["timing"].get(key, 0.0) + value
        for key, value in summary.items():
            total[key] = total.get(key, 0) + value
    return total, opts


def _check_made_by(setup, made_by: dict) -> None:
    """The step that made the traits adjusted them for covariates among its people (record entries ``covariates`` and
    ``people_of``, people by trait). The GWAS must use the same, or the scale of the traits is no longer that of the step."""
    people = made_by.get("people_of", {})
    other = [d.name for d in setup.designs if people.get(d.name, d.n) != d.n]
    if other:
        name, d = other[0], next(d for d in setup.designs if d.name == other[0])
        raise core_tables.TableError(f"{len(other)} trait(s) were made for other people than those of this GWAS (such as "
                                     f"{name!r}: {people[name]} people, here {d.n}); give both steps the same --keep and --covar")
    if "covariates" in made_by and set(made_by["covariates"]) != set(setup.cov_names):
        raise core_tables.TableError(f"the traits were made with {len(made_by['covariates'])} covariate(s) and this GWAS has "
                                     f"{len(setup.cov_names)}, not the same; give both steps the same --covar and --covariates")


def genotype_entry(setup, n_variants: int) -> dict:
    """Digests and sizes of the genotype files (PLINK 2 files are named as such)."""
    files = setup.files
    if isinstance(files, core_genotype.JoinedFiles):
        # The variants are identified by the output's variants_sha256; the people are those of every file.
        return {"format": "one set of files per chromosome", "files": len(files.parts),
                "samples_sha256": core_io.sha256_file(files.parts[0].samples), "variants": n_variants,
                "samples_in_files": setup.n_fam}
    if isinstance(files, core_genotype.PgenFiles):
        return {"format": "PLINK 2 hard calls", "pvar_sha256": core_io.sha256_file(files.pvar),
                "psam_sha256": core_io.sha256_file(files.psam), "variants": n_variants,
                "samples_in_files": setup.n_fam}
    return {"bim_sha256": core_io.sha256_file(files.bim), "fam_sha256": core_io.sha256_file(files.fam),
            "variants": n_variants, "samples_in_files": setup.n_fam}


def score_entries(setup, opts) -> dict:
    """The manifest entry of each score-test family with traits; the logistic entry is always present (None without
    binary traits), as in outputs written before other families existed."""
    entries = {"logistic": None}
    entries.update({models.family.name: models.family.describe(opts) for models in setup.score})
    for models in setup.score:
        record = models.family.record({name: made for name, made in setup.derived.items()
                                       if name in [setup.traits[t] for t in models.index]})
        if record:
            entries[models.family.name]["traits"] = record
    return entries


def overlap_covariance(setup) -> tuple[np.ndarray, np.ndarray]:
    """The overlapping covariance in HE scale of every pair of traits (the value `summit --rg --pheno-rg` computes from
    phenotype and covariate files), and the number of people with both traits. Aggregates only."""
    R = np.asarray(setup.Ytilde, dtype=np.float64)
    cross = R.T @ R
    rss = np.asarray(setup.yPy, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        c = cross / np.sqrt(np.outer(rss, rss))
    c[~np.isfinite(c)] = np.nan
    obs = np.asarray(setup.obs, dtype=np.float64)
    n = np.rint(obs.T @ obs).astype(np.int64)
    return c, n


def choose_block(n_people: int, memory_bytes: int | None = None, requested: int | None = None) -> int:
    """Variants per block on the CPU: the decoded block (float32, people x variants) takes at most a third of the memory."""
    if requested:
        return int(requested)
    if memory_bytes is None:
        return 2048
    per_variant = 4 * max(1, n_people) * 1.25
    return int(max(64, min(2048, (memory_bytes // 3) // per_variant)))
