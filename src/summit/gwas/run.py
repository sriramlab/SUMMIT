"""`summit sumstats` from genotypes: read the inputs, run the genotype pass, write PREFIX.sumstats/."""
from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path
from typing import Sequence

import numpy as np

from ..core import genotype as core_genotype
from ..core import io as core_io
from ..core import tables as core_tables
from ..core import variants as core_variants
from ..core.devices import choose_devices
from ..core.log import RunLog
from . import bundle as bundle_mod
from . import parts as parts_mod
from .engine import Options, Outputs, run as run_pass
from .setup import prepare


def run_sumstats(*, geno: str, pheno: str, out: str, traits: Sequence[str] | None = None, covar: str | None = None,
                 covariates: Sequence[str] | None = None, categorical: Sequence[str] = (), keep: str | None = None,
                 binary: bool | Sequence[str] = False, options: Options | None = None, text: bool = False,
                 overwrite: bool = False, missing: Sequence[str] = core_tables.DEFAULT_MISSING,
                 anchor_min: int = 512, keywords: Sequence[str] = (), status: str = "validated",
                 warnings: Sequence[str] = (), argv: Sequence[str] = (), quiet: bool = False,
                 part: tuple[int, int] | None = None, families: dict | None = None, made_by: dict | None = None) -> Path:
    """Summary statistics of every trait from genotypes, written to OUT.sumstats/. Returns that path.

    ``binary`` selects the traits with the logistic score test (see setup.prepare); ``families`` = {family name: trait
    names} gives traits to other registered score-test families (summit.gwas.families). ``made_by``: the aggregate
    record of the step that made the traits, kept in the manifest for the fits that read it.

    ``part`` = (K, N): only the K-th of N contiguous ranges of the variants, written to OUT.part-K-of-N.sumstats/ with its
    log and run record beside it (see summit.gwas.parts)."""
    opts = options or Options()
    if part is not None:
        part = (int(part[0]), int(part[1]))
        if not 1 <= part[0] <= part[1]:
            raise parts_mod.PartError(f"part {part[0]}/{part[1]}: K must be between 1 and N")
        out = parts_mod.part_prefix(out, *part)
    final = bundle_mod.bundle_path(out)
    if final.exists() and not overwrite:
        raise FileExistsError(f"{final} already exists; pass --overwrite to replace it")
    log = RunLog(out, command="sumstats", argv=argv, quiet=quiet)
    for warning in warnings:
        log.warn(warning)
    try:
        devices = choose_devices(opts.device, (), log.info)
        setup = prepare(geno, pheno, traits, covar, covariates, categorical, keep, binary, missing,
                        anchor_min=anchor_min, log=log, families=families)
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
        if devices:
            from . import device as device_pass
            inputs = device_pass.Inputs(setup, opts, devices)
            opts = inputs.opts
        elif not opts.block:
            opts = replace(opts, block=choose_block(setup.n))
        with core_io.staged_directory(final, overwrite=overwrite) as stage:
            def alloc(name, shape, dtype):
                return np.lib.format.open_memmap(stage / f"{name}.npy", mode="w+", dtype=dtype, shape=shape)

            outputs = Outputs(P, M, alloc, [(m.family.name, m.T) for m in setup.score])
            if devices:
                summary = device_pass.run(inputs, outputs, devices, log=log, variants=(first, stop))
            else:
                summary = run_pass(setup, opts, outputs, log=log, variants=(first, stop))
            outputs.flush()
            for models in setup.score:
                models.family.write_refits(stage, outputs.refits[models.family.name], setup, models, first)
            variants = setup.bim[list(core_variants.COLUMNS)].iloc[first:stop]
            variants.to_csv(stage / "variants.tsv", sep="\t", index=False)
            fingerprint = core_variants.fingerprint(variants)
            pgen = core_genotype.data_files(setup.files)[0].endswith(".pgen")
            overlap_c, overlap_n = overlap_covariance(setup)
            np.save(stage / "overlap_c.npy", overlap_c)
            np.save(stage / "overlap_n.npy", overlap_n)
            manifest = core_io.make_header(
                bundle_mod.KIND, bundle_mod.SCHEMA, command="sumstats", content=core_io.SHAREABLE,
                keywords=list(keywords), status=status,
                genotypes=genotype_entry(setup, M_all),
                variants_sha256=fingerprint,
                **({"part": parts_mod.part_entry(setup, part[0], part[1], first, stop)} if part is not None else {}),
                people_analysed=setup.n,
                effect_allele="A1 (.pvar ALT)" if pgen else "A1 (.bim column 5)",
                linear={"missing_calls": "dropped per variant (as plink2 --glm)", "vif_max": opts.vif,
                        "precision": opts.precision},
                **score_entries(setup, opts),
                **({"made_by": made_by} if made_by else {}),
                covariates=list(setup.cov_names),
                overlap={"arrays": ["overlap_c", "overlap_n"],
                         "definition": "for traits s and t, c = <r_s, r_t> / sqrt(<r_s, r_s> <r_t, r_t>), where r is the "
                                       "phenotype residual after the trait's covariates within its own people (zero "
                                       "elsewhere); the overlapping covariance in HE scale that genetic correlation "
                                       "needs. overlap_n counts the people with both traits."},
                traits=[{**asdict(d)} for d in setup.designs],
                options={k: v for k, v in asdict(opts).items()},
                summary={k: v for k, v in summary.items() if k != "timing"},
            )
            core_io.write_json(stage / "manifest.json", manifest)
        for name, seconds in summary["timing"].items():
            log.time(name, seconds)
        how = (f"{summary['variants']} variants in blocks of {opts.block}" if devices else
               f"variants on the dense path {summary['dense']}, carrier path {summary['sparse']}")
        log.info(f"{how}; missing-call corrections {summary['downdates']}")
        for models in setup.score:
            message = models.family.summary_message(summary)
            if message:
                log.info(message)
        if text:
            b = bundle_mod.Bundle(final)
            for name in b.traits:
                bundle_mod.write_text(b, name, final / "text")
            log.info(f"text tables written to {final / 'text'}")
        log.record.update({"output": str(final), "traits": P, "variants": M, "people": setup.n,
                           "variants_sha256": fingerprint})
        if part is not None:
            log.record["part"] = {"k": part[0], "n": part[1], "first_variant": first, "last_variant": stop - 1}
        log.close("done")
    except BaseException as error:
        log.close("failed", error=f"{type(error).__name__}: {error}")
        raise
    return final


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
