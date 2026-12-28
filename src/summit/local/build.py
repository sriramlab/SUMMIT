"""summit ldmatrix local: write the LD of every region."""
from __future__ import annotations

from contextlib import nullcontext

import numpy as np
import pandas as pd

from ..core import cli as core_cli, io as core_io, runtime
from ..core.cohort import read_cohort
from ..core.devices import resolve_devices
from ..core.genotype import canonical_chromosome, read_variants, resolve_genotypes
from ..core.log import RunLog
from ..core.tables import DEFAULT_MISSING
from ..core.variants import fingerprint
from ..finemap.matrix import RegionReader
from . import partition, reference
from .reference import ReferenceError

LABEL = "summit ldmatrix local"


def run_matrix(args) -> None:
    path = reference.directory(args.out)
    devices = resolve_devices(args.device)
    device = devices[0] if devices else "cpu"
    part = core_cli.parse_part(args.part) if args.part else None
    if part and not args.regions:
        raise core_cli.CommandError("--part needs --regions, so that every part has the same ones; summit ldmatrix local "
                                    "--regions-only writes them")
    bim = read_variants(resolve_genotypes(args.geno, LABEL))
    given = reference.read_regions(args.regions) if args.regions else None
    if args.dry_run:
        many = "" if given is None else f" in {len(given)} regions"
        core_cli.print_plan([f"{LABEL}: {len(bim)} variants{many}, on {device}", f"  writes {path}/, about "
                             f"{core_cli.human_bytes(_size(bim, given, args.region_size))}"])
        return
    path.mkdir(exist_ok=True)
    name = "run" if part is None else core_cli.part_label(*part)
    with RunLog(str(path / name), command="ldmatrix", argv=args.argv, quiet=args.quiet) as log:
        cohort = read_cohort(args.geno, None, None, args.covar, core_cli.split_list(args.covariates),
                             core_cli.split_list(args.categorical) or (), args.keep,
                             DEFAULT_MISSING if args.missing_values is None else tuple(args.missing_values.split(",")), log, LABEL)
        for label, group in cohort.bim.groupby("CHR", sort=False):
            if np.any(np.diff(group.POS.to_numpy()) < 0) or np.any(np.diff(group.index) != 1):
                raise ReferenceError(f"the variants of chromosome {label} are not in order of position")
        if args.regions_only:
            _cut(args, path, cohort, device, log)
            return
        with RegionReader(cohort, device=device, log=log) as reader:
            _write(args, path, cohort, given, reader, part, device, log)


def _write(args, path, cohort, given, reader, part, device, log) -> None:
    table = _regions(args, path, given, reader, device, log)
    numbers = _part(table, *(part or (1, 1)))
    largest = int((table.STOP - table.FIRST).iloc[numbers].max())
    if 24 * largest ** 2 > runtime.memory_budget(args.memory_gib):
        raise core_cli.CommandError(f"a region of {largest} variants needs {core_cli.human_bytes(24 * largest ** 2)} of memory; "
                                    "give smaller regions")
    xp = np
    if device != "cpu":
        import cupy as xp
        xp.cuda.Device(int(device.partition(":")[2])).use()
    members = [np.arange(a, b) for a, b in zip(table.FIRST, table.STOP)]
    some = partition.subset(cohort)
    with RegionReader(some, device=device) if some is not cohort else nullcontext(reader) as screen:
        links = reference.Links(screen, members, table.CHR, cohort.bim.POS.to_numpy(np.int64))
        written = reference.write_regions(path, reader, members, numbers, links, xp=xp, log=log)
    log.info(f"{written} region(s) written and {len(numbers) - written} already there, in {path}")


def _cut(args, path, cohort, device, log) -> pd.DataFrame:
    """Regions cut where the LD is small, in regions.tsv."""
    with RegionReader(partition.subset(cohort), device=device) as reader:
        given = partition.regions(reader, cohort.bim, target=int(args.region_size * 1e6), log=log)
    core_io.atomic_write_text(str(path / "regions.tsv"), given.to_csv(sep="\t", index=False, float_format="%.4g"))
    log.info(f"wrote {path / 'regions.tsv'}")
    return given


def _regions(args, path, given, reader, device, log) -> pd.DataFrame:
    """The regions with their .bim rows [FIRST, STOP), from the manifest of an earlier run or part when there is one."""
    cohort, file = reader.cohort, path / "manifest.json"
    bim = cohort.bim
    entry = dict(variants_sha256=fingerprint(bim), people=int(cohort.rows.size), covariates=list(cohort.covariates),
                 covariate_columns=int(reader.c), smallest_eigenvalue=reference.MIN_VALUE)
    earlier = core_io.read_json(file) if file.is_file() else None
    if earlier is not None:
        wrong = [key for key, value in entry.items() if earlier.get(key) != value]
        table = pd.DataFrame(earlier["regions"])
        if given is not None and not wrong and not table.equals(_rows(bim, given)[table.columns]):
            wrong = ["regions"]
        if wrong:
            raise ReferenceError(f"{path} was made with other {', '.join(wrong)}; give another --out, or remove it")
        return table
    if given is None:
        given = _cut(args, path, cohort, device, log)
    table = _rows(bim, given)
    outside = len(bim) - int((table.STOP - table.FIRST).sum())
    if outside:
        log.info(f"{outside} variant(s) are on chromosomes without regions")
    core_io.write_json(file, core_io.make_header(reference.KIND, reference.SCHEMA, command="ldmatrix", content=core_io.SHAREABLE,
                                                 genotypes=args.geno, regions=table.to_dict("records"), **entry))
    return table


def _rows(bim: pd.DataFrame, given: pd.DataFrame) -> pd.DataFrame:
    """The regions that hold variants, in .bim order, with their rows; one with a single variant joins its neighbour."""
    found = reference.assign(bim, given)
    number, first, count = np.unique(found[found >= 0], return_index=True, return_counts=True)
    first = np.flatnonzero(found >= 0)[first]
    table = given.iloc[number].assign(FIRST=first, STOP=first + count).sort_values("FIRST").reset_index(drop=True)
    while len(table) and (table.STOP - table.FIRST).min() < reference.FEWEST:
        k = int((table.STOP - table.FIRST).argmin())
        same = [j for j in (k - 1, k + 1) if 0 <= j < len(table) and table.CHR[j] == table.CHR[k]]
        if same:
            j = same[0]
            table.loc[j, ["START", "FIRST"]] = table.loc[[j, k], ["START", "FIRST"]].min()
            table.loc[j, ["END", "STOP"]] = table.loc[[j, k], ["END", "STOP"]].max()
        table = table.drop(index=k).reset_index(drop=True)
    if not len(table):
        raise ReferenceError("no region holds two variants of --geno; check the chromosome names and the genome build")
    table["CHR"] = canonical_chromosome(table.CHR)
    return table[["REGION", "CHR", "START", "END", "FIRST", "STOP"]]


def _part(table: pd.DataFrame, k: int, n: int) -> np.ndarray:
    """Part k of n: neighbouring regions, with about the same work (the square of the variants) in every part."""
    work = np.square((table.STOP - table.FIRST).to_numpy(np.float64))
    middle = np.cumsum(work) - 0.5 * work
    numbers = np.flatnonzero(np.minimum((middle / work.sum() * n).astype(np.int64), n - 1) == k - 1)
    if not numbers.size:
        raise core_cli.CommandError(f"part {k} of {n} has no region; there are {len(table)}")
    return numbers


def _size(bim, given, megabases: float) -> float:
    """Bytes of the reference."""
    if given is not None:
        found = reference.assign(bim, given)
        counts = np.bincount(found[found >= 0])
    else:
        counts = np.concatenate([np.histogram(g.POS, bins=max(1, round((g.POS.iloc[-1] - g.POS.iloc[0]) / (megabases * 1e6))))[0]
                                 for _, g in bim.groupby("CHR")])
    return float((np.square(counts, dtype=np.float64) * (1 + 1 + 2)).sum())
