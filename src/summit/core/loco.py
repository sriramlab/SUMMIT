"""Whole-genome predictors by chromosome: a directory PREFIX.loco/ with participant-level data.

Contents:
- manifest.json: the file header, the traits with the people they were fitted in, the chromosomes, and how it was made;
- people.tsv: FID IID, one row per person;
- scores.npy: traits x chromosomes x people (float32), the part of each trait that the variants of each chromosome predict,
  on the scale of the trait. Every person's values come from fits that did not see that person's own trait value;
- relatives.npz, from a run with --pairs: the pairs of related people as rows of people.tsv (from 0) and their relatedness. The
  values of each person then come from fits that did not see the trait values of the person's relatives either.

The predictor of a trait for the tests on a chromosome is the sum over the other chromosomes. A chromosome without
variants in the predictor (X, say) is tested against the sum over all.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np

from . import io as core_io
from . import tables as core_tables
from .genotype import canonical_chromosome, chromosome_group
from .relatives import Relatives

KIND = "loco"
SCHEMA = 1
MOST_RUNS = 200                         # runs of variants of one chromosome in the genotype files
FEWEST = 100                            # people (cases of a 0/1 trait) for each predictor in use; a trait with fewer uses its own


def store_path(prefix: str | os.PathLike) -> Path:
    prefix = os.fspath(prefix)
    return Path(prefix if prefix.endswith(".loco") else prefix + ".loco")


def create_scores(directory: Path, traits: int, chromosomes: int, people: int, number: int = 0) -> np.ndarray:
    """The array of a store being written, to be filled in place. A `number` other than 0 is for scratch of the same shape."""
    return np.lib.format.open_memmap(directory / (f"scratch{number}.npy" if number else "scores.npy"), mode="w+", dtype=np.float32,
                                     shape=(traits, chromosomes, people))


def finish_store(directory: Path, scores: np.ndarray, traits: Sequence[dict], chromosomes: Sequence[str], fid, iid,
                 relatives: Relatives | None = None, **fields) -> None:
    """Write what describes `scores` (from create_scores). Each entry of `traits` has at least a name. `relatives` are pairs of the
    people of the scores."""
    if scores.shape != (len(traits), len(chromosomes), len(iid)):
        raise ValueError("scores are traits x chromosomes x people")
    scores.flush()
    with open(directory / "people.tsv", "w", encoding="utf-8") as handle:
        handle.write("FID\tIID\n")
        handle.writelines(f"{f}\t{i}\n" for f, i in zip(fid, iid))
    if relatives is not None:
        np.savez(directory / "relatives.npz", first=relatives.first, second=relatives.second, relatedness=relatives.relatedness)
        fields["relatives"] = {"pairs": relatives.pairs, "people": int(relatives.people.size)}
    core_io.write_json(directory / "manifest.json", core_io.make_header(
        KIND, SCHEMA, command="pgs loco", content=core_io.PARTICIPANT_LEVEL, people=len(iid), chromosomes=list(chromosomes),
        traits=list(traits), scores_sha256=core_io.sha256_file(directory / "scores.npy"), **fields))


class LocoStore:
    """The predictors in PREFIX.loco/."""

    def __init__(self, prefix: str | os.PathLike) -> None:
        self.path = store_path(prefix)
        manifest = self.path / "manifest.json"
        self.manifest = core_io.read_json(manifest) if manifest.is_file() else {}
        if self.manifest.get("summit_file") != KIND:
            raise core_tables.TableError(f"{self.path} is not the output of summit pgs loco")
        if int(self.manifest.get("schema", -1)) != SCHEMA:
            raise core_tables.TableError(f"{self.path}: unsupported schema {self.manifest.get('schema')}")
        self.traits = [t["name"] for t in self.manifest["traits"]]
        self.chromosomes = list(self.manifest["chromosomes"])
        self.scores = np.load(self.path / "scores.npy", mmap_mode="r")
        if self.scores.shape != (len(self.traits), len(self.chromosomes), int(self.manifest["people"])):
            raise core_tables.TableError(f"{self.path}: scores.npy does not have the shape its manifest gives")

    @property
    def relatives(self) -> Relatives | None:
        """The pairs whose trait values the scores leave out, by position in the store (None: made without --pairs)."""
        if "relatives" not in self.manifest:
            return None
        with np.load(self.path / "relatives.npz") as held:
            return Relatives(self.scores.shape[2], held["first"], held["second"], held["relatedness"])

    def find(self, fid, iid) -> np.ndarray:
        """The position in the store of each given person, -1 when absent."""
        people = core_tables.read_table(self.path / "people.tsv", label="--loco")
        if people.n_rows != self.scores.shape[2]:
            raise core_tables.TableError(f"{self.path}: people.tsv does not have one row per person of scores.npy")
        return people.find(fid, iid)


class Predictions:
    """What a store predicts for the people of an analysis, people x `used`: its traits first and in their order, then the others."""

    def __init__(self, store: LocoStore, traits: Sequence[str], fid, iid) -> None:
        absent = [name for name in traits if name not in store.traits]
        if absent:
            raise core_tables.TableError(f"{store.path} has no predictor of {', '.join(absent[:5])}{' ...' if len(absent) > 5 else ''}; "
                                         "run summit pgs loco with every trait, or choose traits with --trait")
        self.store, self.at = store, store.find(np.asarray(fid, dtype=object), np.asarray(iid, dtype=object))
        lost = int((self.at < 0).sum())
        if lost:
            raise core_tables.TableError(f"{lost} of the {self.at.size} people analyzed are not in {store.path}; make the predictors with "
                                         "the same genotype samples, --covar and --keep")
        index = [store.traits.index(name) for name in traits]
        self.used = np.array(index + [t for t in range(len(store.traits)) if t not in index])
        self.total = np.zeros((self.at.size, self.used.size))
        for chromosome in range(len(store.chromosomes)):
            self.total += self._part(chromosome)
        self.whole = np.flatnonzero(np.isfinite(self.total).all(axis=0))   # a predictor of everyone can serve every trait

    def _part(self, chromosome: int) -> np.ndarray:
        out = np.empty((self.at.size, self.used.size))
        for column, trait in enumerate(self.used):
            out[:, column] = self.store.scores[trait, chromosome][self.at]
        return out

    def left_out(self, chromosome: str) -> list[int]:
        """The store's chromosomes that a test of `chromosome` leaves out: that one, whichever name PLINK gave it, and for X also
        the regions it shares with Y."""
        group = chromosome_group(chromosome)
        return [c for c, name in enumerate(self.store.chromosomes) if chromosome_group(name) == group]

    def others(self, chromosome: str) -> np.ndarray:
        """The sum over the other chromosomes."""
        out = self.total
        for c in self.left_out(chromosome):
            out = out - self._part(c)
        return out

    def relatives(self, rows: np.ndarray, n: int, listed: Relatives | None) -> Relatives | None:
        """The related people, by position among the `n` of the genotype files, that the scores leave out of each other's; `rows` are the
        positions of the people analysed. `listed` are those of --pairs, which have to be the same."""
        held = self.store.relatives
        if held is None:
            if listed is not None:
                raise core_tables.TableError(f"{self.store.path} was made without --pairs, so that the scores of relatives hold each "
                                             "other's traits; run summit pgs loco with the same --pairs first")
            return None

        def placed(pairs: Relatives) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            first, second = np.sort(rows[np.stack([pairs.first, pairs.second])], axis=0)
            order = np.lexsort((second, first))
            return first[order], second[order], pairs.relatedness[order]

        first, second, relatedness = placed(held.among(self.at))
        if listed is not None:
            ours = placed(listed.among(rows))
            if not (np.array_equal(ours[0], first) and np.array_equal(ours[1], second)
                    and np.allclose(ours[2], relatedness, rtol=0.0, atol=1e-3)):
                raise core_tables.TableError(f"--pairs lists other related people than those of {self.store.path}, or other values for "
                                             "them; leave --pairs out to use those, or make the predictors with this table")
        return Relatives(n, first, second, relatedness)


def runs(chromosomes: Sequence[str]) -> Iterator[tuple[str, int, int]]:
    """The runs of variants of one chromosome among those with these labels, as (chromosome, first, stop)."""
    labels = canonical_chromosome(chromosomes)
    edges = np.r_[0, np.flatnonzero(labels[1:] != labels[:-1]) + 1, labels.size]
    if edges.size - 1 > MOST_RUNS:
        raise core_tables.TableError("--loco needs genotype files sorted by chromosome")
    for a, b in zip(edges, edges[1:]):
        yield str(labels[a]), int(a), int(b)


def varied(values: np.ndarray) -> int:
    """How many of the people do not have the most common value of a trait."""
    return int(values.size - np.unique(values, return_counts=True)[1].max())


def slopes(x: np.ndarray, y: np.ndarray, own: np.ndarray, people: np.ndarray) -> np.ndarray:
    """The least-squares slopes (predictors x traits) of the traits y on the predictors x, both after the covariates. The columns own[t]
    (one or an array of them) of x belong to trait t itself, and are the only ones in use when it has fewer than FEWEST `people` for each of them."""
    size = np.sqrt(np.einsum("ij,ij->j", x, x))
    size[size == 0] = 1.0
    gram, toward, g = x.T @ x / np.outer(size, size), x.T @ y / size[:, None], np.zeros((x.shape[1], y.shape[1]))
    many = people >= FEWEST * x.shape[1]
    for t in np.flatnonzero(~many):
        of = np.atleast_1d(own[t])
        g[of, t] = np.linalg.pinv(gram[np.ix_(of, of)], rcond=1e-6, hermitian=True) @ toward[of, t]
    if many.any():
        g[:, many] = np.linalg.pinv(gram, rcond=1e-6, hermitian=True) @ toward[:, many]
    return g / size[:, None]
