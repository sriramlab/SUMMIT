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
from typing import Sequence

import numpy as np

from . import io as core_io
from . import tables as core_tables
from .relatives import Relatives

KIND = "loco"
SCHEMA = 1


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
