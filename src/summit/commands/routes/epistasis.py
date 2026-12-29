"""Routes of summit epistasis: tests of gene-by-gene interaction."""
from __future__ import annotations

from ..registry import EXPERIMENTAL, command, route
from ..steps import Step


def _epistasis_options(step: str) -> dict:
    """The shared options each epistasis step takes (its own --num-threads and --memory-gib where it has them)."""
    options = dict(out="--out")
    if step not in ("fit", "combine", "followup"):
        options["threads"] = "--num-threads"
    if step not in ("fit", "combine", "followup", "make-inputs"):
        options["memory_gib"] = "--memory-gib"
    if step == "prepare":
        options["seed"] = "--seed"
    return options



# Steps whose outputs have a row per person: the ID lists and covariates of make-inputs, the cohort reference of
# prepare (features, fixed effects and targets of each person) and the per-person solver of train-direction.
PARTICIPANT_LEVEL = frozenset({"make-inputs", "prepare", "train-direction"})

EPISTASIS_STEPS = {name: Step(("epistasis", name), text, _epistasis_options(name),
                              content="participant-level" if name in PARTICIPANT_LEVEL else "aggregate")
                   for name, text in (
    ("make-inputs", "manifests of supplied targets"),
    ("prepare", "reference and trait moments"),
    ("scale-free", "statistics of focal context by background in one genotype pass"),
    ("train-direction", "a target direction trained on independent samples"),
    ("fit", "a fit of saved moments, without participant data"),
    ("prepare-traits", "moments of new phenotypes on a prepared reference"),
    ("combine", "pair-effect summaries harmonized across cohorts"),
    ("followup", "conditional follow-up of given pairs"),
    ("scale-test", "test of the trait's scale on fixed features"),
    ("scale-test-honest", "scale test with an independent pilot sample"))}

command("epistasis", "tests of gene-by-gene interaction", rank=7, legacy_words=tuple(EPISTASIS_STEPS))
route("epistasis", "", EPISTASIS_STEPS, status=EXPERIMENTAL,
      note="genotype-by-genotype interaction tests; evaluated in simulations only")
