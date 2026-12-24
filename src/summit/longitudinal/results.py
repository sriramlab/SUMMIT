"""Genetic variances of a trait's level and of its change within people, from the genetic covariance matrix of the
phenotypes of ``phenotypes``, in the trait's units.

The pair fits give the covariances of the standardized phenotypes. Each is multiplied by the residual standard deviations
of the two phenotypes, which summit sumstats records, so that the matrix G over (level, change, start) is that of the
genetic values of the trait: variance of the level, of the change per unit of time, and so on. Every quantity below is a
function of G, with a jackknife standard error (``summit.core.functions``), and any other can be asked of the model file with
``summit report OUT.model.npz --function NAME=EXPRESSION``.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .phenotypes import FUNCTIONS

# name, expression in the elements of G (L = level, C = change, S = start) and constants of the readings (the variances
# between people without the noise of a reading, genetic or not), and whether it needs `start`
QUANTITIES = (
    ("genetic_variance_level", "{L,L}", False),
    ("genetic_variance_change", "{C,C}", False),
    ("genetic_covariance_level_change", "{L,C}", False),
    ("rg_level_change", "{L,C} / sqrt({L,L} * {C,C})", False),
    ("genetic_sd_change", "sqrt({C,C})", False),
    ("h2_level", "{L,L} / [level]", False),
    ("h2_change", "{C,C} / [change]", False),
    ("proportional_change", "{L,C} / {L,L}", False),
    ("genetic_variance_change_beyond_level", "{C,C} - {L,C} ** 2 / {L,L}", False),
    ("genetic_variance_start", "{S,S}", True),
    ("rg_change_start", "{C,S} / sqrt({C,C} * {S,S})", True),
    ("genetic_variance_change_minus_start", "{C,C} - 2 * {C,S} + {S,S}", True),
)


def expression(template: str, trait: str, constants: dict) -> str:
    for a in "LCS":
        for b in "LCS":
            names = [f"'{trait}_{FUNCTIONS['LCS'.index(x)]}'" for x in (a, b)]
            template = template.replace(f"{{{a},{b}}}", f"G[{names[0]}, {names[1]}]")
    for name, value in constants.items():
        template = template.replace(f"[{name}]", repr(float(value)))
    return template


def in_trait_units(model, sd: dict):
    """The model with every genetic covariance multiplied by the two phenotypes' standard deviations."""
    scale = np.ones(model.n_parameters)
    for group in model.groups.values():
        for i, a in enumerate(group.axes[0]):
            for j, b in enumerate(group.axes[1]):
                for k in group.terms((i, j)):
                    scale[k] = sd[a] * sd[b]
    note = "G is in the trait's units: the covariances of the genetic values of the level, of the change per unit of time and " \
           "of the starting time (differences between people read first at different times)"
    return replace(model, estimate=model.estimate * scale, replicates=model.replicates * scale,
                   keywords=["longitudinal"], notes=[note], header={}, path=None)


def record_of(bundle) -> dict:
    """What the step that made the phenotypes of a summit sumstats longitudinal output recorded."""
    from ..core.cli import CommandError
    from .cli import KIND

    made = bundle.manifest.get("made_by") or {}
    if made.get("summit_file") != KIND:
        raise CommandError(f"{bundle.path} was not made by summit sumstats longitudinal")
    return made


def chosen(bundle, traits=None) -> dict:
    """The phenotypes of each trait of a summit sumstats longitudinal output (every trait, or those named)."""
    from ..core.cli import CommandError

    made = record_of(bundle)["traits"]
    absent = [t for t in traits or () if t not in made]
    if absent:
        raise CommandError(f"{bundle.path} has no readings of {', '.join(absent)}; it has {', '.join(made)}")
    return {t: [f"{t}_{function}" for function in made[t]["functions"]] for t in traits or made}


def run(*, model: str, sumstats: str, traits=None, out: str, argv=(), quiet: bool = False) -> None:
    from ..commands.registry import route_status
    from ..core import functions
    from ..core.log import RunLog
    from ..core.model import read_model, write_model
    from ..gwas.bundle import Bundle, parse_trait_spec

    log = RunLog(None, command="longitudinal", argv=argv, quiet=quiet)
    bundle = Bundle(parse_trait_spec(sumstats)[0])
    made = record_of(bundle)
    phenotypes = chosen(bundle, traits)
    fitted = read_model(model)
    sd = {name: float(np.sqrt(bundle.trait_info(name)["residual_variance"])) for name in fitted.traits}
    scaled = in_trait_units(fitted, sd)
    scaled.status = route_status("fit", ("longitudinal",))
    scaled.sample = {**scaled.sample, "time": made["time"]}
    scaled.counts = {**scaled.counts, **{k: v for k, v in made["counts"].items() if k.split(": ")[0] in phenotypes}}
    scaled.source = {"made_from": f"{fitted.source.get('made_from', model)}, traits of {sumstats}"}
    path = write_model(out, scaled, overwrite=True)
    rows = []
    for trait, names in phenotypes.items():
        spread = made["traits"][trait]["true_variance"]
        for name, template, needs_start in QUANTITIES:
            if needs_start and len(names) < 3:
                continue
            f = functions.compile_function(name, expression(template, trait, spread), [scaled], [None])
            rows.append({"trait": trait, **functions.evaluate(f, [scaled], [trait])})
    table = functions.write_table(out + ".results.tsv", rows, first=("trait",), overwrite=True)
    for row in rows:
        log.info(f"{row['trait']}: {row['name']} {row['estimate']:.4g} (SE {row['se']:.2g}, P {row['p']:.2g})")
    log.info(f"wrote {table} and {path}")
