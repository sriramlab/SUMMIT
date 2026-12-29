"""Routes of the survival keyword: event times in summit sumstats, and what their heritability means."""
from __future__ import annotations

from ...core import cli as core_cli
from ..registry import EXPERIMENTAL, keyword, route
from ..steps import Call, Context, Step, ldscore_file, one


def _fit(ctx: Context) -> list[Call]:
    """summit fit survival: every pair of an event-time trait's residual traits (the trait and the thirds of its event
    times), each with itself too, and the pairs of the event-time traits; then the heritability of the event times."""
    from ...gwas.bundle import Bundle, parse_trait_spec
    from ...gwas.survival_results import chosen
    from .plain import fit_pairs

    a = ctx.args
    missing = [n for n, v in (("--sumstats", a.sumstats), ("--ldscores", a.ldscores), ("--out", a.out)) if not v]
    if missing:
        raise core_cli.CommandError(f"summit fit survival needs {', '.join(missing)}")
    parsed = parse_trait_spec(one(ctx, "sumstats"))
    if parsed is None or parsed[1] is not None:
        raise core_cli.CommandError("--sumstats takes the output of summit sumstats survival (OUT.sumstats); --trait picks "
                                    "traits")
    path = str(parsed[0])
    traits = chosen(Bundle(path), core_cli.split_list(a.trait))
    groups = [*traits.values(), list(traits)]
    pairs = list(dict.fromkeys(((x, f"{path}:{x}"), (y, f"{path}:{y}")) for names in groups for i, x in enumerate(names)
                               for y in names[i + 1:]))
    if not pairs:                                  # one trait without thirds: its fit with itself
        (name,) = traits
        pairs = [((name, f"{path}:{name}"), (name, f"{path}:{name}"))]
    fits = a.out + ".pairs"
    tokens = ["survival", "results", "--model", fits + ".model.npz", "--sumstats", path, "--trait", ",".join(traits),
              "--out", a.out, *(["--quiet"] if a.quiet else [])]
    return [*fit_pairs(ctx, pairs, fits, ldscore_file(a.ldscores), write_model=True),
            Call(tokens, label="heritability of the event times")]


keyword("survival", "event times with censoring and late entry: Cox score tests, heritability and genetic correlation", rank=15)

NOTE = "evaluated in simulations; compare with a second cohort before relying on it"
route("sumstats", "survival", status=EXPERIMENTAL, note=NOTE)
route("sumstats", "binary survival", status=EXPERIMENTAL, note=NOTE)
route("fit", "survival", {
    "": Step(("survival", "results"), "heritability of each event-time trait on the liability scale, under proportional "
                                      "hazards and at the risk share fitted from the thirds of its event times, with tests of "
                                      "both models (OUT.results.tsv, OUT.survival.json; the pairs are kept in OUT.pairs)",
             {n: None for n in ("sumstats", "trait", "ldscores", "annot", "njack", "seed", "threads", "quiet")},
             ("sumstats", "ldscores", "out"), build=_fit, results=("{out}.results.tsv",), further="--h2, --rg",
             helps=dict(sumstats="the output of summit sumstats survival, PREFIX.sumstats",
                        trait="event-time trait(s); repeat or separate with commas (default: every one)"))},
      status=EXPERIMENTAL, note=NOTE)
