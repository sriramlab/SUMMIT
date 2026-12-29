"""The shared front end of ``summit COMMAND [KEYWORD ...]``: the parser, --help, --dry-run, the run record, and the
loop that runs each step's engine calls (and --each, --part and --merge, in summit.commands.units).

The commands, keywords and routes are declared by the features in summit.commands.routes (collected by
summit.commands.registry); the steps and the shared options are in summit.commands.steps.
"""
from __future__ import annotations

import argparse
import glob
import importlib
import os
import sys
import time
from typing import Sequence

from ..core import cli as core_cli
from . import registry
from .steps import OPTION_HELP, POSITIONAL, Call, Context, Step, check_options, generic  # noqa: F401  (public names)


def is_legacy(command: str, tokens: Sequence[str]) -> bool:
    """True for an older command line (summit propagate loadings ..., summit pgs fit ..., summit epistasis fit ...)."""
    found = registry.commands().get(command)
    return bool(found and found.is_legacy(tokens))


def __getattr__(name: str):
    """ROUTES and LEGACY_FIRST_WORDS, built from the declarations (kept for code written against earlier versions)."""
    if name in ("ROUTES", "LEGACY_FIRST_WORDS"):
        return getattr(registry, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# ------------------------------------------------------------------------------------------------- the parser
def _routes(command: str, keywords: Sequence[str]) -> dict[str, Step]:
    return registry.steps(command, keywords)


def engine_parser(step: Step) -> argparse.ArgumentParser:
    """The parser of the program that runs a step (Step.parser)."""
    module, _, name = step.parser.partition(":")
    parser = importlib.import_module(f"summit.{module}").build_parser()
    return next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction)).choices[name] if name else parser


def _engine_options(step: Step, shown: set[str]) -> str:
    """The options of the program that runs a step, without those `shown` already, as a section of the help."""
    parser = engine_parser(step)
    formatter = argparse.HelpFormatter(prog="")          # as wide as the rest of the help
    formatter.start_section("options of this analysis")
    formatter.add_arguments([a for a in parser._actions if a.help != argparse.SUPPRESS and not shown & set(a.option_strings)])
    formatter.end_section()
    return formatter.format_help().rstrip()


def build_parser(command: str, keywords: Sequence[str], for_help: bool = False) -> argparse.ArgumentParser:
    """The parser of a route. `for_help`: it is printed and not used, and lists the options of the engines too where the
    steps name their parsers."""
    steps = _routes(command, keywords)
    words = " ".join(keywords)
    lines = []
    for name, step in steps.items():
        label = name or "(default)"
        engine = "summit " + (" ".join(step.engine) if step.engine else step.older)
        lines.append(f"  {label:<16} {step.makes}\n  {'':<16} same as: {engine}")
    state, note = registry.status(command, keywords)
    description = f"summit {command} {words}".rstrip() + f": {state} ({note})\n\nsteps:\n" + "\n".join(lines)
    parser = argparse.ArgumentParser(
        prog=f"summit {command} {words}".rstrip(), description=description, allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Options not listed here go unchanged to the program that runs the step; --help-all lists them.")
    named = [n for n in steps if n]
    if named:
        found = registry.find(command, keywords)
        if "" in steps:
            note = " (default: the first one listed)"
        elif found.default is not None:
            note = f" (default: {found.default_note})"
        else:
            note = " (required)"
        parser.add_argument("--step", choices=named, default=None, help=f"which step to run{note}")
    used = []
    for step in steps.values():
        for name in step.options:
            if name in OPTION_HELP and name not in used:
                used.append(name)
    group = parser.add_argument_group("data")
    for name in OPTION_HELP:
        if name in used:
            kwargs = dict(OPTION_HELP[name])
            kwargs["help"] = next((step.helps[name] for step in steps.values() if name in step.helps), kwargs["help"])
            group.add_argument("--" + name.replace("_", "-"), dest=name, **kwargs)
    assembled = any(step.build is not None for step in steps.values())
    for name in OPTION_HELP:     # steps SUMMIT assembles itself accept every shared option, to name a misplaced one
        if name not in used and assembled:
            kwargs = {k: v for k, v in OPTION_HELP[name].items() if k != "help"}
            parser.add_argument("--" + name.replace("_", "-"), dest=name, help=argparse.SUPPRESS, **kwargs)
    core_cli.add_run_options(parser)
    group = parser.add_argument_group("many units")
    group.add_argument("--each", metavar="TABLE",
                       help="run the step once per row of TABLE (tab-separated: a column unit, then columns named "
                            "after options); outputs go to OUT/UNIT")
    group.add_argument("--part", metavar="K/N",
                       help="with --each, run only rows K, K+N, K+2N, ... (one part of a cluster array)")
    group.add_argument("--merge", action="store_true",
                       help="with --each, after the parts: check every unit and collect their results")
    parser.add_argument("--help-all", action="store_true", help=argparse.SUPPRESS)
    if for_help and steps and all(step.parser for step in steps.values()):
        shown = {flag for action in parser._actions for flag in action.option_strings if action.help != argparse.SUPPRESS}
        parser.epilog = "\n\n".join(dict.fromkeys(_engine_options(step, shown) for step in steps.values()))
    return parser


def _select_step(command: str, keywords, args) -> tuple[str, Step]:
    steps = _routes(command, keywords)
    name = getattr(args, "step", None)
    if name is None:
        if "" in steps:
            return "", steps[""]
        found = registry.find(command, keywords)
        if found.default is not None:
            return "", found.default
        raise core_cli.CommandError(f"summit {command} {' '.join(keywords)}".rstrip()
                                    + f" needs --step ({', '.join(steps)})")
    return name, steps[name]


# On a NUMA machine with numactl installed, the engine re-executes the whole command under numactl
# (gw_ldscore.apply_env) after it has opened its log under --out. The first process records the --out that passed the
# check here, so that the re-executed process does not refuse the run's own log.
_CHECKED_OUT_ENV = "SUMMIT_CHECKED_OUT"


def _reexecuted_after_check(out: str) -> bool:
    return (os.environ.get("SUMMIT_NUMACTL_WRAPPED") == "1"
            and os.environ.get(_CHECKED_OUT_ENV) == os.path.abspath(out))


def _existing_outputs(out: str | None) -> list[str]:
    if not out or _reexecuted_after_check(out):
        return []
    # a log or a run record is no result: the rerun of a command that failed writes them again
    found = [path for path in glob.glob(glob.escape(out) + ".*") if not path.endswith((".log", ".run.json"))]
    if os.path.exists(out):
        found.append(out)
    return sorted(found)


def _given_files(args) -> set[str]:
    """The files that the options name, with the files of a genotype prefix."""
    values = [v for name, value in vars(args).items() if name != "out" for v in (value if isinstance(value, (list, tuple)) else [value])]
    suffixes = ("", ".bed", ".bim", ".fam", ".pgen", ".pvar", ".pvar.zst", ".psam")
    from ..gwas.bundle import parse_trait_spec

    values = [part for v in values if isinstance(v, str) and v for part in {v, v.partition("=")[2]} if part]       # also TRAIT=FILE
    outputs = [found[0] for found in map(parse_trait_spec, values) if found is not None]
    return {os.path.realpath(path) for path in (*(v + suffix for v in values for suffix in suffixes if os.path.isfile(v + suffix)), *outputs)}


def _describe_genotypes(value: str) -> str:
    """Samples and variants of a PLINK 1 or PLINK 2 genotype input, for --dry-run."""
    from ..core.genotype import count_records, pvar_file

    trios = {"PLINK 1": (".bed", ".fam", ".bim"), "PLINK 2": (".pgen", ".psam", ".pvar.zst", ".pvar")}
    base = value
    for suffixes in trios.values():
        for suffix in suffixes:
            if value.endswith(suffix):
                base = value[: -len(suffix)]
    found = []
    for label, (data, samples, *_) in trios.items():
        variants = base + ".bim" if label == "PLINK 1" else pvar_file(base)
        if all(os.path.exists(path) for path in (base + data, base + samples, variants)):
            found.append(f"{label}, {count_records(base + samples)} samples, {count_records(variants)} variants")
    return "; ".join(found) if found else "no PLINK 1 (.bed, .bim, .fam) or PLINK 2 (.pgen, .pvar, .psam) files"


def plan(ctx: Context, calls: list[Call], state: str, note: str) -> list[str]:
    words = " ".join(ctx.keywords) if ctx.keywords else "(no keyword)"
    lines = [f"summit {ctx.command} {words}{' --step ' + ctx.step_name if ctx.step_name else ''}: {state} ({note})",
             f"makes: {ctx.step.makes}",
             f"output: {ctx.step.content}" + (" (keep it with the data)" if ctx.step.content != "aggregate" else ""),
             "inputs"]
    a = ctx.args
    for name in ("geno", "pheno", "readings", "covar", "contexts", "keep", "pairs"):
        value = getattr(a, name, None)
        if not value:
            continue
        if name == "geno":
            lines.append(f"  {name:<10} {value}: {_describe_genotypes(value)}")
        elif os.path.isfile(value):
            lines.append(f"  {name:<10} {value}: {core_cli.count_lines(value)} line(s), "
                         f"{len(core_cli.table_columns(value))} column(s)")
        elif name == "pairs" and value == "auto":
            lines.append(f"  {name:<10} auto: found in the genotypes, and written to {a.out}.relatives.tsv")
        else:
            lines.append(f"  {name:<10} {value}: not found")
    for name in ("ldscores", "annot", "sumstats", "config", "weights"):
        value = getattr(a, name, None)
        if value:
            for item in (value if isinstance(value, list) else [value]):
                lines.append(f"  {name:<10} {item}")
    lines.append("steps")
    for i, call in enumerate(calls, 1):
        label = f" ({call.label})" if call.label else ""
        lines.append(f"  {i}. {call.show()}{label}")
    existing = _existing_outputs(a.out)
    if existing and not a.overwrite:
        lines.append(f"note: {len(existing)} file(s) already start with {a.out}; the run "
                     + ("goes on with them" if ctx.step.resumes else "stops unless --overwrite"))
    return lines


# Sections of the flag-form help (summit --help-flags) that hold the further options of the steps run through it
_FLAG_SECTIONS = {
    "--h2, --rg": ("Inputs", "Output", "HE/LDSC regression", "Standard errors", "Genetic correlation and overlap",
                   "Batched heritability", "Randomization and computation", "Memory budgets"),
    "--geno": ("Inputs", "Output", "LD reference estimation", "Randomization and computation", "Memory budgets",
               "Advanced runtime controls"),
    "--geno --env": ("Inputs", "Output", "GxE preparation and fitting", "Randomization and computation",
                     "Memory budgets", "Advanced runtime controls"),
    "--gxe-fit": ("Inputs", "Output", "GxE preparation and fitting", "Standard errors"),
    "--binary-method pcgc": ("Inputs", "Output", "Binary liability regression", "Standard errors",
                             "Randomization and computation", "Memory budgets"),
}
_FLAG_SECTIONS["--geno --relative-pairs"] = _FLAG_SECTIONS["--geno"]
_FLAG_SECTIONS["--gxe-score-reference"] = _FLAG_SECTIONS["--geno --env"]


def _flag_help_sections() -> dict[str, str]:
    """The flag-form help split into its titled sections (title -> text)."""
    import contextlib
    import io
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        run_engine(["--help-flags"])
    sections: dict[str, list[str]] = {}
    title = None
    for line in buffer.getvalue().splitlines():
        if line and not line[0].isspace():     # a section title, or the text before the first and after the last
            title = line[:-1] if line.endswith(":") and not line.startswith("usage") else None
            if title is not None:
                sections[title] = []
        elif title is not None:
            sections[title].append(line)
    return {t: "\n".join(lines).rstrip() for t, lines in sections.items()}


def _print_further_options(steps: dict[str, Step]) -> None:
    """For --help-all: the options each step passes unchanged to the program that runs it."""
    shown = set()
    flag_help = None
    for name, step in steps.items():
        older = step.further or step.older
        key = older if step.further else step.engine or older
        if key in shown:
            continue
        shown.add(key)
        label = "--step " + name if name else "the default step"
        engine = " ".join(step.engine) if step.engine and not step.further else older
        print(f"\n--- further options of {label} (those of summit {engine}, the previous form):", flush=True)
        if step.engine and not step.further:
            run_engine([*step.engine, "--help"])
            continue
        if flag_help is None:
            flag_help = _flag_help_sections()
        titles = _FLAG_SECTIONS.get(older)
        if titles is None:
            print("summit --help-flags lists them.")
            continue
        for title in titles:
            if title in flag_help:
                print(f"\n{title}:\n{flag_help[title]}")
        print("\nsummit --help-flags lists every option of the previous form.", flush=True)


def run_engine(tokens: Sequence[str]) -> int:
    """Run an engine command line in this process; returns its exit status."""
    from ..entrypoint import main as entry
    try:
        status = entry(list(tokens))
    except SystemExit as stop:
        status = stop.code if isinstance(stop.code, int) else (0 if stop.code is None else 1)
    return int(status or 0)


def _record(ctx: Context, calls: list[Call], argv: Sequence[str], state: str, note: str, seconds: float,
            **fields) -> None:
    if not ctx.args.out:
        return
    from ..core import io as core_io
    header = core_io.make_header("run", 1, command=ctx.command, content="aggregate", keywords=list(ctx.keywords),
                                 step=ctx.step_name or None, status=state, status_note=note,
                                 argv=[ctx.command, *argv], engine=[c.show() for c in calls],
                                 output_content=ctx.step.content, seconds=round(seconds, 3), **fields)
    target = ctx.args.out.rstrip("/") + ".run.json"   # beside an output folder, never inside one that is shared
    # the record of an inner summit sumstats step is kept under "engine_record"; an older one is that of an earlier run
    if os.path.exists(target) and os.path.getmtime(target) >= time.time() - seconds - 2.0:
        header["engine_record"] = core_io.read_json(target)
    core_io.write_json(target, header)


ENGINE_ERRORS = (ValueError, MemoryError, RuntimeError, KeyError, FileNotFoundError, IsADirectoryError,
                 NotADirectoryError, FileExistsError, PermissionError)


def prepare(ctx: Context) -> list[Call]:
    """The engine calls of a step, after checking its options."""
    check_options(ctx)
    return (ctx.step.build or generic)(ctx)


def existing_outputs_error(ctx: Context) -> str | None:
    """Why the step cannot write under --out (files already there), or None."""
    dumped = getattr(ctx.args, "dump_spec", None)                   # written just now, by this command
    existing = [path for path in _existing_outputs(ctx.args.out) if not (dumped and os.path.realpath(path) == os.path.realpath(dumped))]
    if not existing or ctx.args.overwrite or ctx.step.resumes:
        if ctx.args.out:
            os.environ[_CHECKED_OUT_ENV] = os.path.abspath(ctx.args.out)
        return None
    given = _given_files(ctx.args)
    inputs = [path for path in existing if os.path.realpath(path) in given]
    if inputs:                                      # --overwrite is no advice here: a result could take the place of an input
        return (f"the name of {len(inputs)} input file(s) of this command (such as {inputs[0]}) starts with --out {ctx.args.out}; "
                "choose another --out, so that no result can replace an input")
    return (f"{len(existing)} file(s) already start with {ctx.args.out} (such as {existing[0]}); "
            + ("choose another --out or add --overwrite" if ctx.step.replaces else
               "this step never replaces existing files, so choose another --out or remove the old files"))


def execute(ctx: Context, calls: list[Call], argv: Sequence[str], state: str, note: str, **record) -> tuple[int, str]:
    """Run the calls of one step in order and write its run record. Returns (0, "") or the status and a one-line
    message of the call that failed (printed by the caller)."""
    start = time.time()
    for i, call in enumerate(calls, 1):
        if len(calls) > 1 and not ctx.args.quiet:
            print(f"[summit {ctx.command}] step {i} of {len(calls)}: {call.label or call.show()}", file=sys.stderr)
        try:
            status = call.function() if call.function else run_engine(call.tokens)
        except ENGINE_ERRORS as error:
            if os.environ.get("SUMMIT_TRACEBACK"):
                raise
            where = f" (step {i} of {len(calls)})" if len(calls) > 1 else ""
            return 2, f"error{where}: {error}"
        if status != 0:
            return status, f"step {i} stopped with status {status}: {call.show()}"
    _record(ctx, calls, argv, state, note, time.time() - start, **record)
    return 0, ""


def _print_keywords(command: str) -> None:
    print(f"usage: summit {command} KEYWORD [options]\n\nkeywords of summit {command}:")
    for (_, words), found in registry.routes(command).items():
        print(f"  {' '.join(words) or '(no keyword)':<18} {found.status}: {found.note}")
    print(f"\nsummit {command} KEYWORD --help lists the steps and options of one of them.")


def main(command: str, argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        words, rest = registry.split_keywords(argv)
        keywords = registry.canonical(command, words)
        state, note = registry.status(command, keywords)
        if not _routes(command, keywords):
            if not keywords and any(t in ("-h", "--help", "--help-all") for t in rest):
                _print_keywords(command)
                return 0
            raise core_cli.CommandError(registry.unavailable(command, keywords))
        asked = {"-h", "--help", "--help-all"} & set(rest)
        parser = build_parser(command, keywords, for_help=bool(asked))
        if asked:
            parser.print_help()
            if "--help-all" not in asked:
                parser.exit()                      # as argparse does after --help
            _print_further_options({name: step for name, step in _routes(command, keywords).items() if not step.parser})
            return 0
        args, extra = _parse(parser, command, keywords, rest)
        step_name, step = _select_step(command, keywords, args)
        ctx = Context(command, keywords, step_name, step, args, extra)
        if args.each or ((args.part or args.merge) and not step.split):
            from . import units
            return units.main(parser, command, keywords, step_name, step, args, extra, argv, state, note)
        if args.merge:      # a step that splits its own work: merge its parts (OUT.part-K-of-N...)
            return step.merge(ctx)
        if args.part:       # this part writes under its own prefix, OUT.part-K-of-N
            from .units import parse_part, part_label
            args.out = f"{args.out}.{part_label(parse_part(args.part))}"
        calls = prepare(ctx)
        if args.dump_spec:
            _dump_spec(args, extra, command, keywords)
        if args.dry_run:
            core_cli.print_plan(plan(ctx, calls, state, note))
            return 0
        problem = existing_outputs_error(ctx)
        if problem:
            raise FileExistsError(problem)
        if args.threads:
            from ..core.runtime import configure_threads
            configure_threads(args.threads)
        if args.out:
            core_cli.output_parent_ok(args.out)
        if state == core_cli.EXPERIMENTAL:
            print(" ".join(["summit", command, *keywords]) + f" is experimental: {note}", file=sys.stderr)
        status, message = execute(ctx, calls, argv, state, note)
        if status:
            hint = "\n(set SUMMIT_TRACEBACK=1 to see where it arose)" if message.startswith("error") else ""
            print(f"summit {command}: {message}{hint}", file=sys.stderr)
        return status
    except (core_cli.CommandError, FileExistsError, FileNotFoundError) as error:
        print(f"summit {command}: error: {error}", file=sys.stderr)
        return 2


def _dump_spec(args, extra, command, keywords) -> None:
    options = core_cli.spec_options(args)
    if extra:
        options["engine_options"] = list(extra)
    core_cli.write_spec(args.dump_spec, command, keywords, options)


def _parse(parser, command, keywords, rest):
    """Options of the command line, with --spec values filling what it leaves out; returns (args, engine options)."""
    probe = argparse.ArgumentParser(add_help=False)
    probe.add_argument("--spec")
    known, _ = probe.parse_known_args(rest)
    spec_extra = []
    if known.spec:
        spec_keywords, options = registry.read_spec(known.spec, command)
        if tuple(sorted(spec_keywords)) != tuple(keywords):
            raise core_cli.CommandError(f"{known.spec} is for summit {command} {' '.join(spec_keywords)}")
        spec_extra = list(options.pop("engine_options", []))
        dests = {action.dest for action in parser._actions}
        unknown = sorted(set(options) - dests)
        if unknown:
            raise core_cli.CommandError(f"{known.spec}: unknown option(s) {', '.join(unknown)}")
        parser.set_defaults(**options)
    args, extra = parser.parse_known_args(rest)
    return args, merge_options(spec_extra, extra)


def merge_options(first: Sequence[str], over: Sequence[str]) -> list[str]:
    """The options `first` with those of `over` in the place of the ones that both name (every occurrence of an option goes)."""
    name = lambda token: token.split("=", 1)[0] if token.startswith("--") else None
    named = {name(token) for token in over} - {None}
    kept, keep = [], True
    for token in first:
        if name(token) is not None:
            keep = name(token) not in named
        if keep:
            kept.append(token)
    return [*kept, *over]
