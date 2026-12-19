"""Many units of one step: --each TABLE, --part K/N and --merge.

A units table is tab-separated with a header line: a column ``unit`` and columns named after options of the step
(trait, context, sumstats, pheno, ...: the option names of --help, with '-' or '_'). Each row runs the step once with
those options in place of the command line's, writing under OUT/UNIT; an empty cell keeps the command line's value.
Unit names are letters, digits, '.', '_' and '-', and are unique. A unit that fails is recorded and the others go on.

Each finished unit has its run record OUT/UNIT.run.json, which also identifies the options it ran with. A unit whose
record matches is skipped when the command is run again, so only missing or failed units run (what a cluster array
needs after some tasks fail). ``--part K/N`` runs rows K, K+N, K+2N, ... and writes OUT/units.part-K-of-N.json;
``--merge`` then checks every unit and writes OUT/units.json and the step's result tables collected over the units,
beside the directory (OUT.gxe.results.tsv for summit fit gxe). Without --part the run does both at once.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
import re
import sys
import time
from typing import Sequence

from ..core import cli as core_cli
from .steps import Context

UNIT_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
KIND = "units"
SCHEMA = 1
# Options a units table cannot set: where outputs go and how the whole run behaves
_NOT_PER_UNIT = {"out", "each", "part", "merge", "spec", "dump_spec", "dry_run", "help_all", "help", "step",
                 "overwrite", "quiet", "threads", "memory_gib"}
_SHOWN_IN_MESSAGES = 5


# ------------------------------------------------------------------------------------------------ the table
def read_table(path: str, parser) -> tuple[list[tuple[str, dict]], str]:
    """Rows (unit, {option dest: text}) of a units table, and the SHA-256 of the file."""
    try:
        with open(path, "rb") as handle:
            data = handle.read()
    except OSError as error:
        raise core_cli.CommandError(f"--each {path}: {error.strerror or error}") from None
    lines = [line for line in data.decode("utf-8").splitlines() if line.strip()]
    if not lines:
        raise core_cli.CommandError(f"--each {path} is empty; it needs a header line with a column unit")
    reader = csv.reader(lines, delimiter="\t")
    header = [h.strip() for h in next(reader)]
    if "unit" not in header:
        raise core_cli.CommandError(f"--each {path} has no column unit (columns: {', '.join(header)}); the table is "
                                    "tab-separated")
    actions = {a.dest: a for a in parser._actions}
    dests = [h.replace("-", "_").lstrip("_") for h in header]
    allowed = sorted(d for d in actions if d not in _NOT_PER_UNIT)
    unknown = [h for h, d in zip(header, dests) if h != "unit" and (d not in actions or d in _NOT_PER_UNIT)]
    if unknown:
        raise core_cli.CommandError(f"--each {path}: column(s) {', '.join(unknown)} are not options a unit can set; "
                                    f"these are: {', '.join(a.replace('_', '-') for a in allowed)}")
    if len(set(dests)) != len(dests):
        raise core_cli.CommandError(f"--each {path}: a column is given twice")
    rows, seen = [], set()
    for number, cells in enumerate(reader, start=2):
        if len(cells) != len(header):
            raise core_cli.CommandError(f"--each {path}: line {number} has {len(cells)} field(s), the header "
                                        f"{len(header)}")
        values = {d: c.strip() for d, c in zip(dests, cells)}
        unit = values.pop("unit")
        if not UNIT_NAME.match(unit):
            raise core_cli.CommandError(f"--each {path}: line {number}: unit names are letters, digits, '.', '_' and "
                                        "'-', starting with a letter or digit")
        if unit in seen:
            raise core_cli.CommandError(f"--each {path}: unit {unit} is listed twice")
        seen.add(unit)
        rows.append((unit, {d: v for d, v in values.items() if v != ""}))
    if not rows:
        raise core_cli.CommandError(f"--each {path} has a header but no units")
    return rows, hashlib.sha256(data).hexdigest()


def _convert(action, text: str, path: str, unit: str):
    """A table cell as the value argparse would give the option."""
    name = "--" + action.dest.replace("_", "-")
    if action.nargs == 0:      # a switch (store_true)
        word = text.lower()
        if word in ("1", "true", "yes"):
            return True
        if word in ("0", "false", "no"):
            return False
        raise core_cli.CommandError(f"--each {path}: unit {unit}: {name} takes yes or no")
    value = text
    if callable(action.type):
        try:
            value = action.type(text)
        except (ValueError, TypeError) as error:
            raise core_cli.CommandError(f"--each {path}: unit {unit}: {name}: {error}") from None
    if action.nargs in ("+", "*"):
        return text.split()
    if isinstance(action, argparse._AppendAction):
        return [value]
    return value


def parse_part(text: str | None) -> tuple[int, int] | None:
    if text is None:
        return None
    match = re.fullmatch(r"\s*(\d+)\s*/\s*(\d+)\s*", str(text))
    if not match or not 1 <= int(match.group(1)) <= int(match.group(2)):
        raise core_cli.CommandError(f"--part {text}: give K/N with 1 <= K <= N, such as 3/10")
    return int(match.group(1)), int(match.group(2))


def part_label(part: tuple[int, int]) -> str:
    k, n = part
    return f"part-{k:0{len(str(n))}d}-of-{n}"


def unit_key(command: str, keywords: Sequence[str], step: str, args, extra: Sequence[str]) -> str:
    """Identifies what a unit ran: the command, keywords, step and every option but where outputs go and how the run
    behaves. A finished unit is skipped on a new run only when this matches."""
    options = {k: v for k, v in sorted(vars(args).items()) if k not in _NOT_PER_UNIT}
    text = json.dumps(dict(command=command, keywords=list(keywords), step=step, options=options, extra=list(extra)),
                      sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()


# ------------------------------------------------------------------------------------------------- running
def main(parser, command, keywords, step_name, step, args, extra, argv, state, note) -> int:
    from . import translate

    label = f"summit {command} {' '.join(keywords)}".rstrip() + (f" --step {step_name}" if step_name else "")
    if not args.each:
        what = "--merge" if args.merge else "--part"
        raise core_cli.CommandError(f"{label}: {what} goes with --each TABLE (one row per unit); this step has no "
                                    "axis of its own to split")
    if not args.out:
        raise core_cli.CommandError(f"{label} --each needs --out (a directory for the units)")
    rows, digest = read_table(args.each, parser)
    out = args.out.rstrip("/")
    if os.path.exists(out) and not os.path.isdir(out):
        raise core_cli.CommandError(f"--out {out} is a file; with --each it is the directory of the units")
    if args.merge:
        if args.part:
            raise core_cli.CommandError("--merge collects every part; leave out --part")
        return merge(command, keywords, step_name, step, args, argv, rows, digest, out, state, note)
    part = parse_part(args.part)
    chosen = rows if part is None else rows[part[0] - 1::part[1]]
    if args.dump_spec:
        translate._dump_spec(args, extra, command, keywords)
    contexts = [(unit, _unit_context(parser, command, keywords, step_name, step, args, extra, values, out, unit))
                for unit, values in chosen]
    if args.dry_run:
        lines = [f"{len(rows)} unit(s) in {args.each}" + (f"; this part ({args.part}) runs {len(chosen)}"
                                                          if part else "") + f"; outputs under {out}/UNIT"]
        if contexts:
            unit, ctx = contexts[0]
            lines += [f"first unit: {unit}"] + translate.plan(ctx, translate.prepare(ctx), state, note)
        core_cli.print_plan(lines)
        return 0
    if args.threads:
        from ..core.runtime import configure_threads
        configure_threads(args.threads)
    core_cli.output_parent_ok(out)
    os.makedirs(out, exist_ok=True)
    if state == core_cli.EXPERIMENTAL:
        print(" ".join(["summit", command, *keywords]) + f" is experimental: {note}", file=sys.stderr)
    entries = []
    for i, (unit, ctx) in enumerate(contexts, 1):
        if not args.quiet:
            print(f"[summit {command}] unit {unit} ({i} of {len(contexts)})", file=sys.stderr)
        entries.append(_run_unit(translate, command, keywords, step_name, ctx, extra, argv, state, note, unit))
    index = os.path.join(out, "units.json" if part is None else f"units.{part_label(part)}.json")
    _write_index(index, command, keywords, step_name, step, args.each, digest, part, entries)
    done = sum(e["status"] in ("done", "done before") for e in entries)
    failed = [e for e in entries if e["status"] == "failed"]
    print(f"summit {command}: {len(entries)} unit(s): {done} done "
          f"({sum(e['status'] == 'done before' for e in entries)} of them before this run), {len(failed)} failed; "
          f"index {index}", file=sys.stderr)
    for e in failed[:_SHOWN_IN_MESSAGES]:
        print(f"  unit {e['unit']}: {e['message']}", file=sys.stderr)
    if len(failed) > _SHOWN_IN_MESSAGES:
        print(f"  ... {len(failed) - _SHOWN_IN_MESSAGES} more in {index}", file=sys.stderr)
    if part is None and not failed:
        _collect(step, out, [u for u, _ in rows])
        _record_whole(command, keywords, step_name, step, argv, state, note, out, len(rows))
    return 1 if failed else 0


def _unit_context(parser, command, keywords, step_name, step, args, extra, values, out, unit) -> Context:
    unit_args = copy.copy(args)
    actions = {a.dest: a for a in parser._actions}
    for dest, text in values.items():
        setattr(unit_args, dest, _convert(actions[dest], text, args.each, unit))
    unit_args.out = os.path.join(out, unit)
    unit_args.each = unit_args.part = None
    unit_args.merge = False
    unit_args.dump_spec = None
    return Context(command, keywords, step_name, step, unit_args, list(extra))


def _run_unit(translate, command, keywords, step_name, ctx, extra, argv, state, note, unit) -> dict:
    from ..core import io as core_io

    key = unit_key(command, keywords, step_name, ctx.args, extra)
    record = ctx.args.out + ".run.json"
    entry = dict(unit=unit, status="failed", seconds=0.0, message="")
    if os.path.exists(record) and not ctx.args.overwrite:
        try:
            previous = core_io.read_json(record).get("unit_key")
        except (OSError, ValueError):
            previous = None
        if previous == key:
            entry.update(status="done before")
            return entry
        entry["message"] = ("ran before with other options; remove its outputs, add --overwrite, or choose another "
                            "--out")
        return entry
    start = time.time()
    try:
        calls = translate.prepare(ctx)
        problem = translate.existing_outputs_error(ctx)
        if problem:
            raise FileExistsError(problem)
        status, message = translate.execute(ctx, calls, argv, state, note, unit=unit, unit_key=key)
    except (core_cli.CommandError, *translate.ENGINE_ERRORS) as error:
        if os.environ.get("SUMMIT_TRACEBACK"):
            raise
        status, message = 2, f"error: {error}"
    entry["seconds"] = round(time.time() - start, 3)
    if status == 0:
        entry["status"] = "done"
    else:
        entry["message"] = message
        print(f"summit {command}: unit {unit}: {message}", file=sys.stderr)
    return entry


def _write_index(path, command, keywords, step_name, step, table, digest, part, entries) -> None:
    from ..core import io as core_io

    header = core_io.make_header(KIND, SCHEMA, command=command, content="aggregate", keywords=list(keywords),
                                 step=step_name or None, table=os.path.abspath(table), table_sha256=digest,
                                 part=None if part is None else {"k": part[0], "n": part[1]},
                                 results=list(step.results), output_content=step.content, units=entries)
    core_io.write_json(path, header)


# ------------------------------------------------------------------------------------------------- merging
def merge(command, keywords, step_name, step, args, argv, rows, digest, out, state, note) -> int:
    """Check every unit of the table (its run record, or a part index that recorded its failure) and collect."""
    from ..core import io as core_io

    if not os.path.isdir(out):
        raise core_cli.CommandError(f"--merge: no units directory {out}; run the parts first")
    failures, tables = {}, set()
    for name in sorted(os.listdir(out)):
        if re.fullmatch(r"units\.part-\d+-of-\d+\.json", name):
            index = core_io.read_json(os.path.join(out, name))
            tables.add(index.get("table_sha256"))
            for e in index.get("units", []):
                if e.get("status") == "failed":
                    failures[e["unit"]] = e.get("message", "")
    if tables - {digest}:
        raise core_cli.CommandError(f"--merge: the parts in {out} were run with a different units table than "
                                    f"{args.each}")
    entries = []
    for unit, _ in rows:
        record = os.path.join(out, unit) + ".run.json"
        if os.path.exists(record):
            entries.append(dict(unit=unit, status="done", seconds=core_io.read_json(record).get("seconds"),
                                message=""))
        elif unit in failures:
            entries.append(dict(unit=unit, status="failed", seconds=None, message=failures[unit]))
        else:
            entries.append(dict(unit=unit, status="missing", seconds=None, message="no part has run it"))
    index = os.path.join(out, "units.json")
    _write_index(index, command, keywords, step_name, step, args.each, digest, None, entries)
    bad = [e for e in entries if e["status"] != "done"]
    if bad:
        names = ", ".join(e["unit"] for e in bad[:_SHOWN_IN_MESSAGES]) + (" ..." if len(bad) > _SHOWN_IN_MESSAGES
                                                                          else "")
        print(f"summit {command} --merge: {len(bad)} of {len(entries)} unit(s) not done ({names}); run their parts "
              f"again, then --merge (index {index})", file=sys.stderr)
        return 1
    written = _collect(step, out, [u for u, _ in rows])
    _record_whole(command, keywords, step_name, step, argv, state, note, out, len(rows))
    print(f"summit {command} --merge: {len(entries)} unit(s) done; index {index}"
          + (f"; results {', '.join(written)}" if written else ""), file=sys.stderr)
    return 0


def _collect(step, out: str, units: Sequence[str]) -> list[str]:
    """For each result table the step declares, one table over the units with a leading column unit, written beside
    the directory (OUT.gxe.results.tsv)."""
    from ..core import io as core_io

    written = []
    for pattern in step.results:
        suffix = pattern.replace("{out}", "")
        header, lines = None, []
        for unit in units:
            path = pattern.format(out=os.path.join(out, unit))
            if not os.path.exists(path):
                continue
            with open(path, "rt", encoding="utf-8") as handle:
                text = handle.read().splitlines()
            if not text:
                continue
            if header is None:
                header = text[0]
            elif text[0] != header:
                raise core_cli.CommandError(f"{path} has other columns than the first unit's table; collect skipped")
            lines += [f"{unit}\t{line}" for line in text[1:] if line.strip()]
        if header is not None:
            target = out + suffix
            core_io.atomic_write_text(target, "\n".join([f"unit\t{header}"] + lines) + "\n")
            written.append(target)
    return written


def _record_whole(command, keywords, step_name, step, argv, state, note, out, n_units) -> None:
    from ..core import io as core_io

    header = core_io.make_header("run", 1, command=command, content="aggregate", keywords=list(keywords),
                                 step=step_name or None, status=state, status_note=note,
                                 argv=[command, *argv], output_content=step.content, units=n_units,
                                 index=os.path.join(out, "units.json"))
    core_io.write_json(out + ".run.json", header)
