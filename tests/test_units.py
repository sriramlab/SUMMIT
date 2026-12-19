"""--each TABLE, --part K/N and --merge: one step over many units, in parts, with only failed units run again."""
from __future__ import annotations

import json

import pytest

from summit.commands import registry
from summit.commands.steps import Call, Step
from summit.core import cli as core_cli
from summit.entrypoint import main

RUNS: list[str] = []


def _build(ctx):
    trait = ",".join(ctx.args.trait or [])

    def write():
        if trait == "bad":
            raise ValueError("this unit cannot be fitted")
        with open(ctx.args.out + ".toy.results.tsv", "w") as handle:
            handle.write(f"trait\tseed\testimate\n{trait}\t{ctx.args.seed}\t{len(trait) / 10}\n")
        RUNS.append(trait)
        return 0
    return [Call([], function=write, label="toy fit")]


@pytest.fixture(autouse=True)
def toy():
    registry.commands()
    registry.command("toyunits", "a command added by a test", rank=51)
    registry.route("toyunits", "", {"": Step((), "toy results", {"trait": None, "seed": None, "njack": None,
                                                                  "sumstats": None, "matrix": None},
                                             build=_build, results=("{out}.toy.results.tsv",))},
                   status=core_cli.VALIDATED, note="for the test")
    RUNS.clear()
    yield
    registry._COMMANDS.pop("toyunits")
    registry._ROUTES.pop(("toyunits", ()))


def _table(path, rows, header="unit\ttrait"):
    path.write_text("\n".join([header] + rows) + "\n")
    return str(path)


def _index(path):
    return {e["unit"]: e for e in json.loads(path.read_text())["units"]}


def test_each_runs_every_unit_records_failures_and_reruns_only_what_is_missing(tmp_path, capsys):
    table = _table(tmp_path / "units.tsv", ["u1\tldl", "u2\tbad", "u3\thdl"])
    out = tmp_path / "fits"
    assert main(["toyunits", "--each", table, "--seed", "3", "--out", str(out)]) == 1
    index = _index(out / "units.json")
    assert [index[u]["status"] for u in ("u1", "u2", "u3")] == ["done", "failed", "done"]
    assert "cannot be fitted" in index["u2"]["message"] and RUNS == ["ldl", "hdl"]
    assert not (tmp_path / "fits.toy.results.tsv").exists()       # collected only when every unit is done
    err = capsys.readouterr().err
    assert "3 unit(s): 2 done" in err and "unit u2:" in err
    # fixed table: the finished units are skipped, the failed one runs
    _table(tmp_path / "units.tsv", ["u1\tldl", "u2\ttg", "u3\thdl"])
    RUNS.clear()
    assert main(["toyunits", "--each", table, "--seed", "3", "--out", str(out)]) == 0
    assert RUNS == ["tg"]
    assert [e["status"] for e in _index(out / "units.json").values()] == ["done before", "done", "done before"]
    collected = (tmp_path / "fits.toy.results.tsv").read_text().splitlines()
    assert collected[0] == "unit\ttrait\tseed\testimate" and collected[1:] == ["u1\tldl\t3\t0.3", "u2\ttg\t3\t0.2",
                                                                              "u3\thdl\t3\t0.3"]
    record = json.loads((tmp_path / "fits.run.json").read_text())
    assert record["summit_file"] == "run" and record["units"] == 3
    unit_record = json.loads((out / "u2.run.json").read_text())
    assert unit_record["unit"] == "u2" and len(unit_record["unit_key"]) == 64
    # other options on the command line: a finished unit is not silently reused
    RUNS.clear()
    assert main(["toyunits", "--each", table, "--seed", "4", "--out", str(out)]) == 1
    assert RUNS == [] and "ran before with other options" in _index(out / "units.json")["u1"]["message"]


def test_parts_then_merge_give_the_same_tables_as_one_run(tmp_path, capsys):
    rows = [f"u{i}\tt{i}" for i in range(1, 6)]
    table = _table(tmp_path / "units.tsv", rows)
    one = tmp_path / "one"
    assert main(["toyunits", "--each", table, "--out", str(one)]) == 0
    parts = tmp_path / "parts"
    assert main(["toyunits", "--each", table, "--out", str(parts), "--part", "2/2"]) == 0
    assert sorted(_index(parts / "units.part-2-of-2.json")) == ["u2", "u4"]
    assert main(["toyunits", "--each", table, "--out", str(parts), "--merge"]) == 1
    assert "3 of 5 unit(s) not done (u1, u3, u5)" in capsys.readouterr().err
    assert main(["toyunits", "--each", table, "--out", str(parts), "--part", "1/2"]) == 0
    assert main(["toyunits", "--each", table, "--out", str(parts), "--merge"]) == 0
    assert (tmp_path / "parts.toy.results.tsv").read_text() == (tmp_path / "one.toy.results.tsv").read_text()
    assert all(e["status"] == "done" for e in _index(parts / "units.json").values())
    other = _table(tmp_path / "other.tsv", rows[:4])
    assert main(["toyunits", "--each", other, "--out", str(parts), "--merge"]) == 2
    assert "different units table" in capsys.readouterr().err


def test_table_cells_become_option_values(tmp_path, capsys):
    table = _table(tmp_path / "units.tsv", ["a\tx.sumstats y.sumstats\tchr\tyes\t7", "b\tz.sumstats\t\tno\t"],
                   header="unit\tsumstats\tnjack\tmatrix\tseed")
    assert main(["toyunits", "--each", table, "--njack", "50", "--out", str(tmp_path / "o"), "--dry-run"]) == 0
    assert "2 unit(s) in" in capsys.readouterr().out
    from summit.commands import translate, units
    parser = translate.build_parser("toyunits", ())
    args, extra = translate._parse(parser, "toyunits", (), ["--each", table, "--njack", "50", "--out", "o"])
    rows, _ = units.read_table(table, parser)
    a = units._unit_context(parser, "toyunits", (), "", None, args, extra, rows[0][1], "o", "a").args
    b = units._unit_context(parser, "toyunits", (), "", None, args, extra, rows[1][1], "o", "b").args
    assert a.sumstats == ["x.sumstats", "y.sumstats"] and a.njack == "chr" and a.matrix is True and a.seed == 7
    assert b.sumstats == ["z.sumstats"] and b.njack == "50" and b.matrix is False and b.seed is None
    assert a.out == "o/a" and a.each is None


@pytest.mark.parametrize("rows, header, message", [
    (["u1\tldl"], "name\ttrait", "no column unit"),
    (["u1\tldl"], "unit\tout", "not options a unit can set"),
    (["u1\tldl", "u1\thdl"], "unit\ttrait", "listed twice"),
    (["u/1\tldl"], "unit\ttrait", "unit names are letters"),
    (["u1\tldl\textra"], "unit\ttrait", "has 3 field(s)"),
    (["u1\tmaybe"], "unit\tmatrix", "takes yes or no"),
])
def test_table_errors_say_what_to_fix(tmp_path, capsys, rows, header, message):
    table = _table(tmp_path / "units.tsv", rows, header=header)
    assert main(["toyunits", "--each", table, "--out", str(tmp_path / "o")]) == 2
    assert message in capsys.readouterr().err


def test_part_and_merge_need_each(tmp_path, capsys):
    assert main(["toyunits", "--part", "1/2", "--out", str(tmp_path / "o")]) == 2
    assert "--part goes with --each" in capsys.readouterr().err
    table = _table(tmp_path / "units.tsv", ["u1\tldl"])
    assert main(["toyunits", "--each", table, "--part", "3/2", "--out", str(tmp_path / "o")]) == 2
    assert "K must be between 1 and N" in capsys.readouterr().err


def test_a_step_that_splits_its_own_work_takes_part_without_each(tmp_path):
    def build(ctx):
        k, n = (int(x) for x in ctx.args.part.split("/"))

        def write():
            assert ctx.args.out.endswith(f".part-{k}-of-{n}")
            with open(f"{ctx.args.out}.chunk", "w") as handle:
                handle.write(f"{k}\n")
            return 0
        return [Call([], function=write)]

    def merge(ctx):
        import glob
        files = sorted(glob.glob(ctx.args.out + ".part-*-of-2.chunk"))
        with open(ctx.args.out + ".all", "w") as handle:
            handle.write("".join(open(f).read() for f in files))
        return 0

    with pytest.raises(ValueError, match="declares no merge"):
        registry.route("toyunits", "gxe", {"": Step((), "x", {}, build=build, split="variants")},
                       status=core_cli.VALIDATED, note="")
    registry.route("toyunits", "quantile", {"": Step((), "chunks", {}, build=build, split="variants", merge=merge)},
                   status=core_cli.VALIDATED, note="for the test")
    try:
        out = str(tmp_path / "s")
        for k in (2, 1):
            assert main(["toyunits", "quantile", "--part", f"{k}/2", "--out", out]) == 0
        assert main(["toyunits", "quantile", "--merge", "--out", out]) == 0
        assert (tmp_path / "s.part-1-of-2.run.json").exists() and (tmp_path / "s.part-2-of-2.run.json").exists()
        assert (tmp_path / "s.all").read_text() == "1\n2\n"
    finally:
        registry._ROUTES.pop(("toyunits", ("quantile",)))
