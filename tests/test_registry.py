"""The declarations behind summit COMMAND [KEYWORD ...]: routes, keywords, refusals, and adding a command."""
from __future__ import annotations

import subprocess
import sys

import pytest

from summit.commands import registry, translate
from summit.commands.steps import Call, Step
from summit.core import cli as core_cli
from summit.entrypoint import main, overview


def test_every_route_names_declared_commands_and_keywords_and_has_steps_that_say_what_they_make():
    commands = registry.commands()
    vocabulary = registry.keywords()
    assert list(commands)[:4] == ["sumstats", "ldscore", "ldmatrix", "fit"] and list(commands)[-1] == "report"
    assert vocabulary == ("gxe", "nxe", "quantile", "binary", "relatives", "direct", "ancestry", "admixed",
                          "longitudinal", "genes", "loco", "mixed", "local", "factor", "survival")
    for (command, words), found in registry.routes().items():
        assert command in commands and all(w in vocabulary for w in words)
        assert found.status in (core_cli.VALIDATED, core_cli.EXPERIMENTAL) and found.note
        for step in found.steps.values():
            assert step.makes
    assert translate.ROUTES == registry.ROUTES        # the earlier table is a view of the declarations
    assert translate.LEGACY_FIRST_WORDS["pgs"] == {"plan", "fit", "score", "scale", "inspect"}


def test_keywords_that_need_another_and_refusals_with_their_reason():
    assert registry.canonical("fit", ["nxe", "gxe"]) == ("gxe",)
    with pytest.raises(core_cli.CommandError, match="estimated together with genotype-by-context"):
        registry.canonical("ldscore", ["nxe"])
    for command in ("sumstats", "fit", "ldscore", "report"):
        state, note = registry.status(command, ("quantile", "binary"))
        assert state == core_cli.REFUSED and "ranks of a 0/1 trait" in note
    assert "summit sumstats gxe" in registry.status("fit", ("relatives", "gxe"))[1]
    assert registry.status("ldscore", ("relatives", "gxe"))[0] == core_cli.REFUSED
    assert registry.status("ldscore", ("longitudinal", "gxe")) == (core_cli.REFUSED, registry.NOT_AVAILABLE)
    text = registry.unavailable("fit", ("gxe", "quantile"))
    assert "is not available" in text and "with fewer keywords: gxe; quantile" in text


def test_route_modules_load_no_numerical_package():
    code = ("import sys; from summit.commands import registry; registry.routes(); from summit import entrypoint; "
            "entrypoint.overview(); print(sorted(m for m in ('numpy', 'scipy', 'pandas') if m in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "[]"


def test_a_declaration_twice_is_an_error():
    with pytest.raises(ValueError, match="declared twice"):
        registry.route("fit", "gxe", {}, status=core_cli.VALIDATED, note="again")
    with pytest.raises(ValueError, match="declared twice"):
        registry.keyword("gxe", "again", rank=99)
    with pytest.raises(ValueError, match="refuse"):
        registry.route("fit", "direct gxe", {}, status=core_cli.REFUSED, note="x")


@pytest.fixture
def toy_command(tmp_path):
    """A command declared the way a new feature module declares one, removed afterwards."""
    registry.commands()          # load the shipped declarations first
    made = []

    def build(ctx):
        def write():
            with open(ctx.args.out + ".toy.tsv", "w") as handle:
                handle.write(f"trait\tvalue\n{','.join(ctx.args.trait or [])}\t1\n")
            made.append(ctx.args.out)
            return 0
        return [Call([], function=write, label="toy")]

    registry.command("toy", "a command added by a test", rank=50)
    registry.route("toy", "", {"": Step((), "a toy table", {"trait": None}, build=build)},
                   status=core_cli.EXPERIMENTAL, note="for the test")
    yield made
    registry._COMMANDS.pop("toy")
    registry._ROUTES.pop(("toy", ()))


def test_a_new_command_is_one_declaration(toy_command, tmp_path, capsys):
    assert "  toy         a command added by a test" in overview()
    out = str(tmp_path / "t")
    assert main(["toy", "--trait", "a", "--out", out]) == 0
    assert toy_command == [out] and (tmp_path / "t.toy.tsv").exists() and (tmp_path / "t.run.json").exists()
    assert "summit toy is experimental: for the test" in capsys.readouterr().err
