"""Every subcommand of relatives, local-ancestry, quantile and propagate takes --threads, which caps BLAS and OpenMP."""

import argparse

import pytest

from summit.core import runtime

SUBCOMMANDS = {
    "relatives": ["moments", "append", "cross-m12", "traces", "longrange", "direct"],
    "local-ancestry": ["markers", "merge", "test"],
    "quantile": ["phenotypes", "plan", "collect", "report"],
    "propagate": ["loadings", "predict"],
}


def _main(command):
    if command == "relatives":
        from summit.relatives.__main__ import main
    elif command == "local-ancestry":
        from summit.local_ancestry.__main__ import main
    elif command == "quantile":
        from summit.quantile.cli import main
    else:
        from summit.propagate.cli import main
    return main


@pytest.mark.parametrize("command", sorted(SUBCOMMANDS))
def test_every_subcommand_lists_threads(command, capsys):
    main = _main(command)
    for name in SUBCOMMANDS[command]:
        with pytest.raises(SystemExit):
            main([name, "--help"])
        assert "--threads" in capsys.readouterr().out, (command, name)


def test_threads_option_caps_the_pools(monkeypatch):
    threadpoolctl = pytest.importorskip("threadpoolctl")
    import numpy  # noqa: F401  (a BLAS pool to cap)

    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd")
    sub.add_parser("a")
    sub.add_parser("b")
    runtime.add_threads_option(sub)
    runtime.add_threads_option(sub)  # adding twice is harmless
    for variable in runtime._THREAD_VARIABLES:
        monkeypatch.delenv(variable, raising=False)
    with threadpoolctl.threadpool_limits(None):
        assert runtime.apply_threads_option(parser.parse_args(["b", "--threads", "1"])) == 1
        blas = [pool for pool in threadpoolctl.threadpool_info() if pool["user_api"] == "blas"]
        assert all(pool["num_threads"] == 1 for pool in blas)
    assert runtime.apply_threads_option(parser.parse_args(["a"])) is None
    with pytest.raises(SystemExit):
        runtime.apply_threads_option(parser.parse_args(["a", "--threads", "0"]))
