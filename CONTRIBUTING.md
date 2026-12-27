# Development

Install from an activated SUMMIT environment:

```bash
python -m pip install --no-build-isolation -e .
python -m pytest -q
```

To run only the SUMMIT-MIX tests (`summit admixed-ld`, about four minutes), and its
two examples:

```bash
python -m pytest -q tests/test_admixed_ld*.py
bash example/admixed_ld.sh
bash example/admixed_ld_release.sh
```

Rebuild after changing native code. Use the same BLAS configuration for the
build and runtime. Some tests require a particular native build or optional R
and plotting packages. GitHub CI builds against OpenBLAS.

Source modules are grouped by analysis in `src/summit`; genotype decoding and
numerical kernels are in `src/native`. Read [AGENTS.md](AGENTS.md) and the
[methods](docs/wiki/Methods.md) before changing reference estimators.

## Adding a command, keyword or step

The commands (`summit fit`, `summit ldscore`, ...) are declared, not hard-coded.
Each feature has one module in `src/summit/commands/routes`, and
`src/summit/commands/registry.py` collects every module there. A new feature adds
a module and edits none of the others. In it:

- `keyword(name, summary, rank=...)` declares a model keyword, such as `gxe`.
  `requires=` names a keyword it cannot go without (`nxe` requires `gxe`).
- `route(command, "keyword ...", {step name: Step(...)}, status=..., note=...)`
  declares what a command runs for a set of keywords. The status is `validated`
  or `experimental`, and the note says what was checked. A combination with no
  route is refused.
- `refuse("keyword keyword", reason)` gives the reason a combination is not
  defined, such as ranks of a 0/1 trait.
- `command(name, summary, rank=...)` declares a new top-level command.

A `Step` (in `src/summit/commands/steps.py`) either maps the shared options onto an
engine's command line, or builds its engine calls itself (`build=`). It also
says whether its outputs are shareable (`content="aggregate"`) or stay with the
data (`"participant-level"`), which result tables `--each` collects
(`results=`), and whether it can split its own work for `--part` (`split=` and
`merge=`). Route modules import no numerical code at the top, so that
`summit --help` stays fast; builders import what they need when they run.

Add a test that runs the new route on synthetic data, and one that checks its
`--dry-run`. Where the route replaces an older command, check that both give
the same outputs.

## Documentation

Edit user and method guides in `docs/wiki`; these are also the GitHub Wiki
sources. Use links to other wiki pages for guide navigation. The documentation
index is [docs/README.md](docs/README.md).
Keep one current guide for each topic and update links when removing an obsolete
page. Document inputs, commands, outputs, and scientific assumptions. Describe
what the current version does. Corrected errors and changes between versions
belong in the release notes. Keep development logs and machine-specific job
histories out of user guides.

Before publishing, run `python scripts/check_repository_content.py`.
Tests and examples must use synthetic or published aggregate data.
