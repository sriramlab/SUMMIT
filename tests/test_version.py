"""summit --version reports the package version, which equals the pyproject.toml version."""
import subprocess
import sys
import tomllib
from pathlib import Path

import summit


def test_package_version_matches_pyproject():
    pyproject = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text())
    assert summit.__version__ == pyproject["project"]["version"]


def test_cli_prints_version():
    r = subprocess.run([sys.executable, "-m", "summit", "--version"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == f"summit {summit.__version__}"
