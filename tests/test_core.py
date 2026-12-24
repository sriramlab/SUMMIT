"""Tests of the shared foundations in summit.core (synthetic data only)."""
from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest

from summit import utils
from summit.core import design, genotype, io, jackknife, tables
from summit.core.log import RunLog

CORE = Path(__file__).resolve().parents[1] / "src" / "summit" / "core"


def test_core_imports_no_feature_package():
    """Only the version and the compiled kernels come from outside the package."""
    for path in CORE.glob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level >= 2:
                assert node.module is None and all(a.name in ("__version__", "gwldcore", "gwascore") for a in node.names), path.name
            if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                assert not node.module.startswith("summit."), path.name
            if isinstance(node, ast.Import):
                assert not any(a.name.startswith("summit.") for a in node.names), path.name


def _write(path, text):
    path.write_text(text)
    return path


def test_table_numbers_missing_and_hash_header(tmp_path):
    f = _write(tmp_path / "p.tsv", "#FID IID a b\n007 007 1.5 NA\nf2 i2 -9 2\nf3 i3 3 \t\n".replace(" \t", " ."))
    with pytest.raises(tables.TableError):
        tables.read_table(f)  # "." is text by default
    f = _write(tmp_path / "p2.tsv", "#FID IID a b\n007 007 1.5 NA\nf2 i2 -9 2\nf3 i3 3 nan\n")
    t = tables.read_table(f)
    assert t.columns == ("a", "b")
    assert list(t.fid) == ["007", "f2", "f3"] and list(t.iid) == ["007", "i2", "i3"]
    np.testing.assert_array_equal(np.isnan(t.values), [[False, True], [True, False], [False, True]])
    assert t.values[0, 0] == 1.5


def test_table_text_column_error_names_column_and_count_only(tmp_path):
    f = _write(tmp_path / "c.tsv", "FID IID age smoking\na a 50 never\nb b 60 SECRETVALUE\nc c 70 NA\n")
    with pytest.raises(tables.TableError) as error:
        tables.read_table(f, label="--covar")
    message = str(error.value)
    assert "'smoking' (2 of 3 entries)" in message and "--categorical smoking" in message
    assert "SECRETVALUE" not in message and "never" not in message and " a " not in message


def test_table_categorical_indicators(tmp_path):
    f = _write(tmp_path / "c.tsv", "IID age centre\na 50 x\nb 60 y\nc 70 y\nd 80 NA\n")
    t = tables.read_table(f, categorical=["centre"])
    assert not t.has_fid and t.columns == ("age", "centre[0]")  # y (most common) is the reference
    np.testing.assert_array_equal(t.column("centre[0]")[:3], [1.0, 0.0, 0.0])
    assert np.isnan(t.column("centre[0]")[3])


def test_table_duplicates_and_align(tmp_path):
    f = _write(tmp_path / "d.tsv", "FID IID y\na a 1\na a 2\n")
    with pytest.raises(tables.TableError, match="repeat a person"):
        tables.read_table(f)
    f = _write(tmp_path / "e.tsv", "FID IID y\na a 1\nb b 2\nz z 3\n")
    t = tables.read_table(f)
    values, counts = t.align(["b", "a", "c"], ["b", "a", "c"])
    np.testing.assert_array_equal(values[:2, 0], [2.0, 1.0])
    assert np.isnan(values[2, 0]) and counts == {"matched": 2, "table_only": 1, "given_only": 1}


def test_keep_and_binary_coding(tmp_path):
    k = _write(tmp_path / "k.txt", "#FID IID\na a\nb b\n")
    keep = tables.read_keep(k)
    np.testing.assert_array_equal(tables.keep_mask(keep, ["a", "c"], ["a", "c"]), [True, False])
    np.testing.assert_array_equal(tables.binary_coding(np.array([1.0, 2.0, np.nan]))[:2], [0.0, 1.0])
    assert tables.is_binary(np.array([0.0, 1.0, np.nan]))
    with pytest.raises(tables.TableError):
        tables.binary_coding(np.array([0.0, 3.0]))


def _table(tmp_path, text):
    f = tmp_path / "t.txt"
    f.write_text(text)
    return f


def test_table_with_tabs_keeps_empty_fields_in_their_column(tmp_path):
    t = tables.read_table(_table(tmp_path, "FID\tIID\ta\tb\tc\n1\t1\t\t3\t4\n2\t2\t5\t\t\n3\t3\t6\t7\t8\n"))
    np.testing.assert_array_equal(t.values, [[np.nan, 3, 4], [5, np.nan, np.nan], [6, 7, 8]])
    # the same table without its first column of values
    np.testing.assert_array_equal(tables.read_table(tmp_path / "t.txt", columns=["c", "b"]).values, t.values[:, [2, 1]])


@pytest.mark.parametrize("text, message", [
    ("FID\tIID\ta\tb\n1\t1\t2\t3\n2\t2\t4\t5\t6\n", "fields"),       # one field too many, between tabs
    ("FID IID a b\n1 1 2 3\n2 2 4 5 6\n", "fields"),                      # and between spaces
    ("FID IID a b\n1 1 2 3 4\n2 2 4 5 6\n", "more fields than the header"),
    ("FID IID a\n0 S1 S1 2\n1 S2 S2 3\n", "more fields than the header"),     # row names without a column name, as R writes
    ("FID\tIID\ta\n1\t1\t2\t\n2\t2\t3\t\n", "more fields than the header"),    # a tab at the end of each row
    ("\nFID IID a\n\n1 S1 S1 2\n2 S2 S2 3\n", "more fields than the header"),
    ("FID IID a b\n1 1 2\n2 2 4 5\n", "1 row\\(s\\) have fewer fields"),
    ("FID\tIID\ta\n1 1 2\n2 2 3\n", "2 row\\(s\\) are delimited by spaces|text|identifier"),
    ("FID IID a a\n1 1 2 3\n", "repeated column name"),
    ("FID\tIID\ta\n1\t\t2\n", "empty identifier"),
    ("", "empty"), ("FID IID a\n", "no rows")])
def test_table_with_a_wrong_shape_is_refused(tmp_path, text, message):
    for read in (tables.read_table, tables.read_repeated):
        with pytest.raises(tables.TableError, match=message):
            read(_table(tmp_path, text))


def test_table_with_blank_lines_and_spaces_at_the_end_of_rows(tmp_path):
    t = tables.read_table(_table(tmp_path, "\nFID IID a b\n\n1 1 2 3 \n2 2 4 5  \n"))
    np.testing.assert_array_equal(t.values, [[2, 3], [4, 5]])


def test_table_missing_numbers_however_written_and_logical_values(tmp_path):
    f = _table(tmp_path, "IID a b\n1 -9 1\n2 -9.0 2\n3 -9.00 99999999999999999999999\n4 9 NA\n")
    np.testing.assert_allclose(tables.read_table(f).values, [[np.nan, 1], [np.nan, 2], [np.nan, 1e23], [9, np.nan]], rtol=1e-15)
    with pytest.raises(tables.TableError, match="'a' \\(2 of 2 entries\\)"):
        tables.read_table(_table(tmp_path, "IID a\n1 True\n2 False\n"))


def test_repeated_table_lists_people_once_and_aligns_their_readings(tmp_path):
    f = _table(tmp_path, "FID\tIID\tage\ty\tclinic\nf\t2\t1\t10\tA\ng\t1\t1\t20\tB\nf\t2\t2\t\tB\n"
                         "g\t2\t5\t40\tB\nf\t2\t3\t30\t\n")
    t = tables.read_repeated(f, categorical=["clinic"])
    assert (t.n_rows, t.n_readings, list(zip(t.fid, t.iid))) == (3, 5, [("f", "2"), ("g", "1"), ("g", "2")])
    np.testing.assert_array_equal(t.person, [0, 1, 0, 2, 0])
    np.testing.assert_array_equal(t.column("y"), [10, 20, np.nan, 40, 30])
    np.testing.assert_array_equal(t.column("clinic[0]"), [1, 0, 0, 0, np.nan])
    given, counts = t.align(["g", "x", "f"], ["2", "9", "2"])
    np.testing.assert_array_equal(given, [2, -1, 2, 0, 2])
    assert counts == {"matched": 2, "table_only": 1, "given_only": 1}
    with pytest.raises(tables.TableError, match="2 row\\(s\\) repeat a person"):
        tables.read_table(f, categorical=["clinic"])


def test_design_drops_constant_and_collinear_columns():
    rng = np.random.default_rng(1)
    n = 200
    a = rng.normal(size=n)
    covariates = np.column_stack([a, 2 * a + 1, np.full(n, 3.0), rng.normal(size=n)])
    d = design.covariate_design(covariates, ["a", "a2", "const", "b"])
    assert d.names == ("intercept", "a", "b") and d.dropped == ("a2", "const") and d.rank == 3
    np.testing.assert_allclose(d.basis.T @ d.basis, np.eye(3), atol=1e-12)
    y = rng.normal(size=n)
    full = np.column_stack([np.ones(n), a, covariates[:, 3]])
    expected = y - full @ np.linalg.lstsq(full, y, rcond=None)[0]
    np.testing.assert_allclose(d.residualize(y), expected, atol=1e-12)


def test_jackknife_matches_summit_formula():
    rng = np.random.default_rng(2)
    sizes = rng.integers(0, 40, size=30).astype(float)
    sizes[3] = 0
    full = np.array([0.3, -0.1])
    reps = full + rng.normal(scale=0.01, size=(30, 2))
    result = jackknife.delete_one(full, reps, sizes)
    M = sizes.sum()
    pv = (M * full - (M - sizes)[:, None] * reps) / np.where(sizes > 0, sizes, 1)[:, None]
    v1, v2, c12 = utils._unit_pseudovalue_pair_moments(pv[:, 0], pv[:, 1], full[0], full[1], sizes, M, sizes > 0)
    np.testing.assert_allclose(result.covariance, [[v1, c12], [c12, v2]], rtol=1e-12)
    assert result.n_blocks_used == 29
    lo, hi = result.interval()
    assert np.all(lo < full) and np.all(full < hi)


def test_jackknife_blocks_and_function():
    blocks = jackknife.Blocks.even(450_001, 200)
    assert blocks.n_blocks == 200 and blocks.sizes().sum() == 450_001
    keep = np.ones(450_001, bool)
    keep[:2251] = False
    assert blocks.sizes(keep)[0] == 0
    full = np.array([2.0, 3.0])
    reps = full + np.random.default_rng(3).normal(scale=0.01, size=(10, 2))
    r = jackknife.delete_one_function(lambda x: x[0] / x[1], full, reps, np.ones(10))
    assert r.estimate.shape == (1,) and np.isfinite(r.se[0])
    assert jackknife.delete_one(full, reps, np.ones(10)).advice() is not None


def test_io_atomic_json_and_staged_directory(tmp_path):
    io.write_json(tmp_path / "a.json", {"x": np.float64(1.5), "n": np.int64(2)})
    assert io.read_json(tmp_path / "a.json") == {"x": 1.5, "n": 2}
    (tmp_path / "bad.json").write_text('{"a": 1, "a": 2}')
    with pytest.raises(ValueError, match="repeated key"):
        io.read_json(tmp_path / "bad.json")
    (tmp_path / "nan.json").write_text('{"a": NaN}')
    with pytest.raises(ValueError):
        io.read_json(tmp_path / "nan.json")
    final = tmp_path / "out.dir"
    with pytest.raises(RuntimeError):
        with io.staged_directory(final) as stage:
            (stage / "f").write_text("x")
            raise RuntimeError("boom")
    assert not final.exists() and not list(tmp_path.glob(".out.dir.partial-*"))
    with io.staged_directory(final) as stage:
        (stage / "f").write_text("x")
    assert (final / "f").read_text() == "x"
    with pytest.raises(FileExistsError):
        with io.staged_directory(final):
            pass
    header = io.make_header("sumstats", 1, command="sumstats", content=io.SHAREABLE)
    assert header["content"] == "aggregate"


def test_runlog_writes_log_and_record(tmp_path):
    with RunLog(tmp_path / "run", command="sumstats", argv=["--x"], quiet=True) as log:
        log.info("hello")
        log.record["n_traits"] = 2
    record = json.loads((tmp_path / "run.run.json").read_text())
    assert record["status"] == "done" and record["n_traits"] == 2
    assert "hello" in (tmp_path / "run.log").read_text()


def test_genotype_bed_reading(tmp_path):
    prefix = tmp_path / "g"
    (tmp_path / "g.bim").write_text("chr1 rs1 0 10 A G\n1 rs2 0 20 C T\n")
    (tmp_path / "g.fam").write_text("f1 i1 0 0 1 -9\nf2 i2 0 0 2 -9\nf3 i3 0 0 1 -9\n")
    (tmp_path / "g.bed").write_bytes(genotype.BED_MAGIC + bytes([0b00101100, 0b00011011]))
    files = genotype.resolve_bed(str(prefix) + ".bed")
    bim = genotype.read_bim(files.bim)
    assert list(bim["CHR"]) == ["1", "1"] and list(bim["POS"]) == [10, 20]
    fid, iid = genotype.read_fam(files.fam)
    bed = genotype.BedFile(files.bed, fid.size, len(bim))
    assert bed.variant_bytes(0, 2).shape == (2, 1)
    (tmp_path / "g.bed").write_bytes(genotype.BED_MAGIC + bytes([0]))
    with pytest.raises(genotype.GenotypeError, match="do not belong together"):
        genotype.BedFile(files.bed, fid.size, len(bim))


def test_chromosome_labels_mixing_numbers_and_names(tmp_path):
    assert genotype.canonical_chromosome(["chr01", "2", "chrX", "Y", "MT", "x", "1.5"]).tolist() == [
        "1", "2", "X", "Y", "MT", "X", "1.5"]
    (tmp_path / "g.bim").write_text("1 rs1 0 10 A G\nX rs2 0 20 C T\nchrY rs3 0 30 C T\n")
    assert genotype.read_bim(tmp_path / "g.bim")["CHR"].tolist() == ["1", "X", "Y"]
