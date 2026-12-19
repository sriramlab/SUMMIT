"""The training people of a frozen direction: a shareable direction.json with no per-person record, a separate
participant-level list with plain IDs, the disjointness check where the data are (checked, refused, skipped with a
note), version 1 files that still carry per-person hashes, and summit report --release-check on both files.
Synthetic data only; assertions carry counts, never IDs."""
import json
import shutil

import numpy as np
import pytest
from epistasis_helpers import cli, epistasis_threads


class People(list):
    """Synthetic [FID, IID] pairs whose repr is a count, so that no failure report prints them."""

    def __repr__(self):
        return f"<{len(self)} synthetic people>"

    def __getitem__(self, index):
        value = super().__getitem__(index)
        return People(value) if isinstance(index, slice) else value


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    from bed_reader import to_bed

    root = tmp_path_factory.mktemp("direction_samples")
    rng = np.random.default_rng(20261219)
    n, m = 120, 40
    raw = rng.binomial(2, rng.uniform(0.2, 0.5, m), (n, m)).astype(float)
    fid, iid = [f"fam{i:03d}q" for i in range(n)], [f"per{i:03d}q" for i in range(n)]
    to_bed(root / "g.bed", raw, properties=dict(fid=fid, iid=iid, sid=[f"v{i}" for i in range(m)],
                                                 chromosome=["1"] * m, bp_position=np.arange(1, m + 1),
                                                 allele_1=["A"] * m, allele_2=["G"] * m))
    (root / "train.tsv").write_text("FID IID\n" + "".join(f"{fid[i]} {iid[i]}\n" for i in range(60)))
    y = raw[:, 1] + (raw[:, 0] - 1) * (raw[:, 2] - 1) + rng.normal(size=n)
    (root / "y.tsv").write_text("FID IID y\n" + "".join(f"{a} {b} {v}\n" for a, b, v in zip(fid, iid, y)))
    (root / "variants.txt").write_text("\n".join(f"v{i}" for i in range(1, m)) + "\n")
    train = dict(kind="summit.epistasis.train_direction", schema_version=1, genotypes=dict(geno="g.bed"),
                 samples="train.tsv", phenotype=dict(file="y.tsv", column="y", unit="simulated"), target="v0",
                 variants="variants.txt", prior=dict(additive=1.0, interaction=1.0, residual=1.0),
                 storage="packed", solver=dict(rtol=1e-8))
    (root / "train.json").write_text(json.dumps(train))
    cli(["train-direction", str(root / "train.json"), "--out", str(root / "trained")])
    return root, People((fid[i], iid[i]) for i in range(n))


def _score(root, direction, source_path, rows):
    from summit.epistasis.directions import score_frozen
    from summit.prediction.genotype import FileGenotypeSource

    definitions = [dict(name="pgs", direction=direction, component=0, adjust=True),
                   dict(name="interaction", direction=direction, component=1)]
    with FileGenotypeSource(source_path) as source:
        _, _, report = score_frozen(definitions, root, source, np.asarray(rows), threads=epistasis_threads(),
                                    block_size=16, memory_bytes=2**30)
    return report["training_separation"]


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from _strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from _strings(v)


def test_direction_file_has_no_per_person_record_and_the_list_has_plain_ids(trained):
    from summit.epistasis.directions import sample_tokens, training_set_sha256
    from summit.prediction.cli import _table

    root, samples = trained
    record = json.loads((root / "trained/direction.json").read_text())
    assert record["schema_version"] == 2 and record["content"] == "aggregate"
    assert "training_samples" not in record
    assert record["training_sample_count"] == 60
    assert record["training_set_sha256"] == training_set_sha256(samples[:60])
    assert record["training_set_sha256"] == training_set_sha256(samples[:60][::-1])     # order-free
    # No string anywhere in the file is a per-person hash or ID of anyone in the cohort.
    people = set(sample_tokens(samples)) | {s for pair in samples for s in pair}
    leaked = len(set(_strings(record)) & people)     # a count, so that a failure prints no ID
    assert leaked == 0, f"{leaked} per-person values in direction.json"
    listing = root / "trained" / record["training_samples_file"]
    assert listing.name == "training_samples.tsv" and (listing.stat().st_mode & 0o777) == 0o600
    table = _table(listing)
    assert list(table.index.names) == ["FID", "IID"] and table.shape == (60, 0)
    differ = len(set(table.index) ^ set(samples[:60]))
    assert differ == 0, f"{differ} people differ from the training set"
    # Resuming a completed run accepts the same list and direction.
    cli(["train-direction", str(root / "train.json"), "--out", str(root / "trained"), "--resume"])


def test_check_with_the_list_refuses_overlap_and_records_what_it_did(trained):
    root, _ = trained
    separation = _score(root, "trained/direction.json", root / "g.bed", range(60, 120))
    assert separation == {"trained/direction.json": dict(status="checked",
                                                         method="participant-level training list training_samples.tsv",
                                                         training_n=60, scored_n=60)}
    with pytest.raises(ValueError, match=r"training and confirmation samples overlap \(10 of 30 people scored\)"):
        _score(root, "trained/direction.json", root / "g.bed", range(50, 80))
    # A list that is not the direction's training set is refused, whatever it holds.
    shutil.copytree(root / "trained", root / "wrong-list")
    (root / "wrong-list/training_samples.tsv").write_text("FID\tIID\nfam001q\tper001q\n")
    with pytest.raises(ValueError, match="does not match its direction"):
        _score(root, "wrong-list/direction.json", root / "g.bed", range(60, 120))


def test_without_the_list_the_check_is_skipped_elsewhere_and_refused_on_the_training_genotypes(trained):
    root, _ = trained
    # The shareable files only: the direction and its weights travel, the list stays with the data.
    shared = root / "shared"
    shared.mkdir()
    shutil.copy(root / "trained/direction.json", shared / "direction.json")
    shutil.copytree(root / "trained/models", shared / "models")
    other = root / "other"
    other.mkdir()
    for suffix in (".bed", ".bim", ".fam"):
        shutil.copy(root / f"g{suffix}", other / f"g{suffix}")
    separation = _score(root, "shared/direction.json", other / "g.bed", range(60, 120))["shared/direction.json"]
    assert separation["status"] == "skipped" and separation["training_n"] == 60 and separation["scored_n"] == 60
    assert "trained in another cohort" in separation["reason"] and "not checked" in separation["note"]
    with pytest.raises(ValueError, match="training sample list training_samples.tsv is not next to direction.json"):
        _score(root, "shared/direction.json", root / "g.bed", range(60, 120))


def test_version_1_direction_still_loads_and_is_checked_with_its_hashes(trained):
    from summit.epistasis.directions import sample_tokens, same_training_set

    root, samples = trained
    record = json.loads((root / "trained/direction.json").read_text())
    legacy = {k: v for k, v in record.items()
              if k not in ("content", "training_sample_count", "training_set_sha256", "training_samples_file")}
    legacy.update(schema_version=1, training_samples=sample_tokens(samples[:60]))
    (root / "trained/legacy.json").write_text(json.dumps(legacy))
    assert same_training_set(legacy, samples[:60]) and not same_training_set(legacy, samples[1:61])
    assert same_training_set(record, samples[:60]) and not same_training_set(record, samples[1:61])
    separation = _score(root, "trained/legacy.json", root / "g.bed", range(60, 120))["trained/legacy.json"]
    assert separation["status"] == "checked" and separation["method"] == "per-person hashes in the direction file"
    assert "predates version 2" in separation["note"]
    with pytest.raises(ValueError, match="overlap"):
        _score(root, "trained/legacy.json", root / "g.bed", range(55, 120))
    # Resuming into an output that holds a version 1 file asks for a new output path.
    resumed = root / "resumed"
    shutil.copytree(root / "trained", resumed)
    (resumed / "direction.json").write_text(json.dumps(legacy))
    with pytest.raises(ValueError, match="version 1 direction file"):
        cli(["train-direction", str(root / "train.json"), "--out", str(resumed), "--resume"])


def test_release_check_passes_the_direction_and_refuses_the_list(trained, capsys):
    from summit.entrypoint import main

    root, samples = trained
    direction = root / "trained/direction.json"
    assert main(["report", str(direction), "--release-check"]) == 0
    out = capsys.readouterr().out
    assert "frozen interaction direction" in out and "nothing flagged" in out
    assert main(["report", str(direction), "--release-check", "--min-count", "61"]) == 1
    assert "flagged: people in the training set: 60" in capsys.readouterr().out
    assert main(["report", str(direction)]) == 0
    out = capsys.readouterr().out
    assert "training people   60" in out and "participant-level" in out
    assert sum(s in out for pair in samples for s in pair) == 0
    listing = root / "trained/training_samples.tsv"
    assert main(["report", str(listing), "--release-check"]) == 1
    out = capsys.readouterr().out
    assert "participant-level" in out and "cannot be released" in out
    assert main(["report", str(listing)]) == 2
    assert "holds data on people" in capsys.readouterr().err
    # A version 1 file lists a hash of each training person: refused as participant-level.
    legacy = json.loads(direction.read_text())
    legacy.update(schema_version=1, training_samples=["0" * 64] * 60)
    for key in ("content", "training_sample_count", "training_set_sha256", "training_samples_file"):
        legacy.pop(key)
    (root / "old-direction.json").write_text(json.dumps(legacy, indent=2))
    assert main(["report", str(root / "old-direction.json"), "--release-check"]) == 1
    assert "participant-level" in capsys.readouterr().out
    # Without its declaration a direction file is not released either.
    undeclared = json.loads(direction.read_text())
    undeclared.pop("content")
    (root / "undeclared.json").write_text(json.dumps(undeclared))
    assert main(["report", str(root / "undeclared.json"), "--release-check"]) == 1
    assert "not declared aggregate" in capsys.readouterr().out
