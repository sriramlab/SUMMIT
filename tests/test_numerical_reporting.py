"""Conditions that used to pass silently are now reported, with the numbers unchanged."""

import os
import warnings

import numpy as np
import pytest

from summit import utils
from summit.inference.rgcore import fit_intercept
from summit.inference.sumcore import Sumcore
from summit.logger import Logger, SummitWarning


def _stack(matrices, vectors):
    return np.stack(matrices), np.stack(vectors)


def test_singular_system_is_reported_and_solved_as_before():
    good = np.array([[2.0, 0.5], [0.5, 1.0]])
    singular = np.array([[1.0, 1.0], [1.0, 1.0]])  # exactly singular: LU stops on a zero pivot
    b = np.array([1.0, 2.0])
    lhs, rhs = _stack([singular, good, singular], [b, b, b])
    with pytest.warns(SummitWarning, match=r"2 of 3 systems .* singular.*condition number inf"):
        out = utils.solve_linear_batch(lhs, rhs)
    np.testing.assert_allclose(out[0], np.linalg.lstsq(singular, b, rcond=None)[0])
    np.testing.assert_allclose(out[1], np.linalg.solve(good, b))


def test_near_singular_full_data_system_is_reported():
    A = np.array([[1.0, 1.0], [1.0, 1.0 + 1e-14]])
    lhs, rhs = _stack([np.eye(2), A], [np.ones(2), np.ones(2)])
    with pytest.warns(SummitWarning, match="condition number"):
        utils.solve_linear_batch(lhs, rhs)


def test_well_posed_systems_stay_quiet_and_scale_does_not_count():
    A = np.diag([1e-9, 1.0, 1e9])  # badly scaled, well posed
    lhs, rhs = _stack([A, A], [np.ones(3), np.ones(3)])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = utils.solve_linear_batch(lhs, rhs)
    np.testing.assert_allclose(out[1], 1.0 / np.diag(A))
    nonfinite = np.array([[np.nan], [1.0], [np.inf], [2.0]])
    assert utils.nonfinite_replicates(nonfinite[:, 0]) == 2


def test_misspelled_options_are_refused():
    with pytest.raises(TypeError, match="njackk"):
        Sumcore(njackk=200)
    with pytest.raises(TypeError, match="fixed_cc"):
        fit_intercept(None, fixed_cc=0.1)


def test_warnings_reach_the_log_and_saving_keeps_the_log_attached(tmp_path):
    path = tmp_path / "run.log"
    path.write_text("an earlier run\n")
    log = Logger(suppress=True)
    log._log("before attach")
    log.attach_file(str(path), "a")
    log.install_warning_hook()
    log.install_warning_hook()  # installing twice adds nothing
    warnings.warn("annotations are collinear", SummitWarning)
    log._save_log(str(path))
    log._log("after save")
    log.close()
    assert path.read_text() == "before attach\n[warning] annotations are collinear\nafter save\n"
    assert oct(os.stat(path).st_mode & 0o777) == "0o600"
    assert sorted(os.listdir(tmp_path)) == ["run.log"]
