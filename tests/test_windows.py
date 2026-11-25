import numpy as np
import pytest

import odkf


def test_window_errors_and_observations():
    pred = np.zeros(10)
    ref = np.arange(10, dtype=float)
    np.testing.assert_allclose(odkf.window_errors(ref, pred, 4), [1.5, 5.5])
    np.testing.assert_allclose(odkf.observations(ref, pred, 4, 2), [0.5, 4.5])


def test_apply_correction_leaves_tail():
    out = odkf.apply_correction(np.zeros(10), [1.0, 2.0], 4)
    np.testing.assert_array_equal(out, [1, 1, 1, 1, 2, 2, 2, 2, 0, 0])


def test_equal_interval_and_stop():
    np.testing.assert_array_equal(np.flatnonzero(odkf.equal_interval(12, 5)), [0, 5, 10])
    np.testing.assert_array_equal(np.flatnonzero(odkf.equal_interval(12, 5, stop=0.5)), [0, 5])
    np.testing.assert_array_equal(np.flatnonzero(odkf.equal_interval(11, 5, stop=0.5)), [0, 5])


def test_random_review_rate():
    m = odkf.random_review(100000, 0.2, np.random.default_rng(0))
    assert m.mean() == pytest.approx(0.2, abs=0.01)


def test_hand_over():
    s = np.array([5.0, 1.0, 4.0, 3.0, 2.0, 9.0])
    elig = np.array([True, True, True, True, True, False])
    np.testing.assert_array_equal(np.flatnonzero(odkf.hand_over(s, 0.4, elig)), [0, 2])


def test_usable_bounds():
    with pytest.raises(ValueError):
        odkf.observations(np.zeros(8), np.zeros(8), 4, 5)
