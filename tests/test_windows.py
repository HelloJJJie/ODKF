import numpy as np
import pytest

import odkf


def test_window_errors_and_observations():
    pred = np.zeros(10)
    ref = np.arange(10, dtype=float)
    np.testing.assert_allclose(odkf.window_errors(pred, ref, 4), [1.5, 5.5])
    np.testing.assert_allclose(odkf.observations(pred, ref, 4, 2), [0.5, 4.5])


def test_apply_correction_leaves_tail():
    out = odkf.apply_correction(np.zeros(10), [1.0, 2.0], 4)
    np.testing.assert_array_equal(out, [1, 1, 1, 1, 2, 2, 2, 2, 0, 0])


def test_usable_bounds():
    with pytest.raises(ValueError):
        odkf.observations(np.zeros(8), np.zeros(8), 4, 5)
