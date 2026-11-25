import numpy as np
import pytest

import odkf

OBS = np.array([1.0, 9.0, 3.0, 9.0, 5.0])
REV = np.array([True, False, True, False, True])


def test_last_observation():
    np.testing.assert_array_equal(odkf.last_observation(OBS, REV), [0, 1, 1, 3, 3])


def test_cumulative_mean():
    np.testing.assert_array_equal(odkf.cumulative_mean(OBS, REV), [0, 1, 1, 2, 2])


def test_ewma_weights_by_review_time():
    out = odkf.ewma(OBS, REV, half_life=8.0, window_seconds=4.0)
    w = 0.5
    assert out[3] == pytest.approx((w * 1 + 3) / (w + 1))


def test_ewma_long_half_life_is_cumulative_mean():
    np.testing.assert_allclose(odkf.ewma(OBS, REV, 1e12, 4.0), odkf.cumulative_mean(OBS, REV))


def test_baselines_ignore_unreviewed_values():
    other = OBS.copy()
    other[~REV] = -100
    for fn in (odkf.last_observation, odkf.cumulative_mean):
        np.testing.assert_array_equal(fn(other, REV), fn(OBS, REV))


def test_shape_mismatch():
    with pytest.raises(ValueError):
        odkf.cumulative_mean(OBS, REV[:3])
