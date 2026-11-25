from __future__ import annotations

import numpy as np


def _frames(x, window):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError("expected a 1-D frame sequence")
    if window < 1:
        raise ValueError("window must be at least one frame")
    n = len(x) // window
    return x[: n * window].reshape(n, window)


def window_errors(reference, prediction, window: int) -> np.ndarray:
    """(n,) mean of reference - prediction over each complete window; a trailing partial window is dropped."""
    return _frames(np.asarray(reference, np.float64) - np.asarray(prediction, np.float64), window).mean(axis=1)


def observations(reference, prediction, window: int, usable: int) -> np.ndarray:
    """(n,) what a review of each window reveals in time: the mean error over its first `usable` frames."""
    if not 1 <= usable <= window:
        raise ValueError("usable must lie in [1, window]")
    return _frames(np.asarray(reference, np.float64) - np.asarray(prediction, np.float64), window)[:, :usable].mean(axis=1)


def apply_correction(prediction, correction, window: int) -> np.ndarray:
    """Frame-level corrected prediction: each window's correction added to all of its frames.

    Frames of a trailing partial window are returned uncorrected.
    """
    out = np.array(prediction, dtype=np.float64)
    corr = np.asarray(correction, dtype=np.float64)
    n = len(out) // window
    if len(corr) != n:
        raise ValueError(f"expected {n} window corrections, got {len(corr)}")
    out[: n * window] += np.repeat(corr, window)
    return out
