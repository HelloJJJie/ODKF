from __future__ import annotations

import math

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


def equal_interval(n: int, step: int, stop: float | None = None) -> np.ndarray:
    """(n,) mask reviewing every `step`-th window from the first.

    stop: if given, reviewing stops at window ceil(stop * n); later windows are not reviewed.
    """
    if step < 1:
        raise ValueError("step must be at least 1")
    mask = np.arange(n) % step == 0
    if stop is not None:
        if not 0.0 <= stop <= 1.0:
            raise ValueError("stop must lie in [0, 1]")
        mask[math.ceil(stop * n):] = False
    return mask


def random_review(n: int, rate: float, rng: np.random.Generator) -> np.ndarray:
    """(n,) mask reviewing each window independently with probability `rate`."""
    if not 0.0 <= rate <= 1.0:
        raise ValueError("rate must lie in [0, 1]")
    return rng.random(n) < rate


def hand_over(scores, fraction: float, eligible=None) -> np.ndarray:
    """Mask of the windows with the highest scores, `fraction` of the eligible ones (rounded down).

    scores: (N,) e.g. FilterResult.expected_squared_error, pooled over parts.
    eligible: optional (N,) mask restricting the candidates.
    """
    s = np.asarray(scores, dtype=np.float64)
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("fraction must lie in [0, 1]")
    pool = np.ones(len(s), bool) if eligible is None else np.asarray(eligible, dtype=bool)
    idx = np.flatnonzero(pool)
    k = int(math.floor(fraction * len(idx)))
    out = np.zeros(len(s), bool)
    if k:
        out[idx[np.argsort(-s[idx], kind="stable")[:k]]] = True
    return out
