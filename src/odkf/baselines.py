from __future__ import annotations

import numpy as np

from .filter import Params, run_filter


def _check(observations, reviewed):
    obs = np.asarray(observations, dtype=np.float64)
    rev = np.asarray(reviewed, dtype=bool)
    if obs.shape != rev.shape or obs.ndim != 1:
        raise ValueError("observations and reviewed must be 1-D arrays of equal length")
    return obs, rev


def last_observation(observations, reviewed) -> np.ndarray:
    """(n,) correction: the most recent earlier observation, 0 before the first review."""
    obs, rev = _check(observations, reviewed)
    out = np.zeros(len(rev))
    last = 0.0
    for k in range(len(rev)):
        out[k] = last
        if rev[k]:
            last = obs[k]
    return out


def cumulative_mean(observations, reviewed) -> np.ndarray:
    """(n,) correction: the mean of all earlier observations, 0 before the first review."""
    obs, rev = _check(observations, reviewed)
    out = np.zeros(len(rev))
    total, count = 0.0, 0
    for k in range(len(rev)):
        out[k] = total / count if count else 0.0
        if rev[k]:
            total += obs[k]
            count += 1
    return out


def ewma(observations, reviewed, half_life: float, window_seconds: float) -> np.ndarray:
    """(n,) correction: earlier observations weighted by 2^(-(t_last - t_j) / half_life).

    half_life and window_seconds share one time unit; t_j is the start time of reviewed window j.
    """
    if half_life <= 0 or window_seconds <= 0:
        raise ValueError("half_life and window_seconds must be positive")
    obs, rev = _check(observations, reviewed)
    out = np.zeros(len(rev))
    num = den = 0.0
    previous = None
    for k in range(len(rev)):
        out[k] = num / den if den > 0 else 0.0
        if rev[k]:
            decay = 2.0 ** (-(k - previous) * window_seconds / half_life) if previous is not None else 0.0
            num = num * decay + obs[k]
            den = den * decay + 1.0
            previous = k
    return out


def offset_only(observations, reviewed, tau2: float, q: float, rho: float) -> np.ndarray:
    """(n,) correction: shrinkage estimate of a constant part offset (the filter with phi = 0).

    q is the variance of the window-to-window deviation around the offset.
    """
    return run_filter(observations, reviewed, Params(tau2=tau2, phi=0.0, q=q, rho=rho)).correction
