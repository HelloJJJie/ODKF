from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.optimize import minimize

from .filter import Params

PHI_STARTS = (0.3, 0.6, 0.9)
OFFSET_SHARE_STARTS = (0.25, 0.5, 0.75)
_LOG_2PI = math.log(2.0 * math.pi)


@dataclass(frozen=True)
class Fit:
    """Maximum-likelihood fit of the error model.

    mean: the fitted constant mean of the errors (estimated, not used by the correction).
    loglik: total log likelihood at the optimum; converged: whether L-BFGS-B reported success.
    """

    mean: float
    tau2: float
    phi: float
    q: float
    loglik: float
    converged: bool

    def params(self, rho: float) -> Params:
        return Params(tau2=self.tau2, phi=self.phi, q=self.q, rho=rho)

    @property
    def offset_share(self) -> float:
        return self.tau2 / (self.tau2 + self.q)

    def timescale(self, window_seconds: float) -> float:
        """Drift time scale -window_seconds / ln(phi); nan when phi is 0."""
        return -window_seconds / math.log(self.phi) if 0.0 < self.phi < 1.0 else float("nan")


class _Stats:
    def __init__(self, errors: Sequence[np.ndarray]):
        parts = [np.asarray(e, dtype=np.float64) for e in errors]
        parts = [e for e in parts if len(e)]
        if not parts:
            raise ValueError("no windows to fit")
        self.n = np.array([len(e) for e in parts], dtype=np.float64)
        self.sum = np.array([e.sum() for e in parts])
        self.sumsq = np.array([e @ e for e in parts])
        self.ends = np.array([e[0] + e[-1] if len(e) > 1 else e[0] for e in parts])
        self.inner = np.array([e[1:-1].sum() if len(e) > 1 else 0.0 for e in parts])
        self.innersq = np.array([e[1:-1] @ e[1:-1] if len(e) > 1 else 0.0 for e in parts])
        self.lag1 = np.array([e[:-1] @ e[1:] if len(e) > 1 else 0.0 for e in parts])


def _loglik(stats: _Stats, mean: float, tau2: float, phi: float, q: float) -> float:
    s = stats
    n, single = s.n, s.n == 1
    total_sq = s.sumsq - 2 * mean * s.sum + n * mean * mean
    inner_sq = s.innersq - 2 * mean * s.inner + (n - 2) * mean * mean
    lag_sq = s.lag1 - mean * (2 * s.sum - s.ends) + (n - 1) * mean * mean
    om = 1.0 - phi * phi
    quad_ar = np.where(single, total_sq, (total_sq + phi * phi * inner_sq - 2 * phi * lag_sq) / om)
    ends, inner = s.ends - 2 * mean, s.inner - (n - 2) * mean
    one_prec_x = np.where(single, s.sum - mean, (ends + (1 - phi) * inner) / (1 + phi))
    one_prec_one = np.where(single, 1.0, (2 + (n - 2) * (1 - phi)) / (1 + phi))
    logdet_ar = np.where(single, 0.0, (n - 1) * math.log(om))
    r = tau2 * one_prec_one / q
    quad = quad_ar / q - tau2 * (one_prec_x / q) ** 2 / (1 + r)
    return float(np.sum(-0.5 * (n * _LOG_2PI + n * math.log(q) + logdet_ar + np.log1p(r) + quad)))


def log_likelihood(errors: Sequence[np.ndarray], mean: float, tau2: float, phi: float, q: float) -> float:
    """Exact Gaussian log likelihood of the window errors of several parts.

    Each part's errors are N(mean, tau2 11' + q Phi) with Phi_ij = phi^|i-j|; parts are independent.
    """
    return _loglik(_Stats(errors), mean, tau2, phi, q)


def _sigmoid(t):
    return 1.0 / (1.0 + math.exp(-t))


def _logit(p):
    return math.log(p / (1.0 - p))


def _moments(s: _Stats):
    total = s.n.sum()
    mean = float(s.sum.sum() / total)
    part_means = s.sum / s.n
    between = float((s.n * (part_means - mean) ** 2).sum() / total)
    within = float((s.sumsq - s.n * part_means ** 2).sum() / total)
    overall = float((s.sumsq - 2 * mean * s.sum + s.n * mean ** 2).sum() / total)
    return mean, max(between, 1e-12), max(within, 1e-12), max(overall, 1e-12)


def _best(unpack, starts, stats):
    total = stats.n.sum()

    def nll(theta):
        try:
            value = -_loglik(stats, *unpack(theta)) / total
        except (ValueError, OverflowError, FloatingPointError):
            return 1e300
        return value if np.isfinite(value) else 1e300

    best = None
    for x0 in starts:
        res = minimize(nll, np.asarray(x0, dtype=np.float64), method="L-BFGS-B")
        mean, tau2, phi, q = unpack(res.x)
        fit = Fit(mean, tau2, phi, q, -res.fun * total, bool(res.success))
        if best is None or fit.loglik > best.loglik:
            best = fit
    return best


def fit_odkf(errors: Sequence[np.ndarray], phi_starts=PHI_STARTS) -> Fit:
    """Fit tau2, phi, q (and a free mean) by maximum likelihood on fully observed window errors.

    errors: one (n_p,) array of window errors per part, e.g. from a development set.
    The best of L-BFGS-B runs from the given phi starting values is returned.
    """
    stats = _Stats(errors)
    mean0, between0, within0, _ = _moments(stats)

    def unpack(t):
        return t[0], math.exp(t[1]), _sigmoid(t[2]), math.exp(t[3])

    starts = [[mean0, math.log(between0), _logit(p), math.log(within0)] for p in phi_starts]
    return _best(unpack, starts, stats)


def fit_offset_only(errors: Sequence[np.ndarray], share_starts=OFFSET_SHARE_STARTS) -> Fit:
    """Fit the model with phi = 0: offset variance tau2 and window variance q (and a free mean)."""
    stats = _Stats(errors)
    mean0, _, _, overall = _moments(stats)

    def unpack(t):
        return t[0], math.exp(t[1]), 0.0, math.exp(t[2])

    starts = [[mean0, math.log(f * overall), math.log((1 - f) * overall)] for f in share_starts]
    return _best(unpack, starts, stats)


def observation_noise(observations: Sequence[np.ndarray], errors: Sequence[np.ndarray]) -> float:
    """rho: mean of (observation - error)^2 over all windows of all parts."""
    diffs = [np.asarray(o, dtype=np.float64) - np.asarray(e, dtype=np.float64) for o, e in zip(observations, errors)]
    count = sum(len(d) for d in diffs)
    if count == 0:
        raise ValueError("no windows")
    return float(sum(float(d @ d) for d in diffs) / count)
