from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Params:
    """Parameters of the offset-drift error model.

    tau2: prior variance of the part offset.
    phi: AR(1) coefficient of the drift per window, in [0, 1).
    q: stationary variance of the drift.
    rho: variance of the observation noise of a review.
    bias: constant mean of the error, shared by all parts (0 in the paper).
    """

    tau2: float
    phi: float
    q: float
    rho: float
    bias: float = 0.0

    def __post_init__(self):
        if self.tau2 < 0 or self.q < 0 or self.rho < 0:
            raise ValueError("variances must be non-negative")
        if not 0.0 <= self.phi < 1.0:
            raise ValueError("phi must lie in [0, 1)")


@dataclass
class FilterResult:
    """Per-window output of the filter over one part (n windows).

    pred_mean, filt_mean: (n, 2) state means (offset, drift) before and after the window's review.
    pred_cov, filt_cov: (n, 2, 2) the matching covariances. An unreviewed window's filtered values
    equal its predicted ones.
    bias: Params.bias, added to every correction.
    """

    pred_mean: np.ndarray
    pred_cov: np.ndarray
    filt_mean: np.ndarray
    filt_cov: np.ndarray
    bias: float = 0.0

    @property
    def correction(self) -> np.ndarray:
        """(n,) online correction of each window: bias + predicted offset + drift, from earlier reviews only."""
        return self.bias + self.pred_mean.sum(axis=1)

    @property
    def correction_variance(self) -> np.ndarray:
        """(n,) predictive variance of the error of each window (excluding observation noise)."""
        c = self.pred_cov
        return c[:, 0, 0] + 2.0 * c[:, 0, 1] + c[:, 1, 1]

    @property
    def expected_squared_error(self) -> np.ndarray:
        """(n,) expected squared error of the uncorrected prediction: correction^2 + variance."""
        return self.correction ** 2 + self.correction_variance


class OnlineFilter:
    """Two-state Kalman filter of one part, driven window by window.

    Call predict() once per window in playback order (it returns the correction for that window),
    then update(o) if the window was reviewed. The first predict() of a part does not propagate.
    """

    def __init__(self, params: Params):
        self.params = params
        self.a = 0.0
        self.b = 0.0
        self.paa = params.tau2
        self.pab = 0.0
        self.pbb = params.q
        self._started = False

    def predict(self) -> float:
        p = self.params
        if self._started:
            self.b = p.phi * self.b
            self.pab = p.phi * self.pab
            self.pbb = p.phi * p.phi * self.pbb + (1.0 - p.phi * p.phi) * p.q
        self._started = True
        return p.bias + self.a + self.b

    def update(self, observation: float) -> None:
        if not self._started:
            raise RuntimeError("predict() must be called before update()")
        s = self.paa + 2.0 * self.pab + self.pbb + self.params.rho
        if s <= 0.0:
            raise ValueError("innovation variance is zero; set rho > 0 or a positive prior")
        ga = self.paa + self.pab
        gb = self.pab + self.pbb
        innovation = observation - self.params.bias - (self.a + self.b)
        self.a += ga / s * innovation
        self.b += gb / s * innovation
        self.paa -= ga * ga / s
        self.pab -= ga * gb / s
        self.pbb -= gb * gb / s

    @property
    def mean(self) -> np.ndarray:
        return np.array([self.a, self.b])

    @property
    def cov(self) -> np.ndarray:
        return np.array([[self.paa, self.pab], [self.pab, self.pbb]])


def run_filter(observations: np.ndarray, reviewed: np.ndarray, params: Params) -> FilterResult:
    """Filter one part.

    observations: (n,) observed error of each window; read only where reviewed is True.
    reviewed: (n,) boolean mask of reviewed windows.
    """
    obs = np.asarray(observations, dtype=np.float64)
    rev = np.asarray(reviewed, dtype=bool)
    if obs.shape != rev.shape or obs.ndim != 1:
        raise ValueError("observations and reviewed must be 1-D arrays of equal length")
    n = len(rev)
    pm, fm = np.zeros((n, 2)), np.zeros((n, 2))
    pc, fc = np.zeros((n, 2, 2)), np.zeros((n, 2, 2))
    kf = OnlineFilter(params)
    for k in range(n):
        kf.predict()
        pm[k], pc[k] = kf.mean, kf.cov
        if rev[k]:
            kf.update(float(obs[k]))
        fm[k], fc[k] = kf.mean, kf.cov
    return FilterResult(pm, pc, fm, fc, params.bias)


def smooth(result: FilterResult, params: Params) -> np.ndarray:
    """(n,) offline correction: bias + Rauch-Tung-Striebel smoothed offset + drift, using all reviews of the part."""
    n = len(result.filt_mean)
    if n == 0:
        return np.zeros(0)
    F = np.diag([1.0, params.phi])
    xs = result.filt_mean.copy()
    for k in range(n - 2, -1, -1):
        gain = result.filt_cov[k] @ F.T @ _inverse_psd(result.pred_cov[k + 1])
        xs[k] = result.filt_mean[k] + gain @ (xs[k + 1] - result.pred_mean[k + 1])
    return params.bias + xs.sum(axis=1)


def _inverse_psd(m: np.ndarray) -> np.ndarray:
    a, b, d = m[0, 0], m[0, 1], m[1, 1]
    det = a * d - b * b
    if det > 0 and np.isfinite(det):
        return np.array([[d, -b], [-b, a]]) / det
    return np.linalg.pinv(m)
