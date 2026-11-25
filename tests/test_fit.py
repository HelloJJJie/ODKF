import math

import numpy as np
import pytest

import odkf


def kalman_loglik(errors, mean, tau2, phi, q):
    total = 0.0
    for e in errors:
        kf = odkf.OnlineFilter(odkf.Params(tau2=tau2, phi=phi, q=q, rho=0.0))
        for x in e:
            kf.predict()
            s = kf.paa + 2 * kf.pab + kf.pbb
            v = x - mean - (kf.a + kf.b)
            total += -0.5 * (math.log(2 * math.pi * s) + v * v / s)
            kf.update(x - mean)
    return total


def simulate(n_parts, rng, tau2, phi, q):
    out = []
    for _ in range(n_parts):
        n = int(rng.integers(1, 80))
        b = np.empty(n)
        b[0] = rng.normal(0, math.sqrt(q))
        for k in range(1, n):
            b[k] = phi * b[k - 1] + rng.normal(0, math.sqrt((1 - phi * phi) * q))
        out.append(0.05 + rng.normal(0, math.sqrt(tau2)) + b)
    return out


@pytest.mark.parametrize("phi", [0.0, 0.3, 0.9])
def test_closed_form_matches_kalman_recursion(phi):
    errors = simulate(20, np.random.default_rng(2), 0.01, 0.6, 0.02)
    closed = odkf.log_likelihood(errors, 0.03, 0.01, phi, 0.02)
    assert closed == pytest.approx(kalman_loglik(errors, 0.03, 0.01, phi, 0.02), rel=1e-10)


def test_fit_recovers_parameters():
    errors = simulate(800, np.random.default_rng(3), 0.01, 0.7, 0.02)
    fit = odkf.fit_odkf(errors)
    assert fit.converged
    assert fit.phi == pytest.approx(0.7, abs=0.03)
    assert fit.tau2 == pytest.approx(0.01, rel=0.15)
    assert fit.q == pytest.approx(0.02, rel=0.1)
    assert fit.mean == pytest.approx(0.05, abs=0.01)


def test_offset_only_fit_has_zero_phi():
    errors = simulate(300, np.random.default_rng(4), 0.01, 0.0, 0.02)
    fit = odkf.fit_offset_only(errors)
    assert fit.phi == 0.0
    assert fit.tau2 == pytest.approx(0.01, rel=0.2)
    assert fit.q == pytest.approx(0.02, rel=0.1)


def test_observation_noise():
    assert odkf.observation_noise([np.array([1.0, 2.0]), np.array([0.0])], [np.array([0.0, 0.0]), np.array([2.0])]) == pytest.approx(3.0)


def test_timescale_and_share():
    fit = odkf.Fit(mean=0, tau2=1.0, phi=math.exp(-1), q=3.0, loglik=0, converged=True)
    assert fit.timescale(4.0) == pytest.approx(4.0)
    assert fit.offset_share == pytest.approx(0.25)
