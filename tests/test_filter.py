import numpy as np
import pytest

import odkf


def joint_conditional(obs, reviewed, p):
    """Mean and variance of each window's error given earlier reviews, from the joint Gaussian directly."""
    n = len(obs)
    mean, var = np.full(n, p.bias), np.zeros(n)
    for k in range(n):
        j = np.flatnonzero(reviewed[:k])
        if len(j) == 0:
            var[k] = p.tau2 + p.q
            continue
        lag = np.abs(j[:, None] - j[None, :]).astype(float)
        s_jj = p.tau2 + p.q * p.phi ** lag + p.rho * np.eye(len(j))
        s_kj = p.tau2 + p.q * p.phi ** np.abs(k - j).astype(float)
        mean[k] += s_kj @ np.linalg.solve(s_jj, obs[j] - p.bias)
        var[k] = p.tau2 + p.q - s_kj @ np.linalg.solve(s_jj, s_kj)
    return mean, var


def full_conditional(obs, reviewed, p):
    n = len(obs)
    idx = np.arange(n)
    cov = p.tau2 + p.q * p.phi ** np.abs(idx[:, None] - idx[None, :]).astype(float)
    j = np.flatnonzero(reviewed)
    s_jj = cov[np.ix_(j, j)] + p.rho * np.eye(len(j))
    return p.bias + cov[:, j] @ np.linalg.solve(s_jj, obs[j] - p.bias)


@pytest.fixture
def part():
    rng = np.random.default_rng(1)
    n = 30
    return rng.normal(0, 0.1, n), rng.random(n) < 0.3


@pytest.mark.parametrize("phi,bias", [(0.0, 0.0), (0.5, 0.0), (0.9, 0.0), (0.5, 0.3)])
def test_filter_matches_joint_gaussian(part, phi, bias):
    obs, rev = part
    p = odkf.Params(tau2=0.01, phi=phi, q=0.02, rho=0.005, bias=bias)
    res = odkf.run_filter(obs, rev, p)
    mean, var = joint_conditional(obs, rev, p)
    np.testing.assert_allclose(res.correction, mean, atol=1e-12)
    np.testing.assert_allclose(res.correction_variance, var, atol=1e-12)
    np.testing.assert_allclose(res.expected_squared_error, mean ** 2 + var, atol=1e-12)


@pytest.mark.parametrize("bias", [0.0, 0.3])
def test_smoother_matches_full_conditional(part, bias):
    obs, rev = part
    p = odkf.Params(tau2=0.01, phi=0.7, q=0.02, rho=0.005, bias=bias)
    res = odkf.run_filter(obs, rev, p)
    sm = odkf.smooth(res, p)
    np.testing.assert_allclose(sm, full_conditional(obs, rev, p), atol=1e-12)
    assert sm[-1] == bias + res.filt_mean[-1].sum()


def test_smoother_with_zero_offset_variance(part):
    obs, rev = part
    p = odkf.Params(tau2=0.0, phi=0.7, q=0.02, rho=0.005)
    sm = odkf.smooth(odkf.run_filter(obs, rev, p), p)
    np.testing.assert_allclose(sm, full_conditional(obs, rev, p), atol=1e-12)


def test_zero_phi_is_scalar_shrinkage_of_the_offset(part):
    obs, rev = part
    tau2, q, rho = 0.01, 0.02, 0.005
    a, pa, expected = 0.0, tau2, np.zeros(len(obs))
    for k in range(len(obs)):
        expected[k] = a
        if rev[k]:
            s = pa + q + rho
            a += pa / s * (obs[k] - a)
            pa -= pa * pa / s
    res = odkf.run_filter(obs, rev, odkf.Params(tau2=tau2, phi=0.0, q=q, rho=rho))
    np.testing.assert_allclose(res.correction, expected, atol=1e-15)


def test_correction_uses_only_earlier_reviews(part):
    obs, rev = part
    p = odkf.Params(tau2=0.01, phi=0.7, q=0.02, rho=0.005)
    base = odkf.run_filter(obs, rev, p).correction
    k = 15
    changed = obs.copy()
    changed[k:] += 1.0
    np.testing.assert_array_equal(odkf.run_filter(changed, rev, p).correction[: k + 1], base[: k + 1])


def test_no_reviews_gives_zero_correction():
    p = odkf.Params(tau2=0.01, phi=0.7, q=0.02, rho=0.005)
    res = odkf.run_filter(np.ones(10), np.zeros(10, bool), p)
    np.testing.assert_array_equal(res.correction, 0.0)
    np.testing.assert_allclose(res.correction_variance, 0.03)


def test_drift_decays_after_reviews_stop():
    p = odkf.Params(tau2=0.01, phi=0.5, q=0.02, rho=0.005)
    rev = np.zeros(40, bool)
    rev[:10] = True
    res = odkf.run_filter(np.full(40, 0.2), rev, p)
    after = res.pred_mean[10:]
    assert np.all(after[:, 0] == after[0, 0])
    assert abs(after[-1, 1]) < 1e-6 * abs(after[0, 1]) + 1e-15


def test_online_filter_matches_run_filter(part):
    obs, rev = part
    p = odkf.Params(tau2=0.01, phi=0.7, q=0.02, rho=0.005, bias=0.3)
    kf = odkf.OnlineFilter(p)
    out = []
    for o, r in zip(obs, rev):
        out.append(kf.predict())
        if r:
            kf.update(o)
    np.testing.assert_allclose(out, odkf.run_filter(obs, rev, p).correction, atol=1e-15)


def test_update_before_predict_raises():
    with pytest.raises(RuntimeError):
        odkf.OnlineFilter(odkf.Params(0.01, 0.5, 0.02, 0.005)).update(0.1)


@pytest.mark.parametrize("kwargs", [dict(tau2=-1, phi=0.5, q=1, rho=1), dict(tau2=1, phi=1.0, q=1, rho=1)])
def test_invalid_params(kwargs):
    with pytest.raises(ValueError):
        odkf.Params(**kwargs)
