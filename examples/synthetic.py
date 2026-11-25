"""End-to-end run on simulated parts: fit on a development half, correct the test half from sparse reviews."""
from __future__ import annotations

import argparse

import numpy as np

import odkf

FRAME_RATE = 10
WINDOW = 40
USABLE = 10


def simulate(n_parts, rng, tau2=0.004, phi=0.7, q=0.004, frame_sd=0.08, min_windows=40, max_windows=150):
    parts = []
    for _ in range(n_parts):
        n = int(rng.integers(min_windows, max_windows + 1))
        a = rng.normal(0.0, np.sqrt(tau2))
        b = np.empty(n)
        b[0] = rng.normal(0.0, np.sqrt(q))
        for k in range(1, n):
            b[k] = phi * b[k - 1] + rng.normal(0.0, np.sqrt((1 - phi * phi) * q))
        t = np.arange(n * WINDOW) / FRAME_RATE
        prediction = 0.5 + 0.1 * np.sin(2 * np.pi * t / rng.uniform(30, 120))
        error = np.repeat(a + b, WINDOW) + rng.normal(0.0, frame_sd, n * WINDOW)
        parts.append((prediction, prediction + error))
    return parts


def mean_squared_error(parts, corrections, masks):
    sq = []
    for (prediction, reference), corr, keep in zip(parts, corrections, masks):
        out = odkf.apply_correction(prediction, corr, WINDOW)
        frames = np.repeat(keep, WINDOW)
        sq.append(((out[: len(frames)] - reference[: len(frames)]) ** 2)[frames])
    return float(np.concatenate(sq).mean())


def main(n_parts=200, step=5, seed=0):
    rng = np.random.default_rng(seed)
    parts = simulate(n_parts, rng)
    dev, test = parts[: n_parts // 2], parts[n_parts // 2:]

    dev_errors = [odkf.window_errors(p, r, WINDOW) for p, r in dev]
    dev_obs = [odkf.observations(p, r, WINDOW, USABLE) for p, r in dev]
    fit = odkf.fit_odkf(dev_errors)
    params = fit.params(rho=odkf.observation_noise(dev_obs, dev_errors))

    obs = [odkf.observations(p, r, WINDOW, USABLE) for p, r in test]
    reviewed = [np.arange(len(o)) % step == 0 for o in obs]
    results = [odkf.run_filter(o, m, params) for o, m in zip(obs, reviewed)]
    unreviewed = [~m for m in reviewed]
    losses = {
        "uncorrected": mean_squared_error(test, [np.zeros(len(o)) for o in obs], unreviewed),
        "online": mean_squared_error(test, [r.correction for r in results], unreviewed),
        "smoothed": mean_squared_error(test, [odkf.smooth(r, params) for r in results], unreviewed),
    }
    print(f"review every {step}th window; MSE on unreviewed frames")
    for name, value in losses.items():
        print(f"  {name:<12} {value:.5f}")
    return losses


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--parts", type=int, default=200)
    ap.add_argument("--step", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    main(n_parts=args.parts, step=args.step, seed=args.seed)
