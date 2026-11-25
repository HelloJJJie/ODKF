"""End-to-end run on simulated parts: fit on a development half, correct the test half from sparse reviews."""
from __future__ import annotations

import argparse

import numpy as np

import odkf

FRAME_RATE = 10
WINDOW = 40
USABLE = 10
WINDOW_SECONDS = WINDOW / FRAME_RATE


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


def mse(parts, corrections, masks):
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

    dev_errors = [odkf.window_errors(r, p, WINDOW) for p, r in dev]
    dev_obs = [odkf.observations(r, p, WINDOW, USABLE) for p, r in dev]
    fit = odkf.fit_odkf(dev_errors)
    params = fit.params(rho=odkf.observation_noise(dev_obs, dev_errors))
    print(f"offset share {fit.offset_share:.2f}, drift time scale {fit.timescale(WINDOW_SECONDS):.1f} s, rho {params.rho:.2e}")

    obs = [odkf.observations(r, p, WINDOW, USABLE) for p, r in test]
    reviewed = [np.arange(len(o)) % step == 0 for o in obs]
    results = [odkf.run_filter(o, m, params) for o, m in zip(obs, reviewed)]
    unreviewed = [~m for m in reviewed]
    print(f"review every {step}th window; MSE on unreviewed frames")
    print(f"  uncorrected  {mse(test, [np.zeros(len(o)) for o in obs], unreviewed):.5f}")
    print(f"  online       {mse(test, [r.correction for r in results], unreviewed):.5f}")
    print(f"  smoothed     {mse(test, [odkf.smooth(r, params) for r in results], unreviewed):.5f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--parts", type=int, default=200)
    ap.add_argument("--step", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    main(n_parts=args.parts, step=args.step, seed=args.seed)
