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


def loss(parts, corrections, masks):
    sq = []
    for (prediction, reference), corr, keep in zip(parts, corrections, masks):
        out = odkf.apply_correction(prediction, corr, WINDOW)
        frame_keep = np.repeat(keep, WINDOW)
        sq.append(((out[: len(frame_keep)] - reference[: len(frame_keep)]) ** 2)[frame_keep])
    return float(np.concatenate(sq).mean())


def main(n_parts=200, step=5, half_life=24.0, seed=0):
    rng = np.random.default_rng(seed)
    parts = simulate(n_parts, rng)
    dev, test = parts[: n_parts // 2], parts[n_parts // 2:]

    dev_err = [odkf.window_errors(r, p, WINDOW) for p, r in dev]
    dev_obs = [odkf.observations(r, p, WINDOW, USABLE) for p, r in dev]
    rho = odkf.observation_noise(dev_obs, dev_err)
    fit = odkf.fit_odkf(dev_err)
    fit0 = odkf.fit_offset_only(dev_err)
    params = fit.params(rho)
    print(f"fit: offset share {fit.offset_share:.2f}, drift time scale {fit.timescale(WINDOW_SECONDS):.1f} s, rho {rho:.2e}")

    obs = [odkf.observations(r, p, WINDOW, USABLE) for p, r in test]
    reviewed = [odkf.equal_interval(len(o), step) for o in obs]
    unreviewed = [~m for m in reviewed]
    methods = {
        "Uncorrected": lambda o, m: np.zeros(len(o)),
        "LAST": odkf.last_observation,
        "CM": odkf.cumulative_mean,
        "EWMA": lambda o, m: odkf.ewma(o, m, half_life, WINDOW_SECONDS),
        "Offset-only": lambda o, m: odkf.offset_only(o, m, fit0.tau2, fit0.q, rho),
        "ODKF": lambda o, m: odkf.run_filter(o, m, params).correction,
        "ODKF (smoothed)": lambda o, m: odkf.smooth(odkf.run_filter(o, m, params), params),
    }
    print(f"\nreview every {step}th window; MSE on unreviewed frames")
    for name, method in methods.items():
        print(f"  {name:<16}{loss(test, [method(o, m) for o, m in zip(obs, reviewed)], unreviewed):.5f}")

    stopped = [odkf.equal_interval(len(o), step, stop=0.5) for o in obs]
    after = [np.arange(len(o)) >= np.ceil(0.5 * len(o)) for o in obs]
    results = [odkf.run_filter(o, m, params) for o, m in zip(obs, stopped)]
    print("\nreview stops halfway; MSE on the second half")
    print(f"  {'Uncorrected':<16}{loss(test, [np.zeros(len(o)) for o in obs], after):.5f}")
    print(f"  {'ODKF':<16}{loss(test, [r.correction for r in results], after):.5f}")

    scores = np.concatenate([r.expected_squared_error for r in results])
    handed = odkf.hand_over(scores, 0.2, eligible=np.concatenate(after))
    keep = np.split(np.concatenate(after) & ~handed, np.cumsum([len(o) for o in obs])[:-1])
    rand = odkf.hand_over(rng.random(len(scores)), 0.2, eligible=np.concatenate(after))
    keep_rand = np.split(np.concatenate(after) & ~rand, np.cumsum([len(o) for o in obs])[:-1])
    zeros = [np.zeros(len(o)) for o in obs]
    print("hand over 20% of the second half, rest uncorrected; MSE on the windows kept")
    print(f"  {'random':<16}{loss(test, zeros, keep_rand):.5f}")
    print(f"  {'by ODKF score':<16}{loss(test, zeros, keep):.5f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--parts", type=int, default=200)
    ap.add_argument("--step", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    main(n_parts=args.parts, step=args.step, seed=args.seed)
