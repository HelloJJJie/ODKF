# ODKF

Source code for the offset–drift Kalman filter (ODKF) of the paper "An Offset-Drift Kalman Filter for Continuous Emotion Recognition and Annotation from Sparse Human Reviews".

ODKF corrects a continuous prediction (for example an arousal or valence trace) from a few human-reviewed windows. The error of the prediction in each window is modelled as a constant offset of the recording part plus a slowly decaying drift. A two-state Kalman filter estimates both from the reviewed windows, and its estimate is added to every unreviewed window. The predictor itself is not changed and can be any model.

## Get started

```
git clone <repository URL> ODKF
cd ODKF
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
python examples/synthetic.py
```

`examples/synthetic.py` simulates parts, fits the parameters on one half, reviews every fifth window of the other half and prints the loss on the unreviewed frames for each method, then repeats with reviewing stopped halfway and with 20% of the remaining windows handed over.

Run the tests with `pytest`.

## Usage

```python
import odkf

window, usable = 40, 10

dev_errors = [odkf.window_errors(ref, pred, window) for pred, ref in dev_parts]
dev_obs = [odkf.observations(ref, pred, window, usable) for pred, ref in dev_parts]
params = odkf.fit_odkf(dev_errors).params(rho=odkf.observation_noise(dev_obs, dev_errors))

obs = odkf.observations(ref, pred, window, usable)
reviewed = odkf.equal_interval(len(obs), step=5)
result = odkf.run_filter(obs, reviewed, params)
corrected = odkf.apply_correction(pred, result.correction, window)
```

`OnlineFilter` gives the same filter one window at a time, for use during playback: `predict()` returns the correction of the next window, and `update(o)` takes a review.

### Inputs and outputs

- A part is one recording, rated as a whole. `pred` and `ref` are 1-D frame sequences of one part: the prediction and the reference ratings (for example the mean over raters).
- Parts are split into non-overlapping windows of `window` frames from the start. A trailing partial window is dropped and left uncorrected.
- `observations` takes the mean error over the first `usable` frames of each window. It is meant for reviews of which only the start is available before the next window must be predicted. Use `usable = window` when the whole window is available.
- `run_filter(obs, reviewed, params)` reads `obs` only on reviewed windows and returns a `FilterResult`:
  - `correction`: the per-window correction, computed from earlier reviews only;
  - `correction_variance`: its variance;
  - `expected_squared_error`: correction² + variance, for ranking windows to hand over.
- `smooth(result, params)` returns the offline correction, which also uses later reviews.

### Parameters

`Params(tau2, phi, q, rho)` holds:

- `tau2`: variance of the part offset;
- `phi`: per-window AR(1) coefficient of the drift;
- `q`: stationary variance of the drift;
- `rho`: observation noise.

`fit_odkf` estimates `tau2`, `phi` and `q` by maximum likelihood on fully labelled development parts. The errors may have a free mean, which is estimated and then not used by the correction. `observation_noise` gives `rho` as the mean squared difference between observations and window errors. Every part starts from the prior, so parameters are shared but states are not.

### Baselines

All baselines take the same observations and return per-window corrections from earlier reviews only:

- `last_observation`;
- `cumulative_mean`;
- `ewma`, with a half-life in seconds;
- `offset_only`, the filter with `phi = 0`, fitted by `fit_offset_only`.

### Review schedules

- `equal_interval(n, step, stop=None)`: reviews every `step`-th window from the first. With `stop`, reviewing ends after that fraction of the part.
- `random_review(n, rate, rng)`: reviews each window independently with probability `rate`.
- `hand_over(scores, fraction, eligible)`: marks the highest-scoring windows to pass to a person.

## Limitations

- The model is linear and Gaussian. Bounded rating scales are not enforced, and corrected values can leave the scale.
- The parameters are fitted once and shared by all parts. A test set whose error structure differs from the development set will be corrected with mismatched parameters.
- The window length, the usable frames per review and the frame rate are set by the caller; nothing here compensates for annotator reaction lag.

## Requirements

Python 3.10 or later, NumPy and SciPy. `requirements.txt` pins the versions the tests were run with (Python 3.12.5).

## Citation

```
@misc{dong2026odkf,
  author = {Dong, Jie and Zareei, Mahdi},
  title  = {An Offset-Drift Kalman Filter for Continuous Emotion Recognition and Annotation from Sparse Human Reviews},
  year   = {2026}
}
```

## Credits

The filter and smoother are the standard Kalman filter (Kalman, 1960) and Rauch–Tung–Striebel smoother (Rauch, Tung and Striebel, 1965); see Durbin and Koopman, *Time Series Analysis by State Space Methods*. Optimisation uses SciPy's L-BFGS-B.
