# ODKF

Source code for the offset–drift Kalman filter (ODKF) of the paper "An Offset-Drift Kalman Filter for Continuous Emotion Recognition and Annotation from Sparse Human Reviews".

ODKF corrects a continuous prediction, such as an arousal or valence trace, from a few human-reviewed windows. It estimates the prediction's error in each recording part as a constant offset plus a slowly fading drift, and adds the estimate to the windows nobody reviewed. It works with any predictor and leaves it unchanged.

## Install

Python 3.10 or later.

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## How to use

Each part is a pair of 1-D frame sequences: the prediction `pred` and the reference ratings `ref`, for example the mean over raters. Parts are cut into windows of `window` frames.

**1. Fit the parameters** on development parts with full labels:

```python
import numpy as np
import odkf

window, usable = 40, 10
errors = [odkf.window_errors(pred, ref, window) for pred, ref in dev_parts]
obs = [odkf.observations(pred, ref, window, usable) for pred, ref in dev_parts]
params = odkf.fit_odkf(errors).params(rho=odkf.observation_noise(obs, errors))
```

`usable` is how many frames at the start of a reviewed window are available in time. Use `usable = window` if the whole window is.

The fit also estimates a constant mean of the errors, which the correction ignores by default, as in the paper. If the predictor is biased by the same amount in every part, use `params(rho=..., with_bias=True)` to add this mean to every correction.

**2. Correct a new part** from its reviewed windows:

```python
obs = odkf.observations(pred, ref, window, usable)
reviewed = np.arange(len(obs)) % 5 == 0
result = odkf.run_filter(obs, reviewed, params)
corrected = odkf.apply_correction(pred, result.correction, window)
```

- `result.correction` uses only earlier reviews, so it can be applied during playback. `OnlineFilter` does the same one window at a time: `predict()` gives the next window's correction, and `update(o)` adds a review.
- `odkf.smooth(result, params)` gives the offline correction, which also uses later reviews.
- `apply_correction` adds the correction to every complete window. Replace the reviewed windows with the reviewers' ratings.
- If reviewing stops partway through, mark the rest unreviewed. The correction keeps the offset estimate to the end of the part.

**3. Pick windows to hand over.** If the predictions are left uncorrected, `result.expected_squared_error` scores how far each window is expected to be from the reference; if they are corrected, use `result.correction_variance`. Rank the windows after reviewing has stopped, pooled across parts, and hand the highest-scoring ones to a person. Before any review every window has the same score.

## Example and tests

`python examples/synthetic.py` fits and corrects simulated parts and prints the loss with and without correction. `pytest` runs the tests.

## Limitations

- The model is linear and Gaussian, so corrected values can leave a bounded rating scale.
- One set of parameters is shared by all parts. It assumes new data have the same error structure as the development data.

## Citation

```
@misc{dong2026odkf,
  author = {Dong, Jie and Zareei, Mahdi},
  title  = {An Offset-Drift Kalman Filter for Continuous Emotion Recognition and Annotation from Sparse Human Reviews},
  year   = {2026}
}
```

## Credits

The filter and smoother are the standard Kalman filter and Rauch–Tung–Striebel smoother. Fitting uses SciPy's L-BFGS-B.

## License

MIT. See `LICENSE`.
