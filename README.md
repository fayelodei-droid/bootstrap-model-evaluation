# Bootstrap Model Evaluation Engine

A learning project for estimating regression metric uncertainty with NumPy and paired nonparametric bootstrap resampling.

## Features
- Reproducible sampling using `numpy.random.default_rng`.
- Synthetic predictions with uniform targets and Gaussian noise.
- Vectorized MAE, MSE and RMSE for each resample.
- Original point estimates, bootstrap means, medians, standard errors and percentile confidence intervals.
- Input validation and 26 automated tests.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

## Example

```python
from bootstrap_engine import run_bootstrap_evaluation

result = run_bootstrap_evaluation(
    [100, 200, 300, 400, 500],
    [110, 190, 310, 380, 510],
    n_resamples=1000,
    confidence_level=0.95,
    seed=42,
)
print(result['point_estimates'])
print(result['bootstrap_summary']['mae'])
```

Point estimates: MAE = 12, MSE = 160, RMSE ≈ 12.6491. The example uses only five observations for demonstration; it is not a reliable real-world confidence interval.

## Method
For each of B resamples, draw n indices uniformly with replacement from the n paired observations. Use identical indices for targets and predictions, then calculate metrics along the observation axis. Estimate the standard error with the sample standard deviation of the B metric values (`ddof=1`). For confidence level C, take percentiles 100(1-C)/2 and 100(1-(1-C)/2).

## Limitations
- Assumes independent, identically distributed evaluation pairs and a fixed fitted model; does not quantify retraining variability.
- Percentile intervals have approximate coverage and can be unreliable for small or unrepresentative datasets. More resamples do not add independent observations.
- Materializing index and resampled arrays requires O(Bn) memory. No batching is implemented.
- Validation is centralized in the main pipeline. Direct helper calls assume suitable inputs; extreme numeric values can overflow.
- Exact random sequences are not guaranteed across NumPy versions.

## Testing
26 unittest cases cover generation, paired sampling, metrics, summaries, validation and integration. Verified with NumPy 2.3.5.
