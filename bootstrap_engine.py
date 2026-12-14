import numpy as np


def generate_random_indices(n_samples, n_resamples, seed=None):
    rng = np.random.default_rng(seed)
    values = rng.integers(0, n_samples, size=(n_resamples, n_samples), endpoint=False)
    return values


def simulate_predictions(n_samples, noise_std=10.0, seed=None):
    rng = np.random.default_rng(seed)
    y_true = rng.uniform(low=50, high=150, size=n_samples)
    noise = rng.normal(loc=0, scale=noise_std, size=n_samples)
    y_pred = y_true + noise
    results = {'y_true': y_true, 'y_pred': y_pred, 'noise': noise}
    return results


def resample_predictions(y_true, y_pred, n_resamples, seed=None):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n_samples = y_true.size
    indices = generate_random_indices(n_samples, n_resamples, seed=seed)
    y_pred_resampled = y_pred[indices]
    y_true_resampled = y_true[indices]
    results = {"indices": indices, "y_true_samples": y_true_resampled, "y_pred_samples": y_pred_resampled}
    return results


def calculate_bootstrap_metrics(y_true_samples, y_pred_samples):
    y_true = np.asarray(y_true_samples)
    y_pred = np.asarray(y_pred_samples)
    mae = np.mean(np.abs(y_true - y_pred), axis=1)
    mse = np.mean(np.square(y_true - y_pred), axis=1)
    rmse = np.sqrt(mse)
    results = {'mae': mae, 'mse': mse, 'rmse': rmse}
    return results


def summarize_bootstrap(values, confidence_level=0.95):
    values = np.asarray(values, dtype=float)
    mean = np.mean(values)
    median = np.median(values)
    std = np.std(values, ddof=1)
    a = 1 - confidence_level
    p_lower = a / 2 * 100
    p_upper = (1 - a / 2) * 100
    ci_lower, ci_upper = np.percentile(values, [p_lower, p_upper], axis=0)
    results = {"n_resamples": len(values), "mean": mean, "median": median, "standard_error": std,
               "confidence_level": confidence_level, "ci_lower": ci_lower, "ci_upper": ci_upper}
    return results


def validate_bootstrap_inputs(y_true, y_pred, n_resamples, confidence_level):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.ndim != 1 or y_pred.ndim != 1:
        raise ValueError("The arrays must be one-dimensional")
    if y_true.size < 2 or y_pred.size < 2:
        raise ValueError("The arrays must contain at least two observations")
    if y_true.size != y_pred.size:
        raise ValueError("The arrays must have the same size")
    if not np.all(np.isfinite(y_true)) or not np.all(np.isfinite(y_pred)):
        raise ValueError("The arrays must have finite values")
    if type(n_resamples) is not int:
        raise TypeError("n_resamples must be an integer")
    if n_resamples < 2:
        raise ValueError("n_resamples must be at least 2")
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between 0 and 1")
    return y_true, y_pred


def run_bootstrap_evaluation(y_true, y_pred, n_resamples=1000, confidence_level=0.95, seed=None):
    y_true, y_pred = validate_bootstrap_inputs(y_true, y_pred, n_resamples, confidence_level)
    mae = np.mean(np.abs(y_true - y_pred))
    mse = np.mean(np.square(y_true - y_pred))
    rmse = np.sqrt(mse)
    resampled_results = resample_predictions(y_true, y_pred, n_resamples, seed=seed)
    y_true_resampled = resampled_results["y_true_samples"]
    y_pred_resampled = resampled_results["y_pred_samples"]
    bootstrap_metrics = calculate_bootstrap_metrics(y_true_resampled, y_pred_resampled)
    mae_resampled = bootstrap_metrics['mae']
    mse_resampled = bootstrap_metrics['mse']
    rmse_resampled = bootstrap_metrics['rmse']
    summarize_mae = summarize_bootstrap(mae_resampled, confidence_level)
    summarize_mse = summarize_bootstrap(mse_resampled, confidence_level)
    summarize_rmse = summarize_bootstrap(rmse_resampled, confidence_level)
    results = {
        "n_samples": len(y_true), "n_resamples": n_resamples, "confidence_level": confidence_level,
        "point_estimates": {"mae": mae, "mse": mse, "rmse": rmse},
        "bootstrap_distributions": {"mae": mae_resampled, "mse": mse_resampled, "rmse": rmse_resampled},
        "bootstrap_summary": {"mae": summarize_mae, "mse": summarize_mse, "rmse": summarize_rmse}
    }
    return results
