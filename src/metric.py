import numpy as np

def challenge_metric(y_true, y_pred):

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    weights = np.where(y_true < 0.5, 1.0, 1.2)

    squared_errors = weights * (y_pred - y_true) ** 2

    per_sample_error = squared_errors.mean(axis=1)

    return np.sqrt(per_sample_error.mean())