"""Train only on Cal or on pooled prior out-of-fold scores."""

import numpy as np
from sklearn.isotonic import IsotonicRegression  # type: ignore[import-untyped]
from sklearn.linear_model import LogisticRegression  # type: ignore[import-untyped]

from ml.src.v3_apex.runtime_bundle import calibrated, logit, sigmoid

METHODS = ("Platt", "Beta", "Isotonic", "Platt+TailHinge", "Beta+TailHinge")


def linear(x, y):
    fit = LogisticRegression(alpha=1.0, tol=1e-9, max_iter=500).fit(x, y)
    return [float(fit.intercept_[0]), *fit.coef_[0].tolist()]


def align(z, y):
    b, a = linear(np.asarray(z, dtype=float)[:, None], y)
    return a, b


def fit_map(method, z, y, usd):
    z = np.asarray(z, dtype=float)
    if method not in METHODS:
        raise ValueError("Unsupported calibrator")
    params = {"method": method, "tail": 0.0, "alpha": 10.0}
    if method == "Isotonic":
        reg = IsotonicRegression(out_of_bounds="clip").fit(z, y)
        return dict(params, x=reg.X_thresholds_.tolist(), y=reg.y_thresholds_.tolist())
    x = np.column_stack((-np.logaddexp(0, -z), np.logaddexp(0, z))) if method.startswith("Beta") else z[:, None]
    params["coef"] = linear(x, y)
    mask = usd > 500
    if method.endswith("TailHinge") and y[mask].sum() >= 50:
        offset = logit(calibrated(params, z[mask], usd[mask]))
        hinge = np.log(usd[mask] / 500)
        c = 0.0
        for _ in range(15):
            p = sigmoid(offset + c * hinge)
            gradient = ((p - y[mask]) * hinge).sum() + 10 * c
            c = float(np.clip(c - gradient / ((p * (1 - p) * hinge**2).sum() + 10), -0.35, 0.35))
        params["tail"] = c
    return params
