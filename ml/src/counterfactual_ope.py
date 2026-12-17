"""Offline paired diagnostics for predeclared policies with observed losses and overlap.

Use out-of-fold loss predictions. An action propensity is not the probability that
a label has matured. Unobserved losses need their own identification assumptions.
"""

import math

import numpy as np
from scipy.optimize import brentq  # type: ignore[import-untyped]
from scipy.special import ndtr, ndtri, roots_legendre  # type: ignore[import-untyped]


def _vectors(*values):
    arrays = [np.asarray(v, dtype=np.float64) for v in values]
    if any(a.ndim != 1 or a.size < 2 or a.shape != arrays[0].shape or not np.isfinite(a).all() for a in arrays):
        raise ValueError("Expected aligned finite samples")
    return arrays


def doubly_robust_expected_loss(
    loss, logged_action, target_action, logged_propensity, logged_prediction, target_prediction
):
    """Return the deterministic target's mean loss and empirical per-row variances."""
    y, p, logged, target = _vectors(loss, logged_propensity, logged_prediction, target_prediction)
    a, b = np.asarray(logged_action), np.asarray(target_action)
    actions = ("APPROVE", "REVIEW", "BLOCK")
    if any(x.shape != y.shape or not np.isin(x, actions).all() for x in (a, b)):
        raise ValueError("Expected an aligned action pair per loss")
    # One input batch represents one cohort. Never extrapolate to an unlogged arm.
    support = np.unique(a[p > 0])
    if not np.isin(b, support).all() or np.any((p == 1) & (a != b)):
        raise ValueError("Target action lacks overlap support")
    if np.any((p <= 0) | (p > 1)):
        raise ValueError("Invalid propensity")
    weight = (a == b) / p
    ips = y * weight
    dr = target + (y - logged) * weight
    if not np.isfinite(dr).all() or not np.isfinite(ips).all():
        raise ValueError("Unbounded importance weighting")
    return {
        "n": len(y),
        "expected_loss": float(dr.mean()),
        "ips_expected_loss": float(ips.mean()),
        "dr_variance": float(dr.var(ddof=1)),
        "ips_variance": float(ips.var(ddof=1)),
    }


def cuped_savings_estimate(savings, pre_experiment, *, reference_mean=None):
    """Center at the pre-experiment mean. The variance guarantee is in-sample."""
    y, x = _vectors(savings, pre_experiment)
    center = float(x.mean()) if reference_mean is None else float(reference_mean)
    if not math.isfinite(center):
        raise ValueError("Expected finite covariate center")
    dx = x - x.mean()
    dy = y - y.mean()
    xx = float(dx @ dx)
    theta = float(dx @ dy) / xx if xx else 0.0
    before = float(y.var(ddof=1))
    adjusted = y - theta * (x - center)
    after = float(adjusted.var(ddof=1))
    if after > before or not np.isfinite(adjusted).all():
        adjusted, theta, after = y, 0.0, before
    reduction = max(0.0, 1 - after / before) if before else 0.0
    return {
        "theta": theta,
        "mean_savings": float(adjusted.mean()),
        "unadjusted_variance": before,
        "adjusted_variance": after,
        "rho_squared": reduction,
        "variance_reduction_pct": 100 * reduction,
    }


def gst_obrien_fleming_boundary(looks, n_max: int, alpha: float = 0.05):
    """Two-sided Lan-DeMets spending for a fixed schedule of canonical normal looks.

    Integrate the surviving Z density between looks. Using a marginal normal
    quantile of the cumulative spend at every look would count earlier crossings twice.
    """
    if not 0 < alpha < 1 or type(n_max) is not int or n_max < 1 or not len(looks):
        raise ValueError("Invalid design")
    nodes, weights = roots_legendre(160)
    prior = 0
    spent = 0.0
    z, mass = np.zeros(1), np.ones(1)
    table = []
    for n in looks:
        if type(n) is not int or not prior < n <= n_max:
            raise ValueError("Specify increasing looks up to n_max")
        fraction = n / n_max
        budget = float(2 * ndtr(ndtri(alpha / 2) / math.sqrt(fraction))) if n < n_max else alpha
        increment = budget - spent
        if increment <= 0:
            raise ValueError("Look too early for numerical alpha spending")
        means = z * math.sqrt(prior / n)
        sd = math.sqrt(1 - prior / n)

        def excess(bound, means=means, sd=sd, mass=mass, increment=increment):
            tails = ndtr((-bound - means) / sd) + ndtr((means - bound) / sd)
            return float(mass @ tails) - increment

        boundary = brentq(excess, 0.0, 40.0, xtol=1e-12)
        # Gauss-Legendre integration on the continuation region.
        z = boundary * nodes
        kernel = np.exp(-0.5 * ((z[:, None] - means) / sd) ** 2) / (math.sqrt(2 * math.pi) * sd)
        mass = boundary * weights * (kernel @ mass)
        if abs(float(mass.sum()) - (1 - budget)) > 1e-8:
            raise ValueError("Insufficient quadrature resolution for the look schedule")
        table.append(
            {
                "n": n,
                "information_fraction": fraction,
                "alpha_spent": budget,
                "alpha_increment": increment,
                "z_boundary": float(boundary),
            }
        )
        prior, spent = n, budget
    return table
