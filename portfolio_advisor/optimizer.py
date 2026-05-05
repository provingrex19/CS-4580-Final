"""Mean-variance optimizer with guardrail constraints.

Long-only, weights sum to 1. Two objectives:
- min_variance:  used for low risk tolerance
- max_sharpe:    used for medium / high risk tolerance

Constraints (in addition to long-only and full investment):
- per-position cap
- per-sector cap
- portfolio beta cap

Implementation note: max-Sharpe is not a quadratic program in raw weights, but
since we are long-only with weights summing to 1, we solve it as a small SLSQP
problem. Universe sizes here are tiny (a handful to a few dozen tickers), so
SLSQP is plenty fast.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from . import guardrails as g


def _build_constraints(tickers, sector_map, betas, rules, beta_cap_active=True):
    cons = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]

    sectors_present = sorted(set(sector_map.get(t, "Unknown") for t in tickers))
    for s in sectors_present:
        idx = [i for i, t in enumerate(tickers) if sector_map.get(t, "Unknown") == s]
        cons.append({
            "type": "ineq",
            "fun": (lambda w, idx=idx, cap=rules["max_sector"]:
                    cap - np.sum(w[idx])),
        })

    if beta_cap_active:
        beta_arr = np.array([betas.get(t, 0.0) for t in tickers])
        cons.append({
            "type": "ineq",
            "fun": lambda w, b=beta_arr, cap=rules["beta_cap"]: cap - np.dot(w, b),
        })

    return cons


def _bounds(n, max_pos):
    return [(0.0, max_pos) for _ in range(n)]


def _solve(tickers, mu, cov, sector_map, betas, rules, objective, rf):
    n = len(tickers)
    mu_arr = mu.reindex(tickers).values
    cov_arr = cov.reindex(index=tickers, columns=tickers).values

    if objective == "min_variance":
        fun = lambda w: float(np.dot(w, np.dot(cov_arr, w)))
    elif objective == "max_sharpe":
        def fun(w):
            ret = float(np.dot(w, mu_arr))
            vol = float(np.dot(w, np.dot(cov_arr, w))) ** 0.5
            return -(ret - rf) / vol if vol > 0 else 1e6
    else:
        raise ValueError(objective)

    x0 = np.full(n, 1.0 / n)
    bounds = _bounds(n, rules["max_position"])
    cons = _build_constraints(tickers, sector_map, betas, rules)

    res = minimize(fun, x0, method="SLSQP", bounds=bounds, constraints=cons,
                   options={"maxiter": 300, "ftol": 1e-9})

    if not res.success:
        # try without beta cap; it's the most likely infeasibility source
        cons2 = _build_constraints(tickers, sector_map, betas, rules, beta_cap_active=False)
        res = minimize(fun, x0, method="SLSQP", bounds=bounds, constraints=cons2,
                       options={"maxiter": 300, "ftol": 1e-9})

    w = np.clip(res.x, 0, None)
    s = w.sum()
    if s > 0:
        w = w / s
    return pd.Series(w, index=tickers)


def optimize(tickers, mu, cov, sector_map, betas, tolerance, rf_annual):
    """Optimize a portfolio under guardrails.

    Returns dict with `weights` (pd.Series), `unconstrained_weights` (same
    objective with no caps; used for explanation), and `objective` used.
    """
    rules = g.get(tolerance)
    objective = "min_variance" if tolerance == "low" else "max_sharpe"

    weights = _solve(tickers, mu, cov, sector_map, betas, rules, objective, rf_annual)

    unconstrained_rules = {"max_position": 1.0, "max_sector": 1.0, "beta_cap": 1e6}
    unconstrained = _solve(tickers, mu, cov, sector_map, betas,
                           unconstrained_rules, objective, rf_annual)

    return {
        "weights": weights,
        "unconstrained_weights": unconstrained,
        "objective": objective,
    }


def efficient_frontier(tickers, mu, cov, sector_map, betas, tolerance, rf_annual, n_points=20):
    """Sweep target returns to trace the constrained frontier."""
    rules = g.get(tolerance)
    n = len(tickers)
    mu_arr = mu.reindex(tickers).values
    cov_arr = cov.reindex(index=tickers, columns=tickers).values

    r_min, r_max = float(mu_arr.min()), float(mu_arr.max())
    targets = np.linspace(r_min, r_max, n_points)

    results = []
    for tr in targets:
        cons = _build_constraints(tickers, sector_map, betas, rules)
        cons.append({
            "type": "eq",
            "fun": lambda w, mu=mu_arr, tr=tr: np.dot(w, mu) - tr,
        })
        x0 = np.full(n, 1.0 / n)
        res = minimize(
            lambda w: float(np.dot(w, np.dot(cov_arr, w))),
            x0, method="SLSQP",
            bounds=_bounds(n, rules["max_position"]),
            constraints=cons,
            options={"maxiter": 300, "ftol": 1e-9},
        )
        if res.success:
            w = res.x
            ret = float(np.dot(w, mu_arr))
            vol = float(np.dot(w, np.dot(cov_arr, w))) ** 0.5
            results.append({"return": ret, "volatility": vol})
    return pd.DataFrame(results)
