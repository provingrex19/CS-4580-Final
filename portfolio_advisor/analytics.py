"""Post-decision analytics built from a recommend() result.

These functions take the dict returned by recommend.recommend() and produce
data suitable for visualizations in the dashboard / notebook.
"""

import numpy as np
import pandas as pd

from . import guardrails as g


def sensitivity_curve(result: dict, n_points: int = 80) -> pd.DataFrame:
    """Sweep w_new from 0 to the position cap and report the objective.

    Returns a DataFrame with columns:
        w_new, sharpe, volatility, expected_return, beta, sector_exp,
        guardrail_flags (list of currently-violating guardrails at this w_new)

    The dashboard uses this to plot the optimizer's objective as a function of
    the new ticker's weight, with vertical lines marking guardrail boundaries
    and dots marking the chosen and unconstrained optima.
    """
    ticker = result["ticker"]
    tol = result["risk_tolerance"]
    rules = g.get(tol)
    cur_w = result["current_weights"]
    sector_map = result["sector_map"]
    betas = result["betas"]
    mu = result["mu"]
    cov = result["cov"]
    rf = result["rf_annual"]
    budget_max_w = result.get("budget_max_w")

    universe = list(cur_w.keys()) + [ticker]
    e_weights = np.array([cur_w[t] for t in cur_w])
    mu_arr = mu.reindex(universe).values
    cov_arr = cov.reindex(index=universe, columns=universe).values
    beta_arr = np.array([betas[t] for t in universe])
    sectors = [sector_map.get(t, "Unknown") for t in universe]
    new_sector = sector_map.get(ticker, "Unknown")
    new_sector_idx = [i for i, s in enumerate(sectors) if s == new_sector]

    # X-axis: 0 to position cap (always show this range, regardless of budget)
    upper_x = rules["max_position"]
    xs = np.linspace(0, upper_x, n_points)

    rows = []
    for w_new in xs:
        w = np.empty(len(universe))
        w[: len(cur_w)] = (1 - w_new) * e_weights
        w[-1] = w_new
        ret = float(np.dot(w, mu_arr))
        var = float(np.dot(w, np.dot(cov_arr, w)))
        vol = var ** 0.5
        sharpe = (ret - rf) / vol if vol > 0 else 0.0
        port_beta = float(np.dot(w, beta_arr))
        sec_exp = float(np.sum(w[new_sector_idx]))

        flags = []
        if w_new > rules["max_position"]:
            flags.append("position")
        if sec_exp > rules["max_sector"]:
            flags.append("sector")
        if port_beta > rules["beta_cap"]:
            flags.append("beta")
        if budget_max_w is not None and w_new > budget_max_w:
            flags.append("budget")

        rows.append({
            "w_new": w_new,
            "sharpe": sharpe,
            "volatility": vol,
            "expected_return": ret,
            "beta": port_beta,
            "sector_exp": sec_exp,
            "violated": flags,
        })
    df = pd.DataFrame(rows)
    return df


def feasible_max(result: dict) -> float:
    """The largest w_new that satisfies all guardrails (excluding the position
    cap itself, which is the x-axis upper bound). Used for shading."""
    rules = g.get(result["risk_tolerance"])
    sector_map = result["sector_map"]
    betas = result["betas"]
    cur_w = result["current_weights"]
    ticker = result["ticker"]
    universe = list(cur_w.keys()) + [ticker]
    new_sector = sector_map.get(ticker, "Unknown")
    e_weights = np.array([cur_w[t] for t in cur_w])
    beta_arr = np.array([betas[t] for t in universe])
    new_sector_in_existing = sum(
        cur_w[t] for t in cur_w if sector_map.get(t) == new_sector
    )
    # solve for w_new s.t. sector exposure = cap
    # (1 - w) * existing_sector_exposure + w = max_sector
    # -> w * (1 - existing) = max_sector - existing
    # -> w = (max_sector - existing) / (1 - existing)
    if 1 - new_sector_in_existing > 0:
        w_sector = (rules["max_sector"] - new_sector_in_existing) / (1 - new_sector_in_existing)
    else:
        w_sector = 1.0

    # solve for w_new s.t. portfolio beta = cap
    # (1 - w) * existing_beta + w * new_beta = beta_cap
    existing_beta = sum(cur_w[t] * betas[t] for t in cur_w)
    new_beta = betas[ticker]
    if abs(new_beta - existing_beta) > 1e-9:
        w_beta = (rules["beta_cap"] - existing_beta) / (new_beta - existing_beta)
    else:
        w_beta = 1.0
    if new_beta < existing_beta:
        # increasing w decreases beta, so any w is fine for beta cap
        w_beta = 1.0

    candidates = [rules["max_position"], max(0.0, w_sector), max(0.0, w_beta)]
    if result.get("budget_max_w") is not None:
        candidates.append(result["budget_max_w"])
    return min(c for c in candidates if c is not None)


def risk_contribution(weights: dict, cov: pd.DataFrame) -> pd.DataFrame:
    """Risk contribution of each holding to total portfolio variance.

    Math: total variance = w'Σw. Marginal contribution of asset i is w_i * (Σw)_i.
    Sum of contributions = total variance, so we report fractions.
    Returns DataFrame indexed by ticker with columns: weight, risk_contribution.
    """
    tickers = list(weights.keys())
    w = np.array([weights[t] for t in tickers])
    cov_arr = cov.reindex(index=tickers, columns=tickers).values
    sigma_w = cov_arr @ w
    total_var = float(w @ sigma_w)
    if total_var <= 0:
        contribs = np.zeros_like(w)
    else:
        contribs = (w * sigma_w) / total_var
    return pd.DataFrame({
        "ticker": tickers,
        "weight": w,
        "risk_contribution": contribs,
    }).set_index("ticker")
