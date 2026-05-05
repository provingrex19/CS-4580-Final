"""Top-level entry point. Wires every module together.

Public API: recommend(ticker, risk_tolerance, holdings) -> dict.

Decision flow:
1. Hard veto on fundamentally weak stocks (narrow filter).
2. Build the universe (existing holdings + new ticker).
3. Solve for w_new under the 1-D framing (existing weights stay in proportion).
4. Compare current vs. proposed objective:
       - low risk tolerance -> variance must drop
       - medium/high        -> Sharpe must improve
5. Decision:
       - vetoed                                  -> PASS (fundamentally weak)
       - w_new < 0.5%                            -> PASS (trivial position)
       - objective does not improve              -> PASS (no portfolio benefit)
       - otherwise                               -> BUY at w_new
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar, minimize as scimin

from . import data as d, metrics as m, quality_gate as qg, guardrails as g

MIN_POSITION = 0.005


def _new_position_size(new_ticker, existing_weights, mu, cov, sector_map, betas,
                       tolerance, rf_annual, budget_max_w=None):
    rules = g.get(tolerance)
    objective = "min_variance" if tolerance == "low" else "max_sharpe"

    # Effective upper bound on w_new: tighter of position cap and budget cap
    upper_bound = rules["max_position"]
    if budget_max_w is not None:
        upper_bound = min(upper_bound, budget_max_w)

    tickers = list(existing_weights.keys()) + [new_ticker]
    mu_arr = mu.reindex(tickers).values
    cov_arr = cov.reindex(index=tickers, columns=tickers).values
    beta_arr = np.array([betas.get(t, 0.0) for t in tickers])

    e_weights = np.array([existing_weights[t] for t in existing_weights])
    n_existing = len(e_weights)

    def weights_from_wnew(w_new):
        w = np.empty(n_existing + 1)
        w[:n_existing] = (1 - w_new) * e_weights
        w[-1] = w_new
        return w

    def objective_fn(w_new_arr):
        w_new = float(w_new_arr[0])
        w = weights_from_wnew(w_new)
        if objective == "min_variance":
            return float(np.dot(w, np.dot(cov_arr, w)))
        ret = float(np.dot(w, mu_arr))
        vol = float(np.dot(w, np.dot(cov_arr, w))) ** 0.5
        return -(ret - rf_annual) / vol if vol > 0 else 1e6

    res_unc = minimize_scalar(
        lambda x: objective_fn([x]),
        bounds=(0.0, 1.0), method="bounded",
        options={"xatol": 1e-5},
    )
    w_new_unc = float(res_unc.x)

    constraints = []
    sectors_present = set(sector_map.get(t, "Unknown") for t in tickers)
    for s in sectors_present:
        idx = [i for i, t in enumerate(tickers) if sector_map.get(t, "Unknown") == s]
        def sector_con(arr, idx=idx, cap=rules["max_sector"]):
            w_new = float(arr[0])
            w = weights_from_wnew(w_new)
            return cap - np.sum(w[idx])
        constraints.append({"type": "ineq", "fun": sector_con})

    def beta_con(arr, b=beta_arr, cap=rules["beta_cap"]):
        w_new = float(arr[0])
        w = weights_from_wnew(w_new)
        return cap - float(np.dot(w, b))
    constraints.append({"type": "ineq", "fun": beta_con})

    res_c = scimin(
        objective_fn, x0=np.array([min(w_new_unc, upper_bound)]),
        method="SLSQP",
        bounds=[(0.0, upper_bound)],
        constraints=constraints,
        options={"maxiter": 200, "ftol": 1e-9},
    )
    w_new_c = float(res_c.x[0]) if res_c.success else min(w_new_unc, upper_bound)
    return w_new_c, w_new_unc


def _objective_improves(tolerance, current, proposed) -> tuple[bool, float]:
    """Return (improves?, relative change) given the user's objective."""
    if tolerance == "low":
        # variance: lower is better
        cur_var = current["volatility"] ** 2
        prop_var = proposed["volatility"] ** 2
        if cur_var <= 0:
            return False, 0.0
        rel = (cur_var - prop_var) / cur_var
        return prop_var < cur_var, rel
    # max-Sharpe
    if current["sharpe"] <= 0:
        return proposed["sharpe"] > current["sharpe"], 0.0
    rel = (proposed["sharpe"] - current["sharpe"]) / abs(current["sharpe"])
    return proposed["sharpe"] > current["sharpe"], rel


def recommend(ticker: str, risk_tolerance: str, holdings: dict,
              budget: float | None = None) -> dict:
    """Main entry point.

    Args:
        ticker: proposed ticker
        risk_tolerance: 'low' | 'medium' | 'high'
        holdings: {ticker: shares}
        budget: optional cash on hand (in dollars). If set, the recommended
            position can never cost more than this. None = no budget constraint.

    Returns dict suitable for the dashboard / notebook.
    """
    ticker = ticker.upper()
    holdings = {t.upper(): s for t, s in holdings.items()}

    if not holdings:
        raise ValueError("holdings cannot be empty")

    bad = []
    for t in list(holdings.keys()) + [ticker]:
        try:
            d.validate_ticker(t)
        except ValueError:
            bad.append(t)
    if bad:
        raise ValueError(
            f"No Yahoo Finance data for: {', '.join(bad)}. "
            f"Check spelling or remove delisted tickers."
        )

    current_weights = d.shares_to_weights(holdings)
    current_value = sum(d.get_current_price(t) * s for t, s in holdings.items())

    # 1. Standalone metrics + hard veto
    new_metrics = m.stock_metrics(ticker)
    veto_result = qg.veto(new_metrics)

    # 2. Build universe inputs
    universe = list(current_weights.keys()) + ([ticker] if ticker not in current_weights else [])
    sector_map = m.sectors(universe)
    betas = m.beta_vector(universe).to_dict()
    mu = m.expected_returns_vector(universe)
    cov = m.covariance_matrix(universe)
    rf_annual = new_metrics["rf_annual"]

    # 3. Correlations (still useful for explanation regardless of decision)
    rets = m.returns_matrix(universe)
    corr_matrix = rets.corr()
    corr = corr_matrix[ticker].drop(ticker).to_dict() if ticker in corr_matrix.columns else {}

    # 4. Current portfolio stats
    cur_w = pd.Series(current_weights)
    cur_mu = mu.reindex(cur_w.index)
    cur_cov = cov.reindex(index=cur_w.index, columns=cur_w.index)
    cur_stats = m.portfolio_stats(cur_w, cur_mu, cur_cov, rf_annual)
    cur_beta = sum(current_weights[t] * betas[t] for t in current_weights)

    existing_warnings = g.existing_violations(
        current_weights, sector_map, betas, risk_tolerance,
    )

    new_ticker_price = d.get_current_price(ticker)

    # Budget constraint -> max allowed weight
    if budget is not None:
        if budget < 0:
            raise ValueError("budget must be non-negative")
        if budget == 0:
            budget_max_w = 0.0
        else:
            budget_max_w = budget / (current_value + budget)
    else:
        budget_max_w = None

    base_payload = {
        "ticker": ticker,
        "risk_tolerance": risk_tolerance,
        "veto": veto_result,
        "new_ticker_metrics": new_metrics,
        "new_ticker_price": new_ticker_price,
        "current_weights": current_weights,
        "current_stats": {**cur_stats, "beta": cur_beta},
        "current_value": current_value,
        "budget": budget,
        "correlations": corr,
        "correlation_matrix": corr_matrix,
        "sector_map": sector_map,
        "existing_warnings": existing_warnings,
        "universe_metrics": {t: m.stock_metrics(t) for t in universe},
        # Optimizer inputs — exposed so analytics layers can introspect
        "mu": mu,
        "cov": cov,
        "betas": betas,
        "rf_annual": rf_annual,
        "budget_max_w": budget_max_w,
    }

    # ---- Exit path 1: hard veto ----
    if veto_result["vetoed"]:
        return {
            **base_payload,
            "recommendation": "PASS",
            "pass_reason": "veto",
            "weight": 0.0,
            "proposed_weights": current_weights,
            "proposed_stats": {**cur_stats, "beta": cur_beta},
            "guardrails_fired": [],
            "objective_improvement": 0.0,
        }

    # 5. Solve for new position size
    w_new, w_new_unc = _new_position_size(
        ticker, current_weights, mu, cov, sector_map, betas, risk_tolerance, rf_annual,
        budget_max_w=budget_max_w,
    )

    proposed_weights = {t: (1 - w_new) * w for t, w in current_weights.items()}
    proposed_weights[ticker] = proposed_weights.get(ticker, 0.0) + w_new

    unc_weights = {t: (1 - w_new_unc) * w for t, w in current_weights.items()}
    unc_weights[ticker] = unc_weights.get(ticker, 0.0) + w_new_unc

    prop_w = pd.Series(proposed_weights)
    prop_mu = mu.reindex(prop_w.index)
    prop_cov = cov.reindex(index=prop_w.index, columns=prop_w.index)
    prop_stats = m.portfolio_stats(prop_w, prop_mu, prop_cov, rf_annual)
    prop_beta = sum(proposed_weights[t] * betas[t] for t in proposed_weights)

    fired = g.fired_for_new_position(
        ticker, w_new, w_new_unc,
        proposed_weights, unc_weights,
        sector_map, betas, risk_tolerance,
    )

    # Budget guardrail: report only when it bound the answer
    if budget is not None and budget_max_w is not None:
        eps = 1e-4
        unc_dollars = current_value * w_new_unc / (1 - w_new_unc) if w_new_unc < 1 else float("inf")
        if w_new_unc > budget_max_w + eps and w_new < w_new_unc - eps:
            fired.append(
                f"budget cap: optimizer wanted to invest ~${unc_dollars:,.0f} "
                f"({w_new_unc*100:.1f}%) in {ticker}, but your ${budget:,.0f} "
                f"cash budget limits the position to ~${budget:,.0f} "
                f"({budget_max_w*100:.1f}%)"
            )

    improves, rel_change = _objective_improves(
        risk_tolerance, cur_stats, prop_stats,
    )

    # Convert weight to dollar amount and share count
    if w_new < 1.0:
        dollars_to_buy = current_value * w_new / (1.0 - w_new)
    else:
        dollars_to_buy = float("inf")
    # If budget given, never recommend more dollars than budget allows
    if budget is not None:
        dollars_to_buy = min(dollars_to_buy, budget)
    # Fractional shares supported by most modern brokers; 4 decimals matches
    # what brokers like Fidelity / Schwab / Robinhood display.
    shares_to_buy = round(dollars_to_buy / new_ticker_price, 4) if new_ticker_price > 0 else 0.0

    # ---- Exit paths 2-4: trivial position / no improvement / BUY ----
    common = {
        **base_payload,
        "weight": float(w_new),
        "weight_unconstrained": float(w_new_unc),
        "dollars_to_buy": float(dollars_to_buy),
        "shares_to_buy": float(shares_to_buy),
        "proposed_weights": proposed_weights,
        "proposed_stats": {**prop_stats, "beta": prop_beta},
        "guardrails_fired": fired,
        "objective_improvement": float(rel_change),
    }

    if w_new < MIN_POSITION:
        return {**common, "recommendation": "PASS", "pass_reason": "trivial_position"}
    if dollars_to_buy < 1.0:
        return {**common, "recommendation": "PASS", "pass_reason": "insufficient_budget"}
    if not improves:
        return {**common, "recommendation": "PASS", "pass_reason": "no_improvement"}

    return {**common, "recommendation": "BUY", "pass_reason": None}
