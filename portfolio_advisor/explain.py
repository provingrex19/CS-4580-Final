"""Three-level plain-English explanation generator.

Consumes the dict produced by recommend.recommend() and returns:
    {
        "headline":   one-line buy/pass + size
        "standalone": narrative on the stock's standalone fundamentals
        "fit":        how the portfolio's objective changes
        "sizing":     why this size, or why not
        "full":       all of the above stitched together
    }

Decision rule lives in recommend.py. This module only reports it.
"""


def _pct(x):
    return f"{x*100:.1f}%"


def _level1_standalone(result: dict) -> str:
    m = result["new_ticker_metrics"]
    veto = result["veto"]
    parts = [f"{m['ticker']} is a {m['cap_label']} cap {m['sector']} company."]
    parts.extend(s.capitalize() + "." for s in veto["narrative"])
    if veto["vetoed"]:
        parts.append("This triggers the hard veto:")
        parts.extend(f"- {r}" for r in veto["reasons"])
        parts.append(
            "We do not consider this stock for purchase regardless of how it "
            "would fit your portfolio."
        )
    return " ".join(parts)


def _level2_fit(result: dict) -> str:
    if result["veto"]["vetoed"]:
        return ""

    pass_reason = result.get("pass_reason")
    ticker = result["ticker"]
    tolerance = result["risk_tolerance"]
    target = "lower variance" if tolerance == "low" else "a higher Sharpe ratio"

    link = (
        " [See more about how this conclusion was reached]"
        "(#how-this-conclusion-was-reached)."
    )

    if pass_reason == "trivial_position":
        return (
            f"The optimizer evaluated different position sizes for {ticker} and "
            f"found that no allocation produces {target} for your portfolio. "
            f"At any meaningful weight, the trade-off between {ticker}'s expected "
            f"return, volatility, and correlation with your existing holdings "
            f"makes the portfolio worse off — so the recommended position is "
            f"effectively zero." + link
        )
    if pass_reason == "no_improvement":
        return (
            f"The optimizer's best position size for {ticker} does not produce "
            f"{target}. Adding it would not help your portfolio." + link
        )
    if pass_reason == "insufficient_budget":
        return ""

    cur = result["current_stats"]
    prop = result["proposed_stats"]
    sector_map = result.get("sector_map", {})
    sector = sector_map.get(ticker, "Unknown")

    cur_w = result["current_weights"]
    prop_w = result["proposed_weights"]
    cur_sector_exp = sum(w for t, w in cur_w.items() if sector_map.get(t) == sector)
    prop_sector_exp = sum(w for t, w in prop_w.items() if sector_map.get(t) == sector)

    corrs = result.get("correlations", {})
    avg_corr = sum(corrs.values()) / len(corrs) if corrs else 0.0
    most_corr = max(corrs.items(), key=lambda kv: kv[1]) if corrs else None
    least_corr = min(corrs.items(), key=lambda kv: kv[1]) if corrs else None

    parts = []

    # Headline of the trade: what the user actually cares about
    rel = result.get("objective_improvement", 0.0)
    if tolerance == "low":
        parts.append(
            f"Adding {ticker} would change portfolio volatility from "
            f"{_pct(cur['volatility'])} to {_pct(prop['volatility'])} "
            f"(variance change: {_pct(rel)}). Lower is better at low risk tolerance."
        )
    else:
        parts.append(
            f"Adding {ticker} would change portfolio Sharpe from {cur['sharpe']:.2f} "
            f"to {prop['sharpe']:.2f}. "
        )

    parts.append(
        f"Portfolio beta moves from {cur['beta']:.2f} to {prop['beta']:.2f}; "
        f"{sector} exposure from {_pct(cur_sector_exp)} to {_pct(prop_sector_exp)}."
    )
    if corrs:
        parts.append(
            f"Average correlation with existing holdings is {avg_corr:.2f}; "
            f"highest with {most_corr[0]} ({most_corr[1]:.2f}), lowest with "
            f"{least_corr[0]} ({least_corr[1]:.2f})."
        )
        if avg_corr < 0.3:
            parts.append("This is a meaningfully diversifying addition.")
        elif avg_corr > 0.7:
            parts.append(
                "This is highly correlated with what you already own, so the "
                "diversification benefit is limited."
            )
    parts.append(
        "[See more about how this conclusion was reached]"
        "(#how-this-conclusion-was-reached)."
    )
    return " ".join(parts)


def _level3_sizing(result: dict) -> str:
    pass_reason = result.get("pass_reason")
    ticker = result["ticker"]
    tolerance = result["risk_tolerance"]
    objective = "minimum-variance" if tolerance == "low" else "max-Sharpe"
    budget = result.get("budget")

    if pass_reason == "veto":
        return "No position recommended (vetoed at the fundamental level)."

    w = result["weight"]
    w_unc = result.get("weight_unconstrained", w)
    fired = result.get("guardrails_fired", [])

    if pass_reason == "trivial_position":
        msg = (
            f"The {objective} optimizer would only allocate {_pct(w)} to {ticker} — "
            f"a trade smaller than 0.5% is not material. Recommendation: pass."
        )
        if budget is not None:
            msg += f" (Cash budget: ${budget:,.0f}.)"
        return msg
    if pass_reason == "insufficient_budget":
        price = result.get("new_ticker_price", 0.0)
        return (
            f"Your ${budget:,.0f} cash budget is too small for a meaningful "
            f"position in {ticker} (current price ${price:,.2f}). "
            f"Recommendation: pass."
        )
    if pass_reason == "no_improvement":
        target = "lower variance" if tolerance == "low" else "higher Sharpe"
        return (
            f"The {objective} optimizer's best position size for {ticker} ({_pct(w)}) "
            f"does not produce {target} for the portfolio. Recommendation: pass."
        )

    parts = [f"The {objective} optimizer suggests a {_pct(w)} position in {ticker}."]
    if fired:
        parts.append(
            f"Without guardrails it would have suggested {_pct(w_unc)}; "
            f"risk rules bound the answer. "
            f"[See notes](#guardrails-that-bound-the-recommendation)."
        )
    else:
        parts.append("No guardrails were binding; this is the unconstrained optimum.")

    warnings = result.get("existing_warnings", [])
    if warnings:
        parts.append(
            "Note: your existing portfolio already breaches some guidelines. "
            "[See notes](#notes-about-your-existing-portfolio)."
        )
    return " ".join(parts)


def explain(result: dict) -> dict:
    if result["recommendation"] == "BUY":
        shares = result.get("shares_to_buy", 0.0)
        dollars = result.get("dollars_to_buy", 0.0)
        shares_display = round(shares, 1)
        share_word = "share" if abs(shares_display - 1.0) < 1e-6 else "shares"
        ticker_name = result["ticker"]
        # Escape $ to avoid markdown math-mode rendering in Streamlit
        headline = (
            f"BUY ≈\\${dollars:,.0f} of {ticker_name} (≈{shares_display:,.1f} {share_word}). "
            f"{ticker_name} will represent {_pct(result['weight'])} of your "
            f"proposed portfolio."
        )
    else:
        reason = result.get("pass_reason")
        suffix = {
            "veto": "fundamentally weak",
            "trivial_position": "no material position warranted",
            "no_improvement": "would not improve your portfolio",
            "insufficient_budget": "budget too small for a single share",
        }.get(reason, "")
        headline = f"PASS on {result['ticker']}"
        if suffix:
            headline += f" — {suffix}"
        headline += f" ({result['risk_tolerance']} risk tolerance)"

    standalone = _level1_standalone(result)
    fit = _level2_fit(result)
    sizing = _level3_sizing(result)

    full = "\n\n".join(p for p in [
        f"**Recommendation: {headline}**",
        f"**1. Standalone fundamentals.** {standalone}",
        f"**2. Effect on portfolio.** {fit}" if fit else "",
        f"**3. Why this size.** {sizing}",
    ] if p)

    return {
        "headline": headline,
        "standalone": standalone,
        "fit": fit,
        "sizing": sizing,
        "full": full,
    }
