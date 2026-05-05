"""Hard veto layer.

This module is intentionally narrow. It does NOT decide buy/pass — that's the
optimizer's job, downstream. It only catches stocks that are fundamentally
weak enough that we refuse to consider them no matter how they would fit a
portfolio.

The decision rule (whether the trade improves Sharpe / reduces variance) lives
in recommend.py and is grounded in the actual objective the user cares about.
"""


def veto(m: dict) -> dict:
    """Hard fundamental veto. Returns dict with `vetoed`, `reasons`, `narrative`.

    `m` is the dict returned by metrics.stock_metrics().

    `reasons` are veto-causing facts (only populated if vetoed).
    `narrative` is a list of plain-English sentences describing the
        stock's standalone fundamentals — used in the explanation regardless
        of veto outcome.
    """
    alpha = m["alpha"]
    surprises = m["surprises"]

    veto_reasons = []
    narrative = []

    # Build narrative (always)
    if alpha > 0.05:
        narrative.append(
            f"strong alpha of {alpha*100:.1f}% after controlling for market and "
            f"sector factors suggests genuine stock-specific outperformance"
        )
    elif alpha > 0.02:
        narrative.append(
            f"modest alpha of {alpha*100:.1f}% indicates slight outperformance "
            f"after accounting for systematic risk"
        )
    elif alpha > -0.02:
        narrative.append(
            f"alpha of {alpha*100:.1f}% is roughly in line with risk-adjusted "
            f"expectations"
        )
    elif alpha > -0.05:
        narrative.append(
            f"negative alpha of {alpha*100:.1f}% indicates mild underperformance "
            f"of risk-adjusted expectations"
        )
    else:
        narrative.append(
            f"strongly negative alpha of {alpha*100:.1f}% indicates persistent "
            f"underperformance of risk-adjusted expectations"
        )

    if surprises:
        positive = sum(1 for s in surprises if s > 0)
        n = len(surprises)
        if positive == n:
            narrative.append(
                f"beat earnings estimates in all {n} recent quarters, suggesting "
                f"the market is consistently underestimating this company"
            )
        elif positive >= n * 0.75:
            narrative.append(
                f"beat earnings estimates in {positive} of {n} recent quarters, "
                f"indicating reasonable execution"
            )
        elif positive == 0:
            narrative.append(
                f"missed earnings estimates in all {n} recent quarters, "
                f"signaling severe execution risk"
            )
        elif positive <= n * 0.5:
            narrative.append(
                f"missed earnings estimates in {n - positive} of {n} recent "
                f"quarters, signaling execution risk"
            )
    else:
        narrative.append(
            "earnings surprise data unavailable, forward-looking signal omitted"
        )

    # Veto rules (narrow, fire only on clearly bad fundamentals)
    if alpha < -0.05:
        veto_reasons.append(
            f"alpha of {alpha*100:.1f}% is below the -5% hard floor — the stock "
            f"has persistently and substantially underperformed its risk-adjusted "
            f"expectations"
        )
    if surprises:
        positive = sum(1 for s in surprises if s > 0)
        n = len(surprises)
        if positive == 0:
            veto_reasons.append(
                f"missed earnings estimates in all {n} recent quarters — "
                f"forward-looking signal is uniformly negative"
            )
        if alpha < -0.02 and positive <= n * 0.5:
            veto_reasons.append(
                f"alpha is negative ({alpha*100:.1f}%) and earnings missed in "
                f"half or more of recent quarters — both backward and "
                f"forward-looking signals point down"
            )

    return {
        "vetoed": len(veto_reasons) > 0,
        "reasons": veto_reasons,
        "narrative": narrative,
    }
