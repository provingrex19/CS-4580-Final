"""Risk-tolerance-scaled portfolio guardrails."""

GUARDRAILS = {
    "low": {
        "max_position": 0.10,
        "max_sector":   0.25,
        "beta_cap":     0.9,
    },
    "medium": {
        "max_position": 0.15,
        "max_sector":   0.30,
        "beta_cap":     1.2,
    },
    "high": {
        "max_position": 0.25,
        "max_sector":   0.40,
        "beta_cap":     1.5,
    },
}


def get(tolerance: str) -> dict:
    if tolerance not in GUARDRAILS:
        raise ValueError(f"tolerance must be one of {list(GUARDRAILS)}")
    return GUARDRAILS[tolerance]


def fired_for_new_position(new_ticker, w_new, w_new_unconstrained,
                           proposed_weights, unconstrained_proposed_weights,
                           sector_map, betas, tolerance) -> list:
    """Report which guardrails actually bound the new ticker's size.

    A rule fires only if the unconstrained answer for w_new would have
    violated it. Existing holdings are not optimization variables, so we do
    not flag them as "capped" — those are reported separately as portfolio
    warnings.
    """
    rules = get(tolerance)
    msgs = []
    eps = 1e-4

    # 1. Position cap on the new ticker itself
    if w_new_unconstrained > rules["max_position"] + eps and w_new < w_new_unconstrained - eps:
        msgs.append(
            f"position cap: optimizer wanted {w_new_unconstrained*100:.1f}% in "
            f"{new_ticker}, but {tolerance}-risk-tolerance limits any single "
            f"holding to {rules['max_position']*100:.0f}%"
        )

    # 2. Sector cap
    new_sector = sector_map.get(new_ticker, "Unknown")
    unc_sector_exp = sum(
        w for t, w in unconstrained_proposed_weights.items()
        if sector_map.get(t) == new_sector
    )
    cur_sector_exp = sum(
        w for t, w in proposed_weights.items()
        if sector_map.get(t) == new_sector
    )
    if unc_sector_exp > rules["max_sector"] + eps and cur_sector_exp < unc_sector_exp - eps:
        msgs.append(
            f"sector cap: adding the optimizer's preferred {new_ticker} position "
            f"would have pushed {new_sector} exposure to "
            f"{unc_sector_exp*100:.1f}%, exceeding the "
            f"{rules['max_sector']*100:.0f}% sector limit"
        )

    # 3. Beta cap
    unc_beta = sum(
        unconstrained_proposed_weights.get(t, 0.0) * betas.get(t, 0.0)
        for t in unconstrained_proposed_weights
    )
    actual_beta = sum(
        proposed_weights.get(t, 0.0) * betas.get(t, 0.0)
        for t in proposed_weights
    )
    if unc_beta > rules["beta_cap"] + 1e-3 and actual_beta < unc_beta - 1e-3:
        msgs.append(
            f"beta cap: optimizer's preferred allocation would have raised "
            f"portfolio beta to {unc_beta:.2f}, above the {rules['beta_cap']:.1f} "
            f"limit for {tolerance} risk tolerance"
        )

    return msgs


def existing_violations(weights: dict, sector_map: dict, betas: dict, tolerance: str) -> list:
    """Flag pre-existing portfolio issues unrelated to the new ticker.

    These do not affect the recommendation but are surfaced to the user.
    """
    rules = get(tolerance)
    msgs = []
    eps = 1e-4

    for t, w in weights.items():
        if w > rules["max_position"] + eps:
            msgs.append(
                f"{t} is {w*100:.1f}% of your portfolio, above the "
                f"{rules['max_position']*100:.0f}% per-position guideline for "
                f"{tolerance} risk tolerance"
            )

    sector_exp = {}
    for t, w in weights.items():
        s = sector_map.get(t, "Unknown")
        sector_exp[s] = sector_exp.get(s, 0.0) + w
    for s, w in sector_exp.items():
        if w > rules["max_sector"] + eps:
            msgs.append(
                f"{s} is {w*100:.1f}% of your portfolio, above the "
                f"{rules['max_sector']*100:.0f}% sector guideline"
            )

    portfolio_beta = sum(weights[t] * betas.get(t, 0.0) for t in weights)
    if portfolio_beta > rules["beta_cap"] + 1e-3:
        msgs.append(
            f"your current portfolio beta of {portfolio_beta:.2f} is above the "
            f"{rules['beta_cap']:.1f} guideline for {tolerance} risk tolerance"
        )

    return msgs
