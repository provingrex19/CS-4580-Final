CS 4580 – Final Project
Portfolio-Aware Stock Evaluation & Position Sizing

Names: Arya Bhushan and Shaunak Pandey

**LIVE DASHBOARD LINK:** https://cs-4580-final-g4k2vgbaysyjwvb7inb6gm.streamlit.app/

To run the dashboard locally instead:

```bash
git clone https://github.com/provingrex19/CS-4580-Final.git
cd CS-4580-Final
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The local dashboard opens at `http://localhost:8501` and is identical to
the deployed version. (Activation command above is for macOS / Linux;
on Windows use `.venv\Scripts\activate` instead.)

## Files Submitted

- **README.md** (this file) — describes the program and explains the logic
- **portfolio_advisor/** — Python package with all the system's logic. Modules:
  - `data.py` — yfinance fetchers with LRU caching
  - `metrics.py` — CAPM expected return, beta, alpha, Sharpe, covariance
  - `quality_gate.py` — narrow fundamental-veto layer (HW2 alpha + earnings)
  - `optimizer.py` — min-var / max-Sharpe under guardrails (SLSQP)
  - `guardrails.py` — tolerance-scaled caps, "which rule fired" logic
  - `analytics.py` — sensitivity curve, risk-contribution decomposition
  - `recommend.py` — top-level decision flow
  - `explain.py` — three-level plain-English explanation generator
- **app.py** — Streamlit dashboard. Wraps the same `recommend()` / `explain()` API in an interactive UI with visuals such as correlation heatmap, a position-size sensitivity curve, and a risk-contribution chart.
- **sample_report.pdf** — a static example run. The dashboard's output for adding NVDA to a diversified 11-stock portfolio at medium risk tolerance.

## Overview

This project implements `recommend(ticker, risk_tolerance, holdings, budget=None)`,
which takes a proposed stock ticker, a risk tolerance level (`low`, `medium`,
or `high`), an existing portfolio of holdings, and optionally a cash budget,
and returns either a `BUY` recommendation with a specific position size or a
`PASS` along with an explanation. The system is designed to answer a single
question: **"Given my current portfolio, is this a good stock to add right
now, and how much should I buy?"**

The recommendation is driven by mean-variance portfolio optimization. The
system pulls 10 years of monthly returns for the proposed ticker and every
existing holding, estimates expected returns via the Capital Asset Pricing
Model and a sample covariance matrix, and solves for the position size that
either minimizes portfolio variance (low tolerance) or maximizes the Sharpe
ratio (medium or high). Tolerance-scaled risk limits are enforced as
constraints in the optimization to deal with mean-variance optimization's susceptibility to extreme weights arising from noisy data. A narrow fundamental-veto filter rejects
clearly weak stocks before they reach the optimizer.

Every recommendation comes with a structured three-part explanation: the
stock's standalone fundamentals, the trade's effect on the portfolio, and the
rationale behind the chosen position size. The same logic is exposed both
through a Python API and through a Streamlit dashboard with interactive
analytics.

## Motivation

Homework 2 asked a single-stock question: given a ticker, should an investor buy, sell,
or hold? The `invest()` function returned an answer based on only the stock's
own alpha, its earnings surprise, etc.
What it never considered was the rest of the investor's portfolio.

That omission matters heavily when considering any security. A high-quality stock can still be a poor addition if it does not complement the existing portfolio.
If you already hold 40% in tech and the recommended buy is another
high-beta tech stock you are
amplifying concentration and risk. The reverse is also true. A stock with mediocre
standalone metrics can be a genuinely good addition if it has low
correlation with what you already own, helping reduce portfolio risk. This forms the basis of Harry Markowitz's modern portfolio theory.

A successful investor therefore, should not only ask _"is this stock good?"_ but also _"is this
stock good for **my** portfolio?"_ We try to help answer that question in this project.

## Theoretical Foundation: Mean-Variance Optimization

Modern Portfolio Theory (MPT), introduced by Harry Markowitz, formalizes the risk-return relationship of a portfolio. If $w$ is a vector of portfolio weights, $\mu$ a vector of expected
returns, and $\Sigma$ the covariance matrix of returns, then the
portfolio's expected return is $w^\top \mu$ and its variance is
$w^\top \Sigma w$. The off-diagonal entries of $\Sigma$ are what matter
for diversification: a stock that moves out of sync with the rest of
your portfolio reduces variance more than one that moves with it, even
if both have identical standalone characteristics. HW2 had no covariance
matrix and so could never see this.

MPT's standard problem is to find the weights that minimize portfolio
variance for a given expected return, or maximize expected return for a
given variance. This system uses two specific cases of it, selected by
the user's risk tolerance:

- For **low** tolerance, the system minimizes variance:
  $\min_w w^\top \Sigma w$. Expected return is not in the objective.
- For **medium or high** tolerance, the system maximizes the Sharpe ratio:
  $\max_w (w^\top \mu - R_f) / \sqrt{w^\top \Sigma w}$. The Sharpe ratio
  is excess return per unit of volatility, so maximizing it asks the
  optimizer to take more risk only when it buys proportionally more
  return.

In this project, we run both with long-only and full-investment constraints: weights are
nonnegative ($w_i \geq 0$) and sum to one ($\sum_i w_i = 1$). Additional
risk-limit constraints (position cap, sector cap, portfolio beta cap)
are imposed at the user's risk tolerance level and are covered in
the next few sections.

## Inputs to the Optimizer

The optimizer needs two things: a vector of expected returns $\mu$ and a
covariance matrix $\Sigma$. Both are estimated from 10 years of monthly
returns for the proposed ticker plus every
existing holding.

### Expected returns: CAPM

For each ticker $i$, we compute the expected return through the Capital
Asset Pricing Model:

$$
\mathbb{E}[R_i] = R_f + \beta_i \, (R_m - R_f)
$$

where $R_f$ is the annualized risk-free rate (from the 13-week T-bill,
ticker `^IRX`), $R_m$ is the expected return on the market (from the
S&P 500, `^GSPC`), and $\beta_i$ is the slope of a single-factor regression
of stock $i$'s monthly excess returns on the market's. The whole vector
is annualized so the optimizer's outputs (expected return, Sharpe ratio,
volatility) are in interpretable units.

While CAPM is not the only way to estimate expected returns, it forms the basis for rational asset pricing, which we assume holds in the model we build. Future work can incorporate more sophisticated asset pricing models, which continue to be developed heavily in the financial literatue today.

### Covariance: sample covariance, annualized

The covariance matrix is computed directly from the monthly return matrix:

$$
\Sigma = 12 \cdot \mathrm{cov}(R)
$$

The factor of 12 converts monthly covariances to annual ones, matching the
units of $\mu$.

### Alpha and Earnings Surprises from HW2

Although the optimizer itself only sees $\mu$ and $\Sigma$, we use the standalone signals we developed in HW2 signals (multi-factor alpha and earnings-surprise count --- see Arya Bhushan's HW2) to feed into two other parts of the
system: the hard veto, which uses them to reject clearly weak
stocks before the optimizer runs, and the explanation layer,
which uses them to describe the stock's standalone fundamentals to the
user.

## The 1-D Simplification

Standard MPT optimizes over all weights at once. If you ask it about adding
NVDA to a portfolio of ten holdings, it returns an eleven-dimensional
weight vector (the weight of NVDA _and_ the new weight of every existing
holding). In principle that's the right answer since optimal portfolios depend
on every asset jointly. In practice it's not what most investors want to
hear. Telling someone "buy NVDA and also sell 12% of your AAPL and 4% of
your JPM and increase XOM by 6%" is not actionable advice. As in HW2, here we try to tackle the user's
question of "should I add NVDA, and if so how much?" — and the rest of the
portfolio should stay where it is.

This system imposes one extra constraint to honor that framing: existing
holdings retain their _relative_ proportions. If AAPL is currently twice as
large as JPM in the existing portfolio, it stays twice as large after the
new ticker is added. This allows the dollar value of the existing stocks to stay the same and the investor only has to trade the stock they are proposing.

Concretely, let $w^{\text{cur}}$ be the user's current weight vector
(over existing holdings only) and $w_{\text{new}}$ the unknown weight of
the proposed ticker. Under the proportionality constraint, the new
portfolio's weight on each existing holding $i$ is

$$
w_i = (1 - w_{\text{new}}) \cdot w_i^{\text{cur}}
$$

and the proposed ticker takes weight $w_{\text{new}}$. The full weight
vector is now a function of one number. Picking $w_{\text{new}}$
determines everything else. The optimization collapses from
$n$-dimensional to one-dimensional — a search over
$w_{\text{new}} \in [0, w_{\max}]$, where $w_{\max}$ is the smaller of the
position cap and (if the user supplied one) the budget cap (which we discuss further below)

It is important to note that this system produces the optimum _within the slice of
weight-space where existing holdings stay in proportion_. A fully
re-optimized portfolio could in principle achieve a better Sharpe or a
lower variance. The simplification also makes the system path-dependent:
if you run it twice in succession to consider two different new tickers,
the order in which you add them changes the final portfolio. Pure MPT
doesn't have that property.

But, the tradeoff is deliberate because it matches a real-world
constraint where investors have transaction costs, tax considerations, and
psychological commitments to existing positions, and cannot completely rebalance their portfolio every time they invest in a new security.

## Risk-Tolerance-Scaled Guardrails

Pure mean-variance optimization assumes the user's only goal is the
objective function (minimum variance or maximum Sharpe). But real investors can have other constrints as well, including how much they can invest or how much exposure they'd like to have to a certain industry because of other ways they may be exposed to it (through work, other asset class holdings, etc.). In addition, as documented in the literature, mean-variance can be sensitive to small estimation errors in its inputs and recommend extreme positions as a result.

A rational investor understands this, and depending on their risk tolerance, should add guardrails. Our system adds three guardrail constraints to the
optimization, each of which scales with the user's stated risk tolerance:

| Tolerance | Max per position | Max per sector | Portfolio beta cap |
| --------- | ---------------: | -------------: | -----------------: |
| `low`     |              10% |            25% |                0.9 |
| `medium`  |              15% |            30% |                1.2 |
| `high`    |              25% |            40% |                1.5 |

Each guardrail addresses a different failure mode:

- The **per-position cap** ($w_i \leq c_{\text{pos}}$) prevents
  single-stock concentration. The optimizer can be aggressive about
  putting a lot of weight into a single high-Sharpe stock; the cap forces
  the recommendation to spread across multiple holdings.
- The **per-sector cap**
  ($\sum_{i \in S} w_i \leq c_{\text{sec}}$ for each sector $S$) prevents
  sector concentration. Even a well-diversified set of individual tickers
  can fail to be diversified if they are all in the same sector.
- The **portfolio beta cap** ($\sum_i w_i \beta_i \leq c_{\beta}$) bounds
  the portfolio's overall sensitivity to the market. A low-tolerance
  investor wants a portfolio that does not amplify market moves; the cap
  enforces that even if the optimizer would otherwise reach for high-beta
  names to chase Sharpe.

A fourth, optional guardrail, the **cash-budget cap**, limits how much
the system can recommend buying in dollar terms. If the user supplies a
budget $B$ and the existing portfolio is worth $V$, the new ticker's
weight is bounded by $w_{\text{new}} \leq B / (V + B)$. This translates
directly into a tighter upper bound on $w_{\text{new}}$ alongside the
position cap.

All four guardrails are encoded as constraints in the optimization.

## The Decision Rule

HW2 used a single threshold to decide buy/sell/hold: a stock had to clear
a quality score (alpha + earnings surprise) and the client overlay added
or subtracted points. That works for a single-stock decision but maps
poorly onto the portfolio-context question.

The current decision rule is seperated into two jobs:

- **The veto** asks: "is this stock fundamentally bad enough that we
  shouldn't even consider it?" This is a hard floor and exists to keep
  the optimizer from being asked to find a use for a clearly bad
  stock. Note that we intentionally keep this narrow to weed out the worst stocks.
- **The decision** asks: "given the optimizer's recommended position
  size, does adding this stock actually improve the portfolio's
  objective?" (Sharpe ratio for medium / high tolerance or
  variance for low tolerance)

### The veto

The veto fires if one or more of three conditions hold:

- Alpha < −5%.
- Alpha < −2% AND missed earnings in more than half of the last four
  quarters.
- Missed earnings in all four of the last four quarters.

### The decision

If the veto does not fire, the system runs the optimizer and then asks
whether the result is worth executing. The recommendation is `BUY` if
and only if all of the following hold:

1. The portfolio's relevant objective strictly improves. That is, the Sharpe rises
   for medium / high tolerance, or variance falls for low. If the
   optimizer can't find any weight that helps, the answer is `PASS`.
2. The optimizer's chosen weight $w_{\text{new}}$ is at least 0.5% since smaller positions are not material and likely not worth the noise risk.
3. The implied trade costs at least one dollar. (Edge case for very
   small budgets.)

If any of these fail, the system returns `PASS` along with a
categorical reason: `veto`, `trivial_position`, `insufficient_budget`,
or `no_improvement`. The reason determines the language of the
explanation.

### The four exit paths

| Recommendation | Reason                | What happened                                                                       |
| -------------- | --------------------- | ----------------------------------------------------------------------------------- |
| `BUY`          | —                     | Optimizer chose a meaningful weight and the objective improves.                     |
| `PASS`         | `veto`                | Hard veto fired before the optimizer ran.                                           |
| `PASS`         | `trivial_position`    | Optimizer's chosen weight is below 0.5%.                                            |
| `PASS`         | `insufficient_budget` | Budget too small for a meaningful trade.                                            |
| `PASS`         | `no_improvement`      | Optimizer chose a meaningful weight, but it doesn't actually improve the objective. |

## Explainability

Every recommendation comes with a structured three-part explanation.

1. **Standalone fundamentals**

2. **Effect on portfolio**

3. **Why this size**

### The dashboard's analytics panels

The dashboard adds a layer of four visual explanation alongside the prose:

- **Allocation pie chart** (current vs. proposed) visualizes the weights before and after the trade, with sectors as the inner ring and individual tickers as the outer ring.
- **Correlation heatmap** shows the off-diagonal entries
  of $\Sigma$, rescaled to correlations.
- **Position-size sensitivity curve** plots the optimizer's objective
  function (Sharpe or volatility) across all candidate values of
  $w_{\text{new}}$ from 0% to the position cap.
- **Risk contribution** decomposes total portfolio variance into per-
  holding contributions ($w_i (\Sigma w)_i / w^\top \Sigma w$) for both
  the current and proposed portfolios.

### The two warning channels

Apart from the three-level explanation and visuals, the system surfaces two kinds of
flagged information separately:

- **Guardrails that bound the recommendation.** If a guardrail actively
  shaped the answer, it appears here with the unconstrained alternative
  shown.
- **Notes about your existing portfolio.** If the user's _existing_
  holdings already breach a guardrail (e.g. one position is already
  above the per-position cap), it appears here as an informational note.



## Worked Examples

The cases below are two real outputs from the system, picked to span the
different exit paths and to show what the explanations look like in
practice.

### Example 1: NVDA at medium risk tolerance

**Inputs:** ticker = NVDA, risk tolerance = medium, budget = none,
portfolio = default (5 AAPL, 2 MSFT, 5 JPM, 22 BAC, 2 UNH, 35 PFE,
14 KO, 3 HD, 9 XOM, 2 CAT, 8 DUK).

**Recommendation:** BUY ≈$1,468 of NVDA (≈7.4 shares). NVDA will
represent 10.3% of the proposed portfolio.

**Standalone fundamentals.** NVDA is a large-cap technology company.
Strong alpha of 25.7% after controlling for market and sector factors
suggests genuine stock-specific outperformance. Beat earnings estimates
in all 4 recent quarters, suggesting the market is consistently
underestimating this company.

**Effect on portfolio.** Adding NVDA would change portfolio Sharpe from
0.73 to 0.75. Portfolio beta moves from 0.93 to 1.03; technology
exposure from 17.4% to 25.9%. Average correlation with existing
holdings is 0.25, highest with MSFT (0.63), lowest with DUK (−0.06).
This is a meaningfully diversifying addition.

**Why this size.** The max-Sharpe optimizer suggests a 10.3% position in
NVDA. No guardrails were binding; this is the unconstrained optimum.

This case is the textbook good outcome. Strong fundamentals, the
optimizer thinks adding it improves Sharpe, and the recommended size is
inside every guardrail. The user gets a clean answer with no asterisks.

### Example 2: DUK at medium risk tolerance (diversifying despite somewhat weak fundamentals)

**Inputs:** ticker = DUK, risk tolerance = medium, budget = none,
portfolio = a tech-heavy three-stock portfolio (10 AAPL, 5 NVDA, 4 GOOGL).

**Recommendation:** BUY ≈$934 of DUK (≈7.3 shares). DUK will
represent 15.0% of the proposed portfolio.

**Standalone fundamentals.** DUK is a large-cap utilities company.
Alpha of 1.1% is roughly in line with risk-adjusted expectations. Beat
earnings estimates in all four recent quarters.

**Effect on portfolio.** Adding DUK would change portfolio Sharpe from
0.63 to 0.65. Portfolio beta moves from 1.26 to 1.13; utilities exposure
from 0% to 15%. Average correlation with existing holdings is 0.06,
highest with AAPL (0.15), lowest with NVDA (−0.06). This is a
meaningfully diversifying addition.

**Why this size.** The max-Sharpe optimizer suggests a 15.0% position in
DUK. Without guardrails it would have suggested 31.2%, but the
position cap (15%) and sector cap (30%) bound the answer.

## Limitations

The system makes a number of simplifying choices that future work can address:

**CAPM expected returns are coarse.** The single-factor model used here
ignores size, value, momentum, and quality factors that the academic
literature has identified as systematically priced. Future work should investigate the most effective methods for estimating expected returns

**Variance is a Gaussian-implicit risk measure.** Using volatility (or
Sharpe) as the risk metric implicitly assumes that returns are reasonably
well-described by their first two moments. Real returns can have different distributions like  fat tails,
skewness, and regime changes that variance might not capture.

**Hand-picked guardrail thresholds.** The position-cap, sector-cap, and
beta-cap values for each risk tolerance (10%, 25%, 0.9 for low, etc.) are
chosen by hand to be reasonable, but not derived from any optimization or
calibration.

## AI Usage

We used Claude Code for certain parts of this project. Specifically, we used it to
scaffold the Python package structure, write Streamlit and plotting
boilerplate, and wire up the SLSQP optimizer.

However, the conceptual framework is ours, derived from spending time with financial literature on portfolio choice and connecting it to topics and speakers in Automated Decision Systems. In particular, the decision to evaluate stocks in
portfolio context was inspired by the lecture with Professor William Goetzmann. All design choices, from optimal function choice to risk heterogeneity to the explanation mechanism to the visual representation of results was dictated by our research and engagement with the course.  