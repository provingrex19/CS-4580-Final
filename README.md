# Portfolio-Aware Stock Evaluation & Position Sizing

CS 4580 Final Project — Arya Bhushan (ab3563)

An automated decision system that evaluates a stock **in the context of an investor's existing portfolio** and recommends both whether to buy and how much. Builds on HW2's per-stock `invest()` analysis with mean-variance optimization, risk-tolerance-scaled guardrails, and a three-level explanation layer.

## What it does

Given:
- a proposed `ticker`
- a `risk_tolerance` ∈ {`low`, `medium`, `high`}
- current `holdings` as `{ticker: shares}`

it returns:
- a headline recommendation (`BUY X%` or `PASS`)
- a three-level plain-English explanation
- before/after portfolio analytics (expected return, volatility, Sharpe, beta)
- sector exposure, correlations, efficient frontier, guardrails fired

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running

**Dashboard (recommended):**
```bash
streamlit run app.py
```
Set holdings, ticker, and risk tolerance in the sidebar, then click *Analyze*.

**Notebook (graded artifact):**
```bash
jupyter notebook hw6.ipynb
```
Includes two worked examples (medium-vs-low risk tolerance on the same trade).

**Programmatic:**
```python
import portfolio_advisor as pa

result = pa.recommend('NVDA', 'medium', {'AAPL': 10, 'JPM': 5, 'XOM': 8})
explanation = pa.explain(result)
print(explanation['full'])
```

## How the decision is made

The system separates two jobs that are easy to conflate:

- **Hard veto:** "is this stock fundamentally bad enough that we shouldn't even consider it?" A narrow filter using HW2's alpha and earnings signals.
- **The decision itself:** "does adding this stock actually improve my portfolio's objective?" This is the optimizer's job, grounded in the user's actual portfolio.

The pipeline:

1. **Convert shares to weights** using current prices.
2. **Hard veto** on the proposed ticker if any of:
    - Alpha < −5% (clearly negative on the primary signal)
    - Alpha < −2% AND missed > 50% of recent quarters (auto-sell)
    - Missed all 4 of the last 4 quarters
   If vetoed → `PASS` immediately.
3. **Build optimizer inputs** for the universe (existing + new ticker): CAPM expected returns, sample covariance over 10 years of monthly returns, betas, sector map.
4. **Optimize** for `w_new` under the 1-D framing — existing holdings keep their relative proportions, so the only free variable is the new position size.
    - Objective: **min-variance** for `low`, **max-Sharpe** for `medium`/`high`.
    - Constraints (re-solved, never post-hoc clipped):

      | Tolerance | Max position | Max sector | Beta cap |
      |-----------|-------------:|-----------:|---------:|
      | low       | 10%          | 25%        | 0.9      |
      | medium    | 15%          | 30%        | 1.2      |
      | high      | 25%          | 40%        | 1.5      |

5. **Decide** based on whether the trade actually helps:
    - `w_new` < 0.5% → `PASS` (no material position warranted)
    - Objective doesn't improve → `PASS` (trade doesn't help your portfolio)
    - Otherwise → `BUY` at the recommended weight
6. **Explain** at three levels: standalone fundamentals (narrative), effect on portfolio (the headline number — "Sharpe goes from X to Y"), and why this size (optimizer's choice or which guardrails bound it).

## Module layout

```
portfolio_advisor/
├── data.py          # yfinance fetchers with LRU cache
├── metrics.py       # CAPM expected return, beta, alpha, Sharpe, covariance
├── quality_gate.py  # narrow hard-veto layer (HW2 alpha + earnings)
├── optimizer.py     # min-var / max-Sharpe under guardrails (SLSQP)
├── guardrails.py    # tolerance-scaled caps + which-rules-fired logic
├── recommend.py     # decision flow: veto → optimize → does it improve?
└── explain.py       # 3-level plain-English explanation
app.py               # Streamlit dashboard
hw6.ipynb            # graded notebook with two worked examples
```

The dashboard and notebook share the same `recommend()` / `explain()` API — no logic is duplicated in the UI.

## How explainability works

Every recommendation has three parts:

1. **Standalone fundamentals (narrative).** Reports the stock's HW2 alpha and earnings surprise as context. For vetoed stocks, this layer says explicitly *why* the veto fired and that no portfolio-fit analysis follows.
2. **Effect on portfolio (the headline).** The number the user actually cares about: change in Sharpe (medium/high tolerance) or change in volatility (low). Plus sector exposure change, beta change, and average correlation with existing holdings.
3. **Why this size.** Either the optimizer's unconstrained optimum, or which guardrails bound it (with the unconstrained alternative shown).

A separate "existing warnings" channel surfaces pre-existing portfolio breaches (e.g. a current holding already over the per-position cap). These don't change the recommendation but are flagged so the user knows.

## Data sources

All market data comes from `yfinance`:
- 10 years of monthly returns for the stock, S&P 500 (`^GSPC`), and the matching sector ETF
- 13-week T-bill yield (`^IRX`) for the risk-free rate
- `Ticker.info` for sector, market cap, dividend yield
- `earnings_history` for the last 4 quarterly surprises

Fetched data is cached via `functools.lru_cache` so the dashboard stays responsive across interactions in the same Python process.

## Limitations

- **Survivorship bias:** historical returns only include surviving tickers. Alpha estimates skew optimistic.
- **Stale info:** `yfinance` `info` can lag. The system cannot detect a ticker that has been reclassified.
- **Existing holdings are fixed.** The framing keeps the user's existing portfolio in proportion — it does *not* re-optimize their whole book. A more aggressive system would do both and show them as alternatives.
- **CAPM expected returns** are coarse. They ignore size, value, momentum, and quality factors. Fine for ranking; less reliable as point forecasts.
- **No transaction costs or taxes.** A real portfolio adjustment would price these in.

## AI usage

Claude Code was used to scaffold module structure, write boilerplate (Streamlit chrome, plot wiring), and clarify yfinance and SLSQP usage. The decision framing — leaving existing holdings in proportion, the three-level explanation, the way guardrails are reported as binding-vs-pre-existing — is mine, carried over from the proposal. The HW2 quality gate is reused directly.
