# How this conclusion was reached — narrative draft

Working document for the "How this conclusion was reached" section that's
linked from section 2 of the explanation. We'll iterate here before wiring
the final version into `app.py`.

Goals for this section:

- Static (same content for every run)
- Narrative, not formula-heavy (the math expander at the bottom of the page
  has the formulas)
- Walk a curious reader from "you clicked Analyze" to "here's why the system
  said what it said"
- ~5–7 paragraphs, scannable

---

## Current draft (clinical)

The recommendation displayed at the top of the page is produced by a
five-step procedure described below.

**Step 1: Construct the weight vector.**
The user's holdings are supplied as share counts. The system retrieves
current prices, computes the dollar value of each holding, and normalizes
the resulting values so that they sum to one. The portfolio is represented
from this point forward as a vector of weights $w \in [0,1]^n$. This
representation makes positions of different dollar magnitudes directly
comparable.

**Step 2: Apply the fundamental veto.**
The proposed ticker is screened against a narrow set of fundamental
exclusion criteria through the same logic as Homework 2. The screen only rejects securities that exhibit strongly
negative alpha against market and sector benchmarks, or sustained earnings
underperformance, or both. The veto is intentionally narrow as it is
intended to exclude only those securities whose standalone fundamentals are
clearly impaired. If the veto fires, the system terminates with a `PASS`
recommendation and the portfolio analysis is not performed.

**Step 3: Estimate the inputs to the optimizer.**
For each ticker in the universe (existing holdings together with the
proposed ticker), the system retrieves ten years of monthly returns for
the security, the S&P 500, the corresponding sector ETF, and the
13-week Treasury yield. The expected return of each ticker is then
estimated via the Capital Asset Pricing Model:

$$
\mathbb{E}[R_i] = R_f + \beta_i \, (R_m - R_f)
$$

where $R_f$ is the (annualized) risk-free rate, $R_m$ is the expected
market return, and $\beta_i$ is the slope coefficient from a single-factor
regression of the security's monthly excess returns on the market's. The
covariance structure of the universe is estimated as the annualized sample
covariance of the same monthly return series, $\Sigma = 12 \cdot
\mathrm{cov}(R)$. The expected-return vector $\mu$ and covariance matrix
$\Sigma$ together constitute the inputs to the optimization step.

**Step 4: Solve for the position size.**
The system imposes the structural assumption that the user's existing
holdings retain their relative proportions. Let $w_i^{\text{cur}}$ denote
holding $i$'s current weight in the existing portfolio. Under the
proportionality assumption, the proposed weight vector is fully determined
by a single free variable $w_{\text{new}} \in [0, w_{\max}]$:

$$
w_i = (1 - w_{\text{new}}) \cdot w_i^{\text{cur}}, \quad
w_{\text{new ticker}} = w_{\text{new}}.
$$

The optimization therefore reduces to a one-dimensional search. The
objective is portfolio variance under low risk tolerance and the Sharpe
ratio under medium or high risk tolerance:

$$
\min_{w_{\text{new}}} \; w^\top \Sigma w
\qquad \text{or} \qquad
\max_{w_{\text{new}}} \; \frac{w^\top \mu - R_f}{\sqrt{w^\top \Sigma w}}.
$$

In addition to long-only ($w_i \geq 0$) and full-investment
($\sum_i w_i = 1$) requirements, the optimization is subject to four
constraints, each of which scales with risk tolerance: a per-position cap
($w_i \leq c_{\text{pos}}$), a per-sector cap
($\sum_{i \in S} w_i \leq c_{\text{sec}}$ for each sector $S$), a
portfolio-beta cap ($\sum_i w_i \beta_i \leq c_{\beta}$), and an optional
cash-budget cap ($w_{\text{new}} \leq B / (V + B)$ where $B$ is the
supplied budget and $V$ the current portfolio value). All constraints are
encoded directly into the optimization problem and the system re-solves
to obtain the constrained optimum; post-hoc clipping is not used.

**Step 5: Apply the decision rule.**
The recommendation is `BUY` if and only if (i) the proposed ticker did not
trip the veto, (ii) the constrained optimum satisfies
$w_{\text{new}} \geq 0.005$, (iii) the resulting trade costs at least one
dollar, and (iv) the relevant objective strictly improves relative to the
current portfolio. If any of these conditions fail, the system returns
`PASS` together with a categorical reason (`veto`, `trivial_position`,
`insufficient_budget`, or `no_improvement`).

---
