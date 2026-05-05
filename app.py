"""Portfolio-Aware Stock Evaluation & Position Sizing — Streamlit dashboard."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import portfolio_advisor as pa
from portfolio_advisor import metrics as m, guardrails as g, analytics as an

st.set_page_config(page_title="Portfolio Advisor", layout="wide")

# Tighten top padding on the sidebar only so its inputs sit higher.
st.markdown("""
    <style>
        section[data-testid="stSidebar"] > div { padding-top: 0 !important; }
        section[data-testid="stSidebar"] .block-container,
        section[data-testid="stSidebar"] [data-testid="stSidebarContent"],
        section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
            padding-top: 0.5rem !important;
            margin-top: 0 !important;
        }
        section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
            gap: 0.5rem;
        }
    </style>
""", unsafe_allow_html=True)

st.title("Portfolio-Aware Stock Advisor")
st.caption(
    "Hand it your existing portfolio, a ticker you're considering, and your "
    "risk tolerance. It tells you whether to buy, how much, and why."
)

# ---------- Sidebar: inputs ----------
st.sidebar.header("Inputs")

st.sidebar.subheader("Your current holdings")
default_holdings = pd.DataFrame(
    [
        {"ticker": "AAPL", "shares": 5.0},    # Technology
        {"ticker": "MSFT", "shares": 2.0},    # Technology
        {"ticker": "JPM",  "shares": 5.0},    # Financial Services
        {"ticker": "BAC",  "shares": 22.0},   # Financial Services
        {"ticker": "UNH",  "shares": 2.0},    # Healthcare
        {"ticker": "PFE",  "shares": 35.0},   # Healthcare
        {"ticker": "KO",   "shares": 14.0},   # Consumer Defensive
        {"ticker": "HD",   "shares": 3.0},    # Consumer Cyclical
        {"ticker": "XOM",  "shares": 9.0},    # Energy
        {"ticker": "CAT",  "shares": 2.0},    # Industrials
        {"ticker": "DUK",  "shares": 8.0},    # Utilities
    ]
)
holdings_df = st.sidebar.data_editor(
    default_holdings,
    num_rows="dynamic",
    use_container_width=True,
    height=240,
    key="holdings_editor",
    column_config={
        "ticker": st.column_config.TextColumn("ticker", required=True),
        "shares": st.column_config.NumberColumn(
            "shares", min_value=0.0, step=0.0001, format="%g"
        ),
    },
)

st.sidebar.subheader("Proposed addition")
ticker = st.sidebar.text_input("Ticker", value="NVDA").strip().upper()

budget_input = st.sidebar.number_input(
    "Maximum cash to invest ($, optional)",
    min_value=0.0,
    value=0.0,
    step=100.0,
    help=(
        "If set, the recommendation cannot cost more than this amount. "
        "Leave at 0 for no budget constraint."
    ),
)
budget = float(budget_input) if budget_input > 0 else None

risk = st.sidebar.selectbox(
    "Risk tolerance",
    ["low", "medium", "high"],
    index=1,
    help=(
        "low → minimum-variance objective, tight caps. "
        "medium/high → maximum-Sharpe objective, looser caps."
    ),
)

run = st.sidebar.button("Analyze", type="primary", use_container_width=True)

# Auto-run the example on first page load so the user sees a full result
# without having to click. Subsequent runs require explicit clicks.
if "first_load_done" not in st.session_state:
    st.session_state.first_load_done = True
    run = True

st.sidebar.markdown("**Guardrails/Objectives for this risk level**")
rules = g.get(risk)
objective = "Minimum variance" if risk == "low" else "Maximum Sharpe"
st.sidebar.markdown(
    f"- Objective: **{objective}**\n"
    f"- Max per position: **{rules['max_position']*100:.0f}%**\n"
    f"- Max per sector: **{rules['max_sector']*100:.0f}%**\n"
    f"- Portfolio beta cap: **{rules['beta_cap']:.1f}**"
)

# ---------- Main panel ----------
if not run:
    st.info("Set your inputs in the sidebar and click **Analyze**.")
    st.stop()

# Build holdings dict
holdings = {}
for _, row in holdings_df.iterrows():
    t = str(row.get("ticker", "")).strip().upper()
    s = row.get("shares", 0)
    if t and s and float(s) > 0:
        holdings[t] = float(s)

if not holdings:
    st.error("Please enter at least one current holding.")
    st.stop()
if not ticker:
    st.error("Please enter a proposed ticker.")
    st.stop()

with st.spinner(f"Pulling data and optimizing for {ticker}..."):
    try:
        result = pa.recommend(ticker, risk, holdings, budget=budget)
        explanation = pa.explain(result)
    except Exception as e:
        st.error(f"Something went wrong: {e}")
        st.stop()

# ---------- Headline ----------
rec = result["recommendation"]
if rec == "BUY":
    st.success(f"## Recommendation: {explanation['headline']}")
    hc1, hc2, hc3, hc4 = st.columns(4)
    hc1.metric("Shares to buy", f"{result['shares_to_buy']:,.4f}")
    hc2.metric("Approx. cost", f"${result['dollars_to_buy']:,.0f}")
    hc3.metric("Share price", f"${result['new_ticker_price']:,.2f}")
    hc4.metric("Target weight", f"{result['weight']*100:.1f}%")
else:
    st.warning(f"## Recommendation: {explanation['headline']}")

st.markdown(
    "<div style='text-align: center; color: #888; font-size: 0.9rem; "
    "margin-top: 0.5rem;'>↓ Scroll down for the full explanation, "
    "analytics, and charts</div>",
    unsafe_allow_html=True,
)

# ---------- Three-level explanation ----------
st.markdown("### Explanation")
c1, c2, c3 = st.columns(3)
with c1:
    st.markdown("**1. Standalone quality**")
    st.write(explanation["standalone"])
with c2:
    st.markdown("**2. Portfolio fit**")
    st.write(explanation["fit"] or "—")
with c3:
    st.markdown("**3. Why this size**")
    st.write(explanation["sizing"])

st.divider()

# ---------- Before / after metrics ----------
st.markdown("### Portfolio metrics: current vs. proposed")
cur = result["current_stats"]
prop = result["proposed_stats"]

mc1, mc2, mc3, mc4 = st.columns(4)
mc1.metric("Expected return", f"{prop['expected_return']*100:.2f}%",
           f"{(prop['expected_return']-cur['expected_return'])*100:+.2f}%")
mc2.metric("Volatility (annualized)", f"{prop['volatility']*100:.2f}%",
           f"{(prop['volatility']-cur['volatility'])*100:+.2f}%",
           delta_color="inverse")
mc3.metric("Sharpe ratio", f"{prop['sharpe']:.2f}",
           f"{prop['sharpe']-cur['sharpe']:+.2f}")
mc4.metric("Portfolio beta", f"{prop['beta']:.2f}",
           f"{prop['beta']-cur['beta']:+.2f}",
           delta_color="off")

# ---------- Allocation: before / after ----------
st.markdown("### Allocation")
ac1, ac2 = st.columns(2)

cur_w = result["current_weights"]
prop_w = result["proposed_weights"]
sector_map = result.get("sector_map", {})


def _sunburst_df(weights):
    rows = []
    for t, w in weights.items():
        rows.append({
            "ticker": t,
            "sector": sector_map.get(t, "Unknown"),
            "weight": w,
        })
    return pd.DataFrame(rows)


# Build a stable sector -> color map shared across both sunbursts so the
# same sector lands on the same color in current vs. proposed.
all_sectors = sorted({sector_map.get(t, "Unknown") for t in (set(cur_w) | set(prop_w))})
palette = px.colors.qualitative.Plotly + px.colors.qualitative.Set3
sector_colors = {s: palette[i % len(palette)] for i, s in enumerate(all_sectors)}


def _sunburst(weights, title):
    df = _sunburst_df(weights)
    fig = px.sunburst(
        df,
        path=["sector", "ticker"],
        values="weight",
        title=title,
        color="sector",
        color_discrete_map=sector_colors,
    )
    fig.update_traces(
        textinfo="label+percent entry",
        insidetextorientation="radial",
    )
    fig.update_layout(margin=dict(t=40, l=0, r=0, b=0))
    return fig


with ac1:
    st.plotly_chart(_sunburst(cur_w, "Current"), use_container_width=True)

with ac2:
    st.plotly_chart(_sunburst(prop_w, "Proposed"), use_container_width=True)

# ---------- Correlations ----------
st.markdown("### Correlation matrix")
st.caption(
    f"Pairwise correlation of monthly returns. The **{ticker}** row/column "
    f"shows how the new ticker covaries with each existing holding."
)
corr_mat = result.get("correlation_matrix")
if corr_mat is not None and not corr_mat.empty:
    # Order: new ticker first, then existing tickers
    order = [ticker] + [t for t in corr_mat.columns if t != ticker]
    cm = corr_mat.reindex(index=order, columns=order)
    fig = px.imshow(
        cm,
        color_continuous_scale="RdBu_r",
        zmin=-1, zmax=1,
        text_auto=".2f",
        aspect="equal",
    )
    fig.update_layout(margin=dict(t=10, l=0, r=0, b=0))
    fig.update_xaxes(side="top")
    st.plotly_chart(fig, use_container_width=True)

# ---------- Position size sensitivity ----------
if rec == "BUY":
    st.markdown("### Position size sensitivity")
    if risk == "low":
        st.caption(
            f"How portfolio **volatility** changes as you vary the {ticker} "
            f"position size. The optimizer picks the minimum on this curve "
            f"(within the feasible region)."
        )
    else:
        st.caption(
            f"How portfolio **Sharpe ratio** changes as you vary the {ticker} "
            f"position size. The optimizer picks the maximum on this curve "
            f"(within the feasible region)."
        )

    sens = an.sensitivity_curve(result, n_points=80)
    y_col = "volatility" if risk == "low" else "sharpe"
    y_label = "Portfolio volatility" if risk == "low" else "Portfolio Sharpe"
    feasible_max_w = an.feasible_max(result)

    fig = go.Figure()
    # Infeasible region (shaded)
    if feasible_max_w < sens["w_new"].max():
        fig.add_vrect(
            x0=feasible_max_w, x1=sens["w_new"].max(),
            fillcolor="red", opacity=0.08, line_width=0,
            annotation_text="infeasible (guardrails)", annotation_position="top right",
        )
    # The curve
    fig.add_trace(go.Scatter(
        x=sens["w_new"], y=sens[y_col],
        mode="lines", name=y_label,
        line=dict(color="#1f77b4", width=3),
    ))
    # Current portfolio (w_new = 0)
    cur_y = sens.iloc[0][y_col]
    fig.add_trace(go.Scatter(
        x=[0], y=[cur_y],
        mode="markers+text", name="Current (no NVDA)",
        marker=dict(size=12, color="orange", symbol="circle"),
        text=["Current"], textposition="top center",
    ))
    # Recommended position
    w_rec = result["weight"]
    # Find closest sens row
    idx_rec = (sens["w_new"] - w_rec).abs().idxmin()
    fig.add_trace(go.Scatter(
        x=[w_rec], y=[sens.loc[idx_rec, y_col]],
        mode="markers+text", name="Recommended",
        marker=dict(size=14, color="green", symbol="star"),
        text=[f"Buy {w_rec*100:.1f}%"], textposition="top center",
    ))
    # Unconstrained optimum (if different)
    w_unc = result.get("weight_unconstrained")
    if w_unc is not None and abs(w_unc - w_rec) > 0.005:
        idx_unc = (sens["w_new"] - w_unc).abs().idxmin()
        if w_unc <= sens["w_new"].max():
            fig.add_trace(go.Scatter(
                x=[w_unc], y=[sens.loc[idx_unc, y_col]],
                mode="markers+text", name="Unconstrained optimum",
                marker=dict(size=11, color="gray", symbol="diamond"),
                text=[f"{w_unc*100:.1f}%"], textposition="bottom center",
            ))

    fig.update_layout(
        xaxis_title=f"Weight of {ticker}",
        yaxis_title=y_label,
        xaxis_tickformat=".0%",
        hovermode="x unified",
    )
    st.plotly_chart(fig, use_container_width=True)

# ---------- Risk contribution ----------
st.markdown("### Risk contribution")
st.caption("Each holding's share of the portfolio's total variance, vs. its weight.")

cov = result["cov"]
rcc1, rcc2 = st.columns(2)

LABEL_MAP = {"weight": "Weight", "risk_contribution": "Risk Contribution"}


def _risk_chart(weights, title):
    rc = an.risk_contribution(weights, cov).reset_index()
    rc = rc.sort_values("risk_contribution", ascending=True)
    long = rc.melt(id_vars="ticker", var_name="metric", value_name="value")
    long["metric"] = long["metric"].map(LABEL_MAP)
    fig = px.bar(
        long, x="value", y="ticker", color="metric",
        barmode="group", orientation="h", title=title,
        color_discrete_map={"Weight": "#9ecae1", "Risk Contribution": "#fd8d3c"},
    )
    fig.update_xaxes(tickformat=".0%", title="")
    fig.update_yaxes(title="")
    fig.update_layout(margin=dict(t=40, l=0, r=0, b=0), legend_title_text="")
    return fig


with rcc1:
    st.plotly_chart(_risk_chart(cur_w, "Current portfolio"), use_container_width=True)
with rcc2:
    st.plotly_chart(_risk_chart(prop_w, "Proposed portfolio"), use_container_width=True)

# ---------- Guardrails fired & warnings ----------
fired = result.get("guardrails_fired", [])
warnings = result.get("existing_warnings", [])

if fired:
    st.subheader("Guardrails that bound the recommendation",
                 anchor="guardrails-that-bound-the-recommendation")
    for f in fired:
        st.warning(f)

if warnings:
    st.subheader("Notes about your existing portfolio",
                 anchor="notes-about-your-existing-portfolio")
    for w in warnings:
        st.info(w)

# ---------- How this conclusion was reached ----------
# Anchor target: the markdown link in section 2 of the explanation jumps here.
st.markdown(
    "<a id='how-this-conclusion-was-reached'></a>", unsafe_allow_html=True
)
with st.expander("How this conclusion was reached", expanded=False):
    st.markdown(r"""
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
exclusion criteria through the same logic as Homework 2. The screen only
rejects securities that exhibit strongly negative alpha against market and
sector benchmarks, or sustained earnings underperformance, or both. The
veto is intentionally narrow as it is intended to exclude only those
securities whose standalone fundamentals are clearly impaired. If the veto
fires, the system terminates with a `PASS` recommendation and the portfolio
analysis is not performed.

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
""")

# ---------- Stock detail ----------
with st.expander(f"Standalone metrics for {ticker}"):
    st.json(result["new_ticker_metrics"])

with st.expander("Universe metrics"):
    df = pd.DataFrame(result["universe_metrics"]).T
    st.dataframe(df, use_container_width=True)

