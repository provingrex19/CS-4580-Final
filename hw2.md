
CS 458/558 – Problem Set 2
Stock Investment Advisor

Name: Arya Bhushan
NetID: ab3563

## Files Submitted

hw2.py
Implements an automated investment suggestion program.

README
Describes the program, explains logic, and includes transcript of program in action.

## Overview

This program implements `invest(ticker, client=False)`, which takes a stock ticker and returns a recommendation of **buy**, **sell**, or **hold** along with a qualitative explanation. The optional `client` parameter accepts `income`, `growth`, or `esg` to tailor the recommendation to a specific portfolio objective.

The recommendation is driven by two signals. The first is backward-looking: a measure of how well the stock performed on a risk-adjusted basis over the past 10 years. The second is forward-looking: a measure of whether the company has been consistently beating or missing analyst expectations recently. Together, these two signals form a quality assessment of the stock. After that quality assessment is complete the model considers whether the stock fits a specific client's portfolio.

## Theory: Starting with CAPM

The naive way to evaluate a stock is to look at how much its price went up. The problem with this is that it ignores risk. A stock that doubled during a bull market might have simply been riding the wave and not necessarily a good stock. 

The starting point for this model is therefore not raw return, but risk-adjusted return. The Capital Asset Pricing Model (CAPM) gives us a principled way to define what a stock should return given its risk exposure:

```
E[R] = Rf + β * (Rm - Rf)
```

Where `Rf` is the risk-free rate, `Rm` is the market return, and `β` measures how much the stock moves with the market. A stock with β = 1.5 should return 1.5x the market's excess return. If it returns more than that, the difference is **alpha**, which is genuine outperformance that cannot be explained by market exposure alone.

To compute alpha, I run a linear regression of the stock's monthly excess returns on the market's monthly excess returns. The intercept is Alpha:

```
stock_excess = α + β * market_excess + ε
```

I use monthly returns over 10 years (120 data points) rather than annual returns, because 10 annual data points is really thin to estimate standard deviation and regression coefficients reliably. The risk-free rate is fetched dynamically each month from the 13-week Treasury bill yield (`^IRX`), converted to a monthly compounded rate via `(1 + annual_yield)^(1/12) - 1`.

## Improving Alpha by Controlling for Sector

Benchmarking against the S&P 500 alone conflates sector-level performance with stock-specific performance. A tech stock that beat the S&P might have just been an average tech stock in a decade when all of tech outperformed. The alpha should reflect what the company did relative to its own competitive environment, especially when considering a stock in a broader portfolio where one would like to diversify among common themes. 

To address this, the model uses a two-factor regression, adding the relevant sector ETF as a second independent variable:

```
stock_excess = α + β1 * market_excess + β2 * sector_excess + ε
```

Now alpha represents outperformance after stripping out both broad market and sector-level tailwinds. A positive alpha here means the stock genuinely added value beyond what you would have gotten by just holding its sector ETF.

## The Two Signals

With this foundation in place, the recommendation is driven by two main signals:

### Signal 1: Alpha (Backward Looking)

Alpha is the primary signal. It is computed from 120 months of data and is statistically robust. A stock that has generated positive alpha over a decade is consistently doing something right.

| Alpha | Score | Interpretation |
|-------|-------|---------------|
| > 5% | +2 | Strong: clearly above estimation noise |
| > 2% | +1.5 | Modest but real outperformance |
| -2% to 2% | 0 | Neutral: use Sharpe as tiebreaker |
| < -2% | -2 | Persistent underperformance |

The 2% threshold is chosen because annualized alpha below that level is likely within regression estimation error. Above 5% suggests clearly meaningful signal. When alpha is neutral, the Sharpe ratio, which is calculated as return per unit of total volatility, serves as a tiebreaker, contributing ±0.5.

### Signal 2: Earnings Surprise (Forward Looking)

Alpha looks backward and past performance is not necessarily a measure of how a firm will do in the future. However, there is evidence that earnings surprises can look forward. The motivation for this signal comes from behavioral finance, specifically from research on momentum and Post-Earnings Announcement Drift (PEAD). I am currently taking a course with Professor Nicholas Barberis, whose work on investor psychology argues that markets are slow to update on new information. When a company consistently beats analyst estimates, it is often because analysts are anchoring to old expectations. This creates a drift, causing the stock to continue outperforming as the market gradually catches up.

So, the model looks at the last 4 quarters fo earnings and counts how many were positive surprises:

| Quarters Beat | Score | Interpretation |
|--------------|-------|---------------|
| 4/4 | +1 | Analysts are consistently underestimating this company |
| 3/4 | +0.75 | Reasonable execution |
| ≤ 2/4 | -1 | Execution risk |

Earnings surprise carries roughly half the weight of alpha because it is based on 4 data points, not 120.


## Quality Gate

The two signals combine into a quality gate with a maximum score of 3.0 (strong alpha + perfect earnings). The default buy threshold is 2.75, meaning a stock needs strong alpha and at least reasonable earnings, or modest alpha and perfect earnings, to be recommended as a buy.

If both signals are negative the model issues an automatic sell. Both the historical and forward-looking evidence point in the same direction and there is no reason to hold. If alpha is negative but earnings are strong, the model does not automatically sell, since recent improvement may signal a turnaround.

When earnings data is unavailable, the buy threshold drops to 2.0, since strong alpha alone is the best available signal. The model notes the missing forward-looking data in its explanation.

## Portfolio Fit

Once a stock passes the quality gate, the model asks a whether a stock should fit in the specific portfolio of the client, if specified.

An income investor wants stability and cash flows, sitting toward the low-risk end. A growth investor accepts higher variance for higher expected return. An ESG investor applies a constraint that narrows the investable universe, effectively finding the best risk-adjusted return within the ESG-compliant subset. The client layer adjusts the score based on these different objectives.

### Income
Rewards high dividend yield and low beta. Penalizes zero-dividend stocks and high volatility. Buy threshold is higher (3.0) reflecting lower risk tolerance.

| Factor | Score | Threshold |
|--------|-------|-----------|
| Dividend yield | +1.5 | > 1.75% |
| No dividend | -1.5 | = 0% |
| Low beta | +0.5 | < 0.8 |
| High beta | -1 | > 1.3 |

### Growth
Rewards reinvestment and penalizes mature cash-returning companies.

| Factor | Score | Threshold |
|--------|-------|-----------|
| High beta | +0.5 | > 1.2 |
| Minimal dividend | +0.5 | < 0.5% |
| High dividend | -1 | > 2% |

### ESG
Yahoo Finance no longer provides ESG scores so the model uses sector membership as a proxy. Of course, this has major limitations but can still give us a glance of the types of stocks that fit well in an ESG portfolio

| Sector Tier | Score | Examples |
|-------------|-------|---------|
| High | +1.5 | Technology, Healthcare |
| Medium | 0 | Financials, Industrials, Consumer |
| Low | -2 | Energy, Utilities, Basic Materials |


## Limitations

**Survivorship bias**: all the stocks analyzed survived the past 10 years. Bankruptcies and delistings are absent, so historical alpha estimates skew optimistic.

**ESG proxy**: the sector classification approach misses within-sector variation. For example, NextEra Energy (NEE) sits in Utilities and gets penalized despite being one of the largest renewable energy companies in the US.

**Independent evaluation**: perhaps most importantly, the model evaluates stocks one at a time. A more complete model would take learnings from the works of economists like Harry Markowitz and think about mean-variance optimzation across a basket of stocks. A stock with modest standalone alpha might still belong in a portfolio if it has low correlation with other holdings. That extension is left for future work.

## Sample Transcript

--- AAPL (default) ---
buy

AAPL is a large cap Technology company. modest alpha of 3.5% indicates slight outperformance after accounting for systematic risk. beat earnings estimates in all 4 recent quarters, suggesting the market is consistently underestimating this company. Based on this analysis, we recommend to BUY.

--- JPM (default) ---
buy

JPM is a large cap Financial Services company. strong alpha of 6.9% after controlling for market and sector factors suggests genuine stock-specific outperformance. beat earnings estimates in 3 of 4 recent quarters, indicating reasonable execution. Based on this analysis, we recommend to BUY.

--- AAL (default) ---
sell

AAL is a mid cap Industrials company. negative alpha of -20.5% indicates the stock has persistently underperformed its risk-adjusted expectations. beat earnings estimates in 3 of 4 recent quarters, indicating reasonable execution. Based on this analysis, we recommend to SELL.

--- TGT (default) ---
sell

TGT is a large cap Consumer Defensive company. negative alpha of -3.4% indicates the stock has persistently underperformed its risk-adjusted expectations. beat earnings estimates in 3 of 4 recent quarters, indicating reasonable execution. Based on this analysis, we recommend to SELL.

--- AMZN (default) ---
buy

AMZN is a large cap Consumer Cyclical company. strong alpha of 10.3% after controlling for market and sector factors suggests genuine stock-specific outperformance. beat earnings estimates in 3 of 4 recent quarters, indicating reasonable execution. Based on this analysis, we recommend to BUY.

--- NEE (default) ---
buy

NEE is a large cap Utilities company. strong alpha of 5.4% after controlling for market and sector factors suggests genuine stock-specific outperformance. beat earnings estimates in all 4 recent quarters, suggesting the market is consistently underestimating this company. Based on this analysis, we recommend to BUY.

--- MCD (default) ---
hold

MCD is a large cap Consumer Cyclical company. strong alpha of 5.7% after controlling for market and sector factors suggests genuine stock-specific outperformance. missed earnings estimates in half or more recent quarters, signaling execution risk. Based on this analysis, we recommend to HOLD.

--- MCD (income) ---
buy

MCD is a large cap Consumer Cyclical company. strong alpha of 5.7% after controlling for market and sector factors suggests genuine stock-specific outperformance. missed earnings estimates in half or more recent quarters, signaling execution risk. dividend yield of 2.18% provides reliable income stream suitable for income-focused portfolio. low beta of 0.568 indicates price stability, appropriate for capital preservation. Based on this analysis, we recommend to BUY.

--- AMZN (growth) ---
buy

AMZN is a large cap Consumer Cyclical company. strong alpha of 10.3% after controlling for market and sector factors suggests genuine stock-specific outperformance. beat earnings estimates in 3 of 4 recent quarters, indicating reasonable execution. beta of 1.275 provides amplified market exposure suitable for growth investors. minimal dividend suggests company is reinvesting cash for growth rather than distributing it. Based on this analysis, we recommend to BUY.

--- AAL (esg) ---
sell

AAL is a mid cap Industrials company. negative alpha of -20.5% indicates the stock has persistently underperformed its risk-adjusted expectations. beat earnings estimates in 3 of 4 recent quarters, indicating reasonable execution. Industrials sector has mixed ESG characteristics, additional due diligence recommended. Based on this analysis, we recommend to SELL.

--- XOM (esg) ---
hold

XOM is a large cap Energy company. modest alpha of 2.5% indicates slight outperformance after accounting for systematic risk. beat earnings estimates in all 4 recent quarters, suggesting the market is consistently underestimating this company. Energy sector carries significant ESG risk, fundamentally misaligned with responsible investment mandate. Based on this analysis, we recommend to HOLD.

## AI Usage

I used Claude Code for a few parts of this assignment. In particular, I used to help format and clean up portions of my code, as well as to clarify usage of the yfinance API. I also utilized it to receive suggestions on structure and readability for my README file. However, the theoretical framework, including the multi-factor regression used to estimate alpha, the incorporation of earnings surprise as a forward-looking signal, and the overall scoring and decision logic, is mine. 