import yfinance as yf
import pandas as pd
import numpy as np
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

SECTOR_ETF = {
    "Technology":             "XLK",
    "Healthcare":             "XLV",
    "Financial Services":     "XLF",
    "Energy":                 "XLE",
    "Utilities":              "XLU",
    "Consumer Cyclical":      "XLY",
    "Consumer Defensive":     "XLP",
    "Industrials":            "XLI",
    "Basic Materials":        "XLB",
    "Real Estate":            "XLRE",
    "Communication Services": "XLC",
}


ESG_SECTOR_SCORE = {
    "Technology":             "high",
    "Healthcare":             "high",
    "Consumer Defensive":     "medium",
    "Consumer Cyclical":      "medium",
    "Industrials":            "medium",
    "Financial Services":     "medium",
    "Real Estate":            "medium",
    "Communication Services": "medium",
    "Utilities":              "low",
    "Energy":                 "low",
    "Basic Materials":        "low",
}

def get_monthly_returns(ticker):
    hist = yf.Ticker(ticker).history(period="10y")
    monthly = hist["Close"].resample("ME").last().pct_change().dropna()
    monthly.index = monthly.index.tz_localize(None)
    return monthly


def get_monthly_rf():
    tbill = yf.Ticker("^IRX")
    hist = tbill.history(period="10y")
    annual_yield = hist["Close"] / 100
    monthly_rf = (1 + annual_yield.resample("ME").last()) ** (1/12) - 1
    monthly_rf.index = monthly_rf.index.tz_localize(None)
    return monthly_rf


def get_metrics(ticker):
    # monthly returns
    stock_returns  = get_monthly_returns(ticker)
    market_returns = get_monthly_returns("^GSPC")
    monthly_rf     = get_monthly_rf()

    # look up sector and size benchmarks
    stock = yf.Ticker(ticker)
    info  = stock.info

    sector     = info.get("sector", "Unknown")
    market_cap = info.get("marketCap", 0)

    if market_cap > 10e9:
        cap_label = "large"
    elif market_cap > 2e9:
        cap_label = "mid"
    elif market_cap > 250e6:
        cap_label = "small"
    else:
        cap_label = "micro"

    # Assign the proper sector benchmark
    sector_ticker  = SECTOR_ETF.get(sector, "SPY")
    sector_returns = get_monthly_returns(sector_ticker)

    # align everything into one dataframe
    combined = pd.concat([stock_returns, market_returns, sector_returns, monthly_rf], axis=1, sort=True).dropna()
    combined.columns = ["stock", "market", "sector", "rf"]
    combined["stock_excess"]  = combined["stock"]  - combined["rf"]
    combined["market_excess"] = combined["market"] - combined["rf"]
    combined["sector_excess"] = combined["sector"] - combined["rf"]

    # sharpe
    sharpe        = (combined["stock_excess"].mean() / combined["stock_excess"].std()) * (12 ** 0.5)
    market_sharpe = (combined["market_excess"].mean() / combined["market_excess"].std()) * (12 ** 0.5)

    # multivariate regression: stock_excess ~ market + sector
    X = combined[["market_excess", "sector_excess"]].values
    X = np.column_stack([np.ones(len(X)), X])  # add intercept column
    y = combined["stock_excess"].values

    coeffs, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    alpha_monthly = coeffs[0]
    alpha_annual  = (1 + alpha_monthly) ** 12 - 1

    # simple beta from market only regression (for reporting)
    slope, _, _, _, _ = stats.linregress(combined["market_excess"], combined["stock_excess"])
    beta = slope

    # fundamentals
    dividend_yield = info.get("dividendYield", 0.0)
    try:
        surprises = stock.earnings_history["surprisePercent"].tolist()
    except:
        surprises = []

    return {
        "ticker":         ticker,
        "sharpe":         round(sharpe, 3),
        "market_sharpe":  round(market_sharpe, 3),
        "beta":           round(beta, 3),
        "alpha":          round(alpha_annual, 4),
        "sector":         sector,
        "sector_ticker":  sector_ticker,
        "cap_label":      cap_label,
        "dividend_yield": round(dividend_yield, 4),
        "surprises":      surprises,
    }


def score_stock(metrics, client=False):
    score = 0
    reasons = []

    # gate 1 part 1 - alpha (backward looking, primary signal)
    alpha = metrics["alpha"]
    if alpha > 0.05:
        score += 2
        reasons.append(f"strong alpha of {round(alpha*100, 1)}% after controlling for market and sector factors suggests genuine stock-specific outperformance")
    elif alpha > 0.02:
        score += 1.5
        reasons.append(f"modest alpha of {round(alpha*100, 1)}% indicates slight outperformance after accounting for systematic risk")
    elif alpha < -0.02:
        score -= 2
        reasons.append(f"negative alpha of {round(alpha*100, 1)}% indicates the stock has persistently underperformed its risk-adjusted expectations")
    else:
        # alpha neutral, use sharpe as tiebreaker
        if metrics["sharpe"] > metrics["market_sharpe"]:
            score += 0.5
            reasons.append(f"alpha is neutral but sharpe of {metrics['sharpe']} beats the market's {metrics['market_sharpe']}, suggesting modest risk-adjusted efficiency")
        elif metrics["sharpe"] < metrics["market_sharpe"] * 0.8:
            score -= 0.5
            reasons.append(f"alpha is neutral and sharpe significantly trails the market, suggesting poor risk-adjusted returns")

    # gate 1 part 2 - earnings surprise (forward looking)
    surprises = metrics["surprises"]
    if len(surprises) > 0:
        positive = sum(1 for s in surprises if s > 0)
        if positive == len(surprises):
            score += 1
            reasons.append(f"beat earnings estimates in all {len(surprises)} recent quarters, suggesting the market is consistently underestimating this company")
        elif positive >= len(surprises) * 0.75:
            score += 0.75
            reasons.append(f"beat earnings estimates in {positive} of {len(surprises)} recent quarters, indicating reasonable execution")
        elif positive <= len(surprises) * 0.5:
            score -= 1
            reasons.append(f"missed earnings estimates in half or more recent quarters, signaling execution risk")
    else:
        reasons.append("earnings surprise data unavailable, forward-looking signal omitted")

    # automatic sell if both signals are bad
    if alpha < -0.02 and len(surprises) > 0 and sum(1 for s in surprises if s > 0) < len(surprises) * 0.5:
        return "sell", score, reasons + ["both historical alpha and recent earnings signal fundamental weakness, automatic sell"]

    # gate 2 - client fit
    if client == "income":
        # income clients want stable cash flows and low volatility
        if metrics["dividend_yield"] > 1.75:
            score += 1.5
            reasons.append(f"dividend yield of {metrics['dividend_yield']}% provides reliable income stream suitable for income-focused portfolio")
        elif metrics["dividend_yield"] == 0:
            score -= 1.5
            reasons.append("pays no dividend, fundamentally unsuitable for income-focused portfolio")
        if metrics["beta"] < 0.8:
            score += 0.5
            reasons.append(f"low beta of {metrics['beta']} indicates price stability, appropriate for capital preservation")
        elif metrics["beta"] > 1.3:
            score -= 1
            reasons.append(f"high beta of {metrics['beta']} introduces unacceptable volatility for income-focused portfolio")

    elif client == "growth":
        # growth clients want high return potential and accept volatility
        if metrics["beta"] > 1.2:
            score += 0.5
            reasons.append(f"beta of {metrics['beta']} provides amplified market exposure suitable for growth investors")
        if metrics["dividend_yield"] < 0.5:
            score += 0.5
            reasons.append("minimal dividend suggests company is reinvesting cash for growth rather than distributing it")
        elif metrics["dividend_yield"] > 2:
            score -= 1
            reasons.append("high dividend yield suggests mature company prioritizing distributions over reinvestment")

    elif client == "esg":
        # esg clients want responsible companies
        # yahoo finance no longer provides esg scores so we use sector as proxy
        esg_tier = ESG_SECTOR_SCORE.get(metrics["sector"], "medium")
        if esg_tier == "high":
            score += 1.5
            reasons.append(f"{metrics['sector']} sector is broadly considered ESG-friendly, aligning with responsible investment mandate")
        elif esg_tier == "low":
            score -= 2
            reasons.append(f"{metrics['sector']} sector carries significant ESG risk, fundamentally misaligned with responsible investment mandate")
        else:
            reasons.append(f"{metrics['sector']} sector has mixed ESG characteristics, additional due diligence recommended")

    # final thresholds
    if len(surprises) == 0:
        if client:
            buy_threshold  = 1.5
            sell_threshold = -1
        else:
            buy_threshold  = 2.0
            sell_threshold = -1
    else:
        if client:
            buy_threshold  = 3
            sell_threshold = -1
        else:
            buy_threshold  = 2.5
            sell_threshold = -1.25


    if score >= buy_threshold:
        recommendation = "buy"
    elif score <= sell_threshold:
        recommendation = "sell"
    else:
        recommendation = "hold"

    return recommendation, score, reasons

def invest(ticker, client=False):
    # fetch all metrics for the ticker
    metrics = get_metrics(ticker)
    
    # score the stock and get reasons
    recommendation, score, reasons = score_stock(metrics, client=client)
    
    # build explanation paragraph from reasons
    explanation = f"{metrics['ticker'].upper()} is a {metrics['cap_label']} cap {metrics['sector']} company. "
    explanation += ". ".join(reasons) + ". "
    explanation += f"Based on this analysis, we recommend to {recommendation.upper()}."

    
    return recommendation, explanation



# tickers = ["AAPL", "JPM", "AAL", "TGT", "AMZN", "NEE", "MCD"]

# for t in tickers:
#     rec, explanation = invest(t)
#     print(f"--- {t} (default) ---")
#     print(rec)
#     print(explanation)
#     print()

# for t, c in [("MCD", "income"), ("AMZN", "growth"), ("AAL", "esg"), ("XOM", "esg")]:
#     rec, explanation = invest(t, client=c)
#     print(f"--- {t} ({c}) ---")
#     print(rec)
#     print(explanation)
#     print()