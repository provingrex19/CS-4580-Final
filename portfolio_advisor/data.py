"""Data fetching layer.

Wraps yfinance with an in-memory cache so the dashboard does not re-hit Yahoo
on every interaction. Cache lives for the lifetime of the Python process; for a
real production app you would persist it.
"""

from functools import lru_cache
import warnings

import pandas as pd
import yfinance as yf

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

MARKET_TICKER = "^GSPC"
RF_TICKER = "^IRX"


@lru_cache(maxsize=128)
def get_history(ticker: str, period: str = "10y") -> pd.DataFrame:
    return yf.Ticker(ticker).history(period=period)


@lru_cache(maxsize=128)
def get_info(ticker: str) -> dict:
    return yf.Ticker(ticker).info


@lru_cache(maxsize=128)
def get_monthly_returns(ticker: str) -> pd.Series:
    hist = get_history(ticker)
    monthly = hist["Close"].resample("ME").last().pct_change().dropna()
    monthly.index = monthly.index.tz_localize(None)
    monthly.name = ticker
    return monthly


@lru_cache(maxsize=1)
def get_monthly_rf() -> pd.Series:
    hist = get_history(RF_TICKER)
    annual_yield = hist["Close"] / 100
    monthly_rf = (1 + annual_yield.resample("ME").last()) ** (1 / 12) - 1
    monthly_rf.index = monthly_rf.index.tz_localize(None)
    monthly_rf.name = "rf"
    return monthly_rf


def get_current_price(ticker: str) -> float:
    """Most recent close. Used to convert shares -> dollar value -> weight."""
    hist = get_history(ticker)
    if hist.empty or "Close" not in hist.columns:
        raise ValueError(
            f"No price data for ticker '{ticker}'. It may be delisted, "
            f"misspelled, or not on Yahoo Finance."
        )
    return float(hist["Close"].iloc[-1])


def validate_ticker(ticker: str) -> None:
    """Raise a clear error if a ticker has no Yahoo history."""
    hist = get_history(ticker)
    if hist.empty:
        raise ValueError(
            f"No price data for ticker '{ticker}'. It may be delisted, "
            f"misspelled, or not on Yahoo Finance."
        )


def get_sector(ticker: str) -> str:
    return get_info(ticker).get("sector", "Unknown")


def get_market_cap(ticker: str) -> float:
    return get_info(ticker).get("marketCap", 0) or 0


def get_dividend_yield(ticker: str) -> float:
    return get_info(ticker).get("dividendYield", 0.0) or 0.0


def get_earnings_surprises(ticker: str) -> list:
    try:
        return yf.Ticker(ticker).earnings_history["surprisePercent"].tolist()
    except Exception:
        return []


def cap_label(market_cap: float) -> str:
    if market_cap > 10e9:
        return "large"
    if market_cap > 2e9:
        return "mid"
    if market_cap > 250e6:
        return "small"
    return "micro"


def shares_to_weights(holdings: dict) -> dict:
    """Convert {ticker: shares} -> {ticker: weight} using current prices."""
    values = {t: get_current_price(t) * s for t, s in holdings.items()}
    total = sum(values.values())
    if total <= 0:
        raise ValueError("Holdings have non-positive total value")
    return {t: v / total for t, v in values.items()}
