"""Per-stock and portfolio-level financial metrics.

All return series are monthly. Annualization uses 12 months.
"""

from functools import lru_cache

import numpy as np
import pandas as pd
from scipy import stats

from . import data as d


ANNUALIZE = 12


def _aligned_excess_frame(ticker: str) -> pd.DataFrame:
    """Returns a frame with stock_excess, market_excess, sector_excess."""
    sector = d.get_sector(ticker)
    sector_etf = d.SECTOR_ETF.get(sector, "SPY")

    stock = d.get_monthly_returns(ticker)
    market = d.get_monthly_returns(d.MARKET_TICKER)
    sec = d.get_monthly_returns(sector_etf)
    rf = d.get_monthly_rf()

    df = pd.concat([stock, market, sec, rf], axis=1, sort=True).dropna()
    df.columns = ["stock", "market", "sector", "rf"]
    df["stock_excess"] = df["stock"] - df["rf"]
    df["market_excess"] = df["market"] - df["rf"]
    df["sector_excess"] = df["sector"] - df["rf"]
    return df


@lru_cache(maxsize=128)
def stock_metrics(ticker: str) -> dict:
    """Per-stock metrics: alpha (2-factor), beta, sharpe, capm expected return."""
    df = _aligned_excess_frame(ticker)

    # 2-factor alpha
    X = np.column_stack([np.ones(len(df)), df["market_excess"], df["sector_excess"]])
    y = df["stock_excess"].values
    coeffs, *_ = np.linalg.lstsq(X, y, rcond=None)
    alpha_monthly = coeffs[0]
    alpha_annual = (1 + alpha_monthly) ** ANNUALIZE - 1

    # Single-factor beta (clean for CAPM expected return)
    slope, _, _, _, _ = stats.linregress(df["market_excess"], df["stock_excess"])
    beta = float(slope)

    # Sharpe (annualized)
    sharpe = (df["stock_excess"].mean() / df["stock_excess"].std()) * (ANNUALIZE ** 0.5)
    market_sharpe = (df["market_excess"].mean() / df["market_excess"].std()) * (ANNUALIZE ** 0.5)

    # CAPM expected return: Rf + beta * (Rm - Rf), annualized
    rf_monthly_mean = df["rf"].mean()
    market_excess_monthly_mean = df["market_excess"].mean()
    capm_monthly = rf_monthly_mean + beta * market_excess_monthly_mean
    capm_annual = (1 + capm_monthly) ** ANNUALIZE - 1
    rf_annual = (1 + rf_monthly_mean) ** ANNUALIZE - 1

    market_cap = d.get_market_cap(ticker)

    return {
        "ticker": ticker,
        "sector": d.get_sector(ticker),
        "cap_label": d.cap_label(market_cap),
        "market_cap": market_cap,
        "beta": round(beta, 4),
        "alpha": round(float(alpha_annual), 4),
        "sharpe": round(float(sharpe), 4),
        "market_sharpe": round(float(market_sharpe), 4),
        "expected_return": round(float(capm_annual), 4),
        "rf_annual": round(float(rf_annual), 4),
        "dividend_yield": d.get_dividend_yield(ticker),
        "surprises": d.get_earnings_surprises(ticker),
    }


def returns_matrix(tickers: list) -> pd.DataFrame:
    """Aligned monthly returns for the universe (one column per ticker)."""
    series = [d.get_monthly_returns(t).rename(t) for t in tickers]
    df = pd.concat(series, axis=1, sort=True).dropna()
    return df


def covariance_matrix(tickers: list) -> pd.DataFrame:
    """Annualized sample covariance matrix from monthly returns."""
    rets = returns_matrix(tickers)
    return rets.cov() * ANNUALIZE


def expected_returns_vector(tickers: list) -> pd.Series:
    """CAPM expected return per ticker."""
    return pd.Series({t: stock_metrics(t)["expected_return"] for t in tickers})


def beta_vector(tickers: list) -> pd.Series:
    return pd.Series({t: stock_metrics(t)["beta"] for t in tickers})


def sectors(tickers: list) -> dict:
    return {t: d.get_sector(t) for t in tickers}


def portfolio_stats(weights: pd.Series, mu: pd.Series, cov: pd.DataFrame, rf_annual: float) -> dict:
    """Expected return, vol, Sharpe, beta of a weighted portfolio."""
    w = weights.reindex(mu.index).fillna(0.0).values
    exp_ret = float(np.dot(w, mu.values))
    var = float(np.dot(w, np.dot(cov.values, w)))
    vol = var ** 0.5
    sharpe = (exp_ret - rf_annual) / vol if vol > 0 else 0.0
    return {
        "expected_return": exp_ret,
        "volatility": vol,
        "sharpe": sharpe,
    }
