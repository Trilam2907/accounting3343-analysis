import argparse
import io
import math
import pickle
import re
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from rebuild_metrics import (
    CACHE_FILE,
    SHARE_COUNT_ALIASES,
    get_value,
    positive,
    safe_div,
    statement,
    trend_consistency,
)


ROOT = Path(__file__).resolve().parents[1]
METRICS_FILE = ROOT / "sp500_all_company_metrics.csv"
PRICE_FILE = ROOT / "sp500_backtest_prices.csv.gz"
EXPERIMENT_SUMMARY_FILE = ROOT / "sp500_backtest_experiments_summary.csv"
EXPERIMENT_NAV_FILE = ROOT / "sp500_backtest_experiments_nav.csv"
EXPERIMENT_HOLDINGS_FILE = ROOT / "sp500_backtest_experiments_holdings.csv"
FACTOR_FILE = ROOT / "sp500_backtest_factor_returns.csv"
PRICE_START = pd.Timestamp("2022-06-01", tz="UTC")
PRICE_END = pd.Timestamp("2026-07-02", tz="UTC")
REBALANCE_DATES = pd.to_datetime(
    ["2023-06-30", "2024-06-30", "2025-06-30", "2026-06-30"]
)
FISCAL_LAG = pd.Timedelta(days=180)
BENCHMARK = "SPY"
EXPERIMENT_VARIANTS = {
    "Safety Gate OFF": "Experiment 1",
    "Safety Gate ON": "Experiment 1",
    "Equal-Weight Groups": "Experiment 2",
    "Value-First Weights": "Experiment 2",
    "Universe-Wide Percentiles": "Experiment 3",
    "Sector-Relative Percentiles": "Experiment 3",
    "Core Top 50": "Experiment 4",
    "Buyback + Cash Flow Overlay": "Experiment 4",
}
EXPERIMENT_GROUP_WEIGHTS = {
    "Value & Franchise": 0.35,
    "Quality & Moat": 0.25,
    "Financial Strength": 0.20,
    "Earnings Quality": 0.10,
    "Growth & Smart Money": 0.10,
}
EXPERIMENT_FACTOR_WEIGHTS = {
    "Value & Franchise": {
        "EBIT/TEV (%)": 0.60,
        "P/E Ratio": 0.20,
        "Operating Cash Flow / Assets (%)": 0.20,
    },
    "Quality & Moat": {
        "Gross Profitability": 0.40,
        "ROC (%)": 0.30,
        "Gross Margin Stability (0-1)": 0.30,
    },
    "Financial Strength": {
        "Return on Assets (%)": 0.35,
        "Current Ratio": 0.35,
        "Debt/Equity": 0.30,
    },
    "Earnings Quality": {
        "STA (%)": 0.50,
        "Change in SNOA (pp)": 0.50,
    },
    "Growth & Smart Money": {
        "EPS Trend Consistency (0-1)": 0.35,
        "FCF Trend Consistency (0-1)": 0.35,
        "Net Share Issuance (NEQISS, %)": 0.30,
    },
}
EXPERIMENT_DIRECTIONS = {
    "EBIT/TEV (%)": True,
    "P/E Ratio": False,
    "Operating Cash Flow / Assets (%)": True,
    "Gross Profitability": True,
    "ROC (%)": True,
    "Gross Margin Stability (0-1)": True,
    "Return on Assets (%)": True,
    "Current Ratio": True,
    "Debt/Equity": False,
    "STA (%)": False,
    "Change in SNOA (pp)": False,
    "EPS Trend Consistency (0-1)": True,
    "FCF Trend Consistency (0-1)": True,
    "Net Share Issuance (NEQISS, %)": False,
}
EXPERIMENT_SECTOR_EXCLUSIONS = {"Financials", "Utilities", "Real Estate"}
EXPERIMENT_REBALANCE_DATES = REBALANCE_DATES[:-1]

ALIASES = {
    "revenue": ["Total Revenue", "Operating Revenue"],
    "gross_profit": ["Gross Profit"],
    "cost_revenue": ["Cost Of Revenue", "Cost of Revenue"],
    "operating_income": ["Operating Income", "Operating Income Loss", "EBIT"],
    "net_income": [
        "Net Income",
        "Net Income Common Stockholders",
        "Net Income From Continuing Operations",
    ],
    "basic_shares": ["Basic Average Shares"],
    "assets": ["Total Assets"],
    "equity": [
        "Stockholders Equity",
        "Total Equity Gross Minority Interest",
        "Common Stock Equity",
    ],
    "debt": ["Total Debt"],
    "cash": [
        "Cash Cash Equivalents And Short Term Investments",
        "Cash And Cash Equivalents",
        "Cash And Short Term Investments",
    ],
    "current_assets": ["Current Assets"],
    "current_liabilities": ["Current Liabilities"],
    "cfo": [
        "Operating Cash Flow",
        "Cash Flow From Continuing Operating Activities",
        "Total Cash From Operating Activities",
    ],
    "capex": ["Capital Expenditure", "Capital Expenditures"],
}


def column_index(frame, target_date):
    if frame is None or frame.empty:
        return None
    target = pd.Timestamp(target_date).normalize()
    candidates = []
    for index, value in enumerate(frame.columns):
        try:
            date = pd.Timestamp(value).normalize()
        except (TypeError, ValueError):
            continue
        if date <= target:
            candidates.append((date, index))
    if not candidates:
        return None
    date, index = max(candidates, key=lambda item: item[0])
    return index if target - date <= pd.Timedelta(days=75) else None


def value_at(frame, aliases, target_date):
    index = column_index(frame, target_date)
    return get_value(frame, aliases, index) if index is not None else np.nan


def fiscal_metric_row(ticker, record, universe_row, rebalance_date, price_data):
    income = statement(record.get("income"))
    balance = statement(record.get("balance"))
    cashflow = statement(record.get("cashflow"))
    if income.empty:
        return None

    cutoff = pd.Timestamp(rebalance_date).normalize() - FISCAL_LAG
    available_dates = [
        pd.Timestamp(value).normalize()
        for value in income.columns
        if pd.Timestamp(value).normalize() <= cutoff
    ]
    if not available_dates:
        return None
    fiscal_date = max(available_dates)
    income_index = column_index(income, fiscal_date)
    if income_index is None:
        return None

    def at(frame, key, date=fiscal_date):
        return value_at(frame, ALIASES[key], date)

    revenue = at(income, "revenue")
    gross_profit = at(income, "gross_profit")
    cost_of_revenue = at(income, "cost_revenue")
    if pd.isna(gross_profit) and pd.notna(revenue) and pd.notna(cost_of_revenue):
        gross_profit = revenue - cost_of_revenue

    operating_income = at(income, "operating_income")
    net_income = at(income, "net_income")
    assets = at(balance, "assets")
    equity = at(balance, "equity")
    debt = at(balance, "debt")
    if pd.isna(debt):
        current_debt = value_at(
            balance, ["Current Debt", "Current Debt And Lease Obligation"], fiscal_date
        )
        long_debt = value_at(
            balance,
            ["Long Term Debt", "Long Term Debt And Capital Lease Obligation"],
            fiscal_date,
        )
        if pd.notna(current_debt) or pd.notna(long_debt):
            debt = (0 if pd.isna(current_debt) else current_debt) + (
                0 if pd.isna(long_debt) else long_debt
            )
    cash = at(balance, "cash")
    shares = value_at(balance, SHARE_COUNT_ALIASES, fiscal_date)
    current_assets = at(balance, "current_assets")
    current_liabilities = at(balance, "current_liabilities")
    cfo = at(cashflow, "cfo")
    capex = at(cashflow, "capex")
    fcf = cfo + capex if pd.notna(cfo) and pd.notna(capex) else np.nan

    prior_dates = sorted(
        {
            pd.Timestamp(value).normalize()
            for value in income.columns
            if pd.Timestamp(value).normalize() < fiscal_date
        },
        reverse=True,
    )
    prior_balance_date = prior_dates[0] if prior_dates else None
    prior_assets = (
        value_at(balance, ALIASES["assets"], prior_balance_date)
        if prior_balance_date is not None
        else np.nan
    )
    prior_shares = (
        value_at(balance, SHARE_COUNT_ALIASES, prior_balance_date)
        if prior_balance_date is not None
        else np.nan
    )
    def snoa_at_date(date, earlier_dates):
        if not earlier_dates:
            return np.nan
        dated_debt = value_at(balance, ALIASES["debt"], date)
        if pd.isna(dated_debt):
            current_debt = value_at(
                balance, ["Current Debt", "Current Debt And Lease Obligation"], date
            )
            long_debt = value_at(
                balance,
                ["Long Term Debt", "Long Term Debt And Capital Lease Obligation"],
                date,
            )
            if pd.notna(current_debt) or pd.notna(long_debt):
                dated_debt = (0 if pd.isna(current_debt) else current_debt) + (
                    0 if pd.isna(long_debt) else long_debt
                )
        dated_equity = value_at(balance, ALIASES["equity"], date)
        dated_cash = value_at(balance, ALIASES["cash"], date)
        dated_prior_assets = value_at(
            balance, ALIASES["assets"], earlier_dates[0]
        )
        numerator = (
            dated_debt + dated_equity - dated_cash
            if all(pd.notna(value) for value in [dated_debt, dated_equity, dated_cash])
            else np.nan
        )
        return safe_div(numerator, positive(dated_prior_assets)) * 100

    previous_snoa = (
        snoa_at_date(prior_dates[0], prior_dates[1:])
        if prior_dates
        else np.nan
    )

    eps_observations = []
    fcf_observations = []
    for date in [fiscal_date, *prior_dates[:2]]:
        eps = value_at(income, ["Basic EPS"], date)
        if pd.isna(eps):
            annual_net_income = value_at(income, ALIASES["net_income"], date)
            average_shares = value_at(income, ALIASES["basic_shares"], date)
            eps = safe_div(annual_net_income, positive(average_shares))
        eps_observations.append(eps)

        annual_cfo = value_at(cashflow, ALIASES["cfo"], date)
        annual_capex = value_at(cashflow, ALIASES["capex"], date)
        fcf_observations.append(
            annual_cfo + annual_capex
            if pd.notna(annual_cfo) and pd.notna(annual_capex)
            else np.nan
        )

    snoa_numerator = (
        debt + equity - cash
        if not any(pd.isna(value) for value in [debt, equity, cash])
        else np.nan
    )
    sta = (
        safe_div(net_income - cfo, positive(assets)) * 100
        if pd.notna(net_income) and pd.notna(cfo)
        else np.nan
    )
    snoa = safe_div(snoa_numerator, positive(prior_assets)) * 100
    debt_to_equity = safe_div(debt, positive(equity))
    current_ratio = safe_div(positive(current_assets), positive(current_liabilities))
    gross_profitability = safe_div(gross_profit, positive(assets))
    gross_margins = []
    for date in [fiscal_date, *prior_dates[:2]]:
        dated_revenue = value_at(income, ALIASES["revenue"], date)
        dated_gross_profit = value_at(income, ALIASES["gross_profit"], date)
        dated_cost = value_at(income, ALIASES["cost_revenue"], date)
        if pd.isna(dated_gross_profit) and pd.notna(dated_revenue) and pd.notna(dated_cost):
            dated_gross_profit = dated_revenue - dated_cost
        gross_margins.append(
            safe_div(dated_gross_profit, positive(dated_revenue))
        )
    valid_margins = pd.Series(gross_margins, dtype=float).dropna()
    margin_mean = valid_margins.mean()
    gross_margin_stability = (
        margin_mean / (margin_mean + valid_margins.std(ddof=0))
        if len(valid_margins) == 3 and margin_mean > 0
        else np.nan
    )
    invested_capital = (
        debt + equity - cash
        if not any(pd.isna(value) for value in [debt, equity, cash])
        else np.nan
    )
    roc = safe_div(operating_income, positive(invested_capital)) * 100

    price_close = price_at(price_data, rebalance_date, "Close")
    shares_for_cap = positive(shares)
    market_cap = (
        price_close * shares_for_cap
        if pd.notna(price_close) and pd.notna(shares_for_cap)
        else np.nan
    )
    enterprise_value = (
        market_cap
        + (0 if pd.isna(debt) else debt)
        - (0 if pd.isna(cash) else cash)
        if pd.notna(market_cap)
        else np.nan
    )
    ebit_tev = safe_div(operating_income, positive(enterprise_value)) * 100
    pe_ratio = safe_div(market_cap, positive(net_income))
    net_share_issuance = (
        safe_div(shares - prior_shares, positive(prior_shares)) * 100
        if pd.notna(shares) and pd.notna(prior_shares)
        else np.nan
    )

    return {
        "Company": universe_row["Company"],
        "Ticker": ticker,
        "Sector": universe_row["Sector"],
        "Fiscal Date": fiscal_date,
        "Rebalance Date": pd.Timestamp(rebalance_date),
        "Shares Outstanding": shares,
        "Market Cap": market_cap,
        "EBIT/TEV (%)": ebit_tev,
        "P/E Ratio": pe_ratio,
        "ROC (%)": roc,
        "STA (%)": sta,
        "SNOA (%)": snoa,
        "Change in SNOA (pp)": (
            snoa - previous_snoa
            if pd.notna(snoa) and pd.notna(previous_snoa)
            else np.nan
        ),
        "Debt/Equity": debt_to_equity if pd.notna(equity) and equity > 0 else np.nan,
        "Gross Profitability": gross_profitability,
        "Gross Margin Stability (0-1)": gross_margin_stability,
        "Return on Assets (%)": safe_div(net_income, positive(assets)) * 100,
        "Operating Cash Flow / Assets (%)": safe_div(cfo, positive(assets)) * 100,
        "EPS Trend Consistency (0-1)": trend_consistency(eps_observations),
        "FCF Trend Consistency (0-1)": trend_consistency(fcf_observations),
        "Current Ratio": current_ratio,
        "Net Share Issuance (NEQISS, %)": net_share_issuance,
        "Trailing 1-Year Price Return (%)": price_return(price_data, rebalance_date),
    }


def price_at(frame, date, column):
    if frame is None or frame.empty or column not in frame:
        return np.nan
    dates = frame.index[frame.index <= pd.Timestamp(date).normalize()]
    if len(dates) == 0:
        return np.nan
    return pd.to_numeric(frame.loc[dates[-1], column], errors="coerce")


def price_return(frame, date):
    if frame is None or frame.empty or "Adj Close" not in frame:
        return np.nan
    current_date = frame.index[frame.index <= pd.Timestamp(date).normalize()]
    past_date = frame.index[
        frame.index <= pd.Timestamp(date).normalize() - pd.Timedelta(days=365)
    ]
    if len(current_date) == 0 or len(past_date) == 0:
        return np.nan
    current = pd.to_numeric(frame.loc[current_date[-1], "Adj Close"], errors="coerce")
    prior = pd.to_numeric(frame.loc[past_date[-1], "Adj Close"], errors="coerce")
    return (current / prior - 1) * 100 if pd.notna(current) and prior > 0 else np.nan


def fetch_price_history(ticker, period_start, period_end):
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
    params = {
        "period1": int(period_start.timestamp()),
        "period2": int(period_end.timestamp()),
        "interval": "1d",
        "events": "div,splits",
    }
    for attempt in range(4):
        try:
            response = requests.get(
                url,
                params=params,
                headers={"User-Agent": "Mozilla/5.0 (compatible; ScreenerBacktest/1.0)"},
                timeout=30,
            )
            if response.status_code == 429 or response.status_code >= 500:
                if attempt < 3:
                    time.sleep(2**attempt)
                    continue
            response.raise_for_status()
            chart = response.json().get("chart", {})
            result = chart.get("result")
            if not result:
                message = chart.get("error") or {"message": "No price history returned"}
                return ticker, None, str(message)
            item = result[0]
            quote = item.get("indicators", {}).get("quote", [{}])[0]
            adjusted = item.get("indicators", {}).get("adjclose", [{}])[0].get(
                "adjclose", []
            )
            timestamps = item.get("timestamp", [])
            dates = (
                pd.to_datetime(timestamps, unit="s", utc=True)
                .tz_convert("America/New_York")
                .tz_localize(None)
                .normalize()
            )
            frame = pd.DataFrame(
                {
                    "Date": dates,
                    "Close": quote.get("close", []),
                    "Adj Close": adjusted,
                }
            ).dropna(subset=["Close"])
            frame["Ticker"] = ticker
            return ticker, frame, None
        except requests.RequestException as error:
            if attempt == 3:
                return ticker, None, str(error)
            time.sleep(2**attempt)
        except (KeyError, TypeError, ValueError) as error:
            return ticker, None, str(error)
    return ticker, None, "Price download failed after retries"


def download_prices(tickers, refresh=False):
    if PRICE_FILE.exists() and not refresh:
        prices = pd.read_csv(PRICE_FILE, parse_dates=["Date"])
        return {
            ticker: frame.set_index("Date").sort_index()
            for ticker, frame in prices.groupby("Ticker")
        }

    results = {}
    failures = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = {
            pool.submit(fetch_price_history, ticker, PRICE_START, PRICE_END): ticker
            for ticker in tickers
        }
        for future in as_completed(futures):
            ticker, frame, error = future.result()
            if frame is None or frame.empty:
                failures.append((ticker, error or "No rows returned"))
            else:
                results[ticker] = frame
            completed = len(results) + len(failures)
            if completed % 50 == 0 or completed == len(futures):
                print(
                    f"Downloaded price history for {completed}/{len(futures)} tickers "
                    f"({len(results)} with data)."
                )

    if not results:
        raise RuntimeError("Yahoo Finance returned no usable historical prices.")
    all_prices = pd.concat(results.values(), ignore_index=True)
    all_prices.to_csv(PRICE_FILE, index=False, compression="gzip")
    if failures:
        print(f"Price history unavailable for {len(failures)} tickers.")
    return {
        ticker: frame.set_index("Date").sort_index()
        for ticker, frame in all_prices.groupby("Ticker")
    }


def nearest_date(index, target):
    choices = index[index <= pd.Timestamp(target).normalize()]
    return choices[-1] if len(choices) else None


def portfolio_nav(strategy, rebalance_dates, selections, prices, benchmark_prices):
    calendar = benchmark_prices.index
    daily_returns = pd.Series(np.nan, index=calendar, dtype=float)
    if nearest_date(calendar, rebalance_dates[0]) is None:
        raise ValueError("Benchmark data does not cover the first rebalance date.")
    first_invested_date = None
    last_invested_date = None
    asset_prices = pd.DataFrame(
        {
            ticker: frame["Adj Close"]
            for ticker, frame in prices.items()
            if "Adj Close" in frame
        }
    ).reindex(calendar).ffill()

    for index, requested_start in enumerate(rebalance_dates[:-1]):
        requested_end = rebalance_dates[index + 1]
        start = nearest_date(calendar, requested_start)
        end = nearest_date(calendar, requested_end)
        if start is None or end is None or end <= start:
            continue
        holdings = selections.get(strategy, {}).get(pd.Timestamp(requested_start))
        if holdings is None or holdings.empty:
            continue
        holdings = holdings.copy()
        tickers = [ticker for ticker in holdings["Ticker"] if ticker in asset_prices]
        if not tickers:
            continue
        start_prices = asset_prices.loc[start, tickers]
        valid = start_prices.notna() & start_prices.gt(0)
        holdings = holdings.set_index("Ticker").loc[
            [ticker for ticker in tickers if valid.get(ticker, False)]
        ]
        if holdings.empty:
            continue
        start_prices = start_prices.loc[holdings.index]
        caps = pd.to_numeric(holdings["Market Cap"], errors="coerce").where(
            lambda values: values > 0
        )
        weights = caps / caps.sum()
        if weights.isna().all() or not np.isfinite(weights.sum()) or weights.sum() <= 0:
            weights = pd.Series(1 / len(holdings), index=holdings.index)
        else:
            weights = weights.fillna(0) / weights.sum()
        holdings["Weight (%)"] = weights * 100
        selections[strategy][pd.Timestamp(requested_start)] = holdings.reset_index()

        segment_dates = calendar[(calendar >= start) & (calendar <= end)]
        prices_segment = asset_prices.loc[segment_dates, holdings.index]
        relative = prices_segment.divide(start_prices, axis=1)
        segment_nav = relative.mul(weights, axis=1).sum(axis=1, min_count=1)
        if segment_nav.empty or pd.isna(segment_nav.iloc[0]) or segment_nav.iloc[0] == 0:
            continue
        segment_nav = segment_nav / segment_nav.iloc[0]
        segment_returns = segment_nav.pct_change()
        if first_invested_date is None:
            first_invested_date = start
        last_invested_date = end
        daily_returns.loc[start] = 0.0
        daily_returns.loc[segment_dates[1:]] = segment_returns.iloc[1:].to_numpy()

    if first_invested_date is None:
        return pd.Series(dtype=float), pd.Series(dtype=float)
    daily_returns = daily_returns.loc[first_invested_date:last_invested_date].fillna(0.0)
    return (1 + daily_returns).cumprod(), daily_returns


def performance_metrics(nav, daily_returns, benchmark_nav, benchmark_returns):
    if nav.empty or daily_returns.empty:
        return {}
    total_return = nav.iloc[-1] / nav.iloc[0] - 1
    elapsed_days = max((nav.index[-1] - nav.index[0]).days, 1)
    cagr = (1 + total_return) ** (365.25 / elapsed_days) - 1
    volatility = daily_returns.std(ddof=1) * np.sqrt(252)
    sharpe = (
        daily_returns.mean() / daily_returns.std(ddof=1) * np.sqrt(252)
        if daily_returns.std(ddof=1) > 0
        else np.nan
    )
    downside = daily_returns.clip(upper=0).pow(2).mean() ** 0.5 * np.sqrt(252)
    sortino = (
        daily_returns.mean() * 252 / downside if downside > 0 else np.nan
    )
    drawdown = nav / nav.cummax() - 1
    aligned_benchmark = benchmark_nav.reindex(nav.index).dropna()
    benchmark_total = (
        aligned_benchmark.iloc[-1] / aligned_benchmark.iloc[0] - 1
        if not aligned_benchmark.empty
        else np.nan
    )
    return {
        "Total Return (%)": total_return * 100,
        "CAGR (%)": cagr * 100,
        "Years Analyzed": elapsed_days / 365.25,
        "Start Date": nav.index[0].date(),
        "End Date": nav.index[-1].date(),
        "Volatility (%)": volatility * 100,
        "Sharpe Ratio": sharpe,
        "Sortino Ratio": sortino,
        "Maximum Drawdown (%)": drawdown.min() * 100,
        "Benchmark Return (%)": benchmark_total * 100,
        "Excess Return (%)": (total_return - benchmark_total) * 100,
    }


def winsorize(values, lower=0.02, upper=0.98):
    eligible = values.dropna()
    if eligible.empty:
        return values
    low, high = eligible.quantile([lower, upper])
    return values.clip(lower=low, upper=high)


def ranked_factor(values, sectors, scope, higher_is_better):
    grouping = sectors if scope == "sector" else pd.Series("Universe", index=values.index)
    ranks = values.groupby(grouping, dropna=False).rank(method="average", ascending=True)
    counts = values.groupby(grouping, dropna=False).transform("count")
    scores = (ranks - 1).div((counts - 1).where(counts.gt(1))).mul(100)
    scores = scores.where(counts.gt(1), 50).where(values.notna())
    return scores if higher_is_better else 100 - scores


def rank_experiment_signals(
    signals, *, percentile_scope="sector", safety_gate=True, equal_group_weights=False
):
    ranked = signals.copy()
    sectors = ranked["Sector"]
    safety_flags = pd.DataFrame(index=ranked.index)
    for metric in ["STA (%)", "SNOA (%)", "Debt/Equity"]:
        values = pd.to_numeric(ranked[metric], errors="coerce")
        if metric == "Debt/Equity":
            values = values.where(values.gt(0))
            values = values.mask(sectors.isin(EXPERIMENT_SECTOR_EXCLUSIONS))
        values = winsorize(values)
        safety_rank = values.groupby(sectors, dropna=False).rank(
            method="average", ascending=True, pct=True
        )
        safety_flags[metric] = safety_rank.ge(0.95) & safety_rank.notna()
    ranked["Safety Gate"] = ~safety_flags.any(axis=1)

    group_scores = pd.DataFrame(index=ranked.index)
    for group, factors in EXPERIMENT_FACTOR_WEIGHTS.items():
        scores = {}
        for metric, weight in factors.items():
            values = pd.to_numeric(ranked[metric], errors="coerce")
            if metric in {"P/E Ratio", "Debt/Equity", "Current Ratio"}:
                values = values.where(values.gt(0))
            if metric == "P/E Ratio":
                values = values.where(values.le(1000))
            if metric == "Debt/Equity":
                values = values.where(values.le(50))
            if metric == "Current Ratio":
                values = values.where(values.le(10))
            if metric in {"ROC (%)", "EBIT/TEV (%)"}:
                values = values.where(values.abs().le(500))
            if metric not in {
                "EPS Trend Consistency (0-1)",
                "FCF Trend Consistency (0-1)",
            }:
                values = winsorize(values)
            if metric in {"EBIT/TEV (%)", "STA (%)", "Debt/Equity"}:
                values = values.mask(sectors.isin(EXPERIMENT_SECTOR_EXCLUSIONS))
            if metric == "Current Ratio":
                medians = values.groupby(sectors, dropna=False).transform("median")
                values = -(values - medians).abs()
                direction = True
            else:
                direction = EXPERIMENT_DIRECTIONS[metric]
            scores[metric] = ranked_factor(
                values, sectors, percentile_scope, direction
            )

        score_frame = pd.DataFrame(scores, index=ranked.index)
        factor_weights = pd.Series(factors, dtype=float)
        available = score_frame.notna().mul(factor_weights).sum(axis=1)
        group_scores[group] = (
            score_frame.mul(factor_weights, axis=1).sum(axis=1)
            / available.replace(0, np.nan)
        )

    group_weights = pd.Series(
        {group: 0.2 for group in group_scores.columns}
        if equal_group_weights
        else EXPERIMENT_GROUP_WEIGHTS,
        dtype=float,
    )
    available_weights = group_scores.notna().mul(group_weights).sum(axis=1)
    ranked["Composite Score"] = (
        group_scores.mul(group_weights, axis=1).sum(axis=1)
        / available_weights.replace(0, np.nan)
    )
    eligible = group_scores.notna().sum(axis=1).ge(3)
    if safety_gate:
        eligible &= ranked["Safety Gate"]
    ranked["Overall Rank"] = np.nan
    ranked.loc[eligible, "Overall Rank"] = (
        ranked.loc[eligible, "Composite Score"]
        .rank(method="min", ascending=False)
    )
    ranked["Eligible"] = eligible
    return ranked


def experiment_selections(signals):
    scores = {
        "Safety Gate OFF": rank_experiment_signals(
            signals, safety_gate=False
        ),
        "Safety Gate ON": rank_experiment_signals(
            signals, safety_gate=True
        ),
        "Equal-Weight Groups": rank_experiment_signals(
            signals, safety_gate=True, equal_group_weights=True
        ),
        "Value-First Weights": rank_experiment_signals(
            signals, safety_gate=True
        ),
        "Universe-Wide Percentiles": rank_experiment_signals(
            signals, percentile_scope="universe", safety_gate=True
        ),
        "Sector-Relative Percentiles": rank_experiment_signals(
            signals, percentile_scope="sector", safety_gate=True
        ),
    }
    selections = {}
    for name, ranked in scores.items():
        selections[name] = (
            ranked[ranked["Eligible"]]
            .sort_values(["Composite Score", "Ticker"], ascending=[False, True])
            .head(50)
            .copy()
        )

    core = scores["Value-First Weights"]
    candidates = (
        core[core["Eligible"]]
        .sort_values(["Composite Score", "Ticker"], ascending=[False, True])
        .head(100)
        .copy()
    )
    sector_cashflow_medians = pd.to_numeric(
        signals["Operating Cash Flow / Assets (%)"], errors="coerce"
    ).groupby(signals["Sector"], dropna=False).transform("median")
    candidates = candidates[
        pd.to_numeric(candidates["Net Share Issuance (NEQISS, %)"], errors="coerce").le(0)
        & pd.to_numeric(
            candidates["Operating Cash Flow / Assets (%)"], errors="coerce"
        ).gt(sector_cashflow_medians.reindex(candidates.index))
    ]
    selections["Core Top 50"] = selections["Value-First Weights"]
    selections["Buyback + Cash Flow Overlay"] = candidates.head(50).copy()
    return selections


def parse_factor_archive(content, wanted_columns):
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        name = next(
            file_name
            for file_name in archive.namelist()
            if file_name.lower().endswith(".csv")
        )
        lines = archive.read(name).decode("latin-1").splitlines()
    start = next(
        index
        for index, line in enumerate(lines)
        if re.match(r"^\s*\d{6}\s*,", line)
    )
    end = start
    while end < len(lines) and re.match(r"^\s*\d{6}\s*,", lines[end]):
        end += 1
    frame = pd.read_csv(
        io.StringIO("\n".join(lines[start - 1 : end])),
        skipinitialspace=True,
    )
    frame.columns = [str(column).strip() for column in frame.columns]
    date_column = frame.columns[0]
    frame = frame.rename(columns={date_column: "Month"})
    frame["Month"] = pd.to_numeric(frame["Month"], errors="coerce")
    frame = frame[frame["Month"].between(190001, 209912)].copy()
    frame["Date"] = pd.to_datetime(
        frame["Month"].astype("Int64").astype(str), format="%Y%m"
    ) + pd.offsets.MonthEnd(0)
    for column in wanted_columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame.set_index("Date")[wanted_columns].dropna(how="all") / 100


def ensure_factor_returns():
    if FACTOR_FILE.exists():
        factors = pd.read_csv(FACTOR_FILE, parse_dates=["Date"]).set_index("Date")
        return factors
    urls = {
        "ff3": (
            "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
            "F-F_Research_Data_Factors_CSV.zip"
        ),
        "momentum": (
            "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
            "F-F_Momentum_Factor_CSV.zip"
        ),
    }
    ff3_response = requests.get(urls["ff3"], timeout=30)
    ff3_response.raise_for_status()
    momentum_response = requests.get(urls["momentum"], timeout=30)
    momentum_response.raise_for_status()
    ff3 = parse_factor_archive(
        ff3_response.content, ["Mkt-RF", "SMB", "HML", "RF"]
    )
    momentum = parse_factor_archive(momentum_response.content, ["Mom"])
    factors = ff3.join(momentum, how="inner").rename(
        columns={"Mkt-RF": "Mkt-RF", "Mom": "WML"}
    )
    factors.index.name = "Date"
    factors.reset_index().to_csv(FACTOR_FILE, index=False)
    return factors


def factor_alpha(monthly_returns, factors, factor_columns):
    sample = pd.concat(
        [
            monthly_returns.rename("Portfolio"),
            factors[factor_columns + ["RF"]],
        ],
        axis=1,
        join="inner",
    ).dropna()
    if len(sample) < max(24, len(factor_columns) + 3):
        return np.nan, np.nan, len(sample)
    target = sample["Portfolio"] - sample["RF"]
    design = np.column_stack(
        [np.ones(len(sample)), sample[factor_columns].to_numpy()]
    )
    coefficients, _, _, _ = np.linalg.lstsq(design, target.to_numpy(), rcond=None)
    residuals = target.to_numpy() - design @ coefficients
    degrees_freedom = len(sample) - design.shape[1]
    residual_variance = float(residuals @ residuals) / degrees_freedom
    covariance = residual_variance * np.linalg.pinv(design.T @ design)
    alpha_se = math.sqrt(max(float(covariance[0, 0]), 0))
    alpha_t = coefficients[0] / alpha_se if alpha_se > 0 else np.nan
    return coefficients[0] * 12 * 100, alpha_t, len(sample)


def sector_comparison_metrics(
    variant,
    variant_selections,
    signals_by_date,
    prices,
    benchmark_prices,
    portfolio_returns,
):
    sector_weights_by_date = []
    matched_returns = []
    dates = list(EXPERIMENT_REBALANCE_DATES)
    calendar = benchmark_prices.index
    for rebalance_date, next_rebalance_date in zip(dates[:-1], dates[1:]):
        holdings = variant_selections.get(pd.Timestamp(rebalance_date))
        signals = signals_by_date.get(pd.Timestamp(rebalance_date))
        if holdings is None or holdings.empty or signals is None:
            continue
        start = nearest_date(calendar, rebalance_date)
        end = nearest_date(calendar, next_rebalance_date)
        if start is None or end is None or end <= start:
            continue
        if "Weight (%)" not in holdings:
            continue
        sector_weights = (
            pd.to_numeric(holdings["Weight (%)"], errors="coerce")
            .groupby(holdings["Sector"])
            .sum(min_count=1)
            .div(100)
            .dropna()
        )
        if sector_weights.empty:
            continue
        sector_weights_by_date.append(sector_weights)
        segment_dates = calendar[(calendar >= start) & (calendar <= end)]
        sector_returns = {}
        for sector in sector_weights.index:
            sector_tickers = signals.loc[
                signals["Sector"].eq(sector), "Ticker"
            ].astype(str)
            sector_prices = pd.DataFrame(
                {
                    ticker: prices[ticker]["Adj Close"]
                    for ticker in sector_tickers
                    if ticker in prices and "Adj Close" in prices[ticker]
                }
            ).reindex(segment_dates).ffill()
            if sector_prices.empty:
                continue
            sector_returns[sector] = sector_prices.pct_change(fill_method=None).mean(
                axis=1
            ).fillna(0)
        if not sector_returns:
            continue
        matched = pd.DataFrame(sector_returns).mul(sector_weights, axis=1).sum(axis=1)
        matched = matched.reindex(segment_dates).fillna(0)
        matched_returns.append(matched.iloc[1:])

    active_sharpe = np.nan
    if matched_returns:
        benchmark_returns = pd.concat(matched_returns).sort_index()
        aligned_portfolio = portfolio_returns.reindex(
            benchmark_returns.index
        ).fillna(0)
        active = aligned_portfolio - benchmark_returns
        active_sharpe = (
            active.mean() / active.std(ddof=1) * np.sqrt(252)
            if active.std(ddof=1) > 0
            else np.nan
        )

    concentration = []
    for holdings in variant_selections.values():
        if holdings is None or holdings.empty or "Weight (%)" not in holdings:
            continue
        weights = pd.to_numeric(holdings["Weight (%)"], errors="coerce").dropna()
        sectors = holdings.loc[weights.index, "Sector"]
        sector_weights = weights.groupby(sectors).sum() / 100
        if not sector_weights.empty:
            concentration.append(
                {
                    "max_sector": sector_weights.max() * 100,
                    "hhi": sector_weights.pow(2).sum(),
                }
            )
    return {
        "Sector-Adjusted Sharpe": active_sharpe,
        "Mean Largest Sector Weight (%)": (
            np.mean([item["max_sector"] for item in concentration])
            if concentration
            else np.nan
        ),
        "Mean Sector HHI": (
            np.mean([item["hhi"] for item in concentration])
            if concentration
            else np.nan
        ),
    }


def build_experiments(signals_by_date, prices, benchmark_prices):
    selections_by_variant = {
        name: {} for name in EXPERIMENT_VARIANTS
    }
    source_by_date = {}
    for rebalance_date, signals in signals_by_date.items():
        variant_selections = experiment_selections(signals)
        source_by_date[pd.Timestamp(rebalance_date)] = signals
        for name, selected in variant_selections.items():
            selected = selected.copy()
            selected["Rebalance Date"] = pd.Timestamp(rebalance_date)
            selections_by_variant[name][pd.Timestamp(rebalance_date)] = selected

    factors = ensure_factor_returns()
    calendar = benchmark_prices.index[
        (benchmark_prices.index >= nearest_date(benchmark_prices.index, EXPERIMENT_REBALANCE_DATES[0]))
        & (benchmark_prices.index <= nearest_date(benchmark_prices.index, REBALANCE_DATES[-1]))
    ]
    benchmark_nav = (
        benchmark_prices.loc[calendar, "Adj Close"]
        / benchmark_prices.loc[calendar[0], "Adj Close"]
    )
    nav_frame = pd.DataFrame(index=calendar)
    nav_frame.index.name = "Date"
    nav_frame["S&P 500 (SPY)"] = benchmark_nav * 100
    summaries = []
    holdings_frames = []
    all_variant_navs = {}
    for variant, experiment in EXPERIMENT_VARIANTS.items():
        variant_map = {variant: selections_by_variant[variant]}
        nav, daily_returns = portfolio_nav(
            variant,
            REBALANCE_DATES,
            variant_map,
            prices,
            benchmark_prices,
        )
        if nav.empty:
            raise RuntimeError(f"No investable holdings were available for {variant}.")
        nav_frame[variant] = nav.reindex(calendar) / nav.iloc[0] * 100
        all_variant_navs[variant] = (nav, daily_returns)
        metrics = performance_metrics(
            nav,
            daily_returns,
            benchmark_nav.reindex(nav.index).ffill(),
            benchmark_nav.pct_change().reindex(nav.index).fillna(0),
        )
        mar_daily = (1.05 ** (1 / 252)) - 1
        downside_deviation = (
            daily_returns.sub(mar_daily).clip(upper=0).pow(2).mean() ** 0.5
            * np.sqrt(252)
        )
        metrics["Sortino Ratio (MAR 5%)"] = (
            (daily_returns.mean() - mar_daily) * 252 / downside_deviation
            if downside_deviation > 0
            else np.nan
        )
        metrics["Downside Volatility (MAR 5%, %)"] = downside_deviation * 100
        metrics["Maximum Drawdown (%)"] = (nav / nav.cummax() - 1).min() * 100
        selected_dates = selections_by_variant[variant]
        metrics["Mean Holdings"] = (
            np.mean([len(frame) for frame in selected_dates.values()])
            if selected_dates
            else 0
        )
        if experiment == "Experiment 3":
            metrics.update(
                sector_comparison_metrics(
                    variant,
                    selected_dates,
                    source_by_date,
                    prices,
                    benchmark_prices,
                    daily_returns,
                )
            )
        metrics["Experiment"] = experiment
        metrics["Variant"] = variant

        variant_frames = []
        for rebalance_date, selected in selected_dates.items():
            if selected.empty:
                continue
            output = selected.copy()
            output["Variant"] = variant
            variant_frames.append(output)
        if variant_frames:
            holdings_frames.extend(variant_frames)
        summaries.append(metrics)

    monthly_returns = {
        variant: nav.resample("ME").last().pct_change().dropna()
        for variant, (nav, _) in all_variant_navs.items()
    }
    factor_columns = ["Mkt-RF", "SMB", "HML"]
    for item in summaries:
        if item["Experiment"] != "Experiment 4":
            continue
        monthly = monthly_returns[item["Variant"]]
        ff3_alpha, ff3_t, ff3_n = factor_alpha(monthly, factors, factor_columns)
        carhart_alpha, carhart_t, carhart_n = factor_alpha(
            monthly, factors, factor_columns + ["WML"]
        )
        item["FF3 Alpha (Annualized, %)"] = ff3_alpha
        item["FF3 Alpha t-stat"] = ff3_t
        item["Carhart Alpha (Annualized, %)"] = carhart_alpha
        item["Carhart Alpha t-stat"] = carhart_t
        item["Factor Months"] = min(ff3_n, carhart_n)

    summary = pd.DataFrame(summaries)
    summary.to_csv(EXPERIMENT_SUMMARY_FILE, index=False)
    nav_frame.reset_index().to_csv(EXPERIMENT_NAV_FILE, index=False)
    holdings = (
        pd.concat(holdings_frames, ignore_index=True)
        if holdings_frames
        else pd.DataFrame()
    )
    holdings.to_csv(EXPERIMENT_HOLDINGS_FILE, index=False)
    print(
        f"Saved {EXPERIMENT_SUMMARY_FILE.name}, {EXPERIMENT_NAV_FILE.name}, "
        f"and {EXPERIMENT_HOLDINGS_FILE.name}."
    )


def main():
    parser = argparse.ArgumentParser(
        description="Build the comparative value-first ranking backtests."
    )
    parser.add_argument(
        "--refresh-prices",
        action="store_true",
        help="Redownload adjusted prices instead of using the bundled price file.",
    )
    args = parser.parse_args()

    metrics = pd.read_csv(METRICS_FILE)
    universe = metrics[["Ticker", "Company", "Sector"]].drop_duplicates("Ticker")
    with CACHE_FILE.open("rb") as handle:
        records = pickle.load(handle)
    tickers = sorted(set(universe["Ticker"].astype(str)) | {BENCHMARK})
    prices = download_prices(tickers, refresh=args.refresh_prices)
    benchmark_prices = prices.get(BENCHMARK)
    if benchmark_prices is None or benchmark_prices.empty:
        raise RuntimeError("Could not retrieve SPY benchmark prices.")

    universe_by_ticker = universe.set_index("Ticker")
    experiment_signals = {}
    for rebalance_date in EXPERIMENT_REBALANCE_DATES:
        rows = []
        for ticker in universe["Ticker"].astype(str):
            record = records.get(ticker)
            if record is None:
                continue
            row = fiscal_metric_row(
                ticker,
                record,
                universe_by_ticker.loc[ticker],
                rebalance_date,
                prices.get(ticker),
            )
            if row:
                rows.append(row)
        signals = pd.DataFrame(rows)
        if signals.empty:
            raise RuntimeError(f"No historical signals for {rebalance_date.date()}.")
        experiment_signals[pd.Timestamp(rebalance_date)] = signals
        print(
            f"{rebalance_date.date()}: {len(signals)} companies with dated fundamentals"
        )

    build_experiments(experiment_signals, prices, benchmark_prices)
    print(f"Downloaded {len(prices) - 1}/{len(tickers) - 1} current constituent price series.")


if __name__ == "__main__":
    main()
