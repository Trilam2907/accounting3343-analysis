import argparse
import math
import pickle
import time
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
SUMMARY_FILE = ROOT / "sp500_backtest_summary.csv"
NAV_FILE = ROOT / "sp500_backtest_nav.csv"
HOLDINGS_FILE = ROOT / "sp500_backtest_holdings.csv"
PRICE_START = pd.Timestamp("2022-06-01", tz="UTC")
PRICE_END = pd.Timestamp("2026-07-02", tz="UTC")
REBALANCE_DATES = pd.to_datetime(
    ["2023-06-30", "2024-06-30", "2025-06-30", "2026-06-30"]
)
FISCAL_LAG = pd.Timedelta(days=180)
BENCHMARK = "SPY"

STRATEGIES = {
    "S1 · Full QV": "Safety-screened value, quality, and share-repurchase preference",
    "S2A · Naive Value": "Top 10% EBIT/TEV yield without safety screening",
    "S2B · Cleansed Value": "Top 10% EBIT/TEV yield after STA, SNOA, and debt/equity screens",
    "S3A · EBIT/TEV": "Top 10% highest EBIT/TEV yield",
    "S3B · Low P/E": "Top 10% lowest positive P/E",
    "S3C · ROC + EBIT/TEV": "Top 10% equal-weighted ROC and EBIT/TEV percentile ranks",
    "S4A · Cheap Only": "Top 20% highest EBIT/TEV yield",
    "S4B · Cheap + Quality": "Cheap pool filtered by profitability, FCF trend, and current ratio",
}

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
        "Debt/Equity": debt_to_equity,
        "Gross Profitability": gross_profitability,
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
    pd.DataFrame(failures, columns=["Ticker", "Error"]).to_csv(
        ROOT / "sp500_backtest_price_failures.csv", index=False
    )
    if failures:
        print(f"Price history unavailable for {len(failures)} tickers.")
    return {
        ticker: frame.set_index("Date").sort_index()
        for ticker, frame in all_prices.groupby("Ticker")
    }


def percentile(series, *, ascending=True):
    return pd.to_numeric(series, errors="coerce").rank(
        method="average", pct=True, ascending=ascending
    )


def exclude_worst_five_percent(frame, metrics):
    keep = pd.Series(True, index=frame.index)
    for metric in metrics:
        values = pd.to_numeric(frame[metric], errors="coerce")
        worst_rank = values.rank(method="first", ascending=False, pct=True)
        keep &= values.isna() | worst_rank.gt(0.05)
    return frame.loc[keep]


def top_fraction(frame, metric, fraction, *, ascending=False):
    candidates = frame.dropna(subset=[metric]).sort_values(
        [metric, "Ticker"],
        ascending=[ascending, True],
        kind="stable",
    )
    if candidates.empty:
        return candidates.copy()
    count = max(1, math.ceil(len(candidates) * fraction))
    return candidates.head(count).copy()


def selections_for_rebalance(signals, rebalance_date):
    selections = {}
    universe = signals.copy()
    base = universe.dropna(subset=["Market Cap"]).copy()
    safety_metrics = ["STA (%)", "SNOA (%)", "Debt/Equity"]
    safe_value = exclude_worst_five_percent(universe, safety_metrics).dropna(
        subset=["Market Cap"]
    )
    safe_qv = exclude_worst_five_percent(
        universe, safety_metrics
    )
    safe_qv = safe_qv[
        safe_qv["Trailing 1-Year Price Return (%)"].isna()
        | safe_qv["Trailing 1-Year Price Return (%)"].ge(-50)
    ].dropna(subset=["Market Cap"])

    cheap_qv = top_fraction(safe_qv, "EBIT/TEV (%)", 0.20)
    quality_columns = [
        "Gross Profitability",
        "EPS Trend Consistency (0-1)",
        "FCF Trend Consistency (0-1)",
    ]
    quality = cheap_qv.dropna(subset=quality_columns).copy()
    if not quality.empty:
        quality["Quality Score"] = pd.concat(
            [percentile(quality[column]) for column in quality_columns], axis=1
        ).mean(axis=1)
        quality_count = max(1, math.ceil(len(quality) * 0.50))
        quality["Buyback Priority"] = (
            pd.to_numeric(quality["Net Share Issuance (NEQISS, %)"], errors="coerce")
            .le(0)
            .astype(int)
        )
        quality = quality.sort_values(
            ["Buyback Priority", "Quality Score", "Ticker"],
            ascending=[False, False, True],
            kind="stable",
        ).head(quality_count)
    selections["S1 · Full QV"] = quality

    selections["S2A · Naive Value"] = top_fraction(
        base, "EBIT/TEV (%)", 0.10
    )
    selections["S2B · Cleansed Value"] = top_fraction(
        safe_value, "EBIT/TEV (%)", 0.10
    )
    selections["S3A · EBIT/TEV"] = top_fraction(
        base, "EBIT/TEV (%)", 0.10
    )
    positive_pe = base[pd.to_numeric(base["P/E Ratio"], errors="coerce").gt(0)]
    selections["S3B · Low P/E"] = top_fraction(
        positive_pe, "P/E Ratio", 0.10, ascending=True
    )

    combined = base.dropna(subset=["ROC (%)", "EBIT/TEV (%)"]).copy()
    if not combined.empty:
        combined["Selection Score"] = (
            percentile(combined["ROC (%)"])
            + percentile(combined["EBIT/TEV (%)"])
        ) / 2
        combined = combined.sort_values(
            ["Selection Score", "Ticker"], ascending=[False, True], kind="stable"
        )
        selections["S3C · ROC + EBIT/TEV"] = combined.head(
            max(1, math.ceil(len(combined) * 0.10))
        )
    else:
        selections["S3C · ROC + EBIT/TEV"] = combined

    cheap = top_fraction(base, "EBIT/TEV (%)", 0.20)
    selections["S4A · Cheap Only"] = cheap
    median_gp = pd.to_numeric(
        universe["Gross Profitability"], errors="coerce"
    ).median()
    quality_filter = (
        pd.to_numeric(cheap["Gross Profitability"], errors="coerce").gt(median_gp)
        & pd.to_numeric(
            cheap["FCF Trend Consistency (0-1)"], errors="coerce"
        ).ge(0.5)
        & pd.to_numeric(cheap["Current Ratio"], errors="coerce").gt(1.0)
    )
    selections["S4B · Cheap + Quality"] = cheap.loc[quality_filter].copy()

    for strategy, holdings in selections.items():
        if holdings.empty:
            selections[strategy] = holdings.assign(
                **{"Rebalance Date": pd.Timestamp(rebalance_date)}
            )
            continue
        holdings = holdings.copy()
        holdings["Rebalance Date"] = pd.Timestamp(rebalance_date)
        selections[strategy] = holdings
    return selections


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


def holding_win_rate(strategy, selections, prices, benchmark_prices, rebalance_dates):
    outcomes = []
    for start_requested, end_requested in zip(rebalance_dates[:-1], rebalance_dates[1:]):
        start = nearest_date(benchmark_prices.index, start_requested)
        end = nearest_date(benchmark_prices.index, end_requested)
        if start is None or end is None:
            continue
        holdings = selections.get(strategy, {}).get(pd.Timestamp(start_requested))
        if holdings is None or holdings.empty:
            continue
        benchmark_return = (
            benchmark_prices.loc[end, "Adj Close"]
            / benchmark_prices.loc[start, "Adj Close"]
            - 1
        )
        for ticker in holdings["Ticker"]:
            frame = prices.get(ticker)
            if frame is None:
                continue
            start_price = price_at(frame, start, "Adj Close")
            end_price = price_at(frame, end, "Adj Close")
            if pd.notna(start_price) and start_price > 0 and pd.notna(end_price):
                outcomes.append(end_price / start_price - 1 > benchmark_return)
    return float(np.mean(outcomes) * 100) if outcomes else np.nan


def main():
    parser = argparse.ArgumentParser(
        description="Build a public-data approximation of the four S&P 500 strategy backtests."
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
    signal_sets = {}
    for rebalance_date in REBALANCE_DATES:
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
        signal_sets[pd.Timestamp(rebalance_date)] = selections_for_rebalance(
            signals, rebalance_date
        )
        print(
            f"{rebalance_date.date()}: {len(signals)} companies with dated "
            f"fundamentals; "
            + ", ".join(
                f"{name.split(' · ')[0]}={len(rows)}"
                for name, rows in signal_sets[pd.Timestamp(rebalance_date)].items()
            )
        )

    strategy_selections = {
        name: {
            date: selections.get(name, pd.DataFrame()).copy()
            for date, selections in signal_sets.items()
        }
        for name in STRATEGIES
    }
    benchmark_calendar = benchmark_prices.index[
        (benchmark_prices.index >= nearest_date(benchmark_prices.index, REBALANCE_DATES[0]))
        & (benchmark_prices.index <= nearest_date(benchmark_prices.index, REBALANCE_DATES[-1]))
    ]
    benchmark_nav = (
        benchmark_prices.loc[benchmark_calendar, "Adj Close"]
        / benchmark_prices.loc[benchmark_calendar[0], "Adj Close"]
    )
    benchmark_returns = benchmark_nav.pct_change().fillna(0.0)
    daily_nav = pd.DataFrame(index=benchmark_calendar)
    daily_nav["S&P 500 (SPY)"] = benchmark_nav * 100

    summaries = []
    for strategy, description in STRATEGIES.items():
        nav, daily_returns = portfolio_nav(
            strategy,
            REBALANCE_DATES,
            strategy_selections,
            prices,
            benchmark_prices,
        )
        if nav.empty:
            raise RuntimeError(f"No investable holdings were available for {strategy}.")
        benchmark_for_strategy = benchmark_nav.reindex(nav.index).ffill()
        benchmark_returns_for_strategy = benchmark_returns.reindex(nav.index).fillna(0.0)
        display_nav = nav.reindex(benchmark_calendar) / nav.iloc[0] * 100
        daily_nav[strategy] = display_nav
        result = performance_metrics(
            nav,
            daily_returns,
            benchmark_for_strategy,
            benchmark_returns_for_strategy,
        )
        result["Strategy"] = strategy
        result["Description"] = description
        result["Holding Win Rate (%)"] = holding_win_rate(
            strategy,
            strategy_selections,
            prices,
            benchmark_prices,
            REBALANCE_DATES,
        )
        summaries.append(result)

    summary = pd.DataFrame(summaries)
    benchmark_metrics = performance_metrics(
        benchmark_nav, benchmark_returns, benchmark_nav, benchmark_returns
    )
    benchmark_metrics.update(
        {
            "Strategy": "S&P 500 (SPY)",
            "Description": "SPDR S&P 500 ETF total-return proxy for the index",
            "Holding Win Rate (%)": np.nan,
        }
    )
    summary = pd.concat([summary, pd.DataFrame([benchmark_metrics])], ignore_index=True)
    summary.to_csv(SUMMARY_FILE, index=False)
    daily_nav.index.name = "Date"
    daily_nav.reset_index().to_csv(NAV_FILE, index=False)

    holdings_frames = []
    signal_columns = [
        "Company",
        "Ticker",
        "Sector",
        "Rebalance Date",
        "Fiscal Date",
        "Weight (%)",
        "Market Cap",
        "Selection Score",
        "Quality Score",
        "EBIT/TEV (%)",
        "P/E Ratio",
        "ROC (%)",
        "STA (%)",
        "SNOA (%)",
        "Debt/Equity",
        "Gross Profitability",
        "EPS Trend Consistency (0-1)",
        "FCF Trend Consistency (0-1)",
        "Current Ratio",
        "Net Share Issuance (NEQISS, %)",
        "Trailing 1-Year Price Return (%)",
    ]
    for strategy, dates in strategy_selections.items():
        for rebalance_date, frame in dates.items():
            if (
                frame is None
                or frame.empty
                or "Weight (%)" not in frame
                or frame["Weight (%)"].isna().all()
            ):
                continue
            output = frame.copy()
            output["Strategy"] = strategy
            for column in signal_columns:
                if column not in output:
                    output[column] = np.nan
            holdings_frames.append(output[["Strategy", *signal_columns]])
    holdings = (
        pd.concat(holdings_frames, ignore_index=True)
        if holdings_frames
        else pd.DataFrame(columns=["Strategy", *signal_columns])
    )
    holdings.to_csv(HOLDINGS_FILE, index=False)

    print(f"Saved {SUMMARY_FILE.name}, {NAV_FILE.name}, and {HOLDINGS_FILE.name}.")
    print(f"Downloaded {len(prices) - 1}/{len(tickers) - 1} current constituent price series.")


if __name__ == "__main__":
    main()
