import pickle
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT.parent / ".copilot" / "missing"
CACHE_FILE = Path(
    "/Users/eddy/.copilot/session-state/e75952a2-6679-4135-a7c5-c21a93093457/"
    "files/stock_screener_cache/sp500_company_data.pkl"
)
UNIVERSE_FILE = Path(
    "/Users/eddy/.copilot/session-state/e75952a2-6679-4135-a7c5-c21a93093457/"
    "files/stock_screener_cache/sp500_tickers.csv"
)
OUTPUT_SNAPSHOT = ROOT / "sp500_all_company_metrics.csv"
OUTPUT_HISTORY = ROOT / "sp500_three_year_historical_metrics.csv"
FORMULA_VERSION = "2.0.0"


def statement(frame):
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        return pd.DataFrame()
    frame = frame.copy()
    try:
        frame = frame.reindex(
            sorted(frame.columns, key=lambda value: pd.Timestamp(value), reverse=True),
            axis=1,
        )
    except Exception:
        pass
    return frame


def get_value(frame, aliases, column=0):
    if frame is None or frame.empty or frame.shape[1] <= column:
        return np.nan
    normalized = {str(index).strip().lower(): index for index in frame.index}
    for alias in aliases:
        index = normalized.get(alias.strip().lower())
        if index is None:
            continue
        try:
            value = float(frame.loc[index].iloc[column])
            return value if np.isfinite(value) else np.nan
        except (TypeError, ValueError):
            continue
    return np.nan


def safe_div(numerator, denominator):
    if pd.isna(numerator) or pd.isna(denominator):
        return np.nan
    try:
        if float(denominator) == 0:
            return np.nan
        value = float(numerator) / float(denominator)
        return value if np.isfinite(value) else np.nan
    except (TypeError, ValueError, ZeroDivisionError):
        return np.nan


def net_equity_issuance(cashflow, column=0):
    net_issuance = get_value(cashflow, ["Net Common Stock Issuance"], column)
    if not pd.isna(net_issuance):
        return net_issuance
    issuance = get_value(
        cashflow,
        ["Common Stock Issuance", "Issuance Of Capital Stock", "Stock Issuance"],
        column,
    )
    repurchases = get_value(
        cashflow,
        ["Repurchase Of Capital Stock", "Repurchase Of Stock"],
        column,
    )
    if pd.isna(issuance) or pd.isna(repurchases):
        return np.nan
    return abs(issuance) - abs(repurchases)


def total_debt(balance, column=0):
    value = get_value(balance, ["Total Debt"], column)
    if not pd.isna(value):
        return value
    current_debt = get_value(
        balance,
        ["Current Debt", "Current Debt And Lease Obligation",
         "Current Debt And Capital Lease Obligation"],
        column,
    )
    long_debt = get_value(
        balance,
        ["Long Term Debt", "Long Term Debt And Capital Lease Obligation"],
        column,
    )
    if pd.isna(current_debt) and pd.isna(long_debt):
        return np.nan
    return (0 if pd.isna(current_debt) else current_debt) + (
        0 if pd.isna(long_debt) else long_debt
    )


def framework_features(history):
    rows = []
    for ticker, company_history in history.groupby("Ticker", sort=False):
        company_history = company_history.sort_values("Fiscal Year")
        latest = company_history.iloc[-1]
        previous = company_history.iloc[-2] if len(company_history) >= 2 else None
        recent = company_history.tail(3)

        def geometric_average(values):
            values = pd.to_numeric(values, errors="coerce")
            if len(values) != 3 or values.isna().any() or (values <= 0).any():
                return np.nan
            return np.prod(values.to_numpy(dtype=float)) ** (1 / 3) * 100

        roa_3yr = geometric_average(recent["ROA Factor"])
        roc_3yr = geometric_average(recent["ROC Factor"])
        fcfa_3yr = (
            safe_div(recent["Free Cash Flow"].sum(), latest["Total Assets"]) * 100
            if len(recent) == 3
            and recent["Free Cash Flow"].notna().all()
            and pd.notna(latest["Total Assets"])
            and latest["Total Assets"] > 0
            else np.nan
        )
        margins = pd.to_numeric(recent["Gross Margin (%)"], errors="coerce")
        margin_cagr = np.nan
        margin_stability = np.nan
        if (
            len(recent) == 3
            and margins.notna().all()
            and (margins > 0).all()
        ):
            years = float(recent["Fiscal Year"].iloc[-1] - recent["Fiscal Year"].iloc[0])
            if years > 0:
                margin_cagr = (
                    (float(margins.iloc[-1]) / float(margins.iloc[0])) ** (1 / years)
                    - 1
                ) * 100
            deviation = float(margins.std(ddof=0))
            if deviation > 0:
                margin_stability = float(margins.mean()) / deviation

        fs_score = np.nan
        fs_checks = []
        if previous is not None:
            fs_checks = [
                latest["ROA Factor"] > 0,
                latest["FCFTA Factor"] > 0,
                latest["FCFTA Factor"] > latest["ROA Factor"],
                latest["Leverage Factor"] < previous["Leverage Factor"],
                latest["Current Ratio"] > previous["Current Ratio"],
                latest["Net Equity Issuance"] <= 0,
                latest["ROA Factor"] > previous["ROA Factor"],
                latest["FCFTA Factor"] > previous["FCFTA Factor"],
                latest["Gross Margin (%)"] > previous["Gross Margin (%)"],
                latest["Asset Turnover"] > previous["Asset Turnover"],
            ]
            inputs = [
                latest["ROA Factor"],
                latest["FCFTA Factor"],
                previous["FCFTA Factor"],
                latest["Leverage Factor"],
                previous["Leverage Factor"],
                latest["Current Ratio"],
                previous["Current Ratio"],
                latest["Net Equity Issuance"],
                previous["ROA Factor"],
                latest["Gross Margin (%)"],
                previous["Gross Margin (%)"],
                latest["Asset Turnover"],
                previous["Asset Turnover"],
            ]
            if all(pd.notna(value) for value in inputs):
                fs_score = int(sum(fs_checks))

        rows.append({
            "Ticker": ticker,
            "3-Year Geometric ROA (%)": roa_3yr,
            "3-Year Geometric ROC (%)": roc_3yr,
            "3-Year FCFA (%)": fcfa_3yr,
            "3-Year Gross Margin CAGR (%)": margin_cagr,
            "3-Year Gross Margin Stability": margin_stability,
            "FS_SCORE (0-10)": fs_score,
        })
    return pd.DataFrame(rows)


def positive(value):
    return value if not pd.isna(value) and float(value) > 0 else np.nan


def calculate(ticker, record, universe_row=None):
    info = record.get("info", {}) or {}
    income = statement(record.get("income"))
    balance = statement(record.get("balance"))
    cashflow = statement(record.get("cashflow"))
    operating_income = get_value(income, ["Operating Income", "Operating Income Loss"])
    net_income = get_value(
        income,
        ["Net Income", "Net Income Common Stockholders",
         "Net Income From Continuing Operations"],
    )
    total_assets = get_value(balance, ["Total Assets"])
    total_debt_value = total_debt(balance)
    cash = get_value(balance, ["Cash Cash Equivalents And Short Term Investments",
                               "Cash And Cash Equivalents", "Cash And Short Term Investments"])
    cfo = get_value(cashflow, ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities",
                               "Total Cash From Operating Activities"])

    net_issuance = net_equity_issuance(cashflow)
    market_cap = info.get("marketCap", np.nan)
    market_cap = (
        positive(market_cap)
        if not pd.isna(positive(market_cap))
        else np.nan
    )
    preferred_stock = get_value(balance, ["Preferred Stock"])
    minority_interest = get_value(balance, ["Minority Interest"])
    if pd.isna(minority_interest):
        total_equity = get_value(
            balance,
            ["Total Equity Gross Minority Interest"],
        )
        stockholders_equity = get_value(
            balance,
            ["Stockholders Equity", "Common Stock Equity"],
        )
        if not pd.isna(total_equity) and not pd.isna(stockholders_equity):
            minority_interest = total_equity - stockholders_equity
    enterprise_value = (
        market_cap + total_debt_value - cash
        + (0 if pd.isna(preferred_stock) else preferred_stock)
        + (0 if pd.isna(minority_interest) else minority_interest)
        if not any(pd.isna(value) for value in [market_cap, total_debt_value, cash])
        else np.nan
    )
    enterprise_value = positive(enterprise_value)
    ebit_tev = safe_div(operating_income, enterprise_value) * 100

    sta = safe_div(net_income - cfo, positive(total_assets)) * 100 if not pd.isna(net_income) and not pd.isna(cfo) else np.nan
    total_liabilities = get_value(
        balance,
        ["Total Liabilities Net Minority Interest", "Total Liabilities"],
    )
    snoa_numerator = (
        (total_assets - cash)
        - (total_liabilities - total_debt_value)
        if not any(pd.isna(value) for value in [
            total_assets, cash, total_debt_value, total_liabilities,
        ])
        else np.nan
    )
    snoa = safe_div(snoa_numerator, positive(total_assets)) * 100

    sector = (
        universe_row["Sector"]
        if universe_row is not None and pd.notna(universe_row["Sector"])
        else info.get("sector", np.nan)
    )
    company = info.get("longName") or info.get("shortName") or ticker
    if universe_row is not None and pd.notna(universe_row["Company"]):
        company = universe_row["Company"]

    return {
        "Company": company,
        "Ticker": ticker,
        "Sector": sector,
        "Reporting Currency": info.get("currency") or info.get("financialCurrency") or np.nan,
        "EBIT/TEV (%)": ebit_tev,
        "Enterprise Value": enterprise_value,
        "Net Equity Issuance": net_issuance,
        "Net Equity Issuance (%)": (
            safe_div(net_issuance, positive(market_cap)) * 100
            if not pd.isna(net_issuance) and not pd.isna(positive(market_cap))
            else np.nan
        ),
        "Short Interest Ratio": info.get("shortRatio", np.nan),
        "Short Interest (% Float)": info.get("shortPercentOfFloat", np.nan) * 100
        if not pd.isna(info.get("shortPercentOfFloat", np.nan))
        else np.nan,
        "STA (%)": sta,
        "SNOA (%)": snoa,
    }


def main():
    universe = pd.read_csv(UNIVERSE_FILE)
    universe["Ticker"] = universe["Ticker"].astype(str).str.replace(".", "-", regex=False)
    universe_by_ticker = universe.set_index("Ticker")

    with open(CACHE_FILE, "rb") as handle:
        records = pickle.load(handle)

    rows = []
    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    for ticker, record in records.items():
        universe_row = (
            universe_by_ticker.loc[ticker]
            if ticker in universe_by_ticker.index
            else None
        )
        row = calculate(ticker, record, universe_row)
        status = record.get("download_error")
        if status or not record.get("info"):
            status = status or "Missing company information"
        else:
            status = "OK"
        row["Download Status"] = status
        row["Calculation Timestamp"] = timestamp
        row["Formula Version"] = FORMULA_VERSION
        row["Restatement Flag"] = np.nan
        rows.append(row)

    snapshot = pd.DataFrame(rows)
    snapshot = snapshot.merge(
        universe[["Ticker", "Sector", "Company"]],
        on="Ticker",
        how="left",
        suffixes=("", "_Universe"),
    )
    snapshot["Sector"] = snapshot["Sector"].fillna(snapshot["Sector_Universe"])
    snapshot["Company"] = snapshot["Company"].fillna(snapshot["Company_Universe"])
    snapshot = snapshot.drop(
        columns=[column for column in snapshot.columns if column.endswith("_Universe")]
    )
    history_rows = []
    for ticker, record in records.items():
        if record.get("download_error") or not record.get("info"):
            continue
        universe_row = (
            universe_by_ticker.loc[ticker]
            if ticker in universe_by_ticker.index
            else None
        )
        income = statement(record.get("income"))
        balance = statement(record.get("balance"))
        cashflow = statement(record.get("cashflow"))
        info = record.get("info", {}) or {}
        currency = info.get("currency") or info.get("financialCurrency") or np.nan
        sector = (
            universe_row["Sector"]
            if universe_row is not None and pd.notna(universe_row["Sector"])
            else info.get("sector", np.nan)
        )
        company = (
            universe_row["Company"]
            if universe_row is not None and pd.notna(universe_row["Company"])
            else info.get("longName") or info.get("shortName") or ticker
        )

        for column in range(min(3, income.shape[1])):
            try:
                fiscal_year = int(pd.Timestamp(income.columns[column]).year)
            except Exception:
                continue

            revenue = get_value(income, ["Total Revenue", "Operating Revenue"], column)
            gross_profit = get_value(income, ["Gross Profit"], column)
            cost_revenue = get_value(income, ["Cost Of Revenue", "Cost of Revenue"], column)
            if pd.isna(gross_profit) and not pd.isna(revenue) and not pd.isna(cost_revenue):
                gross_profit = revenue - cost_revenue
            operating_income = get_value(income, ["Operating Income", "Operating Income Loss"], column)
            depreciation_amortization = get_value(
                income,
                [
                    "Depreciation And Amortization In Income Statement",
                    "Depreciation Amortization Depletion Income Statement",
                    "Reconciled Depreciation",
                ],
                column,
            )
            if pd.isna(depreciation_amortization):
                ebitda = get_value(income, ["EBITDA", "Normalized EBITDA"], column)
            elif not pd.isna(operating_income):
                ebitda = operating_income + abs(depreciation_amortization)
            else:
                ebitda = np.nan
            net_income = get_value(income, ["Net Income", "Net Income Common Stockholders",
                                            "Net Income From Continuing Operations"], column)
            basic_shares = get_value(income, ["Basic Average Shares"], column)
            basic_shares_prior = get_value(income, ["Basic Average Shares"], column + 1)
            eps = (
                safe_div(net_income, positive(basic_shares))
                if not pd.isna(net_income)
                else np.nan
            )
            eps_prior = (
                safe_div(
                    get_value(
                        income,
                        ["Net Income", "Net Income Common Stockholders",
                         "Net Income From Continuing Operations"],
                        column + 1,
                    ),
                    positive(basic_shares_prior),
                )
                if not pd.isna(basic_shares_prior)
                else np.nan
            )

            assets = get_value(balance, ["Total Assets"], column)
            equity = get_value(balance, ["Stockholders Equity", "Total Equity Gross Minority Interest",
                                         "Common Stock Equity"], column)
            prior_equity = get_value(balance, ["Stockholders Equity", "Total Equity Gross Minority Interest",
                                               "Common Stock Equity"], column + 1)
            debt = total_debt(balance, column)
            cash = get_value(balance, ["Cash Cash Equivalents And Short Term Investments",
                                       "Cash And Cash Equivalents", "Cash And Short Term Investments"], column)
            liabilities = get_value(
                balance,
                ["Total Liabilities Net Minority Interest", "Total Liabilities"],
                column,
            )
            current_assets = get_value(balance, ["Current Assets"], column)
            current_liabilities = get_value(balance, ["Current Liabilities"], column)
            cfo = get_value(cashflow, ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities",
                                       "Total Cash From Operating Activities"], column)
            capex = get_value(cashflow, ["Capital Expenditure", "Capital Expenditures"], column)
            fcf = cfo + capex if not pd.isna(cfo) and not pd.isna(capex) else np.nan
            net_issuance = net_equity_issuance(cashflow, column)
            roa_factor = safe_div(net_income, positive(assets))
            fcfta_factor = safe_div(fcf, positive(assets))
            leverage_factor = safe_div(debt, positive(assets))
            invested_capital = (
                debt + equity - cash
                if not any(pd.isna(value) for value in [debt, equity, cash])
                else np.nan
            )
            roc_factor = safe_div(operating_income, positive(invested_capital))
            gross_margin = safe_div(gross_profit, positive(revenue)) * 100
            asset_turnover = safe_div(revenue, positive(assets))
            sta = safe_div(net_income - cfo, positive(assets)) * 100 if not pd.isna(net_income) and not pd.isna(cfo) else np.nan
            snoa_numerator = (
                (assets - cash) - (liabilities - debt)
                if not any(pd.isna(value) for value in [assets, cash, liabilities, debt])
                else np.nan
            )
            snoa = safe_div(snoa_numerator, positive(assets)) * 100
            roe = safe_div(net_income, positive(equity)) * 100
            if not pd.isna(roe) and abs(float(roe)) > 500:
                roe = np.nan
            debt_to_equity = safe_div(debt, positive(equity))
            if not pd.isna(debt_to_equity) and float(debt_to_equity) > 50:
                debt_to_equity = np.nan
            current_ratio = safe_div(positive(current_assets), positive(current_liabilities))
            if not pd.isna(current_ratio) and float(current_ratio) > 10:
                current_ratio = np.nan
            history_rows.append({
                "Company": company,
                "Ticker": ticker,
                "Sector": sector,
                "Fiscal Year": fiscal_year,
                "Revenue": revenue,
                "Net Income": net_income,
                "EPS (Basic)": eps,
                "Free Cash Flow": fcf,
                "Operating Income": operating_income,
                "Total Assets": assets,
                "Total Liabilities": liabilities,
                "Cash and Short-Term Investments": cash,
                "Total Debt": debt,
                "Stockholders Equity": equity,
                "Current Assets": current_assets,
                "Current Liabilities": current_liabilities,
                "Net Equity Issuance": net_issuance,
                "ROA Factor": roa_factor,
                "FCFTA Factor": fcfta_factor,
                "ROC Factor": roc_factor,
                "Leverage Factor": leverage_factor,
                "Gross Margin (%)": gross_margin,
                "Asset Turnover": asset_turnover,
                "Gross Profitability": safe_div(gross_profit, positive(assets)),
                "Operating Margin (%)": safe_div(operating_income, positive(revenue)) * 100,
                "EBITDA Margin (%)": safe_div(ebitda, positive(revenue)) * 100,
                "Net Profit Margin (%)": safe_div(net_income, positive(revenue)) * 100,
                "Return on Assets (%)": safe_div(net_income, positive(assets)) * 100,
                "Return on Equity (%)": roe,
                "Debt/Equity": debt_to_equity,
                "Current Ratio": current_ratio,
                "STA (%)": sta,
                "SNOA (%)": snoa,
                "Operating Cash Flow / Assets (%)": safe_div(cfo, positive(assets)) * 100,
                "Reporting Currency": currency,
                "Calculation Timestamp": timestamp,
                "Formula Version": FORMULA_VERSION,
                "Restatement Flag": np.nan,
            })

    history = pd.DataFrame(history_rows)
    if not history.empty:
        history["Total Assets"] = pd.to_numeric(history["Total Assets"], errors="coerce")
        features = framework_features(history)
        snapshot = snapshot.merge(features, on="Ticker", how="left")
        snapshot.to_csv(OUTPUT_SNAPSHOT, index=False)
    history.to_csv(OUTPUT_HISTORY, index=False)
    print(f"Saved {len(snapshot)} snapshot rows")
    print(f"Saved {len(history)} historical rows")


if __name__ == "__main__":
    main()
