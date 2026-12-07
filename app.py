from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st


DATA_FILE = Path(__file__).parent / "sp500_all_company_metrics.csv"
IDENTIFIER_COLUMNS = ["Company", "Ticker", "Sector", "Reporting Currency"]
STATUS_COLUMN = "Download Status"
METRIC_COLUMNS = [
    "Gross Profitability",
    "Gross Margin Stability (0-1)",
    "Gross Margin (%)",
    "Operating Margin (%)",
    "EBITDA Margin (%)",
    "Net Profit Margin (%)",
    "Return on Assets (%)",
    "Change in ROA (pp)",
    "Return on Equity (%)",
    "Debt / Total Assets (%)",
    "Asset Turnover",
    "Operating Cash Flow / Assets (%)",
    "EBIT/TEV (%)",
    "ROC (%)",
    "EPS (Basic)",
    "Buyback Yield (%)",
    "Net Equity Issuance (%)",
    "Net Share Issuance (NEQISS, %)",
    "P/E Ratio",
    "Earnings Yield (%)",
    "Debt/Equity",
    "Current Ratio",
    "EPS Growth (%)",
    "FCF Growth (%)",
    "FCF Change / Assets (%)",
    "Change in SNOA (pp)",
    "EPS Trend Consistency (0-1)",
    "FCF Trend Consistency (0-1)",
    "Trailing 1-Year Price Return (%)",
    "STA (%)",
    "SNOA (%)",
]
FILTER_GROUPS = {
    "Value & Franchise": [
        "EBIT/TEV (%)",
        "P/E Ratio",
        "Operating Cash Flow / Assets (%)",
    ],
    "Quality & Moat": [
        "Gross Profitability",
        "ROC (%)",
        "Gross Margin Stability (0-1)",
    ],
    "Financial Strength": [
        "Return on Assets (%)",
        "Current Ratio",
        "Debt/Equity",
    ],
    "Earnings Quality": [
        "STA (%)",
        "Change in SNOA (pp)",
    ],
    "Growth & Smart Money": [
        "EPS Trend Consistency (0-1)",
        "FCF Trend Consistency (0-1)",
        "Net Share Issuance (NEQISS, %)",
    ],
}
RANKING_GROUPS = {
    "Value & Franchise": [
        ("EBIT/TEV (%)", True),
        ("P/E Ratio", False),
        ("Operating Cash Flow / Assets (%)", True),
    ],
    "Quality & Moat": [
        ("Gross Profitability", True),
        ("ROC (%)", True),
        ("Gross Margin Stability (0-1)", True),
    ],
    "Financial Strength": [
        ("Return on Assets (%)", True),
        ("Current Ratio", "sector_median"),
        ("Debt/Equity", False),
    ],
    "Earnings Quality": [
        ("STA (%)", False),
        ("Change in SNOA (pp)", False),
    ],
    "Growth & Smart Money": [
        ("EPS Trend Consistency (0-1)", True),
        ("FCF Trend Consistency (0-1)", True),
        ("Net Share Issuance (NEQISS, %)", False),
    ],
}
DISCRETE_RANKING_METRICS = {
    "EPS Trend Consistency (0-1)",
    "FCF Trend Consistency (0-1)",
}
CONTINUOUS_RANKING_METRICS = {
    metric
    for factors in RANKING_GROUPS.values()
    for metric, _ in factors
    if metric not in DISCRETE_RANKING_METRICS
}
SECTOR_EXCLUSIONS_BY_FACTOR = {
    "STA (%)": {"Financials", "Utilities", "Real Estate"},
    "EBIT/TEV (%)": {"Financials", "Utilities", "Real Estate"},
    "Debt/Equity": {"Financials", "Utilities", "Real Estate"},
}
RANKING_WEIGHTS = {
    "Value & Franchise": 0.35,
    "Quality & Moat": 0.25,
    "Financial Strength": 0.20,
    "Earnings Quality": 0.10,
    "Growth & Smart Money": 0.10,
}
RANKING_FACTOR_WEIGHTS = {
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
    }
}
SCORE_EXPLANATIONS = {
    "Composite Score": "Weighted average of available group scores: Value 35%, Quality 25%, Financial Strength 20%, Earnings Quality 10%, and Growth & Smart Money 10%.",
    "Value & Franchise Score": "EBIT/TEV receives 60%, P/E receives 20%, and Operating Cash Flow/Assets receives 20%. EBIT/TEV and P/E rank lower-is-better appropriately.",
    "Quality & Moat Score": "Gross Profitability receives 40%, ROC 30%, and Gross Margin Stability 30%.",
    "Financial Strength Score": "ROA receives 35%, Current Ratio 35%, and inverted Debt/Equity 30%.",
    "Earnings Quality Score": "STA and Change in SNOA each receive 50%; lower values score better.",
    "Growth & Smart Money Score": "EPS consistency and FCF consistency receive 35% each; lower NEQISS receives 30%.",
}
RANKING_COLUMNS = [
    "Overall Rank",
    "Sector Rank",
    "Composite Score",
    "Safety Gate",
    "Safety Gate Reason",
    "Price Drawdown Review",
    *[f"{group} Score" for group in RANKING_GROUPS],
]
METADATA_COLUMNS = [
    "Calculation Timestamp",
    "Formula Version",
    "Restatement Flag",
]
MONETARY_COLUMNS = {"Revenue", "Net Income", "Free Cash Flow"}
FORMULA_VERSION = "1.10.0"
SNAPSHOT_LABEL = "November 21, 2026"
DATA_VERSION = "value-first-safety-v1-10-2026-12-06"
BACKTEST_VERSION = "public-backtests-v1-2026-12-04"
BACKTEST_SUMMARY_FILE = Path(__file__).parent / "sp500_backtest_summary.csv"
BACKTEST_NAV_FILE = Path(__file__).parent / "sp500_backtest_nav.csv"
BACKTEST_HOLDINGS_FILE = Path(__file__).parent / "sp500_backtest_holdings.csv"
BACKTEST_FAILURES_FILE = Path(__file__).parent / "sp500_backtest_price_failures.csv"
BACKTEST_GROUPS = {
    "Full QV": ["S1 · Full QV"],
    "Safety impact": ["S2A · Naive Value", "S2B · Cleansed Value"],
    "Valuation head-to-head": [
        "S3A · EBIT/TEV",
        "S3B · Low P/E",
        "S3C · ROC + EBIT/TEV",
    ],
    "Quality vs. value traps": ["S4A · Cheap Only", "S4B · Cheap + Quality"],
}


st.set_page_config(page_title="S&P 500 Strategy Research", page_icon="📊", layout="wide")


@st.cache_data
def load_metrics(data_version: str) -> pd.DataFrame:
    if not DATA_FILE.is_file():
        raise FileNotFoundError(f"Dataset not found: {DATA_FILE.name}")

    data = pd.read_csv(DATA_FILE)
    required = {
        *IDENTIFIER_COLUMNS,
        *METRIC_COLUMNS,
        *METADATA_COLUMNS,
        STATUS_COLUMN,
    }
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {', '.join(sorted(missing))}")
    for column in METRIC_COLUMNS:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    return data


def percentile_rank(
    values: pd.Series, sectors: pd.Series, *, higher_is_better: bool
) -> pd.Series:
    ranks = values.groupby(sectors, dropna=False).rank(
        method="average", ascending=True
    )
    counts = values.groupby(sectors, dropna=False).transform("count")
    denominator = (counts - 1).where(counts.gt(1))
    scores = ((ranks - 1) / denominator).mul(100)
    scores = scores.where(counts.gt(1), 50).where(values.notna())
    return scores if higher_is_better else 100 - scores


def winsorize(
    values: pd.Series,
    lower=0.02,
    upper=0.98,
    reference_values: pd.Series | None = None,
) -> pd.Series:
    eligible = (reference_values if reference_values is not None else values).dropna()
    if eligible.empty:
        return values
    low, high = eligible.quantile([lower, upper])
    return values.clip(lower=low, upper=high)


def add_rankings(data: pd.DataFrame) -> pd.DataFrame:
    ranked = data.copy()
    usable = ranked[STATUS_COLUMN].eq("OK")
    group_scores = pd.DataFrame(index=ranked.index)

    safety_values = {}
    for metric in ["STA (%)", "SNOA (%)", "Debt/Equity"]:
        values = pd.to_numeric(ranked[metric], errors="coerce").where(usable)
        if metric == "Debt/Equity":
            values = values.where(
                values > 0
            ).mask(ranked["Sector"].isin(
                SECTOR_EXCLUSIONS_BY_FACTOR["Debt/Equity"]
            ))
        if metric in {"STA (%)", "SNOA (%)", "Debt/Equity"}:
            values = winsorize(values)
        safety_values[metric] = values

    worst_in_sector = pd.DataFrame(index=ranked.index)
    for metric, values in safety_values.items():
        worst_in_sector[metric] = (
            values.groupby(ranked["Sector"], dropna=False).rank(
                method="average", ascending=True, pct=True
            ).where(values.notna())
        )
    worst_flags = worst_in_sector.notna() & worst_in_sector.ge(0.95)
    ranked["Safety Gate"] = usable & ~worst_flags.any(axis=1)
    reasons = []
    for index in ranked.index:
        failed = worst_flags.loc[index]
        reasons.append(
            ", ".join(metric for metric, failed_metric in failed.items() if failed_metric)
            if bool(failed.any())
            else ("Passed" if usable.loc[index] else "Incomplete download")
        )
    ranked["Safety Gate Reason"] = reasons

    price_returns = pd.to_numeric(
        ranked["Trailing 1-Year Price Return (%)"], errors="coerce"
    )
    ranked["Price Drawdown Review"] = pd.Series(
        pd.NA, index=ranked.index, dtype="boolean"
    )
    has_price_return = price_returns.notna()
    ranked.loc[has_price_return, "Price Drawdown Review"] = (
        price_returns.loc[has_price_return] < -50
    )

    for group_name, factors in RANKING_GROUPS.items():
        factor_scores = {}
        for metric, direction in factors:
            values = pd.to_numeric(ranked[metric], errors="coerce").where(usable)
            if metric in {"P/E Ratio", "Debt/Equity", "Current Ratio"}:
                values = values.where(values > 0)
            if metric == "P/E Ratio":
                values = values.where(values <= 1000)
            if metric == "Debt/Equity":
                values = values.where(values <= 50)
            if metric == "Current Ratio":
                values = values.where(values <= 10)
            if metric == "Return on Equity (%)":
                values = values.where(values.abs() <= 500)
            if metric == "ROC (%)":
                values = values.where(values.abs() <= 500)
            if metric == "EBIT/TEV (%)":
                values = values.where(values.abs() <= 500)
            if metric in CONTINUOUS_RANKING_METRICS:
                values = winsorize(values)
            excluded_sectors = SECTOR_EXCLUSIONS_BY_FACTOR.get(metric)
            if excluded_sectors:
                values = values.mask(ranked["Sector"].isin(excluded_sectors))

            if direction == "sector_median":
                sector_medians = values.groupby(
                    ranked["Sector"], dropna=False
                ).transform("median")
                relative = -(values - sector_medians).abs()
                score = percentile_rank(
                    relative, ranked["Sector"], higher_is_better=True
                )
            else:
                score = percentile_rank(
                    values,
                    ranked["Sector"],
                    higher_is_better=bool(direction),
                )
            factor_scores[metric] = score

        factor_frame = pd.DataFrame(factor_scores, index=ranked.index)
        factor_weights = pd.Series(
            RANKING_FACTOR_WEIGHTS.get(group_name, {}),
            dtype=float,
        ).reindex(factor_frame.columns).fillna(1.0)
        available_weights = factor_frame.notna().mul(factor_weights).sum(axis=1)
        weighted_factors = factor_frame.mul(factor_weights, axis=1).sum(axis=1)
        group_scores[f"{group_name} Score"] = (
            weighted_factors / available_weights.replace(0, np.nan)
        )

    ranked = pd.concat([ranked, group_scores], axis=1)
    score_weights = pd.Series(
        {
            f"{group_name} Score": weight
            for group_name, weight in RANKING_WEIGHTS.items()
        }
    ).reindex(group_scores.columns)
    available_weights = group_scores.notna().mul(score_weights)
    weighted_scores = group_scores.mul(score_weights, axis=1)
    ranked["Composite Score"] = (
        weighted_scores.sum(axis=1) / available_weights.sum(axis=1)
    ).where(group_scores.notna().any(axis=1))
    eligible = (
        usable
        & ranked["Safety Gate"]
        & group_scores.notna().sum(axis=1).ge(3)
    )
    ranked["Overall Rank"] = np.nan
    ranked["Sector Rank"] = np.nan
    ranked.loc[eligible, "Overall Rank"] = (
        ranked.loc[eligible, "Composite Score"]
        .rank(method="min", ascending=False)
        .astype(int)
    )
    ranked.loc[eligible, "Sector Rank"] = (
        ranked.loc[eligible]
        .groupby("Sector", dropna=False)["Composite Score"]
        .rank(method="min", ascending=False)
        .astype(int)
    )
    ranked["Overall Rank"] = ranked["Overall Rank"].astype("Int64")
    ranked["Sector Rank"] = ranked["Sector Rank"].astype("Int64")
    return ranked


def format_number(value: object) -> str:
    if pd.isna(value):
        return "—"
    rounded = f"{float(value):,.2f}".rstrip("0").rstrip(".")
    return "0" if rounded in {"-0", ""} else rounded


def format_amount(value: object, currency: object) -> str:
    if pd.isna(value):
        return "—"
    amount = float(value)
    absolute = abs(amount)
    for threshold, suffix in (
        (1_000_000_000_000, "T"),
        (1_000_000_000, "B"),
        (1_000_000, "M"),
        (1_000, "K"),
    ):
        if absolute >= threshold:
            compact = f"{format_number(amount / threshold)}{suffix}"
            break
    else:
        compact = format_number(amount)
    currency_label = str(currency).strip() if pd.notna(currency) else ""
    return f"{currency_label} {compact}".strip()


def show_table(data: pd.DataFrame, *, height: int | None = None) -> None:
    display_data = data.copy()
    formatters = {
        column: format_number
        for column in display_data.select_dtypes(include="number").columns
    }
    currency = display_data.get(
        "Reporting Currency", pd.Series("", index=display_data.index)
    )
    for column in MONETARY_COLUMNS.intersection(display_data.columns):
        display_data[column] = [
            format_amount(value, currency.loc[index])
            for index, value in display_data[column].items()
        ]
        formatters.pop(column, None)
    options = {"hide_index": True, "width": "stretch"}
    if height is not None:
        options["height"] = height
    st.dataframe(
        display_data.style.format(formatter=formatters, na_rep="—"),
        **options,
    )


@st.cache_data
def load_backtests(backtest_version: str) -> tuple[pd.DataFrame, ...]:
    required_files = (
        BACKTEST_SUMMARY_FILE,
        BACKTEST_NAV_FILE,
        BACKTEST_HOLDINGS_FILE,
        BACKTEST_FAILURES_FILE,
    )
    missing_files = [path.name for path in required_files if not path.is_file()]
    if missing_files:
        raise FileNotFoundError(f"Backtest data not found: {', '.join(missing_files)}")

    summary = pd.read_csv(BACKTEST_SUMMARY_FILE)
    nav = pd.read_csv(BACKTEST_NAV_FILE, parse_dates=["Date"])
    holdings = pd.read_csv(
        BACKTEST_HOLDINGS_FILE, parse_dates=["Rebalance Date", "Fiscal Date"]
    )
    failures = pd.read_csv(BACKTEST_FAILURES_FILE)
    if "Strategy" not in summary or "Date" not in nav or "Strategy" not in holdings:
        raise ValueError("Backtest data files are missing required columns.")
    return summary, nav, holdings, failures


def annual_return_table(
    portfolio_nav: pd.Series, benchmark_nav: pd.Series
) -> pd.DataFrame:
    returns = pd.DataFrame(
        {
            "PORTFOLIO": portfolio_nav.pct_change(fill_method=None),
            "BENCHMARK": benchmark_nav.reindex(portfolio_nav.index).pct_change(
                fill_method=None
            ),
        }
    )
    if returns.empty:
        return pd.DataFrame(columns=["YEAR", "PORTFOLIO", "BENCHMARK"])
    returns.iloc[0] = 0.0
    annual = (1 + returns).groupby(returns.index.year).prod().sub(1).mul(100)
    return annual.rename_axis("YEAR").reset_index()


def render_backtesting(universe_size: int) -> None:
    try:
        summary, nav, holdings, failures = load_backtests(BACKTEST_VERSION)
    except (FileNotFoundError, ValueError, pd.errors.ParserError) as error:
        st.error(f"Could not load backtest results: {error}")
        return

    strategy_summary = summary[summary["Strategy"].ne("S&P 500 (SPY)")].copy()
    price_coverage = max(universe_size - len(failures), 0)
    overview = st.columns(3)
    overview[0].metric(
        "Price history coverage", f"{price_coverage:,} / {universe_size:,}"
    )
    overview[1].metric("Portfolio variants", f"{len(strategy_summary):,}")
    overview[2].metric("Rebalance schedule", "Annual · June 30")
    st.warning(
        "Public-data approximation, not a point-in-time institutional backtest. "
        "It uses today's S&P 500 constituents retrospectively (survivorship bias), "
        "latest provider statements with a 180-day reporting lag (possible restatements "
        "and imperfect filing dates), Yahoo adjusted prices, and SPY as the index proxy. "
        "Trading costs, taxes, and market impact are not modeled. Strategy 1 and "
        "Strategy 4B have shorter valid histories because older trend observations "
        "are unavailable; their actual test dates are shown below."
    )
    if not failures.empty:
        with st.expander("Price-history coverage gaps", expanded=False):
            show_table(failures)

    group_tabs = st.tabs(list(BACKTEST_GROUPS))
    for tab, (group_name, strategies) in zip(group_tabs, BACKTEST_GROUPS.items()):
        with tab:
            group_summary = strategy_summary[
                strategy_summary["Strategy"].isin(strategies)
            ].copy()
            summary_columns = [
                "Strategy",
                "Start Date",
                "End Date",
                "Years Analyzed",
                "CAGR (%)",
                "Volatility (%)",
                "Sharpe Ratio",
                "Sortino Ratio",
                "Maximum Drawdown (%)",
                "Benchmark Return (%)",
                "Excess Return (%)",
                "Holding Win Rate (%)",
            ]
            st.caption(
                "Returns, risk, and win rates use each strategy's available invested "
                "period. Holding win rate is the share of selected stocks that beat "
                "SPY during their next annual holding period. Sharpe and Sortino use "
                "daily adjusted returns and a 0% risk-free/target rate."
            )
            show_table(group_summary[summary_columns])

            selected_strategy = st.selectbox(
                "Strategy details",
                strategies,
                key=f"backtest_strategy_{group_name}",
            )
            nav_data = nav.set_index("Date")
            strategy_nav = nav_data[selected_strategy].dropna()
            if strategy_nav.empty:
                st.info("No invested-period NAV is available for this strategy.")
                continue
            start_date = strategy_nav.index[0]
            benchmark_nav = nav_data["S&P 500 (SPY)"].loc[start_date:]
            benchmark_nav = benchmark_nav / benchmark_nav.iloc[0] * 100
            chart = pd.DataFrame(
                {
                    selected_strategy: strategy_nav / strategy_nav.iloc[0] * 100,
                    "S&P 500 (SPY)": benchmark_nav,
                }
            ).dropna()
            st.line_chart(
                chart,
                x_label="Date",
                y_label="Growth of 100",
                height=360,
            )
            st.subheader("Annual returns")
            st.caption(
                "Calendar-year returns in percent. The first and last years can be "
                "partial; portfolio and SPY use the same available dates."
            )
            show_table(
                annual_return_table(
                    strategy_nav,
                    nav_data["S&P 500 (SPY)"].reindex(strategy_nav.index),
                )
            )

            strategy_holdings = holdings[
                holdings["Strategy"].eq(selected_strategy)
            ].copy()
            if strategy_holdings.empty:
                st.info("No weighted holdings are available for this strategy.")
                continue
            rebalance_dates = sorted(
                strategy_holdings["Rebalance Date"].dropna().unique()
            )
            selected_date = st.selectbox(
                "Rebalance holdings",
                rebalance_dates,
                format_func=lambda value: pd.Timestamp(value).strftime("%Y-%m-%d"),
                key=f"backtest_date_{group_name}",
            )
            date_holdings = strategy_holdings[
                strategy_holdings["Rebalance Date"].eq(selected_date)
            ]
            holding_columns = [
                "Company",
                "Ticker",
                "Sector",
                "Weight (%)",
                "EBIT/TEV (%)",
                "P/E Ratio",
                "ROC (%)",
                "Gross Profitability",
                "EPS Trend Consistency (0-1)",
                "FCF Trend Consistency (0-1)",
                "Current Ratio",
                "Net Share Issuance (NEQISS, %)",
            ]
            show_table(date_holdings[holding_columns], height=400)
            st.download_button(
                "Download these holdings",
                data=date_holdings[holding_columns].to_csv(index=False).encode("utf-8"),
                file_name=f"{selected_strategy.split(' · ')[0].lower()}_holdings.csv",
                mime="text/csv",
                key=f"backtest_download_{group_name}",
            )


st.title("S&P 500 Strategy Research")
st.caption(
    f"Financial statement snapshot: {SNAPSHOT_LABEL}. This is not live market data "
    "or investment advice."
)

try:
    metrics = load_metrics(DATA_VERSION)
except (FileNotFoundError, ValueError, pd.errors.ParserError) as error:
    st.error(f"Could not load stock data: {error}")
    st.stop()

successful = metrics[STATUS_COLUMN].eq("OK")
sectors = sorted(metrics["Sector"].dropna().astype(str).unique())
metrics = add_rankings(metrics)

section = st.radio(
    "Section",
    ["Overview", "Backtesting", "Methodology"],
    horizontal=True,
    label_visibility="collapsed",
)

visible_ranking_columns = [
    column
    for column in RANKING_COLUMNS
    if column != "Sector Rank"
]
screen = metrics[successful].copy()
if section == "Overview":
    with st.container(border=True):
        st.subheader("Filter companies")
        st.caption(
            "Choose sectors and metric ranges; selected ranges are combined. "
            "Continuous ranking factors are clipped at the global 2nd/98th percentiles "
            "then ranked within GICS sectors. STA and EBIT/TEV are not ranked for "
            "Financials, Utilities, or Real Estate; those companies remain eligible "
            "on other factors."
        )
        sector_column, status_column = st.columns([3, 2])
        selected_sectors = sector_column.multiselect(
            "Sectors",
            sectors,
            default=[],
            placeholder="All sectors",
            help="Leave empty to include all sectors, or choose specific sectors.",
        )
        include_download_issues = status_column.checkbox(
            "Include incomplete downloads",
            value=False,
            help="Include companies with incomplete financial data.",
        )
        if include_download_issues:
            screen = metrics.copy()
        filter_tabs = st.tabs(
            ["Value", "Quality", "Strength", "Earnings", "Growth"]
        )
        active_metric_filters = []
        for tab, (group_name, group_metrics) in zip(filter_tabs, FILTER_GROUPS.items()):
            with tab:
                st.caption(group_name)
                chosen_metrics = st.multiselect(
                    "Choose metrics to filter",
                    group_metrics,
                    key=f"filter_select_{group_name}",
                    label_visibility="collapsed",
                    placeholder="Select one or more metrics",
                )
                active_metric_filters.extend(chosen_metrics)
                for metric in chosen_metrics:
                    filter_values = pd.to_numeric(metrics[metric], errors="coerce")
                    if metric in CONTINUOUS_RANKING_METRICS:
                        filter_values = winsorize(
                            filter_values,
                            reference_values=filter_values.where(successful),
                        )
                    values = filter_values.dropna()
                    if values.empty:
                        st.caption(f"{metric}: no reported values")
                        screen = screen.iloc[0:0]
                        continue

                    low, high = float(values.min()), float(values.max())
                    if low == high:
                        st.caption(f"{metric}: {low:.3g} (only reported value)")
                        screen = screen[screen[metric].eq(low)]
                        continue

                    selected_range = st.slider(
                        f"{metric} range",
                        min_value=low,
                        max_value=high,
                        value=(low, high),
                        key=f"range_{group_name}_{metric}",
                        help=(
                            "Continuous values use the global 2nd/98th percentile "
                            "bounds. Only companies with a reported value are included."
                        ),
                        format="%.2f",
                    )
                    screen_values = filter_values.reindex(screen.index)
                    screen = screen[
                        screen_values.notna()
                        & screen_values.between(
                            selected_range[0], selected_range[1]
                        )
                    ]
        st.caption(
            f"{len(selected_sectors) or 'All'} sector(s) · "
            f"{len(active_metric_filters)} metric range(s) active. "
            "Selected ranges are combined; companies must satisfy all of them."
        )

    if selected_sectors:
        screen = screen[screen["Sector"].isin(selected_sectors)]
    if len(selected_sectors) == 1:
        visible_ranking_columns.append("Sector Rank")

if section == "Overview":
    st.header("Overview")
    metric_columns = st.columns(4)
    metric_columns[0].metric("S&P 500 universe", f"{len(metrics):,}")
    metric_columns[1].metric("Successful downloads", f"{int(successful.sum()):,}")
    metric_columns[2].metric("Passing active screen", f"{len(screen):,}")
    metric_columns[3].metric("Incomplete downloads", f"{int((~successful).sum()):,}")

    st.caption(
        "Five value-first groups are weighted 35% Value & Franchise, 25% Quality & "
        "Moat, 20% Financial Strength, 10% Earnings Quality, and 10% Growth & "
        "Smart Money. Missing weights are renormalized and companies that fail the "
        "STA/SNOA/Debt/Equity safety gate are not ranked."
    )
    with st.expander("How the scores work", expanded=False):
        for score_name, explanation in SCORE_EXPLANATIONS.items():
            st.markdown(f"**{score_name}:** {explanation}")
    st.subheader("Top companies")
    top_screen = screen.dropna(subset=["Overall Rank"]).sort_values(
        ["Overall Rank", "Ticker"], kind="stable"
    ).head(3)
    if top_screen.empty:
        st.info("No ranked companies match the active screen.")
    else:
        top_columns = st.columns(min(3, len(top_screen)))
        for column, (_, company) in zip(top_columns, top_screen.iterrows()):
            with column:
                st.metric(
                    f"#{int(company['Overall Rank'])} · {company['Ticker']}",
                    format_number(company["Composite Score"]),
                    help=f"{company['Company']} · {company['Sector']}",
                )

    st.subheader("Companies passing the active screen")
    overview_columns = [
        "Company",
        "Ticker",
        "Sector",
        "Overall Rank",
        "Price Drawdown Review",
        *(
            ["Sector Rank"]
            if "Sector Rank" in visible_ranking_columns
            else []
        ),
        "Composite Score",
        "Value & Franchise Score",
        "Quality & Moat Score",
        "Financial Strength Score",
        "Earnings Quality Score",
        "Growth & Smart Money Score",
    ]
    show_table(
        screen[overview_columns].sort_values("Overall Rank", na_position="last")
    )

    with st.expander("Complete company financial data", expanded=False):
        st.caption(
            "All companies and calculated metrics in the bundled snapshot, including "
            "incomplete-download rows. Missing values appear as —."
        )
        complete_columns = [
            "Overall Rank",
            "Company",
            "Ticker",
            "Sector",
            "Price Drawdown Review",
            *[
                column
                for column in METRIC_COLUMNS
                if column not in {"Company", "Ticker", "Sector", "Reporting Currency"}
            ],
            *METADATA_COLUMNS,
            STATUS_COLUMN,
        ]
        complete_columns = [
            column for column in complete_columns if column in metrics.columns
        ]
        complete_data = metrics[
            complete_columns
        ].sort_values(
            ["Overall Rank", "Ticker"],
            kind="stable",
            na_position="last",
        )
        show_table(complete_data)

    st.subheader("Metric relationship explorer")
    st.caption(
        "Choose a metric for each axis to compare companies with successful downloads. "
        "Each point is a company, colored by sector; companies missing either value are excluded."
    )
    x_column, y_column = st.columns(2)
    with x_column:
        x_metric = st.selectbox(
            "X-axis metric",
            METRIC_COLUMNS,
            index=METRIC_COLUMNS.index("Gross Margin (%)"),
        )
    with y_column:
        y_options = [metric for metric in METRIC_COLUMNS if metric != x_metric]
        y_default = "Operating Margin (%)"
        y_metric = st.selectbox(
            "Y-axis metric",
            y_options,
            index=y_options.index(y_default) if y_default in y_options else 0,
        )

    scatter_data = metrics.loc[
        successful, ["Sector", x_metric, y_metric]
    ].dropna(subset=[x_metric, y_metric])
    st.caption(f"{len(scatter_data):,} companies have both selected metrics.")
    if scatter_data.empty:
        st.info("No companies have values for both selected metrics.")
    else:
        st.scatter_chart(
            scatter_data,
            x=x_metric,
            y=y_metric,
            x_label=x_metric,
            y_label=y_metric,
            color="Sector",
            height=500,
        )

elif section == "Backtesting":
    st.header("Backtesting")
    render_backtesting(len(metrics))

else:
    st.header("Methodology")
    st.caption(
        f"Formula version {FORMULA_VERSION} · Data snapshot {SNAPSHOT_LABEL}. "
        "Formula definitions below describe the metrics calculated by this app."
    )

    st.subheader("Metric dictionary")
    formula_rows = [
        ("Gross Profitability", "Gross profit ÷ total assets"),
        ("Gross Margin Stability (0-1)", "Mean of the last three annual gross margins ÷ (mean + population standard deviation); higher is more stable"),
        ("Gross Margin (%)", "Gross profit ÷ revenue × 100"),
        ("Operating Margin (%)", "Operating income ÷ revenue × 100"),
        ("EBITDA Margin (%)", "(Operating income + depreciation and amortization) ÷ revenue × 100"),
        ("Net Profit Margin (%)", "Net income ÷ revenue × 100"),
        ("Return on Assets (%)", "Net income ÷ total assets × 100"),
        ("Change in ROA (pp)", "Current annual ROA (%) − prior annual ROA (%), using consecutive fiscal years"),
        ("Return on Equity (%)", "Net income ÷ positive total equity × 100; missing when equity is zero or negative"),
        ("Debt / Total Assets (%)", "Total debt ÷ total assets × 100"),
        ("Asset Turnover", "Revenue ÷ total assets"),
        ("Operating Cash Flow / Assets (%)", "Operating cash flow ÷ total assets × 100"),
        ("EBIT/TEV (%)", "Operating income ÷ enterprise value × 100"),
        ("ROC (%)", "Operating income ÷ (total debt + total equity − cash) × 100"),
        ("EPS (Basic)", "Net income ÷ basic weighted-average shares"),
        ("Buyback Yield (%)", "(Share repurchases − share issuance) ÷ current market capitalization × 100"),
        ("Net Equity Issuance (%)", "(Share issuance − share repurchases) ÷ current market capitalization × 100"),
        ("Net Share Issuance (NEQISS, %)", "(Shares outstanding this year − prior-year shares outstanding) ÷ prior-year shares outstanding × 100"),
        ("P/E Ratio", "Current share price ÷ positive trailing EPS"),
        ("Earnings Yield (%)", "Positive trailing EPS ÷ current share price × 100, capped to 0–25%"),
        ("Debt/Equity", "Total debt ÷ positive total equity; missing when equity is zero or negative"),
        ("Current Ratio", "Current assets ÷ current liabilities"),
        ("EPS Growth (%)", "(Current annual EPS − prior annual EPS) ÷ absolute prior annual EPS × 100"),
        ("FCF Growth (%)", "(Current annual free cash flow − prior annual free cash flow) ÷ absolute prior annual free cash flow × 100"),
        ("FCF Change / Assets (%)", "(Current annual FCF − prior annual FCF) ÷ current total assets × 100"),
        ("Change in SNOA (pp)", "Current annual SNOA (%) − prior annual SNOA (%), using consecutive fiscal years"),
        ("EPS Trend Consistency (0-1)", "1 if EPS rises in both consecutive years; 0.5 if latest EPS exceeds the value two years earlier but the trend was not monotonic; otherwise 0"),
        ("FCF Trend Consistency (0-1)", "Same consistency score applied to free cash flow"),
        ("Trailing 1-Year Price Return (%)", "Provider-reported 52-week price change × 100"),
        ("Price Drawdown Review", "True when trailing 1-year price return is below −50%; review flag only, not an automatic exclusion"),
        ("STA (%)", "(Net income − operating cash flow) ÷ total assets × 100"),
        ("SNOA (%)", "(Total debt + total equity − cash and short-term investments) ÷ prior-year total assets × 100"),
    ]
    show_table(pd.DataFrame(formula_rows, columns=["Metric", "Formula"]))

    st.subheader("Ranking")
    st.markdown(
        "Each metric is converted to a sector-relative percentile using "
        "(rank − 1) ÷ (N − 1) × 100; a single eligible observation receives 50. "
        "Companies failing the worst-5% safety gate for STA, SNOA, or Debt/Equity "
        "within their GICS sector are removed before composite ranking. The "
        "five groups receive **35% Value & Franchise, 25% Quality & Moat, "
        "20% Financial Strength, 10% Earnings Quality, and 10% Growth & Smart Money**. "
        "Every continuous factor is winsorized at the 2nd and 98th percentiles "
        "across the eligible universe; the discrete EPS/FCF trend scores are not. "
        "Winsorized values are then converted to sector-relative percentiles. STA "
        "and EBIT/TEV are not ranked for Financials, Utilities, or Real Estate, "
        "although those companies remain eligible for their other factors. Lower "
        "STA, Change in SNOA, Debt/Equity, P/E, and NEQISS score better; higher "
        "EBIT/TEV, profitability, cash flow, and consistency score better. "
        "Within Value & Franchise, EBIT/TEV receives 60%, P/E 20%, and CFO/Assets "
        "20%. Quality uses Gross Profitability 40%, ROC 30%, and Gross Margin "
        "Stability 30%. Financial Strength uses ROA 35%, Current Ratio 35%, and "
        "Debt/Equity 30%. Missing factor weights are renormalized within a group, "
        "and missing group weights are renormalized in the composite. A successful "
        "company needs at least three of five group scores to receive an overall rank."
    )
    with st.expander("Score explanations", expanded=False):
        for score_name, explanation in SCORE_EXPLANATIONS.items():
            st.markdown(f"**{score_name}:** {explanation}")

    st.subheader("Calculation policy")
    st.markdown(
        """
- **Missing values:** Missing inputs produce no metric. They display as “—”, are excluded from ranks, and are never replaced with zero or an average.
- **Invalid denominators:** Ratios are omitted when a denominator is missing, zero, or makes the result meaningless. P/E and Earnings Yield require positive earnings; ROE and Debt/Equity are missing when book equity is zero or negative. Debt/Assets is retained as a leverage measure regardless of equity.
- **Range handling:** Negative gross, operating, EBITDA, and net margins are floored at -30%. Earnings Yield is capped at 0–25%. Every continuous ranking factor is winsorized at the 2nd and 98th percentiles across the eligible universe before sector-relative ranking; discrete trend consistency scores are not clipped.
- **Invalid growth:** EPS and FCF percentage growth are missing when prior-year EPS or FCF is zero or negative.
- **Sector exclusions:** Financials, Utilities, and Real Estate are excluded from the STA and EBIT/TEV factor ranking distributions. They remain eligible for the rest of the composite.
- **Safety gate:** Within each GICS sector, companies at or above the 95th percentile for winsorized STA, SNOA, or Debt/Equity are excluded from ranking. Debt/Equity is not used in excluded non-standard sectors. Companies in the 95th percentile tie are excluded consistently; missing safety values do not trigger a binary exclusion.
- **New screening metrics:** EBIT/TEV uses operating income divided by enterprise value, using reported enterprise value or market capitalization plus debt minus cash as a fallback. ROC uses operating income divided by debt plus equity minus cash.
- **Trend consistency:** EPS and FCF use the latest three annual observations. Score 1 requires two consecutive increases; 0.5 means positive net growth over two years despite a dip; 0 means no positive two-year growth. Fewer than three valid observations are unscored.
- **Scaled changes:** Change in ROA and Change in SNOA are current-year minus prior-year percentage values, expressed in percentage points. FCF Change/Assets is the change in annual FCF divided by current-year total assets. These require consecutive fiscal years; raw EPS and FCF growth remain visible but are not ranking inputs.
- **Period alignment:** Calculated metrics use the annual fiscal periods provided by the source. Companies with different fiscal year ends are not pooled into calendar periods.
- **Currency:** Each row carries the provider-reported reporting currency. Ratios use numerator and denominator from the same company; monetary sector comparisons are grouped by currency.
- **Share counts:** NEQISS uses balance-sheet Ordinary Shares Number, falling back to Share Issued when unavailable. Positive values indicate net share issuance; negative values indicate a reduction in shares. Basic EPS uses reported basic weighted-average shares. Provider split adjustments are not independently verified.
- **Gross-margin stability:** Requires three annual observations and a positive mean margin. It is calculated as mean margin divided by mean margin plus population standard deviation; higher values indicate more stable margins.
- **Price drawdown:** The static 1-year return uses the provider-reported 52-week change. Returns below −50% are flagged for review, not automatically excluded. Price data is not refreshed by the deployed app.
- **Restatements:** The provider does not expose a reliable restatement flag in this dataset. The field is missing, rather than marked false; latest revised provider values are used where supplied.
- **Timestamps and versioning:** Every company row records its calculation timestamp and formula version. The bundled snapshot is static and is not recalculated by the deployed app.
- **Growth:** Growth uses the absolute prior-period value in the denominator. A zero or missing prior value produces no growth metric.
"""
    )

    st.subheader("Data quality")
    status_counts = (
        metrics[STATUS_COLUMN].fillna("Status unavailable").value_counts().rename_axis("Download status").reset_index(name="Companies")
    )
    show_table(status_counts)

    coverage = (
        metrics[METRIC_COLUMNS]
        .notna()
        .sum()
        .rename("Available values")
        .to_frame()
        .assign(**{"Universe size": len(metrics)})
        .assign(**{"Coverage (%)": lambda frame: frame["Available values"] / len(metrics) * 100})
        .reset_index(names="Metric")
        .sort_values("Coverage (%)")
    )
    show_table(coverage)
    st.warning(
        "Yahoo Finance coverage can be incomplete, revised, or inconsistent; unusual "
        "values and cross-company accounting differences require review."
    )
    st.caption(
        "These metrics are screening aids, not audited financial data or investment advice."
    )
