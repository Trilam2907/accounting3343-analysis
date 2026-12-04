from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st


DATA_FILE = Path(__file__).parent / "sp500_all_company_metrics.csv"
HISTORY_FILE = Path(__file__).parent / "sp500_three_year_historical_metrics.csv"
IDENTIFIER_COLUMNS = ["Company", "Ticker", "Sector", "Reporting Currency"]
STATUS_COLUMN = "Download Status"
METRIC_COLUMNS = [
    "STA (%)",
    "SNOA (%)",
    "EBIT/TEV (%)",
    "Enterprise Value",
    "3-Year Geometric ROA (%)",
    "3-Year Geometric ROC (%)",
    "3-Year FCFA (%)",
    "3-Year Gross Margin CAGR (%)",
    "3-Year Gross Margin Stability",
    "FS_SCORE (0-10)",
    "Net Equity Issuance (%)",
    "Short Interest Ratio",
    "Short Interest (% Float)",
]
RANKING_COLUMNS = [
    "Overall Rank",
    "Safety Pass",
    "STA Top 5% Risk",
    "SNOA Top 5% Risk",
    "Value Rank",
    "Value Pass",
    "P_FP_3yr",
    "P_FS",
    "QUALITY",
    "Short Interest Percentile",
    "Smart Money Pass",
]
METADATA_COLUMNS = [
    "Calculation Timestamp",
    "Formula Version",
    "Restatement Flag",
]
HISTORY_METRICS = [
    "Revenue",
    "Net Income",
    "EPS (Basic)",
    "Free Cash Flow",
    "Gross Profitability",
    "Gross Margin (%)",
    "Operating Margin (%)",
    "EBITDA Margin (%)",
    "Net Profit Margin (%)",
    "Return on Assets (%)",
    "Return on Equity (%)",
    "Operating Cash Flow / Assets (%)",
    "Asset Turnover",
    "Debt/Equity",
    "Current Ratio",
    "STA (%)",
    "SNOA (%)",
]
MONETARY_COLUMNS = {
    "Revenue",
    "Net Income",
    "Free Cash Flow",
    "Enterprise Value",
    "Net Equity Issuance",
}
P_FP_COMPONENTS = [
    "3-Year Geometric ROA (%)",
    "3-Year Geometric ROC (%)",
    "3-Year FCFA (%)",
    "3-Year Gross Margin CAGR (%)",
    "3-Year Gross Margin Stability",
]
FORMULA_VERSION = "2.0.0"
SNAPSHOT_LABEL = "December 3, 2026"
DATA_VERSION = "four-stage-screen-v2-0-2026-12-03"


st.set_page_config(page_title="S&P 500 Stock Screener", page_icon="📊", layout="wide")


@st.cache_data
def load_metrics(_data_version: str) -> pd.DataFrame:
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


@st.cache_data
def load_history(_data_version: str) -> pd.DataFrame:
    if not HISTORY_FILE.is_file():
        raise FileNotFoundError(f"Historical dataset not found: {HISTORY_FILE.name}")

    data = pd.read_csv(HISTORY_FILE)
    required = {
        "Company",
        "Ticker",
        "Sector",
        "Reporting Currency",
        "Fiscal Year",
        *HISTORY_METRICS,
        *METADATA_COLUMNS,
    }
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(
            f"Historical dataset is missing columns: {', '.join(sorted(missing))}"
        )
    data["Fiscal Year"] = pd.to_numeric(data["Fiscal Year"], errors="coerce")
    for column in HISTORY_METRICS:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    return data.dropna(subset=["Fiscal Year"])


def add_rankings(data: pd.DataFrame) -> pd.DataFrame:
    ranked = data.copy()
    usable = ranked[STATUS_COLUMN].eq("OK")

    sta_percentile = ranked["STA (%)"].where(usable).rank(pct=True, method="max")
    snoa_percentile = ranked["SNOA (%)"].where(usable).rank(pct=True, method="max")
    ranked["STA Top 5% Risk"] = sta_percentile.gt(0.95)
    ranked["SNOA Top 5% Risk"] = snoa_percentile.gt(0.95)
    ranked["Safety Pass"] = (
        usable
        & ranked["STA (%)"].notna()
        & ranked["SNOA (%)"].notna()
        & ~ranked["STA Top 5% Risk"]
        & ~ranked["SNOA Top 5% Risk"]
    )

    value_pool = ranked["Safety Pass"] & ranked["EBIT/TEV (%)"].notna()
    ranked["Value Rank"] = np.nan
    ranked.loc[value_pool, "Value Rank"] = (
        ranked.loc[value_pool, "EBIT/TEV (%)"]
        .rank(method="min", ascending=False)
        .astype(int)
    )
    value_count = int(value_pool.sum())
    bargain_limit = int(np.ceil(value_count * 0.10))
    ranked["Value Pass"] = (
        value_pool & ranked["Value Rank"].le(bargain_limit)
    )

    component_scores = pd.DataFrame(index=ranked.index)
    for metric in P_FP_COMPONENTS:
        values = pd.to_numeric(ranked[metric], errors="coerce").where(
            ranked["Safety Pass"]
        )
        component_scores[metric] = values.rank(pct=True) * 100
    full_pfp = component_scores.notna().all(axis=1)
    ranked["P_FP_3yr"] = component_scores.mean(axis=1).where(full_pfp)
    ranked["P_FS"] = (
        pd.to_numeric(ranked["FS_SCORE (0-10)"], errors="coerce") * 10
    )
    ranked["QUALITY"] = (
        0.5 * ranked["P_FP_3yr"] + 0.5 * ranked["P_FS"]
    ).where(ranked["P_FP_3yr"].notna() & ranked["P_FS"].notna())

    short_pool = ranked["Value Pass"] & ranked["Short Interest Ratio"].notna()
    ranked["Short Interest Percentile"] = np.nan
    ranked.loc[short_pool, "Short Interest Percentile"] = (
        ranked.loc[short_pool, "Short Interest Ratio"].rank(pct=True, method="max")
    )
    ranked["Smart Money Pass"] = (
        ranked["Value Pass"]
        & ranked["QUALITY"].notna()
        & ranked["Net Equity Issuance"].notna()
        & ranked["Net Equity Issuance"].le(0)
        & ranked["Short Interest Percentile"].notna()
        & ranked["Short Interest Percentile"].le(0.90)
    )
    ranked["Overall Rank"] = pd.Series(pd.NA, index=ranked.index, dtype="Int64")
    ranked.loc[ranked["Smart Money Pass"], "Overall Rank"] = (
        ranked.loc[ranked["Smart Money Pass"], "QUALITY"]
        .rank(method="min", ascending=False)
        .astype(int)
    )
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


st.title("S&P 500 Stock Screener")
st.caption(
    f"Financial statement snapshot: {SNAPSHOT_LABEL}. This is not live market data "
    "or investment advice."
)

try:
    metrics = load_metrics(DATA_VERSION)
    history = load_history(DATA_VERSION)
except (FileNotFoundError, ValueError, pd.errors.ParserError) as error:
    st.error(f"Could not load stock data: {error}")
    st.stop()

successful = metrics[STATUS_COLUMN].eq("OK")
sectors = sorted(metrics["Sector"].dropna().astype(str).unique())
metrics = add_rankings(metrics)

st.sidebar.header("Four-stage screen")
selected_sectors = st.sidebar.multiselect("Sectors", sectors, default=sectors)
sector_metrics = metrics[metrics["Sector"].isin(selected_sectors)]
safety_count = int(sector_metrics["Safety Pass"].sum())
bargain_count = int(sector_metrics["Value Pass"].sum())
smart_money_count = int(sector_metrics["Smart Money Pass"].sum())
screen = sector_metrics[sector_metrics["Smart Money Pass"]].copy()

section = st.radio(
    "Section",
    ["Overview", "Stock Screener", "Methodology"],
    horizontal=True,
    label_visibility="collapsed",
)

if section == "Overview":
    st.header("Overview")
    metric_columns = st.columns(4)
    metric_columns[0].metric("S&P 500 universe", f"{len(metrics):,}")
    metric_columns[1].metric("Pass safety screen", f"{safety_count:,}")
    metric_columns[2].metric("Cheapest 10% bucket", f"{bargain_count:,}")
    metric_columns[3].metric("Final ranked stocks", f"{smart_money_count:,}")

    st.caption(
        "Safety removes the highest 5% for STA and SNOA separately. The cheapest "
        "10% by EBIT/TEV are then ranked by a 50/50 quality score. Smart-money gates "
        "use net equity issuance and short interest."
    )
    st.warning(
        "PMAN/Beneish probability, PFD bankruptcy risk, and insider buying are "
        "unavailable in the bundled data and are not part of this screen."
    )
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
                    format_number(company["QUALITY"]),
                    help=f"{company['Company']} · {company['Sector']}",
                )

    st.subheader("Highest-quality stocks passing the screen")
    overview_columns = [
        "Company",
        "Ticker",
        "Sector",
        "Overall Rank",
        "QUALITY",
        "P_FP_3yr",
        "FS_SCORE (0-10)",
        "EBIT/TEV (%)",
        "Net Equity Issuance (%)",
        "Short Interest Ratio",
    ]
    show_table(
        screen[overview_columns].sort_values("Overall Rank", na_position="last")
    )

    with st.expander("Complete company financial data", expanded=False):
        st.caption(
            "All companies and calculated metrics in the bundled snapshot, including "
            "companies removed at each screen stage. Missing values appear as —."
        )
        complete_columns = [
            *RANKING_COLUMNS,
            "Company",
            "Ticker",
            "Sector",
            "Reporting Currency",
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
        "Compare companies on the new framework measures. Each point is a company; "
        "companies missing either value are excluded."
    )
    x_column, y_column = st.columns(2)
    with x_column:
        x_metric = st.selectbox(
            "X-axis metric",
            METRIC_COLUMNS,
            index=METRIC_COLUMNS.index("EBIT/TEV (%)"),
        )
    with y_column:
        y_options = [metric for metric in METRIC_COLUMNS if metric != x_metric]
        y_default = "3-Year Geometric ROA (%)"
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

elif section == "Stock Screener":
    st.header("Stock Screener")
    st.caption(
        f"{len(screen):,} companies pass all available stages in the selected sectors. "
        f"{bargain_count:,} reached the cheapest 10% bucket; {safety_count:,} passed safety."
    )
    summary_columns = [
        "Company",
        "Ticker",
        "Sector",
        "Overall Rank",
        "QUALITY",
        "P_FP_3yr",
        "FS_SCORE (0-10)",
        "EBIT/TEV (%)",
        "STA (%)",
        "SNOA (%)",
        "Net Equity Issuance (%)",
        "Short Interest Ratio",
    ]
    result = screen[
        IDENTIFIER_COLUMNS + RANKING_COLUMNS + METRIC_COLUMNS
    ].copy()

    result = result.sort_values(
        ["Overall Rank", "Ticker"], kind="stable", na_position="last"
    ).reset_index(drop=True)
    summary = result[
        [column for column in summary_columns if column in result.columns]
    ]

    summary_tab, full_tab = st.tabs(["Screening summary", "All metrics"])
    with summary_tab:
        show_table(summary, height=500)
    with full_tab:
        show_table(result, height=500)

    if not result.empty:
        st.subheader("Selected company")
        company_options = [
            f"{row['Ticker']} — {row['Company']}"
            for _, row in result.iterrows()
        ]
        selected_company_label = st.selectbox(
            "Company",
            company_options,
            label_visibility="collapsed",
        )
        selected_ticker = selected_company_label.split(" — ", 1)[0]
        selected_row = result[result["Ticker"].astype(str).eq(selected_ticker)].iloc[0]

        score_items = [
            ("Franchise Power", "P_FP_3yr"),
            ("Piotroski F-score", "FS_SCORE (0-10)"),
            ("Quality", "QUALITY"),
        ]
        score_columns = st.columns(len(score_items))
        for column, (label, score_column) in zip(score_columns, score_items):
            with column:
                st.metric(label, format_number(selected_row.get(score_column)))

        st.caption("All calculated metrics")
        show_table(
            selected_row[["Ticker", "Company", "Sector", *METRIC_COLUMNS]]
            .to_frame()
            .T,
            height=310,
        )

    st.download_button(
        "Download passing screen as CSV",
        data=result.to_csv(index=False, na_rep="").encode("utf-8"),
        file_name="sp500_screen_results.csv",
        mime="text/csv",
        disabled=result.empty,
    )

    with st.expander("Three-year historical trends", expanded=False):
        history_tickers = sorted(history["Ticker"].dropna().astype(str).unique())
        history_companies = (
            history.drop_duplicates("Ticker").set_index("Ticker")["Company"].fillna("")
        )
        controls = st.columns(3)
        ticker = controls[0].selectbox(
            "Company",
            history_tickers,
            format_func=lambda value: f"{value} — {history_companies.get(value, value)}",
        )
        history_metric = controls[1].selectbox("Historical metric", HISTORY_METRICS)
        comparison_sector = controls[2].selectbox(
            "Sector comparison",
            ["No comparison", *sorted(history["Sector"].dropna().astype(str).unique())],
        )

        company_history = history[history["Ticker"].astype(str).eq(ticker)].sort_values(
            "Fiscal Year"
        )
        chart_history = company_history.dropna(subset=[history_metric])
        if chart_history.empty:
            st.info(f"No {history_metric} observations are available for this company.")
        else:
            chart_values = chart_history.set_index("Fiscal Year")[[history_metric]].copy()
            chart_label = history_metric
            if history_metric in MONETARY_COLUMNS:
                currency = chart_history["Reporting Currency"].dropna()
                currency_label = currency.iloc[0] if not currency.empty else "Currency"
                maximum = chart_values[history_metric].abs().max()
                divisor, suffix = next(
                    (
                        (threshold, unit)
                        for threshold, unit in (
                            (1_000_000_000_000, "T"),
                            (1_000_000_000, "B"),
                            (1_000_000, "M"),
                            (1_000, "K"),
                        )
                        if maximum >= threshold
                    ),
                    (1, ""),
                )
                chart_values[history_metric] /= divisor
                chart_label = f"{history_metric} ({currency_label} {suffix})".strip()
            st.line_chart(
                chart_values,
                x_label="Fiscal year",
                y_label=chart_label,
            )
            show_table(chart_history[["Fiscal Year", history_metric]].reset_index(drop=True))

        if comparison_sector != "No comparison":
            selected_year = company_history["Fiscal Year"].max()
            peers = history[
                history["Sector"].eq(comparison_sector)
                & history["Fiscal Year"].eq(selected_year)
            ][["Company", "Ticker", "Reporting Currency", history_metric]].dropna(
                subset=[history_metric]
            )
            st.caption(
                f"Sector comparison for fiscal year {int(selected_year)}. "
                "Monetary values are kept separate by reporting currency."
            )
            for currency, currency_peers in peers.groupby("Reporting Currency", dropna=False):
                st.markdown(f"**{currency if pd.notna(currency) else 'Currency unavailable'}**")
                show_table(
                    currency_peers.sort_values(
                        history_metric, ascending=False, kind="stable"
                    ).reset_index(drop=True)
                )

    st.download_button(
        "Download three-year history as CSV",
        data=history.to_csv(index=False, na_rep="").encode("utf-8"),
        file_name="sp500_three_year_historical_metrics.csv",
        mime="text/csv",
    )

else:
    st.header("Methodology")
    st.caption(
        f"Formula version {FORMULA_VERSION} · Data snapshot {SNAPSHOT_LABEL}. "
        "Formula definitions below describe the metrics calculated by this app."
    )

    st.subheader("Four-stage screening method")
    st.markdown(
        """
1. **Safety:** Exclude the highest 5% of STA and the highest 5% of SNOA separately across the successful-download universe. Both accrual measures must be available to pass.
2. **Value:** Within the safety-passed pool, rank EBIT/TEV from highest yield to lowest and keep the cheapest 10%.
3. **Quality:** Calculate `P_FP_3yr` as the average of five 0–100 percentile ranks: 3-year geometric ROA, 3-year geometric ROC, 3-year cumulative FCF/assets, gross-margin CAGR, and gross-margin stability. Calculate `P_FS` as the 10-point financial-strength checklist multiplied by 10. `QUALITY = 0.5 × P_FP_3yr + 0.5 × P_FS`. Rank the cheap bucket by QUALITY.
4. **Smart money:** Require net equity issuance at or below zero and exclude the top 10% of short-interest ratios within the bargain bucket. Insider transactions are not included because they are absent from the bundled data.
"""
    )
    st.info(
        "PMAN/Beneish and PFD risk screens are not calculated: the bundled data and "
        "specification do not contain the full model coefficients and inputs. They "
        "are not treated as passing signals."
    )

    st.subheader("Metric definitions")
    formula_rows = [
        ("STA (%)", "(Net income − operating cash flow) ÷ total assets × 100"),
        ("SNOA (%)", "[(Total assets − cash) − (total liabilities − total debt)] ÷ total assets × 100"),
        ("Enterprise Value", "Market capitalization + total debt − cash and short-term investments + preferred stock + minority interest"),
        ("EBIT/TEV (%)", "Operating income ÷ Enterprise Value × 100"),
        ("3-Year Geometric ROA (%)", "Geometric mean of annual net income ÷ total assets; all three annual ROAs must be positive"),
        ("3-Year Geometric ROC (%)", "Geometric mean of annual operating income ÷ (debt + equity − cash); all three ROC values must be positive"),
        ("3-Year FCFA (%)", "Cumulative FCF over the latest three fiscal years ÷ latest-year total assets × 100"),
        ("3-Year Gross Margin CAGR (%)", "Annualized change from earliest to latest gross margin over the available 3-year fiscal span"),
        ("3-Year Gross Margin Stability", "Mean gross margin ÷ population standard deviation over three years; unavailable when the deviation is zero or data is incomplete"),
        ("FS_SCORE (0-10)", "Ten binary checks: ROA>0, FCFTA>0, FCFTA>ROA; debt/assets falls, current ratio rises, net issuance≤0; ROA, FCFTA, gross margin, and asset turnover each improve"),
        ("Net Equity Issuance (%)", "Net stock issuance (positive issuance, negative repurchases) ÷ current market capitalization × 100"),
        ("Short Interest Ratio", "Provider-reported current short-interest ratio; not a historical series"),
    ]
    show_table(pd.DataFrame(formula_rows, columns=["Metric", "Formula"]))

    st.subheader("Data and interpretation limits")
    st.markdown(
        """
- The financial calculations use annual statement data. Geometric ROA/ROC require positive values in all three periods; missing inputs produce unavailable scores.
- Franchise Power component ranks are calculated across the safety-passed universe. P_FP_3yr is shown only when all five component metrics are available.
- The enterprise-value calculation uses cash and short-term investments as a proxy for excess cash. Preferred stock and minority interest are included when reported; otherwise treated as zero.
- The current short-interest ratio is available for most, but not all, companies. Missing issuance or short-interest data cannot pass the smart-money gate.
- PMAN/Beneish probability is not calculated because the exact probability model was not specified. PFD distress probability is unavailable without daily price/return history and its specified coefficients. No proxy scores are substituted; insider transaction history is absent.
- Company coverage and reported statement labels vary. These are screening estimates, not audited values or investment advice.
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
