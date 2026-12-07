# S&P 500 Strategy Research

An interactive Streamlit app with a company-screening overview and historical
backtests for four quantitative value strategy groups.

## Run locally

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

The app reads `sp500_all_company_metrics.csv` from the repository. The bundled
financial snapshot was generated from cached provider data dated November 21, 2026;
it is not refreshed automatically.
Each company record carries its reporting currency, calculation timestamp, formula
version, and a missing restatement flag because the data provider does not expose a
reliable one. The historical dataset contains up to three fiscal-year observations for
each company with available statement data, including total assets and the scaled-change
factors used in the ranking.
The ranking uses five value-first groups: Value & Franchise 35%, Quality & Moat 25%,
Financial Strength 20%, Earnings Quality 10%, and Growth & Smart Money 10%.
Value & Franchise weights EBIT/TEV at 60%, P/E at 20%, and Operating Cash Flow/Assets
at 20%. Quality & Moat weights Gross Profitability 40%, ROC 30%, and Gross Margin
Stability 30%. Financial Strength weights ROA 35%, Current Ratio 35%, and Debt/Equity
30%. Earnings Quality weights STA and Change in SNOA at 50% each. Growth & Smart Money
weights EPS consistency and FCF consistency at 35% each and NEQISS at 30%.
NEQISS is calculated from changes in annual shares outstanding; positive values indicate
dilution and negative values indicate a reduction in shares. The app also retains the
cash-flow-based Net Equity Issuance measure as a separate metric.
Trend consistency scores EPS and FCF separately: 1 for two consecutive increases, 0.5
for positive net two-year growth despite a dip, and 0 otherwise. Gross Margin Stability
is mean gross margin divided by mean plus population standard deviation over three years.
A provider-reported 52-week price return below -50% triggers a review flag, not automatic
exclusion. EBIT/TEV uses operating income divided by enterprise value; ROC uses operating
income divided by debt plus equity minus cash.
Earnings Yield is positive trailing EPS divided by share price, capped at 0–25%.
Debt/Equity and ROE are missing when total equity is non-positive; Debt/Assets remains
available as an equity-independent leverage measure. Change in ROA and Change in SNOA
are consecutive-year differences in percentage points; FCF Change/Assets divides the
annual FCF change by current total assets. Negative gross, operating, EBITDA, and net margins
are floored at -30%. Every continuous ranking factor is winsorized at the 2nd and 98th
percentiles across the eligible universe before percentile ranking; discrete trend
scores are not clipped. Percentile scores are then calculated within each GICS sector,
with lower-is-better metrics inverted. Financials, Utilities, and Real Estate are
excluded only from STA and EBIT/TEV factor-ranking distributions; companies in those
sectors remain eligible for all other factors. Raw values remain available in the
company data table. Companies need at least three of the five group scores to receive
an overall rank.
The bundled metrics can be rebuilt with `python scripts/rebuild_metrics.py`. The rebuild
requires the cached Yahoo statement and quote records in the session cache. It excludes
P/E values above 1000, EPS or FCF growth outside -1000% to 1000%, ROE/ROC outside
-500% to 500%, Debt/Equity above 50, Current Ratio above 10, and STA outside -500% to
500%.
Sector filters and peer rankings use the 11 broad GICS sectors from the S&P 500
constituent list, rather than Yahoo Finance's inconsistent sector/category labels.

The app has three sections: an overview with universe and active-screen summaries,
backtesting, and methodology with formulas and data-quality coverage. The supplied
metric list included only a subset of the referenced 97 definitions; unprovided
definitions are not inferred or presented as implemented.

Company rankings use global 2nd–98th percentile winsorization followed by sector-relative
percentile scores. Stocks in the worst 5% of winsorized STA, SNOA, or Debt/Equity within
their GICS sector fail the safety gate and are not ranked. Negative-equity ROE and
Debt/Equity values are N/A. Financials, Utilities, and Real Estate are excluded from
STA and EBIT/TEV factor distributions. Weights for missing metrics and groups are
renormalized over available data; a company needs at least three available group scores.
Missing metrics are not imputed. Current Ratio is scored by closeness to its sector median.

## Backtesting

The Backtesting section compares:

1. **Full QV:** safety filters, top 20% EBIT/TEV, quality ranking by gross
   profitability and EPS/FCF trend consistency, then prioritization of companies
   with net share repurchases.
2. **Safety impact:** naive top-decile EBIT/TEV versus top-decile EBIT/TEV after
   excluding the worst 5% on STA, SNOA, and Debt/Equity.
3. **Valuation head-to-head:** top-decile EBIT/TEV, lowest positive P/E, and a
   combined ROC/EBIT-TEV ranking.
4. **Quality vs. value traps:** top-quintile EBIT/TEV alone versus the same pool
   filtered by above-median gross profitability, FCF trend consistency of at least
   0.5, and Current Ratio above 1.

Portfolios rebalance annually on June 30 and use market-cap weights. The interface
reports calendar-year returns, CAGR, volatility, Sharpe and Sortino ratios, maximum
drawdown, benchmark and excess return, holding win rate, NAV charts, and weighted
holdings. First and last calendar-year returns can be partial. Strategy 1 and Strategy
4B have shorter usable periods because the bundled statements do not contain enough
older trend observations; the tested dates are shown for each result.

These are public-data approximations, not point-in-time institutional backtests. The
current S&P 500 constituent list is used retrospectively, creating survivorship bias.
Annual Yahoo statements may be revised, and exact filing-availability timestamps are
unavailable; a 180-day fiscal reporting lag is used as an approximation. Yahoo adjusted
prices and SPY as an index total-return proxy are used. Trading costs, taxes, and market
impact are not modeled. Price-history failures and limitations are disclosed in the
app.

The app reads `sp500_backtest_summary.csv`, `sp500_backtest_nav.csv`,
`sp500_backtest_holdings.csv`, and `sp500_backtest_price_failures.csv`. The
reproducible build script also uses
`sp500_backtest_prices.csv.gz` and the cached Yahoo statements used by
`scripts/rebuild_metrics.py`. To rebuild backtests, run
`python scripts/build_backtests.py`; pass `--refresh-prices` to fetch price histories
again.

## Deploy to Streamlit Community Cloud

Push this repository to GitHub, then create an app in Streamlit Community Cloud using
this repository, the desired branch, and `app.py` as the main file. The `requirements.txt`
file supplies the app dependencies.

The bundled metrics and backtests are educational research tools, are not live market
data, and should not be treated as investment advice.
