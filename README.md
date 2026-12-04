# S&P 500 Stock Screener

An interactive Streamlit app for screening S&P 500 companies by sector and financial metrics.

## Run locally

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

The app reads `sp500_all_company_metrics.csv` and
`sp500_three_year_historical_metrics.csv` from the repository. These bundled datasets
are snapshots generated from cached provider data dated November 21, 2026; they are
not refreshed automatically.
Each company record carries its reporting currency, calculation timestamp, formula
version, and a missing restatement flag because the data provider does not expose a
reliable one. The historical dataset contains up to three fiscal-year observations for
each company with available statement data.
The screening framework includes Accruals and Manipulation (STA/SNOA), Financial
Distress (Debt/Equity, Current Ratio, operating cash flow/assets), Value and Franchise
(P/E, EBIT/TEV, ROC, asset turnover), Financial Strength (ROA, gross profitability,
Gross Margin Stability, Current Ratio, ROE, and share-count-based NEQISS), and Recent
Operational Improvements (EPS/FCF growth and three-year trend consistency). Financial
Strength gives Gross Profitability and Gross Margin Stability 30% weight each; its
remaining inputs receive 10% each. The five screening groups remain equally weighted.
NEQISS is calculated from changes in annual shares outstanding; positive values indicate
dilution and negative values indicate a reduction in shares. The app also retains the
cash-flow-based Net Equity Issuance measure as a separate metric.
Trend consistency scores EPS and FCF separately: 1 for two consecutive increases, 0.5
for positive net two-year growth despite a dip, and 0 otherwise. Gross Margin Stability
is mean gross margin divided by mean plus population standard deviation over three years.
A provider-reported 52-week price return below -50% triggers a review flag, not automatic
exclusion. EBIT/TEV uses operating income divided by enterprise value; ROC uses operating
income divided by debt plus equity minus cash.
The bundled metrics can be rebuilt with `python scripts/rebuild_metrics.py`. The rebuild
requires the cached Yahoo statement and quote records in the session cache. It excludes
P/E values above 1000, EPS or FCF growth outside -1000% to 1000%, ROE/ROC outside
-500% to 500%, Debt/Equity above 50, Current Ratio above 10, and STA outside -500% to
500%.
Sector filters and peer rankings use the 11 broad GICS sectors from the S&P 500
constituent list, rather than Yahoo Finance's inconsistent sector/category labels.

The app has three sections: an overview with universe and active-screen summaries, a
stock screener with filters and historical trends, and methodology with formulas,
calculation policy, and data-quality coverage. The supplied metric list included only
a subset of the referenced 97 definitions; unprovided definitions are not inferred or
presented as implemented.

Company rankings use sector-relative metric percentiles averaged into five equally
weighted groups. Weights for missing groups are renormalized across available groups; a
company needs at least three available group scores. Missing metrics are not imputed.
Current Ratio is scored by closeness to its sector median.

## Deploy to Streamlit Community Cloud

Push this repository to GitHub, then create an app in Streamlit Community Cloud using
this repository, the desired branch, and `app.py` as the main file. The `requirements.txt`
file supplies the app dependencies.

The metrics are provided for educational screening only, are not live market data, and
should not be treated as investment advice. The three-year history does not include
historical P/E, market capitalization, cash-flow-based buyback yields, or a full
historical price-return series. Share-count NEQISS is included where annual share data
is available.
