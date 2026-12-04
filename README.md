# S&P 500 Stock Screener

An interactive Streamlit app for screening S&P 500 companies by sector and financial metrics.

## Run locally

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

The app reads `sp500_all_company_metrics.csv` and
`sp500_three_year_historical_metrics.csv` from the repository. The bundled snapshot is
dated December 3, 2026 and is not refreshed automatically. Company rows carry a
calculation timestamp, formula version, and a missing restatement flag because the data
provider does not expose a reliable one.

## Screening stages

1. **Safety:** Remove the top 5% highest STA and top 5% highest SNOA separately across
   companies with successful downloads. Both metrics must be available to pass.
2. **Value:** Keep the 10% highest EBIT/TEV yields among safety-passed companies.
   Enterprise value is market capitalization + debt − cash and short-term investments
   + preferred stock + minority interest. Cash is used as the available proxy for excess
   cash.
3. **Quality:** Combine five percentile-ranked three-year Franchise Power measures
   (geometric ROA, geometric ROC, cumulative FCF/assets, gross-margin CAGR, and
   gross-margin stability) with the 10-point financial-strength checklist, weighted
   equally. The final QUALITY score ranks stocks inside the value bucket.
4. **Smart money:** Require non-positive net equity issuance and remove the highest
   decile of current short-interest ratios in the value bucket.

The cached statements contain annual financial data and a current short-interest
snapshot. PMAN/Beneish probability, PFD distress probability, and insider transaction
history are unavailable and are not represented by proxy scores.

The bundled metrics can be rebuilt with `python scripts/rebuild_metrics.py`. Rebuilding
requires the cached Yahoo Finance records in the session cache. Sector filters use the
11 broad GICS sectors from the supplied S&P 500 constituent list.

The app has an overview, a stock screener, and methodology/data-quality details. The
historical trends viewer is retained for annual statement metrics. Financial data and
screening scores are estimates, not audited values or investment advice.

## Deploy to Streamlit Community Cloud

Push this repository to GitHub, then create an app in Streamlit Community Cloud using
this repository, the desired branch, and `app.py` as the main file. The `requirements.txt`
file supplies the app dependencies.

The metrics are provided for educational screening only, are not live market data, and
should not be treated as investment advice. Short-interest data is a current snapshot;
historical market prices, PFD return inputs, and insider transaction history are not
included in the bundled files.
