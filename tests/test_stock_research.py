import unittest
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]


class StockResearchTests(unittest.TestCase):
    def test_company_list_opens_and_returns_from_stock_profile(self):
        app = AppTest.from_file(str(ROOT / "app.py")).run(timeout=30)
        self.assertFalse(app.exception)
        self.assertIn("Stock Research", app.radio[0].options)

        app.radio[0].set_value("Stock Research").run(timeout=30)
        self.assertFalse(app.exception)
        expected_count = len(pd.read_csv(ROOT / "sp500_all_company_metrics.csv"))
        stock_table = app.dataframe[0].value
        self.assertEqual(len(stock_table), expected_count)

        selected_ticker = stock_table.iloc[0]["Ticker"]
        app.session_state["stock_research_table_0"] = {
            "selection": {"rows": [0], "columns": [], "cells": []}
        }
        app.run(timeout=30)
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["stock_research_ticker"], selected_ticker)
        self.assertEqual(list(app.dataframe[0].value.columns), ["Metric", "Value"])

        app.button[0].click().run(timeout=30)
        self.assertFalse(app.exception)
        self.assertNotIn("stock_research_ticker", app.session_state)
        self.assertEqual(len(app.dataframe[0].value), expected_count)


if __name__ == "__main__":
    unittest.main()
