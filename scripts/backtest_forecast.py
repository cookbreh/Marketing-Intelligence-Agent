"""Measure how far the revenue forecasts are from what really happened.

For each cut-off date, a forecast only sees the orders before it. The dashboard's weekly
forecast covers the next eight weeks, the chat's monthly forecast the next three months.

uv run python -m scripts.backtest_forecast
"""

from __future__ import annotations

import logging

import pandas as pd

from src.agents.forecast_agent import ForecastAgent, full_months, monthly_totals
from src.api import main

CUTOFFS = ["2018-02-05", "2018-03-05", "2018-04-02", "2018-05-07", "2018-06-04", "2018-06-25"]


def percentage_error(predicted: pd.Series, actual: pd.Series) -> float:
    return float(((predicted - actual).abs() / actual).mean() * 100)


def backtest_weekly() -> pd.DataFrame:
    orders = main.get_orders_df()
    week = orders["order_purchase_timestamp"].dt.to_period("W").dt.start_time
    actual = orders.groupby(week)["price"].sum()

    rows = []
    try:
        for cutoff in CUTOFFS:
            known = orders[orders["order_purchase_timestamp"] < cutoff]
            main.get_orders_df = lambda known=known: known
            points = pd.DataFrame(main._compute_forecast_demo.__wrapped__())
            points["period"] = pd.to_datetime(points["period"])
            history = points[points["type"] == "historical"].set_index("period")["value"]
            forecast = points[points["type"] == "forecast"].set_index("period")["value"]
            truth = actual.reindex(forecast.index)
            baseline = pd.Series(history.tail(4).mean(), index=forecast.index)
            rows.append(
                {
                    "cutoff": cutoff,
                    "prophet_error_%": percentage_error(forecast, truth),
                    "last_4_weeks_average_error_%": percentage_error(baseline, truth),
                }
            )
    finally:
        main.get_orders_df = lambda: orders
    return pd.DataFrame(rows).set_index("cutoff")


def backtest_monthly(months: int = 3) -> pd.DataFrame:
    orders = full_months(main.get_orders_df())
    actual = monthly_totals(orders)["revenue"]
    rows = []
    for month in pd.period_range("2017-10", actual.index[-1] - months, freq="M"):
        known = orders[orders["order_purchase_timestamp"] < (month + 1).to_timestamp()]
        predicted = ForecastAgent(df=known).forecast(periods=months)["predicted_revenue_per_month"]
        truth = actual[month + 1 : month + months]
        rows.append(
            {
                "last_known_month": str(month),
                "chat_forecast_error_%": percentage_error(
                    pd.Series(predicted, index=truth.index), truth
                ),
            }
        )
    return pd.DataFrame(rows).set_index("last_known_month")


if __name__ == "__main__":
    logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
    for title, results in [("Weekly", backtest_weekly()), ("Monthly", backtest_monthly())]:
        print(f"\n{title}\n{results.round(1).to_string()}")
        print(f"\nAverage\n{results.mean().round(1).to_string()}")
