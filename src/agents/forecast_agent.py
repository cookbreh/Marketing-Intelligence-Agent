"""Forecast agent: projects monthly revenue and orders from past sales. Runs locally."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from src.agents.state import AgentState
from src.config.settings import get_settings

MAX_PERIODS = 12
HISTORY_MONTHS = 6

# Words people use for a category, and the start of the category name in the dataset
CATEGORY_ALIASES = {
    "computers": ["computer", "computers", "laptop", "pc"],
    "telephony": ["phone", "phones", "telephone", "mobile"],
    "furniture_decor": ["furniture", "decor", "decoration"],
    "health_beauty": ["health", "beauty", "cosmetics"],
    "sports_leisure": ["sport", "sports", "leisure", "fitness"],
    "toys": ["toy", "toys"],
    "watches_gifts": ["watch", "watches", "gift", "gifts"],
    "baby": ["baby", "babies"],
    "fashion_bags_accessories": ["fashion", "bag", "bags"],
}


def full_months(orders: pd.DataFrame) -> pd.DataFrame:
    """Drop the last month if the data stops before the month ends.

    The dataset ends on 3 September 2018. Counting those three days as a month
    would pull every average down.
    """
    dates = orders["order_purchase_timestamp"]
    last_day = dates.max().normalize()
    if last_day.is_month_end:
        return orders
    return orders[dates < last_day.replace(day=1)]


def monthly_totals(orders: pd.DataFrame) -> pd.DataFrame:
    """Revenue and number of orders for each month, with 0 for months without orders."""
    month = orders["order_purchase_timestamp"].dt.to_period("M")
    totals = orders.groupby(month).agg(revenue=("price", "sum"), orders=("order_id", "nunique"))
    every_month = pd.period_range(totals.index.min(), totals.index.max(), freq="M")
    return totals.reindex(every_month, fill_value=0)


@dataclass
class ForecastAgent:
    """Predicts that the coming months will look like the average of the last few.

    On this dataset that was at least as accurate as smoothing and clearly better than
    a linear trend. `scripts/backtest_forecast.py` measures the error.
    """

    orders_view_path: Path | None = None
    window_months: int = 3
    forecast_periods: int = 3
    df: pd.DataFrame | None = field(default=None, repr=False)
    categories: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.df is None:
            path = (
                self.orders_view_path
                or Path(get_settings().data_processed_dir) / "orders_view.parquet"
            )
            if not path.exists():
                raise FileNotFoundError(
                    f"{path} not found. Run src/data/etl.py to generate processed views."
                )
            self.df = pd.read_parquet(path)
        self.df = full_months(self.df)
        if "product_category_name_english" in self.df.columns:
            self.categories = sorted(self.df["product_category_name_english"].dropna().unique())

    def invoke(self, state: AgentState) -> AgentState:
        query = state.get("query", "")
        periods = self._extract_periods(query) or self.forecast_periods
        state["forecast_result"] = self.forecast(self._extract_category(query), periods)
        state["agents_used"] = [*state.get("agents_used", []), "forecast"]
        return state

    def forecast(self, category: str | None = None, periods: int = 3) -> dict[str, Any]:
        """Project revenue and orders for the months after the data ends."""
        orders = self.df
        if category:
            orders = orders[orders["product_category_name_english"] == category]

        monthly = monthly_totals(orders)
        expected = monthly.tail(self.window_months).mean()
        revenue = round(float(expected["revenue"]), 2)
        future = pd.period_range(monthly.index[-1] + 1, periods=periods, freq="M")

        history = [
            {"period": str(month), "revenue": round(float(row["revenue"]), 2), "type": "historical"}
            for month, row in monthly.tail(HISTORY_MONTHS).iterrows()
        ]
        return {
            "category": category or "all",
            "method": f"average of the last {self.window_months} full months",
            "currency": "BRL",
            "chart_type": "line",
            "chart_title": f"Revenue forecast ({category or 'all categories'})",
            "x_field": "period",
            "y_field": "revenue",
            "summary": history
            + [{"period": str(month), "revenue": revenue, "type": "forecast"} for month in future],
            "predicted_revenue_per_month": revenue,
            "predicted_revenue_total": round(revenue * periods, 2),
            "predicted_orders_per_month": round(float(expected["orders"])),
        }

    def _extract_periods(self, query: str) -> int | None:
        """Number of months the question asks for, such as 6 in "next 6 months"."""
        match = re.search(r"\b(\d+)[\s-]+months?\b", query.lower())
        return min(max(int(match.group(1)), 1), MAX_PERIODS) if match else None

    def _extract_category(self, query: str) -> str | None:
        """Category the question names, by its name in the dataset or a common word for it."""
        text = " ".join(re.findall(r"[a-z0-9]+", query.lower()))
        named = [c for c in self.categories if f" {c.replace('_', ' ')} " in f" {text} "]
        if named:
            return max(named, key=len)

        words = set(text.split())
        for prefix, aliases in CATEGORY_ALIASES.items():
            if words.intersection(aliases):
                return next((c for c in self.categories if c.startswith(prefix)), None)
        return None
