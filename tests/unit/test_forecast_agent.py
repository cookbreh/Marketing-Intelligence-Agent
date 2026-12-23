from __future__ import annotations

import pandas as pd
import pytest

from src.agents.forecast_agent import ForecastAgent, full_months, monthly_totals


def orders(days: dict[str, float], category: str = "toys") -> pd.DataFrame:
    return pd.DataFrame(
        {
            "order_id": [f"{category}-{day}" for day in days],
            "order_purchase_timestamp": pd.to_datetime(list(days), format="mixed"),
            "price": list(days.values()),
            "product_category_name_english": category,
        }
    )


@pytest.fixture(scope="module")
def agent() -> ForecastAgent:
    """The agent with the real dataset."""
    return ForecastAgent()


def test_leaves_out_a_month_that_has_only_started():
    data = orders({"2018-07-31": 100, "2018-08-31": 200, "2018-09-03": 1})

    assert full_months(data)["price"].tolist() == [100, 200]


def test_keeps_a_last_month_that_is_complete():
    data = orders({"2018-07-31": 100, "2018-08-31 23:10": 200})

    assert full_months(data)["price"].tolist() == [100, 200]


def test_counts_a_month_without_orders_as_zero():
    data = orders({"2018-05-10": 100, "2018-07-31": 300})

    assert monthly_totals(data)["revenue"].tolist() == [100, 0, 300]


def test_predicts_the_average_of_the_last_three_full_months():
    data = orders(
        {
            "2018-05-10": 999,
            "2018-06-10": 100,
            "2018-07-10": 200,
            "2018-08-31": 300,
            "2018-09-02": 1,
        }
    )

    result = ForecastAgent(df=data).forecast(periods=2)

    assert result["predicted_revenue_per_month"] == 200
    assert result["predicted_revenue_total"] == 400
    assert [p["period"] for p in result["summary"] if p["type"] == "forecast"] == [
        "2018-09",
        "2018-10",
    ]


def test_uses_the_number_of_months_in_the_question(agent):
    result = agent.invoke({"query": "Forecast revenue for the next 6 months"})["forecast_result"]

    assert len([p for p in result["summary"] if p["type"] == "forecast"]) == 6
    # June, July and August 2018: 865,124 + 895,507 + 854,686, divided by 3
    assert result["predicted_revenue_per_month"] == pytest.approx(871_772, abs=1)


@pytest.mark.parametrize(
    ("question", "category"),
    [
        ("Forecast sales of health beauty", "health_beauty"),
        ("How many laptops and computers will we sell?", "computers"),
        ("What will watches bring in next month?", "watches_gifts"),
        ("Compare with the last quarter and forecast revenue", None),
    ],
)
def test_finds_the_category_in_the_question(agent, question, category):
    assert agent._extract_category(question) == category
