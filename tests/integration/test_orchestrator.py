"""Integration tests for the orchestrator, with real sales data and a fake LLM."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

from src.agents.orchestrator import Orchestrator
from src.agents.sentiment_agent import SentimentAgent

SOURCES = [{"id": "1", "text": "Great product, fast delivery!", "score": 0.9}]


def fake_llm(messages, max_tokens=100, return_usage=False, **kwargs):
    answer = "A summary written by the language model."
    usage = {"input_tokens": 100, "output_tokens": 20}
    return (answer, usage) if return_usage else answer


@pytest.fixture
def orchestrator():
    chain = MagicMock()
    chain.invoke.return_value = {"answer": "Customers are happy.", "sources": SOURCES}
    with patch("src.agents.orchestrator.call_xai_chat", side_effect=fake_llm) as llm:
        instance = Orchestrator(sentiment_agent=SentimentAgent(chain=chain, use_comprehend=False))
        instance.llm = llm
        yield instance


@pytest.mark.parametrize(
    ("question", "intent", "agents"),
    [
        ("What is our total revenue?", "sales", ["sales"]),
        ("What are customers complaining about in reviews?", "sentiment", ["sentiment"]),
        ("Forecast revenue for the next 3 months", "forecast", ["forecast"]),
        (
            "Which products drove revenue and what is the customer sentiment?",
            "multi",
            ["sales", "sentiment"],
        ),
    ],
)
def test_routes_each_question_to_the_right_agents(orchestrator, question, intent, agents):
    result = orchestrator.invoke(question)

    assert result["intent"] == intent
    assert result["agents_used"] == agents
    assert result["final_answer"] == "A summary written by the language model."


def test_returns_the_reviews_behind_a_sentiment_answer(orchestrator):
    result = orchestrator.invoke("What do reviews say about delivery?")

    assert result["sources"] == SOURCES
    assert result["sentiment_result"]["reviews_analyzed"] == 1


def test_gives_the_language_model_real_figures(orchestrator):
    orchestrator.invoke("What are our top categories by revenue?")

    prompt = json.loads(orchestrator.llm.call_args.args[0][-1]["content"])
    top = prompt["sales"]["summary"][0]
    assert top["product_category_name_english"] == "health_beauty"
    assert top["total_revenue"] == pytest.approx(1_258_681.34)


def test_counts_the_tokens_used(orchestrator):
    result = orchestrator.invoke("What is our total revenue?")

    assert (result["input_tokens"], result["output_tokens"]) == (100, 20)
