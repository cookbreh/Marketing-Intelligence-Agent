# Marketing Intelligence Agent

Ask questions about a shop's sales, customer reviews and expected revenue in plain language. Several small agents look up the answer in real data, and a language model writes it down.

[![CI](https://github.com/cookbreh/Marketing-Intelligence-Agent/actions/workflows/ci.yml/badge.svg)](https://github.com/cookbreh/Marketing-Intelligence-Agent/actions/workflows/ci.yml)

![Dashboard with total orders and revenue, the revenue trend and the top categories](docs/dashboard.png)

The data is the public [Olist dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce): 98,666 orders and 40,977 written reviews from Brazilian online shops, 2016 to 2018. A processed copy is included, so the dashboard works right after installing.

## How it works

```mermaid
flowchart LR
    Q[Question] --> O[Orchestrator<br>picks the agents]
    O --> S[Sales agent<br>pandas]
    O --> R[Sentiment agent<br>review search]
    O --> F[Forecast agent<br>monthly average]
    S --> A[Synthesizer<br>writes the answer]
    R --> A
    F --> A
```

| Question | Agents |
| --- | --- |
| What are our top categories by revenue? | Sales |
| What do customers say about delivery? | Sentiment |
| Forecast revenue for the next 6 months | Forecast |
| Which products drove revenue, and what do reviews say? | Sales and sentiment |

- **Routing:** keywords decide the clear cases. The language model decides the rest.
- **Review search:** combines search by meaning (Qdrant, MiniLM embeddings) with keyword search, and merges both rankings. If Qdrant can't be reached, keyword search still works.
- **Figures:** come from pandas, not from the language model.
- **Forecasts:** run locally, without an API.

## Run it

You need Python 3.11 or newer and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/cookbreh/Marketing-Intelligence-Agent.git
cd Marketing-Intelligence-Agent
uv sync --all-extras
```

Start the API and the web app in two terminals:

```bash
uv run uvicorn src.api.main:app --port 8000
```

```bash
uv run python -m streamlit run src/app/streamlit_app.py --server.port 8500
```

Wait until the first terminal shows `Uvicorn running`. The very first start can take a minute or longer. The app is then at http://localhost:8500. The dashboard and the data explorer need no keys. For the chat, copy `.env.example` to `.env` and add:

| Key | Needed for |
| --- | --- |
| `XAI_API_KEY` | All chat answers (xAI Grok) |
| `QDRANT_URL`, `QDRANT_API_KEY` | Questions about reviews |

Then load the reviews into Qdrant once:

```bash
uv run python -m src.retrieval.index
```

AWS is optional and off by default. With AWS keys, the app can also use Bedrock, Comprehend, CloudWatch and DynamoDB.

## How good are the forecasts?

![Weekly revenue for one year, followed by an eight-week forecast with its 80% range](docs/forecast.png)

`scripts/backtest_forecast.py` hides the most recent orders, makes a forecast and compares it with what really happened:

| Forecast | Average error |
| --- | --- |
| Chat: average of the last 3 full months, for the next 3 months | 12.9% |
| Dashboard: Prophet, for the next 8 weeks | 20.1% |
| For comparison: average of the last 4 weeks, for the next 8 weeks | 15.1% |

Prophet does worse than a simple average here. With only about a year of steady sales, there is no yearly pattern to learn from. That is why the chat uses the simple method.

## Tests

```bash
uv run pytest
```

The tests use the real dataset and an in-memory Qdrant, and replace the language model with a fake one, so they cost nothing. Three more tests run only if `XAI_API_KEY` is set. They call the real API.

## Project layout

| Path | Content |
| --- | --- |
| `src/agents/` | Orchestrator and the three agents (LangGraph) |
| `src/retrieval/` | Review search and indexing |
| `src/api/` | FastAPI backend |
| `src/app/` | Streamlit web app |
| `src/data/` | Turns the raw Olist files into the processed tables |
| `src/aws/` | Optional AWS services |
| `data/processed/` | Processed Olist data |

## License

The code is under the [MIT License](LICENSE). The Olist data has its own license, CC BY-NC-SA 4.0, which doesn't allow commercial use.
