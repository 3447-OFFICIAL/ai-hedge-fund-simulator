import pytest
from fastapi.testclient import TestClient
from api.main import app
from workflows.graph import create_hedge_fund_graph
import pandas as pd
from optimization.portfolio_optimizer import InstitutionalPortfolioOptimizer

client = TestClient(app)


def test_read_root():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {
        "message": "Welcome to the Enterprise AI Hedge Fund Simulator API"
    }


def test_simulate_unauthorized():
    response = client.post(
        "/simulate", json={"tickers": ["AAPL", "MSFT"], "portfolio_value": 100000}
    )
    # Should be 401 due to APIKeyHeader dependency
    assert response.status_code == 401


def test_simulate_authorized_but_invalid_payload():
    response = client.post(
        "/simulate",
        headers={"X-API-Key": "default-dev-key"},
        json={
            "tickers": ["AAPL"] * 25,  # Too many, should trigger max_length validation
            "portfolio_value": -100,  # Invalid value
        },
    )
    assert response.status_code == 422  # Unprocessable Entity (Pydantic Validation)


def test_portfolio_optimizer():
    optimizer = InstitutionalPortfolioOptimizer()

    # Create dummy historical data
    dates = pd.date_range("2023-01-01", periods=10)
    data = pd.DataFrame(
        {
            "AAPL": [150, 152, 151, 155, 156, 154, 158, 160, 159, 162],
            "MSFT": [250, 255, 252, 260, 262, 260, 265, 270, 268, 275],
        },
        index=dates,
    )

    weights = optimizer.optimize_risk_parity(data)

    assert set(weights) == {"AAPL", "MSFT"}
    assert sum(weights.values()) == pytest.approx(1.0)


def test_graph_passes_rl_allocation_to_portfolio_agent(monkeypatch, tmp_path):
    seen = {}

    def fake_llm(self, system_prompt, user_prompt):
        if "Master Portfolio Manager" in system_prompt:
            seen["prompt"] = user_prompt
        return "{}"

    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setenv("RL_ALLOCATION_PATH", str(tmp_path / "none.json"))
    monkeypatch.setattr("agents.base.BaseAgent.invoke_llm", fake_llm)
    monkeypatch.setattr(
        "data.news_scraper.NewsScraper.scrape_yahoo_finance_news", lambda self, t: []
    )
    state = create_hedge_fund_graph().invoke({"messages": [], "tickers": ["AAPL"]})

    assert state["rl_allocation"]["status"] == "unavailable"
    assert '"reinforcement_learning": {"status": "unavailable"' in seen["prompt"]
