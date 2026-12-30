import pytest
from pydantic import ValidationError

from rag.budget import Budget, BudgetExceeded
from rag.config import Settings


def test_without_a_limit_nothing_is_ever_refused() -> None:
    budget = Budget(None)
    budget.charge(10**9, 10**9)
    budget.check()


def test_the_next_call_is_refused_once_the_ceiling_is_reached() -> None:
    budget = Budget(0.01, price_input=1.0, price_output=2.0)  # $ per 1M tokens
    budget.check()
    budget.charge(5_000, 2_500)  # 0.005 + 0.005 = 0.01
    assert budget.spent_usd == pytest.approx(0.01)
    with pytest.raises(BudgetExceeded, match="ceiling"):
        budget.check()


def test_a_call_under_the_ceiling_is_allowed_and_counted() -> None:
    budget = Budget(1.0, price_input=1.0, price_output=1.0)
    budget.charge(1000, 1000)
    budget.check()
    assert budget.calls == 1


def test_a_ceiling_without_prices_is_refused_at_construction() -> None:
    with pytest.raises(ValueError, match="PRICE"):
        Budget(1.0)


def test_settings_reject_a_ceiling_without_prices() -> None:
    with pytest.raises(ValidationError, match="MAX_RUN_COST_USD"):
        Settings(_env_file=None, max_run_cost_usd=1.0, openai_price_input=None)


def test_settings_reject_a_zero_or_negative_ceiling() -> None:
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None, max_run_cost_usd=0, openai_price_input=1.0, openai_price_output=1.0
        )


def test_budget_from_settings_uses_its_prices() -> None:
    settings = Settings(
        _env_file=None, max_run_cost_usd=0.5, openai_price_input=2.0, openai_price_output=4.0
    )
    budget = Budget.from_settings(settings)
    budget.charge(1_000_000, 0)
    assert budget.spent_usd == pytest.approx(2.0)
