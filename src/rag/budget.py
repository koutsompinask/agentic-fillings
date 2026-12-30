"""A spending ceiling for one run.

Every paid model call (answer, re-rank, judge, calculator round) asks the budget before it
is made and reports its tokens after. When the money spent has reached the ceiling the next
call raises `BudgetExceeded`, and the caller stops cleanly with what it has. The check is
before a call, so a run can overshoot by at most one call.

Embeddings are not counted: indexing the whole corpus costs about $0.025 and a question
embedding is a fraction of a cent. The prices are the answer model's from the settings; a
call to another model is counted at the same price, which is an estimate, not an invoice.
"""

from rag.config import Settings


class BudgetExceeded(RuntimeError):
    """The run reached its spending ceiling; no further paid call is made."""


class Budget:
    def __init__(
        self,
        limit_usd: float | None,
        price_input: float | None = None,
        price_output: float | None = None,
    ) -> None:
        if limit_usd is not None and (price_input is None or price_output is None):
            raise ValueError("a cost ceiling needs OPENAI_PRICE_INPUT and OPENAI_PRICE_OUTPUT")
        self.limit_usd = limit_usd
        self._price_input = price_input
        self._price_output = price_output
        self.spent_usd = 0.0
        self.calls = 0

    @classmethod
    def from_settings(cls, settings: Settings) -> "Budget":
        return cls(
            settings.max_run_cost_usd, settings.openai_price_input, settings.openai_price_output
        )

    def check(self) -> None:
        """Raise before a paid call if the ceiling has been reached."""
        if self.limit_usd is not None and self.spent_usd >= self.limit_usd:
            raise BudgetExceeded(
                f"cost ceiling of ${self.limit_usd:.4f} reached after {self.calls} calls "
                f"(${self.spent_usd:.4f} spent)"
            )

    def charge(self, input_tokens: int, output_tokens: int) -> None:
        """Record the tokens of a finished call."""
        self.calls += 1
        if self._price_input is not None and self._price_output is not None:
            self.spent_usd += (
                input_tokens * self._price_input + output_tokens * self._price_output
            ) / 1_000_000
