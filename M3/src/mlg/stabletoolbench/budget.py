"""Per-query accounting shared by planning, graph maintenance and execution."""
from __future__ import annotations

from dataclasses import asdict, dataclass


class BudgetExceeded(RuntimeError):
    """Stop the trajectory without sending an out-of-budget request."""


@dataclass
class QueryBudget:
    cumulative_limit: int | None = None
    business_limit: int = 50
    tokens: int = 0
    business_calls: int = 0
    finish_calls: int = 0
    stop_reason: str = ""
    model_calls: int = 0
    elapsed_seconds: float = 0.0

    def __post_init__(self):
        if not 1 <= self.business_limit <= 50:
            raise ValueError("business_limit must be in [1, 50]")
        if self.cumulative_limit is not None and self.cumulative_limit <= 0:
            raise ValueError("cumulative_limit must be positive")

    @property
    def available(self) -> int:
        if self.cumulative_limit is None:
            return 16_384
        return min(16_384, self.cumulative_limit - self.tokens)

    def record_tool(self, name: str) -> None:
        if name == "Finish":
            self.finish_calls += 1
        elif self.business_calls < self.business_limit:
            self.business_calls += 1
        else:
            raise BudgetExceeded("business-tool limit reached")

    def report(self) -> dict:
        return asdict(self)


class BudgetedModel:
    """Apply the serving model's local chat template before each dispatch."""

    def __init__(self, model, tokenizer, budget: QueryBudget):
        self.model = model
        self.tokenizer = tokenizer
        self.budget = budget
        self.messages = []
        self._prepared = None

    def change_messages(self, messages):
        self.messages = messages
        self._prepared = None
        self.model.change_messages(messages)

    def input_tokens(self, messages, tools):
        tokens = self.tokenizer.apply_chat_template(
            messages, tools=tools or None, add_generation_prompt=True,
            tokenize=True, return_dict=False,
        )
        return len(tokens)

    def parse(self, *, tools, max_tokens=1024, **kwargs):
        prepared, self._prepared = self._prepared, None
        prompt = prepared[1] if prepared and prepared[0] is tools else self.input_tokens(self.messages, tools)
        reserve = min(max_tokens, self.budget.available - prompt)
        if reserve <= 0:
            raise BudgetExceeded("request exceeds remaining token budget")
        self.budget.model_calls += 1
        message, code, usage = self.model.parse(tools=tools, max_tokens=reserve, **kwargs)
        # A failed request without usage still consumes its reservation.
        charged = int(usage or 0)
        if charged <= 0:
            charged = prompt + reserve
        available = self.budget.available
        self.budget.tokens += charged
        if charged > available:
            raise BudgetExceeded("reported usage exceeds local token count")
        return message, code, charged

    def pack_action(self, base, instruction, tools, render, char_limit):
        """Repack in graph priority order. Never slice a serialized tool schema."""
        limit = char_limit
        while limit > 0:
            memory = render(limit)
            messages = [*base, {"role": "system", "content": instruction + memory}]
            size = len(self.tokenizer.encode(memory, add_special_tokens=False))
            prompt = self.input_tokens(messages, tools)
            if size <= 12_000 and prompt + 1024 <= self.budget.available:
                self.change_messages(messages)
                self._prepared = (tools, prompt)
                return memory, size
            # Re-render with a smaller allowance, keeping required entries first.
            if not size:
                break
            excess = max(size - 12_000, prompt + 1024 - self.budget.available)
            limit = int(min(limit, len(memory)) * (1 - excess / size) * 0.95)
        raise BudgetExceeded("insufficient token budget for action and output")
