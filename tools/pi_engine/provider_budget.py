import os
import re
from typing import Literal, NamedTuple, TypedDict

_MAX_LIMIT = 2**53 - 1
_SCALE = 100


class CacheWeights(NamedTuple):
    read: int
    write: int


# Percent of an uncached input token. An unidentified tariff gets the smallest
# discount representable here and pays full price for writes.
_CACHE_WEIGHTS: dict[tuple[str, str], CacheWeights] = {
    ("openai-codex", "gpt-5"): CacheWeights(10, 100),
    ("openai-codex", "gpt-6"): CacheWeights(10, 100),
    ("unknown", ""): CacheWeights(99, 100),
}


class ProviderUsage(NamedTuple):
    uncached_input_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    output_tokens: int

    @classmethod
    def from_response(cls, raw: dict, *, explicit: bool) -> "ProviderUsage":
        total_in, output = raw.get("input_tokens"), raw.get("output_tokens")
        details = raw.get("input_tokens_details", {})
        if not isinstance(details, dict):
            raise ValueError("invalid input token details")
        reads = details.get("cached_tokens", None if explicit else 0)
        writes = details.get("cache_write_tokens", None if explicit else 0)
        if any(type(n) is not int or not 0 <= n <= _MAX_LIMIT for n in (total_in, output, reads, writes)):
            raise ValueError("invalid provider token count")
        uncached = total_in - reads - writes
        reported = details.get("uncached_tokens", None if explicit else uncached)
        if uncached < 0 or type(reported) is not int or reported != uncached or total_in + output == 0:
            raise ValueError("inconsistent provider token counts")
        return cls(uncached, reads, writes, output)


class BudgetContinuation(TypedDict):
    action: Literal["continue_with_higher_budget"]
    proposed_limit: int


class BudgetMessage(TypedDict):
    zh: str
    en: str


class ProviderBudgetStop(TypedDict):
    reason_code: Literal["provider_budget_exhausted"]
    used: int
    limit: int
    message: BudgetMessage
    continuation: BudgetContinuation | None


class ProviderBudget:
    def __init__(self, provider: str = "unknown", model: str = "") -> None:
        raw = os.environ.get("EASYICU_PI_TOKEN_BUDGET", "1000000").lstrip("0")
        if not re.fullmatch(r"[0-9]{1,16}", raw) or int(raw) > _MAX_LIMIT:
            raise ValueError("Invalid EASYICU_PI_TOKEN_BUDGET")
        self.limit = int(raw)
        family = re.match(r"gpt-[0-9]+(?=[.-]|$)", model.lower())
        self.weights = _CACHE_WEIGHTS.get((provider, family[0] if family else ""), _CACHE_WEIGHTS["unknown", ""])
        self._charged = 0
        self._denied_tokens: int | None = None
        self.usage = dict.fromkeys(ProviderUsage._fields, 0)

    @property
    def remaining(self) -> int:
        return self.limit - self.used

    @property
    def used(self) -> int:
        return (self._charged + _SCALE - 1) // _SCALE

    @property
    def stop(self) -> ProviderBudgetStop | None:
        if self._denied_tokens is None:
            return None
        used = self.billable
        required = self.used + self._denied_tokens
        proposed = min(_MAX_LIMIT, max(self.limit * 2, required))
        continuation: BudgetContinuation | None = None
        if proposed > self.limit and proposed >= required:
            continuation = {"action": "continue_with_higher_budget", "proposed_limit": proposed}
        return {
            "reason_code": "provider_budget_exhausted",
            "used": used,
            "limit": self.limit,
            "message": {
                "zh": f"模型用量预算不足（已用 {used:,} / 上限 {self.limit:,} 个等效令牌）。",
                "en": f"Model usage budget exhausted ({used:,} of {self.limit:,} equivalent tokens used).",
            },
            "continuation": continuation,
        }

    def continue_with_higher_budget(self, action: BudgetContinuation) -> bool:
        stop = self.stop
        if (stop is None or not isinstance(action, dict)
                or type(action.get("proposed_limit")) is not int or action != stop["continuation"]):
            return False
        self.limit = action["proposed_limit"]
        self._denied_tokens = None
        return True

    def reserve(self, payload: bytes, output_tokens: int, *, frames: int = 0) -> int:
        # UTF-8 byte bound, request framing, and per-item framing after translation.
        # No cached input is guaranteed, and writes cost at most full price.
        if type(output_tokens) is not int or output_tokens <= 0 or type(frames) is not int or frames < 0:
            raise ValueError("invalid request token bound")
        tokens = len(payload) + 4096 + 64 * frames + output_tokens
        if self._denied_tokens is not None:
            return 0
        if tokens > self.remaining:
            self._denied_tokens = tokens
            return 0
        self._charged += tokens * _SCALE
        return tokens

    def _price(self, usage: ProviderUsage) -> int:
        uncached, reads, writes, output = usage
        return (uncached + output) * _SCALE + reads * self.weights.read + writes * self.weights.write

    def settle(self, reserved: int, usage: ProviderUsage) -> bool:
        actual = self._price(usage)
        self._charged += actual - reserved * _SCALE
        for field, count in usage._asdict().items():
            self.usage[field] += count
        # A denial caused by an overlapping reservation can expire on settlement.
        if self._denied_tokens is not None and self._denied_tokens <= self.remaining:
            self._denied_tokens = None
        return sum(usage) <= reserved

    @property
    def billable(self) -> int:
        priced = self._price(ProviderUsage(**self.usage))
        return (priced + _SCALE - 1) // _SCALE

    def receipt(self) -> dict:
        return {
            "limit": self.limit,
            "used": self.used,
            "usage": dict(self.usage),
            "billable_equivalent_tokens": self.billable,
            "cache_weights_percent": self.weights._asdict(),
        }
