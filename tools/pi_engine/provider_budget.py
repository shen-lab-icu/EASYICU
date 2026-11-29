import os
import re


class ProviderBudget:
    def __init__(self) -> None:
        raw = os.environ.get("EASYICU_PI_TOKEN_BUDGET", "1000000").lstrip("0")
        if not re.fullmatch(r"[0-9]{1,16}", raw) or int(raw) >= 2**53:
            raise ValueError("Invalid EASYICU_PI_TOKEN_BUDGET")
        self.remaining, self.stop = int(raw), None

    def reserve(self, payload: bytes, output_tokens: int) -> int:
        tokens = len(payload) + 4096 + output_tokens  # Includes provider framing.
        if self.stop is None and tokens <= self.remaining:
            self.remaining -= tokens
            return tokens
        self.stop = "budget_exhausted"
        return 0
