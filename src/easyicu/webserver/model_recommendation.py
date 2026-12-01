"""Rank and verify the default chat tier on a provider-reported catalog."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import Enum
from typing import Final, Literal


@dataclass(frozen=True)
class ModelTier:
    family: str
    tier: str


DEFAULT_CHAT_TIER: Final = ModelTier(family="gpt", tier="luna")
PROBE_TIMEOUT_SECONDS: Final = 6.0
MAX_MODEL_PROBES: Final = 3
PROBE_PROMPT: Final = "Reply with READY."
ModelSource = Literal["user", "recommended", "unset"]


class RecommendationReason(str, Enum):
    NO_CALLABLE_CANDIDATE = "model_recommendation_no_callable_candidate"
    CATALOG_UNAVAILABLE = "model_recommendation_catalog_unavailable"


@dataclass(frozen=True)
class ModelSelection:
    model: str | None = None
    source: ModelSource = "unset"


@dataclass(frozen=True)
class ModelRecommendation:
    selection: ModelSelection
    recommended: str | None = None
    reason: RecommendationReason | None = None

    def public_fields(self) -> dict[str, object]:
        return {
            "model_selection": {"model": self.selection.model, "source": self.selection.source},
            "recommended": self.recommended,
            "recommendation_reason_code": self.reason.value if self.reason else None,
        }


def newest_models(models: Iterable[str]) -> list[str]:
    """Sort catalog IDs by numeric version, preserving server order for ties."""
    def version(model: str) -> tuple[int, ...]:
        match = re.search(r"(?:^|[^0-9.])([0-9]+(?:\.[0-9]+)*)", model)
        if match is None:
            return ()
        parts = tuple(int(part) for part in match[1].split("."))
        return parts + (0,) * (128 - len(parts))

    return sorted(models, key=version, reverse=True)


def _ranked_models(models: Iterable[str], tier: ModelTier) -> list[tuple[tuple[int, ...], bool, str, str]]:
    pattern = re.compile(
        rf"{re.escape(tier.family)}-(?P<version>[0-9]{{1,6}}(?:\.[0-9]{{1,6}}){{0,3}})"
        rf"-{re.escape(tier.tier)}(?P<preview>-preview)?"
        r"(?:-(?P<date>[0-9]{4}(?:-[0-9]{2}-[0-9]{2}|[0-9]{4})?))?"
        r"(?P<preview_suffix>-preview)?",
        re.IGNORECASE,
    )
    stable = []
    previews = []
    for model in set(models):
        match = pattern.fullmatch(model)
        if match is None:
            continue
        version = tuple(int(part) for part in match["version"].split("."))
        version += (0,) * (4 - len(version))
        date = (match["date"] or "").replace("-", "")
        target = previews if match["preview"] or match["preview_suffix"] else stable
        target.append((version, not date, date.ljust(8, "0"), model))
    return sorted(stable or previews, reverse=True)


def ordered_models(models: Iterable[str], tier: ModelTier = DEFAULT_CHAT_TIER) -> list[str]:
    """Sort numeric versions, preferring an alias over dated peers within a version."""
    return [model for _, _, _, model in _ranked_models(models, tier)]


def recommend_model(
    selection: ModelSelection,
    models: Iterable[str],
    probe: Callable[[str], bool],
) -> ModelRecommendation:
    if selection.source == "user":
        return ModelRecommendation(selection)
    candidates: dict[tuple[int, ...], str] = {}
    for version, _, _, model in _ranked_models(models, DEFAULT_CHAT_TIER):
        candidates.setdefault(version, model)
    for model in list(candidates.values())[:MAX_MODEL_PROBES]:
        if probe(model):
            return ModelRecommendation(ModelSelection(model, "recommended"), model)
    return ModelRecommendation(selection, reason=RecommendationReason.NO_CALLABLE_CANDIDATE)
