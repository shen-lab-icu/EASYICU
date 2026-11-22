"""Host judgments for the outcomes in the study's requested endpoint roster."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

from pydantic import BaseModel, ConfigDict, model_validator

from ..schema import AnalysisPlan, ResearchContext
from .progressive_contract import ProgressiveCapabilityGap
from .question_quote import QuestionQuoteMatcher

OUTCOME_REQUIREMENTS_FACT = "requested_outcome_requirements"


class RequestedOutcomeRequirement(BaseModel):
    """One requested endpoint and the executable steps that actually answer it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    concept: str
    label: str
    aliases: tuple[str, ...]
    owner_step_ids: tuple[str, ...]
    omission_accepted: bool = False

    @model_validator(mode="after")
    def _consistent(self) -> RequestedOutcomeRequirement:
        if not self.concept.strip() or not self.label.strip() or (self.owner_step_ids and self.omission_accepted):
            raise ValueError("outcome coverage and accepted omission must be distinct")
        return self

    @property
    def limitation(self) -> str:
        return f"This study partially answers the research question because the requested outcome ({self.label}) was not analysed"

    def question_row(self, index: int) -> dict:
        covered = bool(self.owner_step_ids)
        gap = None if covered else ProgressiveCapabilityGap(
            requirement="design_element_unsupported",
            element="outcome",
            concept=self.concept,
            detail="The reviewed plan has no executable analysis owner for this requested outcome.",
        )
        return {
            "id": f"o{index}",
            "kind": "outcome",
            "quote": self.label,
            "concepts": [self.concept],
            "disposition": "covered" if covered else "capability_gap",
            "reason_code": "typed_plan_owner_present" if covered else "question_requirement_capability_gap",
            "owner_step_ids": list(self.owner_step_ids),
            "host_judged": True,
            "verified_by_host": True,
            "gap": gap.model_dump(mode="json") if gap else None,
            "gap_verification": "verified" if gap else None,
            "gap_fact": gap.detail if gap else None,
            **({"limitation": self.limitation + ".", "omission_accepted": True} if self.omission_accepted else {}),
        }


def requested_outcome_requirements(
    context: ResearchContext,
    plan: AnalysisPlan,
    outcomes: Sequence[str],
    owners: Mapping[str, Sequence[str]],
    *,
    accept_omission: bool,
) -> tuple[RequestedOutcomeRequirement, ...]:
    """Keep the sealed roster independently of the Planner's optional requirement list."""
    if len(outcomes) < 2:
        return ()

    from easyicu.concept.catalog import CONCEPT_DICTIONARY

    matcher = QuestionQuoteMatcher(context.research_question)
    rows = []
    for outcome in outcomes:
        variable = context.variable(outcome)
        source = variable.source_concept if variable and variable.source_concept else outcome
        aliases = tuple(dict.fromkeys(
            " ".join(value.split())
            for value in (
                plan.display_labels.get(outcome),
                *(CONCEPT_DICTIONARY.get(source) or ())[:2],
                re.sub(r"_+", " ", outcome),
                outcome,
            )
            if isinstance(value, str) and value.strip()
        ))
        span = next((span for alias in aliases if (span := matcher.find(alias)) is not None), None)
        label = span.text if span else aliases[0]
        step_ids = tuple(owners.get(outcome, ()))
        rows.append(RequestedOutcomeRequirement(
            concept=outcome,
            label=label,
            aliases=aliases,
            owner_step_ids=step_ids,
            omission_accepted=bool(accept_omission and owners.get(context.target_outcome or "") and not step_ids),
        ))
    return tuple(rows)
