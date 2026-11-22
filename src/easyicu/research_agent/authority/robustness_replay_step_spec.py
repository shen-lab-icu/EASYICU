"""Shared capability contract for a deterministic robustness replay step."""

from __future__ import annotations

from types import MappingProxyType
from typing import Mapping

from ..planning.robustness_contract import ROBUSTNESS_REPLAY_OUTPUT_PRODUCT_KINDS
from ..schema import AnalysisStep, spec_backs_every_declared_product


ROBUSTNESS_REPLAY_OUTPUT_FILES: Mapping[str, str] = MappingProxyType(
    {
        "robustness_matrix": "robustness_matrix.csv",
        "robustness_summary": "robustness_summary.csv",
        "specification_grid": "sensitivity_specification_grid.csv",
        "membership_change": "membership_change_summary.csv",
        "outcome_label_executability": "outcome_label_executability.csv",
        "missingness_strategy_notes": "missingness_strategy_notes.txt",
        "primary_effect": "primary_effect.json",
        "complete_case_n": "complete_case_n.json",
    }
)
ROBUSTNESS_REPLAY_OUTPUT_KINDS = frozenset(ROBUSTNESS_REPLAY_OUTPUT_PRODUCT_KINDS.values())


def robustness_replay_output_kind(output: object) -> str | None:
    """Return the product kind emitted for a mapped replay output."""

    return ROBUSTNESS_REPLAY_OUTPUT_PRODUCT_KINDS.get(str(output or "").strip())


def robustness_replay_spec_has_kind_mismatch(step: AnalysisStep) -> bool:
    """Report incompatible kinds for mapped outputs, independently of coverage."""

    spec = step.robustness_replay_spec
    if spec is None:
        return False
    for declared in step.expected_outputs or ():
        kind, separator, product_id = str(declared or "").strip().partition(":")
        if separator and (output := spec.output_for(product_id)) is not None:
            required_kind = robustness_replay_output_kind(output)
            if required_kind is not None and kind != required_kind:
                return True
    return False


def robustness_replay_spec_is_emittable(step: AnalysisStep) -> bool:
    """Require a typed mapping to an emittable output for every step promise."""

    spec = step.robustness_replay_spec
    if spec is None or not spec.products:
        return False
    if not all(item.output in ROBUSTNESS_REPLAY_OUTPUT_FILES for item in spec.products):
        return False
    if robustness_replay_spec_has_kind_mismatch(step):
        return False
    return spec_backs_every_declared_product(
        step.expected_outputs,
        spec=spec,
        lookup="output_for",
        allowed_kinds=ROBUSTNESS_REPLAY_OUTPUT_KINDS,
    )
