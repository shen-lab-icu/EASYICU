"""Read variable labels and units from the host-bound context and plan bytes."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from ...figures.display_labels import figure_language_labels
from ...planning.exposure_group_reader_names import exposure_group_reader_names
from ...research_context.typed import parse_research_context_json
from ...reporting.manuscript_labels import is_derived_flag, paper_language_display_labels
from .typed_input_binding import contained_regular_file, sha256_file


@dataclass(frozen=True)
class BoundVariableDisplay:
    column: str
    label: str
    unit: str | None
    context_sha256: str
    plan_sha256: str


def _bound_bytes(run_dir: Path, manifest: Mapping[str, Any], key: str) -> tuple[bytes, str]:
    binding = manifest.get(key)
    if not isinstance(binding, Mapping):
        raise ValueError(f"variable display requires a bound {key}")
    relative = binding.get("relative_path")
    digest = binding.get("sha256")
    if (not isinstance(relative, str) or not relative or Path(relative).is_absolute()
            or not isinstance(digest, str) or len(digest) != 64):
        raise ValueError(f"variable display {key} binding is incomplete")
    path = contained_regular_file(run_dir.resolve() / relative, run_dir.resolve())
    if path is None:
        raise ValueError(f"variable display {key} path is not contained")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest or sha256_file(path) != digest:
        raise ValueError(f"variable display {key} digest mismatch")
    return raw, digest


def load_bound_variable_descriptions(
    *, run_dir: Path, resolved_inputs: Path | Mapping[str, Any],
) -> dict[str, str]:
    """Return each context variable's source description from the bound bytes.

    A manifest without a context binding yields no descriptions; a present
    binding must still match its digest.  An event-time variable described
    exactly like the outcome of its own source concept is named after that
    event ("Time to <outcome> (<unit>)"), so the outcome and its timing never
    share one name.
    """
    context = _optional_bound_context(run_dir, resolved_inputs)
    return _variable_descriptions(context) if context is not None else {}


def _optional_bound_context(run_dir, resolved_inputs):
    manifest = (
        resolved_inputs
        if isinstance(resolved_inputs, Mapping)
        else json.loads(Path(resolved_inputs).read_text(encoding="utf-8"))
    )
    if not isinstance(manifest, Mapping) or manifest.get("context") is None:
        return None
    context_bytes, _context_sha = _bound_bytes(run_dir, manifest, "context")
    return parse_research_context_json(context_bytes)


def _variable_descriptions(context):
    described = [
        (variable, " ".join(str(variable.description or "").split()))
        for variable in context.variables
        if str(variable.description or "").strip()
    ]
    outcome_descriptions = {
        (variable.source_concept, description.casefold())
        for variable, description in described
        if variable.role == "outcome" and variable.source_concept
    }
    result: dict[str, str] = {}
    for variable, description in described:
        if (
            variable.role == "time"
            and (variable.source_concept, description.casefold()) in outcome_descriptions
        ):
            unit = str(variable.unit or "").strip()
            description = f"time to {description}" + (f" ({unit})" if unit else "")
        result[variable.name] = description
    # Grouping and level names are sealed into this context; a derived
    # column's source description may instead be CJK or its internal code.
    result = paper_language_display_labels(context, result)
    result.update(exposure_group_reader_names(context))
    return result


def load_bound_missingness_display_labels(*, run_dir, resolved_inputs, display_labels):
    """Name derived binary fields by their recorded status in missingness panels."""
    context = _optional_bound_context(run_dir, resolved_inputs)
    if context is None:
        return figure_language_labels(display_labels)
    descriptions = _variable_descriptions(context)
    labels = figure_language_labels(display_labels, descriptions)
    qualified = paper_language_display_labels(
        context, {**descriptions, **(display_labels or {})}, include_unlabeled=True,
    )
    labels.update({variable.name: qualified[variable.name] + " status" for variable in context.variables
                   if qualified.get(variable.name, "").endswith(" flag") and is_derived_flag(variable)})
    return labels


def load_bound_grouping_variable(
    *, run_dir: Path, resolved_inputs: Path | Mapping[str, Any],
) -> str | None:
    """Return the recorded primary grouping, only when its levels are sealed."""
    manifest = (
        resolved_inputs
        if isinstance(resolved_inputs, Mapping)
        else json.loads(Path(resolved_inputs).read_text(encoding="utf-8"))
    )
    if not isinstance(manifest, Mapping) or manifest.get("context") is None:
        return None
    context_bytes, _context_sha = _bound_bytes(run_dir, manifest, "context")
    context = parse_research_context_json(context_bytes)
    primary = context.primary_exposure
    return primary if primary and primary in exposure_group_reader_names(context) else None


def load_bound_variable_display(
    *, run_dir: Path, manifest: Mapping[str, Any], step_id: str, column: str,
    language: str = "en",
) -> BoundVariableDisplay:
    """Project the bound variable name for display and keep its exact unit."""
    if manifest.get("step_id") != step_id:
        raise ValueError("variable display manifest belongs to another step")
    context_bytes, context_sha = _bound_bytes(run_dir, manifest, "context")
    plan_bytes, plan_sha = _bound_bytes(run_dir, manifest, "plan")
    context = parse_research_context_json(context_bytes)
    variables = [variable for variable in context.variables if variable.name == column]
    if len(variables) != 1:
        raise ValueError("variable display requires one exact context variable")
    variable = variables[0]
    plan = json.loads(plan_bytes)
    labels = plan.get("display_labels", {}) if isinstance(plan, dict) else None
    if not isinstance(labels, dict):
        raise ValueError("bound plan display_labels must be an object")
    label = labels.get(column) or variable.description or column
    if not isinstance(label, str) or not label.strip():
        raise ValueError("variable display label must be nonempty text")
    localized = paper_language_display_labels(context, {column: label}, language=language)
    if column not in localized:
        raise ValueError("variable has no reader display label")
    unit = variable.unit.strip() if variable.unit else None
    return BoundVariableDisplay(column, localized[column], unit, context_sha, plan_sha)


def load_bound_outcome_label(
    *, run_dir: Path, resolved_inputs: Path | Mapping[str, Any], step_id: str,
) -> str | None:
    """Name the context's endpoint with its digest-bound plan display label.

    Older table-only figure inputs have no endpoint metadata. Keep their
    generic label; a present context/plan binding must pass the usual checks.
    """
    manifest = (
        resolved_inputs if isinstance(resolved_inputs, Mapping)
        else json.loads(Path(resolved_inputs).read_text(encoding="utf-8"))
    )
    if not isinstance(manifest, Mapping) or manifest.get("context") is None:
        return None
    raw, _ = _bound_bytes(run_dir, manifest, "context")
    context = parse_research_context_json(raw)
    if not context.target_outcome:
        return None
    display = load_bound_variable_display(
        run_dir=run_dir, manifest=manifest, step_id=step_id, column=context.target_outcome,
    )
    descriptions = {variable.name: variable.description for variable in context.variables}
    return figure_language_labels({display.column: display.label}, descriptions).get(display.column)
