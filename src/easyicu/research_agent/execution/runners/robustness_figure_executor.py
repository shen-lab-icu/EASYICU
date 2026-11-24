"""Deterministic renderer for the robustness matrix the replay owner emits.

The producing side of this pair is already deterministic: the robustness
replay owner refits the locked specification grid and writes
``table:robustness_matrix`` with a fixed column contract. Drawing that table
is arithmetic-free -- one row per specification, its point estimate and
interval on the declared effect scale -- and yet it was left to the Coder to
write from scratch on every study.

CLAIMED BY WHAT THE STEP CONSUMES, NOT BY WHAT THE FIGURE IS CALLED.
Across two recorded nine-task runs, eight visualization steps consume
``table:robustness_matrix`` and emit one figure, under five different product
names: ``robustness_plot``, ``robustness``, ``robustness_sensitivity``,
``robustness_replay`` and ``complete_case_robustness``. A renderer keyed on a
name set would own whichever names happened to be listed and abandon the next
synonym the Planner invents; the input contract is the same in all eight, so
that is what decides. The rule this follows is the one a name-keyed check
keeps breaking: anchor on what is exclusive to the work, not on its label.

THE EXTRA BINDINGS ARE READ, NOT EXCUSED. Two of the eight steps bind the
matrix alone; six bind five typed inputs -- the matrix,
``table:robustness_summary``, and the statistics ``statistic:primary_effect``
(or its historical OR-specific alias ``statistic:primary_or``),
``statistic:complete_case_n`` and ``statistic:robustness_summary``. The first
draft of this renderer read only the matrix and was refused by
``TypedInputCapability`` for the other four, which was the right refusal: a
step binding the primary estimate is asking for a figure that SHOWS the
primary estimate, and a renderer that quietly dropped it would publish a
figure answering a different question from the one the plan registered. A
robustness forest without its anchor is exactly that figure.

So they are declared optional -- the claim being about this renderer's code
path, that it draws a correct figure with or without each -- and every one
that is bound is actually drawn: the primary estimate as the anchor line the
specifications are compared against, the complete-case count as an
annotation. A bound statistic whose recorded value is null is annotated as
not reported rather than skipped; a real ``complete_case_n.json`` in the
corpus carries exactly that.

THE SPECIFICATION GRID IS THE PRODUCER'S OWN PRODUCT AND WAS NOT READABLE.
The replay owner registers eight products; this capability listed five. A plan
that bound one of the other three was refused -- silently, because declining
is how a renderer says no -- and the figure went to the Coder, whose
hand-written source-data bundle then failed ``figure_source_data`` lineage and
killed the step. Measured 2026-08-03 over the 364 recorded robustness-figure
steps: 56 refused, and **38 of the 56 (68%) were refused only for products
this renderer's own producer had written**. The grid alone accounts for 22.

The grid is read, not waved through. It carries one row per locked
specification with the sentence the plan registered for it; the matrix carries
only ``spec_id``. Labelling a forest plot ``complete case required variables``
when the plan wrote a sentence explaining what that specification changes is
the same figure with its legend deleted, so the description becomes the row
label wherever the grid supplies one.

It is recognised by CONTRACT, not by name. Real plans promise this one file
under ``table:robustness_grid`` (x20) and ``table:specification_grid`` (x4);
the binding's ``product`` field carries whichever name the Planner chose, so
matching on it would own two spellings and abandon the third. What is
invariant is the producer's own header -- ``description`` appears in no other
product it writes -- and its own file stem, both imported from the producer so
that a producer that changes its contract changes this gate with it.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import textwrap
from typing import Any, Mapping, Sequence

import pandas as pd

from ...figures.display_labels import effect_measure_label
from ...reporting.manuscript_labels import project_internal_display_label
from ...figures.publication import (
    apply_publication_style,
    draw_interval_rows,
    make_figure_contract,
    save_publication_figure,
    style_category_axis,
    style_value_axis,
    wrap_figure_label,
)
from ...contracts.figure_plan import (
    ROBUSTNESS_COMPLETE_CASE_INPUT,
    ROBUSTNESS_FIGURE_INPUT,
    ROBUSTNESS_FIGURE_KNOWN_INPUTS,
    ROBUSTNESS_PRIMARY_EFFECT_INPUT,
    ROBUSTNESS_PRIMARY_ESTIMATE_INPUT,
    robustness_figure_panels,
)
from ...schema import AnalysisStep
from ...numeric_scalars import coerce_optional_finite_float as _finite
from .deterministic_robustness import (
    _MATRIX_COLUMNS,
    _SPECIFICATION_GRID_COLUMNS,
    ROBUSTNESS_REPLAY_OUTPUT_FILES,
)
from ...figures.robustness import (
    assess_robustness_effect_comparability,
    independent_sensitivity_rows,
    primary_restatement_rows,
)
from ...contracts.effect_scale import describe_effect_scale
from .figure_input_capability import TypedInputCapability
from ._shared import figure_product as _figure_product, method_head as _method_head

__all__ = [
    "ROBUSTNESS_FIGURE_INPUT",
    "robustness_figure_consumed_input_keys",
    "robustness_figure_executor_code",
    "robustness_figure_executor_owns_step",
    "run_robustness_figure",
]


#: The columns this renderer reads. The replay owner's contract is wider; a
#: figure that required every one of its columns would break the next time the
#: producer gained a diagnostic field, so the check is containment, not
#: equality. Every column below is read, and none of them is optional.
_READ_COLUMNS = (
    "spec_id",
    "effect_scale",
    "point_estimate",
    "ci_low",
    "ci_high",
    "axis",
    "converged",
)


#: Statistics and companion tables the recorded steps bind alongside the
#: matrix. Optional because the figure is correct without each of them, and
#: read whenever present -- see the module docstring on why "optional" may
#: never mean "ignored".
ROBUSTNESS_FIGURE_CAPABILITY = TypedInputCapability(
    required=frozenset({ROBUSTNESS_FIGURE_INPUT}),
    optional=ROBUSTNESS_FIGURE_KNOWN_INPUTS - {ROBUSTNESS_FIGURE_INPUT},
)


#: The replay owner's own header, imported rather than restated, so a producer
#: that changes its contract changes this gate with it.
_PRODUCER_CONTRACT_COLUMNS = frozenset(_MATRIX_COLUMNS)
_SIGNED_LANDMARK_PROJECTION_COLUMNS = frozenset(
    {
        *_READ_COLUMNS,
        "model_contract_n",
        "event_n",
        "source_model_id",
        "independent_variant",
        "notes",
    }
)
_SIGNED_LANDMARK_ODDS_RATIO_COLUMNS = frozenset(
    {
        "spec_id",
        "axis",
        "n",
        "events",
        "odds_ratio",
        "ci_low",
        "ci_high",
        "converged",
        "fit_method",
    }
)

#: The same, for the specification grid: its guaranteed columns and the stem
#: the producer writes it to.
_PRODUCER_GRID_COLUMNS = frozenset(_SPECIFICATION_GRID_COLUMNS)
_PRODUCER_GRID_FILENAME = ROBUSTNESS_REPLAY_OUTPUT_FILES["specification_grid"]


def _contract_columns(binding: Any) -> set[str] | None:
    """The declared column header of a bound table, or ``None``."""

    if not isinstance(binding, Mapping):
        return None
    contract = binding.get("product_contract")
    if not isinstance(contract, Mapping):
        return None
    columns = contract.get("columns")
    if not isinstance(columns, list) or not all(
        isinstance(value, str) for value in columns
    ):
        return None
    return set(columns)


def _binding_is_producer_contract(binding: Any) -> bool:
    """Whether this binding is a host-owned deterministic robustness matrix."""

    columns = _contract_columns(binding)
    return columns is not None and (
        _PRODUCER_CONTRACT_COLUMNS <= columns
        or _SIGNED_LANDMARK_PROJECTION_COLUMNS <= columns
        or _SIGNED_LANDMARK_ODDS_RATIO_COLUMNS <= columns
    )


def _binding_is_specification_grid(binding: Any) -> bool:
    """Whether this binding is the replay owner's own specification grid.

    Both halves are required. The header alone would also admit a Coder-written
    table that happened to carry the three columns, and the file stem alone
    would admit anything a step copied to that name; together they say the
    producer wrote this file for this run.
    """

    if not isinstance(binding, Mapping):
        return False
    if (
        binding.get("declared_kind") != "table"
        or binding.get("evidence_kind") != "table"
    ):
        return False
    relative_path = binding.get("relative_path")
    if not isinstance(relative_path, str) or not relative_path.endswith(
        _PRODUCER_GRID_FILENAME
    ):
        return False
    columns = _contract_columns(binding)
    return columns is not None and _PRODUCER_GRID_COLUMNS <= columns


def _specification_grid_key(resolved_bindings: Any) -> str | None:
    """The one declared input key bound to the producer's grid, if exactly one.

    Two keys bound to it would be one file promised as two products, and the
    renderer cannot say which of the two the figure's lineage belongs to.
    Returning ``None`` there declines the step, which is what already happened
    before the grid was readable at all -- ambiguity must not buy ownership.
    """

    if not isinstance(resolved_bindings, Mapping):
        return None
    matches = [
        str(key)
        for key, binding in resolved_bindings.items()
        if _binding_is_specification_grid(binding)
    ]
    return matches[0] if len(matches) == 1 else None


def _capability_for(resolved_bindings: Any) -> TypedInputCapability:
    """This renderer's capability, widened by the grid key the plan chose.

    ``TypedInputCapability`` is a set of literal keys because that is what a
    step declares. The grid's key is not literal -- it is whatever the Planner
    promised the product under -- so it can only be known once the bindings are
    resolved, and it is added here rather than by relaxing the shared check for
    every renderer.
    """

    grid_key = _specification_grid_key(resolved_bindings)
    if grid_key is None or grid_key in ROBUSTNESS_FIGURE_CAPABILITY.readable:
        return ROBUSTNESS_FIGURE_CAPABILITY
    return TypedInputCapability(
        required=ROBUSTNESS_FIGURE_CAPABILITY.required,
        optional=ROBUSTNESS_FIGURE_CAPABILITY.optional | {grid_key},
    )


def robustness_figure_executor_owns_step(
    step: AnalysisStep,
    *,
    resolved_bindings: Mapping[str, Any] | None = None,
) -> bool:
    """Return whether every scientific choice is already fixed upstream.

    No clause names a figure product. What makes the step renderable is that
    it consumes the replay owner's matrix and promises exactly one figure; the
    specification grid, effect scale, estimates and intervals were all decided
    by the plan and computed by the producer.

    THE PRODUCER CLAUSE IS NOT OPTIONAL, and its absence was a live defect.
    This renderer first shipped claiming the step from the input key alone, on
    the belief that only the deterministic replay owner ever writes
    ``robustness_matrix``. Measured 2026-07-31 against the five real matrices
    on disk, that was false: four were Coder-authored under three different
    headers -- a two-by-two audit table, a complete-case comparison row -- and
    for those the renderer would have claimed the step and then raised at load,
    turning four steps the Coder was drawing successfully into four dead ones.
    Claiming a step is a promise to produce its figure, so the check that the
    bound table is really the producer's belongs here, before the promise, not
    only inside the sandbox after it.
    """

    products = [_figure_product(value) for value in step.expected_outputs]
    if not (
        step.planned_analysis_role == "auxiliary"
        and _method_head(step.method) == "visualization"
        and _capability_for(resolved_bindings).admits_step(step)
        and len(products) == 1
        and products[0] is not None
        # A renderer that also froze a clustering would be choosing science.
        # ``model_requirements`` and ``table_one_spec`` are not checked because
        # ``AnalysisStep`` already refuses both on a visualization step whose
        # sole output is one figure (verified 2026-07-31); a guard the type
        # system enforces reads as protection while protecting nothing.
        and step.trajectory_stability_spec is None
    ):
        return False
    if not isinstance(resolved_bindings, Mapping):
        return False
    return _binding_is_producer_contract(resolved_bindings.get(ROBUSTNESS_FIGURE_INPUT))


def robustness_figure_executor_code(step: AnalysisStep) -> str:
    """Return the small sandbox entrypoint for the exact declared figure."""

    # Ownership is NOT re-derived here. The selector consulted this owner with
    # the step's resolved bindings; a second evaluation without them cannot see
    # what the selector saw and would answer differently -- which it did, once
    # the producer clause landed. What this builder checks is its own input:
    # that the step names exactly one canonical figure product to render.
    product = (
        _figure_product(step.expected_outputs[0]) if step.expected_outputs else None
    )
    if product is None:
        raise ValueError("The step is not owned by the robustness renderer")
    chart_type = step.figure_panels[0].chart_type if step.figure_panels else "specification_grid"
    return textwrap.dedent(
        f"""
        import os
        from pathlib import Path

        from easyicu.research_agent.execution.runners.robustness_figure_executor import (
            run_robustness_figure,
        )

        run_robustness_figure(
            out_dir=Path(os.environ["STEP_OUT_DIR"]),
            run_dir=Path(os.environ["EASYICU_RUN_DIR"]),
            resolved_inputs=Path(os.environ["EASYICU_RESOLVED_INPUTS_JSON"]),
            step_id={step.step_id!r},
            figure_product={product!r},
            chart_type={chart_type!r},
        )
        """
    ).strip()


def _canonical_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_matrix(
    *,
    run_dir: Path,
    resolved_inputs: Path | Mapping[str, Any],
    step_id: str,
) -> tuple[pd.DataFrame, Mapping[str, Any], Mapping[str, Any]]:
    """Verify and read the bound robustness matrix, and hand back all bindings.

    The bindings travel with it so the optional statistics this figure draws
    are read from the same verified manifest rather than a second read of it.
    """

    if isinstance(resolved_inputs, Mapping):
        payload = dict(resolved_inputs)
    else:
        payload = json.loads(Path(resolved_inputs).read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("step_id") != step_id:
        raise ValueError("resolved-input manifest does not belong to this step")
    inputs = payload.get("inputs")
    if not isinstance(inputs, dict):
        raise ValueError("resolved-input manifest carries no bindings")
    binding = inputs.get(ROBUSTNESS_FIGURE_INPUT)
    if not isinstance(binding, dict):
        raise ValueError("the robustness matrix binding is absent")

    expected_sha256 = str(binding.get("sha256") or "")
    relative_path = binding.get("relative_path")
    product_contract = binding.get("product_contract")
    consumption = binding.get("consumption_contract")
    identity = binding.get("identity_row")
    if (
        not re.fullmatch(r"[0-9a-f]{64}", expected_sha256)
        or not isinstance(relative_path, str)
        or not relative_path
        or not isinstance(product_contract, dict)
        or not isinstance(consumption, dict)
        or not isinstance(identity, dict)
        or binding.get("declared_kind") != "table"
        or binding.get("evidence_kind") != "table"
        or binding.get("product") != "robustness_matrix"
        or identity.get("input_key") != ROBUSTNESS_FIGURE_INPUT
        or identity.get("product") != "robustness_matrix"
        or identity.get("sha256") != expected_sha256
        or consumption.get("input_key") != ROBUSTNESS_FIGURE_INPUT
        # Every specification the grid locked has to be drawn: a figure that
        # showed a chosen subset would report a different sensitivity analysis
        # from the one the plan registered.
        or consumption.get("mode") != "all_rows"
        or consumption.get("artifact_sha256") != expected_sha256
    ):
        raise ValueError("robustness matrix authority binding is incomplete")

    path = (Path(run_dir).resolve() / relative_path).resolve()
    try:
        path.relative_to(Path(run_dir).resolve())
    except ValueError as exc:
        raise ValueError("robustness matrix binding escapes the run directory") from exc
    if path.is_symlink() or not path.is_file() or path.suffix.lower() != ".csv":
        raise ValueError("robustness matrix must be a regular bound CSV")
    if _canonical_sha256(path) != expected_sha256:
        raise ValueError("robustness matrix digest verification failed")

    # The clause selection already applied, re-asked of the manifest the
    # sandbox actually received. Selection decides who runs; this decides what
    # may be drawn, and it does not take the earlier answer on trust.
    if not _binding_is_producer_contract(binding):
        raise ValueError(
            "robustness matrix was not written by the deterministic replay owner"
        )

    columns = product_contract.get("columns")
    row_count = product_contract.get("row_count")
    declared_columns = (
        {str(name) for name in columns} if isinstance(columns, list) else set()
    )
    normalized_columns = set(declared_columns)
    if _SIGNED_LANDMARK_ODDS_RATIO_COLUMNS <= declared_columns:
        normalized_columns.update({"point_estimate", "effect_scale"})
    if (
        not isinstance(columns, list)
        or not set(_READ_COLUMNS).issubset(normalized_columns)
        or isinstance(row_count, bool)
        or not isinstance(row_count, int)
        or row_count < 1
        or consumption.get("verified_row_count") != row_count
    ):
        raise ValueError("robustness matrix product contract is unsupported")

    frame = pd.read_csv(path)
    if _SIGNED_LANDMARK_ODDS_RATIO_COLUMNS <= set(frame.columns):
        frame = frame.rename(columns={"odds_ratio": "point_estimate"})
        frame["effect_scale"] = "odds_ratio"
    if not set(_READ_COLUMNS).issubset(set(frame.columns)) or len(frame) != row_count:
        raise ValueError("robustness matrix bytes disagree with its product contract")
    if _canonical_sha256(path) != expected_sha256:
        raise ValueError("robustness matrix changed while it was being read")
    return frame, binding, inputs


def _load_specification_grid(
    *,
    run_dir: Path,
    inputs: Mapping[str, Any],
) -> tuple[str | None, pd.DataFrame | None]:
    """Read the bound specification grid, verified the way the matrix is.

    Returns ``(None, None)`` when the plan bound no grid. Anything bound but
    unreadable raises: this renderer already claimed the step on the strength
    of that binding, so degrading to unlabelled rows would publish a figure
    quietly missing what the plan asked it to show.
    """

    key = _specification_grid_key(inputs)
    if key is None:
        return None, None
    binding = inputs[key]
    expected_sha256 = str(binding.get("sha256") or "")
    relative_path = binding.get("relative_path")
    if not re.fullmatch(r"[0-9a-f]{64}", expected_sha256) or not isinstance(
        relative_path, str
    ):
        raise ValueError(f"{key} authority binding is incomplete")
    path = (run_dir.resolve() / relative_path).resolve()
    try:
        path.relative_to(run_dir.resolve())
    except ValueError as exc:
        raise ValueError(f"{key} binding escapes the run directory") from exc
    if path.is_symlink() or not path.is_file() or path.suffix.lower() != ".csv":
        raise ValueError(f"{key} must be a regular bound CSV")
    if _canonical_sha256(path) != expected_sha256:
        raise ValueError(f"{key} digest verification failed")
    frame = pd.read_csv(path)
    if not _PRODUCER_GRID_COLUMNS <= set(frame.columns):
        raise ValueError(f"{key} bytes disagree with the producer's grid header")
    return key, frame


def _specification_notes(grid: pd.DataFrame | None) -> list[str]:
    """What each locked specification changes, as the figure's own notes.

    This is where the grid's ``description`` belongs, and it is not the axis.
    Measured over the 65 recorded specification descriptions: 95 to 232
    characters, median 161 -- full sentences. Set as tick labels they pushed
    the axes into the right quarter of the canvas and produced an unreadable
    forest plot; a figure note is where a journal puts the sentence explaining
    a specification, and the axis keeps the short identity that distinguishes
    the rows.

    A blank description contributes nothing rather than an empty note.
    """

    if grid is None:
        return []
    notes: list[str] = []
    for spec_id, description in zip(grid["spec_id"], grid["description"]):
        key = str(spec_id).strip()
        text = str(description).strip()
        if key and text and text.lower() != "nan":
            notes.append(f"{_reader_label(key)}: {text}")
    return notes


ROBUSTNESS_SUMMARY_TABLE_INPUT = "table:robustness_summary"


def robustness_figure_consumed_input_keys(
    resolved_bindings: Mapping[str, Any] | None,
) -> tuple[str, ...]:
    """Every typed parent this renderer will read, in a stable order.

    The host stamps one input-binding receipt per consumed key.  Declaring only
    the matrix while reading the optional parents left three of four resolved
    inputs unstamped, and ``step_summary_integrity`` refused the step for
    incomplete coverage -- naming exactly the parents the renderer had drawn
    from.

    An optional key that is NOT bound is not returned: the host can only stamp
    a receipt for something it resolved, and claiming to consume an absent
    input would fail the same check from the other side.
    """

    bound = resolved_bindings if isinstance(resolved_bindings, Mapping) else {}
    capability = _capability_for(resolved_bindings)
    keys = [ROBUSTNESS_FIGURE_INPUT]
    keys.extend(key for key in sorted(capability.optional) if key in bound)
    return tuple(dict.fromkeys(keys))


def _write_bound_parent_source_data(
    *,
    out_dir: Path,
    run_dir: Path,
    figure_product: str,
    bound_inputs: Mapping[str, Any],
    bound_statistics: Sequence[tuple[str, bool, float | None]],
    specification_grid: pd.DataFrame | None = None,
) -> list[str]:
    """Write one source-data companion per bound parent beyond the matrix.

    Returns the file names, in a stable order, for the figure contract.

    Only parents that are actually bound produce a file: an absent optional
    input is not a coverage gap, and inventing an empty table for it would
    claim evidence for something the plan never supplied.  A bound statistic
    whose recorded value is null is likewise skipped -- there is no value to
    verify, and ``complete_case_n.json`` really is null in recorded runs.
    """

    written: list[str] = []

    summary_binding = bound_inputs.get(ROBUSTNESS_SUMMARY_TABLE_INPUT)
    if isinstance(summary_binding, dict):
        relative_path = str(summary_binding.get("relative_path") or "")
        if relative_path:
            summary_path = (run_dir.resolve() / relative_path).resolve()
            try:
                summary_path.relative_to(run_dir.resolve())
            except ValueError as exc:
                raise ValueError(
                    f"{ROBUSTNESS_SUMMARY_TABLE_INPUT} binding escapes the run "
                    "directory"
                ) from exc
            if summary_path.is_file() and not summary_path.is_symlink():
                companion = (
                    out_dir / f"{figure_product}_robustness_summary_source_data.csv"
                )
                pd.read_csv(summary_path).to_csv(companion, index=False)
                written.append(companion.name)

    if specification_grid is not None:
        companion = out_dir / f"{figure_product}_specification_grid_source_data.csv"
        # Written verbatim, like the matrix: a copy is traceable to its parent
        # row for row, and any reshaping here would be the renderer inventing a
        # lineage the producer never wrote.
        specification_grid.to_csv(companion, index=False)
        written.append(companion.name)

    rows = [
        {"statistic": input_key.split(":", 1)[-1], "value": value}
        for input_key, bound, value in bound_statistics
        if bound and value is not None
    ]
    if rows:
        companion = out_dir / f"{figure_product}_bound_statistics_source_data.csv"
        pd.DataFrame(rows).to_csv(companion, index=False)
        written.append(companion.name)
    return written


def _load_statistic(
    *,
    run_dir: Path,
    inputs: Mapping[str, Any],
    input_key: str,
) -> tuple[bool, float | None]:
    """Return whether the statistic was bound, and its value when recorded.

    ``(False, None)`` means the plan did not bind it; ``(True, None)`` means it
    was bound and its recorded value is null, which a real
    ``complete_case_n.json`` in the corpus is. The two are not the same thing
    on the figure -- one is absent, the other is reported as not estimated --
    so they are not collapsed here.
    """

    binding = inputs.get(input_key)
    if binding is None:
        return False, None
    if not isinstance(binding, dict):
        raise ValueError(f"{input_key} binding is not a mapping")
    expected_sha256 = str(binding.get("sha256") or "")
    relative_path = binding.get("relative_path")
    if (
        not re.fullmatch(r"[0-9a-f]{64}", expected_sha256)
        or not isinstance(relative_path, str)
        or not relative_path
        or binding.get("declared_kind") != "statistic"
        or binding.get("evidence_kind") != "statistic"
    ):
        raise ValueError(f"{input_key} authority binding is incomplete")
    path = (Path(run_dir).resolve() / relative_path).resolve()
    try:
        path.relative_to(Path(run_dir).resolve())
    except ValueError as exc:
        raise ValueError(f"{input_key} binding escapes the run directory") from exc
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{input_key} must be a regular bound file")
    if _canonical_sha256(path) != expected_sha256:
        raise ValueError(f"{input_key} digest verification failed")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or "value" not in payload:
        raise ValueError(f"{input_key} sidecar records no value")
    return True, _finite(payload.get("value"))


def _validated_rows(frame: pd.DataFrame) -> tuple[pd.DataFrame, str, bool]:
    """Return the drawable rows, the effect scale, and whether any was dropped.

    A specification whose refit did not converge has no interval to draw. It is
    kept in the figure as a labelled gap rather than deleted, because a
    sensitivity analysis that silently omits the variants that failed reads as
    though every variant agreed.
    """

    scales = {
        str(value).strip()
        for value in frame["effect_scale"].tolist()
        if str(value).strip()
    }
    if len(scales) != 1:
        raise ValueError(
            "robustness matrix mixes effect scales; one figure cannot carry two axes"
        )
    effect_scale = scales.pop()

    rows = frame.copy()
    rows["__estimate"] = [_finite(value) for value in rows["point_estimate"]]
    rows["__low"] = [_finite(value) for value in rows["ci_low"]]
    rows["__high"] = [_finite(value) for value in rows["ci_high"]]
    rows["__drawable"] = [
        str(converged).lower() == "true" and estimate is not None and low is not None and high is not None and low <= estimate <= high
        for estimate, low, high, converged in zip(
            rows["__estimate"], rows["__low"], rows["__high"], rows["converged"]
        )
    ]
    labels = [str(value).strip() for value in rows["spec_id"].tolist()]
    if any(not label for label in labels):
        raise ValueError("robustness specifications must carry unique non-empty ids")
    contrasts = (
        [str(value).strip() for value in rows["contrast_id"].tolist()]
        if "contrast_id" in rows
        else [""] * len(rows)
    )
    repeated_specs = {label for label in labels if labels.count(label) > 1}
    row_identities = list(zip(labels, contrasts, strict=True))
    if any(
        label in repeated_specs and not contrast
        for label, contrast in row_identities
    ) or len(set(row_identities)) != len(row_identities):
        raise ValueError("robustness specifications must carry unique non-empty ids")
    rows["__label"] = labels
    return rows, effect_scale, bool((~rows["__drawable"]).any())


def _interval_text(estimate: float, low: float, high: float) -> str:
    """Format an interval at the precision that actually separates its ends.

    A fixed precision defeats the purpose here: the rows that need printing are
    exactly the ones whose interval is tight, and
    ``0.9999976 [0.9999782, 1.0000170]`` at four significant digits prints as
    ``1 [1, 1]`` -- which reads as a degenerate interval, the very misreading
    this annotation exists to prevent. Stopping at the first precision where
    the two ends merely differ is not enough either: it yields the lopsided
    ``1 [0.99998, 1]``, whose upper bound is not 1.

    So the precision is derived from the interval itself -- how many
    significant digits it takes to resolve a half-width at this magnitude --
    and both ends are printed at that same precision.
    """

    point, lower, upper = _interval_parts(estimate, low, high)
    return f"{point} [{lower}, {upper}]"


def _interval_digits(estimate: float, low: float, high: float) -> int:
    """Significant digits needed to resolve this interval's half-width."""

    width = abs(high - low)
    scale = max(abs(estimate), abs(low), abs(high))
    if width <= 0.0 or scale <= 0.0 or not math.isfinite(width / scale):
        digits = 4
    else:
        digits = int(math.ceil(math.log10(scale / width))) + 2
    return max(4, min(digits, 12))


def _interval_parts(estimate: float, low: float, high: float) -> tuple[str, str, str]:
    """The three numbers of one interval at one shared decimal precision.

    Significant-digit formatting drops trailing zeros number by number, so
    ``0.7383 [0.702, 0.7765]`` reads as though the lower bound were known
    less precisely than the others.  The decimals are chosen so the smallest
    of the three still carries the resolving digits, and a trailing zero is
    dropped only when all three can drop it -- ``1.96 [1.89, 2.03]`` stays
    short while ``0.7383 [0.7020, 0.7765]`` keeps its zero.
    """

    digits = _interval_digits(estimate, low, high)
    magnitudes = [abs(value) for value in (estimate, low, high) if value]
    finite = [value for value in magnitudes if math.isfinite(value)]
    magnitude = math.floor(math.log10(min(finite))) if finite else 0
    decimals = max(0, digits - 1 - magnitude)
    texts = [f"{value:.{decimals}f}" for value in (estimate, low, high)]
    while decimals > 0 and all(text.endswith("0") for text in texts):
        texts = [text[:-1] for text in texts]
        decimals -= 1
    if decimals == 0:
        texts = [text.rstrip(".") for text in texts]
    return texts[0], texts[1], texts[2]


def _reader_label(value: str) -> str:
    return str(value).replace("_", " ").strip()


def _declared_label(row, key, fallback):
    value = str(row.get(key, "")).strip()
    declared = value if value and value.lower() not in {"nan", "none"} else None
    if key == "spec_label":
        label = project_internal_display_label(fallback, declared)
        if label == "Unnamed study label":
            return {
                "primary": "Primary analysis", "missing": "Missing-data specification",
                "cohort": "Cohort specification", "outcome": "Outcome specification",
                "functional_form": "Functional-form specification",
            }.get(str(row.get("axis")), "Sensitivity specification")
        return label
    return declared or fallback


# The one panel this renderer owns. The contract panel title and the reader
# legend lead from the same token, so the legend can never describe a panel
# the figure stopped drawing.
ROBUSTNESS_PANEL_TITLE = "Prespecified sensitivity analyses"
_PRIMARY_REFERENCE_LABEL = "Primary estimate (reference)"


def _plain_legend(parts: Sequence[str]) -> str:
    """Collapse a legend into the single plain line a contract may carry.

    ``FigureContract.reader_caption`` rejects control characters, and a
    specification label or comparability message can legitimately carry a
    newline, so joining here is the renderer's obligation, not the reader's.
    """

    return " ".join(" ".join(str(part).split()) for part in parts if str(part or "").strip())


def _declared_identity_present(rows: pd.DataFrame) -> bool:
    """Whether any drawn row really shows its contrast and effect unit.

    ``_draw_specification_table`` prints that pair only when both halves are
    declared, so the legend may claim it only when the table can show it.
    """

    for _, row in rows.iterrows():
        contrast = _declared_label(
            row, "contrast_label", _declared_label(row, "contrast_id", "")
        )
        unit = _declared_label(row, "effect_unit", "")
        if contrast and unit:
            return True
    return False


def _bound_identity_legend(rows: pd.DataFrame) -> list[str]:
    """Describe only the contrast and interval metadata the producer supplied."""
    descriptions: dict[str, list[str]] = {}
    for _, row in rows.iterrows():
        if not row["__drawable"]:
            continue
        parts = []
        contrast = _declared_label(row, "contrast_label", "")
        unit = _declared_label(row, "effect_unit", "")
        if contrast:
            parts.append(contrast + (f" ({_reader_label(unit)})" if unit else "") + ".")
        estimand = _declared_label(row, "estimand_label", "")
        if estimand:
            parts.append(f"Estimand: {estimand}.")
        method = _declared_label(row, "ci_method", "")
        level = _finite(row.get("confidence_level"))
        variance = _declared_label(row, "variance_estimator", "")
        if method or level is not None or variance:
            interval = f"{100 * level:g}% " if level is not None and 0 < level < 1 else ""
            interval += f"{_reader_label(method)} " if method else ""
            interval += "confidence intervals"
            if variance:
                cluster_unit = _declared_label(row, "cluster_unit", "")
                variance_label = (
                    (f"{_reader_label(cluster_unit)}-" if cluster_unit else "") + "cluster-robust"
                    if variance == "cluster_robust" else _reader_label(variance)
                )
                interval += f" using {variance_label} covariance"
                count = _finite(row.get("cluster_count"))
                if variance == "cluster_robust" and count is not None and count > 0 and count.is_integer():
                    interval += f" ({int(count)} clusters)"
            parts.append(interval[:1].upper() + interval[1:] + ".")
            if level is None or not 0 < level < 1:
                parts.append("Confidence level not declared.")
        if parts:
            label = _declared_label(row, "spec_label", {
                "primary": _PRIMARY_REFERENCE_LABEL, "missing": "Missing-data specification",
                "cohort": "Cohort specification", "outcome": "Outcome specification",
            }.get(str(row.get("axis")), "Specification"))
            descriptions.setdefault(_plain_legend(parts), []).append(_reader_label(label))
    return [f"{', '.join(dict.fromkeys(labels))}: {description}"
            for description, labels in descriptions.items()]


def _reader_legend(
    *,
    panel_title: str,
    chart_type: str,
    effect_scale: str,
    declared_identity: bool,
    multiplicative_axis: bool,
    null_value_shown: bool,
    anchor_line_shown: bool,
    has_nonestimable_row: bool,
    narrow_rows: Sequence[str],
    axis_authorized: bool,
    complete_case_n: Any,
    rows: pd.DataFrame,
) -> str:
    """State the reader-facing legend from what this renderer actually drew.

    Every sentence names an element the code above either drew or deliberately
    skipped, so nothing here is inferred from the image. The manuscript figure
    projection refuses to invent a legend for a contract that lacks one, which
    is what made an absent legend a delivery blocker rather than a cosmetic
    gap: measured 2026-09-12, a run that completed all 13 steps and passed
    numeric verification was still held at ``evidence_complete=false`` by this
    renderer's silence.
    """

    parts: list[str] = [f"{panel_title}."]
    independent_count = int(independent_sensitivity_rows(rows).sum())
    if independent_count:
        noun = "variant" if independent_count == 1 else "variants"
        parts.append(f"The figure shows {independent_count} independent sensitivity {noun}.")
    if rows["axis"].eq("primary").any():
        parts.append(f"Rows labelled '{_PRIMARY_REFERENCE_LABEL}' give the primary contrasts.")
    if chart_type == "specification_grid":
        parts.append(
            "Each estimable row gives its point estimate and "
            f"interval in {_reader_label(effect_scale)} units"
            + (
                " together with the declared contrast and effect unit each row "
                "was estimated on."
                if declared_identity
                else "; a row whose contrast or effect unit was not declared "
                "says so on its own line."
            )
        )
        parts.append(
            "A specification table is drawn instead of a shared axis."
            if axis_authorized
            else "A specification table is drawn instead of a shared axis, "
            "because these rows were not authorized as directly comparable; "
            "no cross-row contrast is implied."
        )
    else:
        parts.append(
            "Each estimate is plotted with "
            "its confidence interval on a shared "
            f"{_reader_label(effect_scale)} axis."
        )
        if multiplicative_axis:
            parts.append(
                "The effect axis is logarithmic, so equal distances are equal ratios."
            )
        if null_value_shown:
            parts.append(
                "The dashed vertical line marks the null value of that scale."
            )
        if anchor_line_shown:
            parts.append(
                "The solid vertical line labelled 'primary estimate' is the bound "
                "primary result, reproduced from its registered statistic."
            )
    if has_nonestimable_row:
        parts.append(
            "A row labelled 'Not estimable' records a specification whose refit "
            "did not yield an estimate; it is named rather than dropped."
        )
    if narrow_rows:
        parts.append(
            "An interval too narrow to resolve against this axis is printed "
            "beside its marker: " + ", ".join(_reader_label(name) for name in narrow_rows) + "."
        )
    if complete_case_n is not None:
        try:
            parts.append(
                f"The complete-case analysis denominator is n={int(complete_case_n):,}."
            )
        except (TypeError, ValueError):
            pass
    parts.extend(_bound_identity_legend(rows))
    if (rows["axis"].ne("primary") & primary_restatement_rows(rows)).any():
        parts.append("Rows marked 'not an independent variant' restate the primary analysis.")
    return _plain_legend(parts)


def _anchor_already_shown(rows, anchor_value) -> bool:
    """Whether the bound primary estimate is already printed in the table.

    The anchor and the matrix row are two copies of one statistic, and they
    need not be rounded identically: a bound ``2.09106`` against a row value
    of ``2.0910632`` failed an exact comparison, and the table then printed
    "Primary estimate: 2.09106 (contrast not declared)" beneath the very row
    that shows ``2.091`` with its declared contrast.  The reader-facing
    question is whether that number is already visible, so compare what the
    table displays, at the row's own precision. Undeclared contrast metadata
    stays visible on that row; repeating the same scalar adds no information.
    """

    if anchor_value is None or "axis" not in rows:
        return False
    for _, row in rows.loc[rows["axis"].eq("primary")].iterrows():
        if not bool(row["__drawable"]):
            continue
        shown, _, _ = _interval_parts(row["__estimate"], row["__low"], row["__high"])
        anchor, _, _ = _interval_parts(anchor_value, row["__low"], row["__high"])
        if shown == anchor:
            return True
    return False


def _variant_evidence_shown(rows: pd.DataFrame) -> bool:
    """Whether the grid shows at least one estimated, independent variant.

    A grid whose non-primary rows are all gaps, or documented identities with
    the primary analysis, carries no robustness evidence whatever its role.
    """

    return bool((independent_sensitivity_rows(rows) & rows["__drawable"]).any())


def _draw_specification_table(ax, rows, effect_scale, anchor_bound, anchor_value):
    """Show each source estimate without implying a common contrast or axis."""
    records = []
    labels = [
        _declared_label(row, "spec_label", row["__label"]) for _, row in rows.iterrows()
    ]
    # One specification may report several declared contrasts, one row each.
    # Printing the same label on every row reads as a duplicated line, so a
    # repeated label names the contrast it reports.
    repeated = {label for label in labels if labels.count(label) > 1}
    restatement_flags = primary_restatement_rows(rows).tolist()
    for position, (_, row) in enumerate(rows.iterrows()):
        is_primary = row["axis"] == "primary"
        is_restatement = not is_primary and bool(restatement_flags[position])
        if is_restatement:
            estimate = "Restates the primary analysis"
        else:
            estimate = (_interval_text(row["__estimate"], row["__low"], row["__high"])
                        if row["__drawable"] else "Not estimable")
        identity = [
            _declared_label(row, "contrast_label", _declared_label(row, "contrast_id", "")),
            _declared_label(row, "effect_unit", ""),
        ]
        identity = [value for value in identity if value and value.lower() != "nan"]
        basis = "; ".join(identity) if len(identity) == 2 else "Contrast / unit not declared"
        basis = textwrap.fill(_reader_label(basis), 34, break_long_words=False, break_on_hyphens=False)
        if is_primary:
            basis += f"\n{_PRIMARY_REFERENCE_LABEL}"
        elif is_restatement:
            basis += "\nnot an independent variant"
        label = labels[position]
        contrast = _declared_label(row, "contrast_label", "")
        if label in repeated and contrast and contrast.lower() != "nan":
            label = f"{label}, {contrast}"
        records.append((textwrap.fill(_reader_label(label), 28, break_long_words=False, break_on_hyphens=False),
                        estimate, basis))
    line_counts = [max(value.count("\n") + 1 for value in record) for record in records]
    total = 1.8 + sum(lines + 0.6 for lines in line_counts) + (1.5 if anchor_bound else 0)
    ax.figure.set_figheight(max(58, total * 4.5 + 12) / 25.4)
    ax.set_xlim(0, 1)
    ax.set_ylim(total, 0)
    ax.axis("off")
    columns = (0.01, 0.36, 0.69)
    for x, label in zip(columns, ("Specification", f"{effect_scale} estimate [CI]", "Interpretation")):
        ax.text(x, 0, label, va="top", fontsize=7.5, fontweight="bold")
    y = 1.4
    for record, lines in zip(records, line_counts):
        ax.axhline(y - 0.2, color="#d8dde3", linewidth=0.5)
        for x, value in zip(columns, record):
            ax.text(x, y, value, va="top", fontsize=7, linespacing=1.25)
        y += lines + 0.6
    if anchor_bound:
        value = f"{anchor_value:.4g}" if anchor_value is not None else "not reported"
        # Do not add a detached scalar when its value is already shown by a
        # primary row, including one that discloses missing contrast metadata.
        if not _anchor_already_shown(rows, anchor_value):
            ax.text(columns[0], y, f"Primary estimate: {value} (contrast not declared)",
                    va="top", fontsize=7)


def run_robustness_figure(
    *,
    out_dir: Path,
    run_dir: Path,
    resolved_inputs: Path | Mapping[str, Any],
    step_id: str,
    figure_product: str,
    chart_type: str = "specification_grid",
) -> Mapping[str, Any]:
    """Render the locked specification grid and write its figure contract."""

    if not re.fullmatch(r"[a-z][a-z0-9_]*", figure_product or ""):
        raise ValueError("figure product must be one canonical lowercase token")
    if chart_type not in {"specification_grid", "sensitivity_forest"}:
        raise ValueError("unsupported robustness chart grammar")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frame, binding, bound_inputs = _load_matrix(
        run_dir=Path(run_dir),
        resolved_inputs=resolved_inputs,
        step_id=step_id,
    )
    rows, effect_scale, has_gap = _validated_rows(frame)
    variant_evidence = _variant_evidence_shown(rows)
    # CSV blanks become NaN; the identity assessor must see absence, never the
    # shared string "nan" as a declared estimand, contrast or unit.
    comparability = assess_robustness_effect_comparability(frame.assign(**{
        key: frame[key].fillna("") for key in ("estimand_id", "contrast_id", "effect_unit") if key in frame
    }))
    if chart_type == "sensitivity_forest" and not comparability.authorized:
        raise ValueError("common robustness effect axis is not authorized: " + comparability.message)
    scale_contract = describe_effect_scale(effect_scale)
    if chart_type == "sensitivity_forest" and scale_contract.multiplicative and (rows["__low"] <= 0).any():
        raise ValueError("ratio confidence intervals must be positive for a logarithmic effect axis")
    primary_effect_bound, primary_effect_value = _load_statistic(
        run_dir=Path(run_dir),
        inputs=bound_inputs,
        input_key=ROBUSTNESS_PRIMARY_EFFECT_INPUT,
    )
    primary_or_bound, primary_or_value = _load_statistic(
        run_dir=Path(run_dir),
        inputs=bound_inputs,
        input_key=ROBUSTNESS_PRIMARY_ESTIMATE_INPUT,
    )
    if (
        primary_effect_value is not None
        and primary_or_value is not None
        and not math.isclose(
            primary_effect_value,
            primary_or_value,
            rel_tol=1e-12,
            abs_tol=1e-12,
        )
    ):
        raise ValueError("primary_effect and primary_or bindings disagree")
    anchor_bound = primary_effect_bound or primary_or_bound
    anchor_value = (
        primary_effect_value if primary_effect_value is not None else primary_or_value
    )
    complete_case_bound, complete_case_n = _load_statistic(
        run_dir=Path(run_dir),
        inputs=bound_inputs,
        input_key=ROBUSTNESS_COMPLETE_CASE_INPUT,
    )
    _grid_key, specification_grid = _load_specification_grid(
        run_dir=Path(run_dir),
        inputs=bound_inputs,
    )

    source_path = out_dir / f"{figure_product}_source_data.csv"
    frame.to_csv(source_path, index=False)
    # Evidence every parent this renderer READ, not only the matrix it plots.
    #
    # The module contract above already says "optional may never mean
    # ignored", and these values are read: the primary estimate becomes the
    # anchor line and the complete-case denominator is reported. But only the
    # matrix had source data, so ``figure_source_data`` -- which requires each
    # bound parent to be independently value-verified -- reported the rest as
    # ``incomplete_source_lineage_coverage`` and failed the step closed.
    companion_sources = _write_bound_parent_source_data(
        out_dir=out_dir,
        run_dir=Path(run_dir),
        figure_product=figure_product,
        bound_inputs=bound_inputs,
        bound_statistics=(
            (
                ROBUSTNESS_PRIMARY_EFFECT_INPUT,
                primary_effect_bound,
                primary_effect_value,
            ),
            (
                ROBUSTNESS_PRIMARY_ESTIMATE_INPUT,
                primary_or_bound,
                primary_or_value,
            ),
            (ROBUSTNESS_COMPLETE_CASE_INPUT, complete_case_bound, complete_case_n),
        ),
        specification_grid=specification_grid,
    )
    source_data_names = [source_path.name, *companion_sources]
    panel_template = robustness_figure_panels(tuple(bound_inputs))[0]

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    palette = apply_publication_style(font_size=7.0)
    # A forest gets a fixed gutter plus a compact pitch per row; the table
    # variant sizes itself from its wrapped text.
    height_mm = (
        max(40.0, 16.0 + 7.4 * len(rows)) if chart_type == "specification_grid"
        else max(30.0, 24.0 + 6.0 * len(rows))
    )
    fig, ax = plt.subplots(figsize=((180 if chart_type == "specification_grid" else 120) / 25.4, height_mm / 25.4))

    drawn = [index for index, ok in enumerate(rows["__drawable"]) if ok]
    narrow_rows: list[str] = []
    null_value = None
    if chart_type == "specification_grid":
        _draw_specification_table(ax, rows, effect_scale, anchor_bound, anchor_value)
    else:
        forest_labels = [
            _reader_label(_declared_label(row, "spec_label", row["__label"]))
            + (f" — {_PRIMARY_REFERENCE_LABEL}" if row["axis"] == "primary" else "")
            for _, row in rows.iterrows()
        ]
        positions = list(range(len(rows)))
        restatement_flags = primary_restatement_rows(rows).tolist()
        drawn = [index for index, ok in enumerate(rows["__drawable"]) if ok]
        drawn_independent = [index for index in drawn if not restatement_flags[index]]
        estimates = [rows["__estimate"].iloc[i] for i in drawn_independent]
        lows = [rows["__low"].iloc[i] for i in drawn_independent]
        highs = [rows["__high"].iloc[i] for i in drawn_independent]
        null_value = scale_contract.null_value
        draw_interval_rows(
            ax, estimates, lows, highs, drawn_independent, palette=palette, color="blue", null=null_value,
        )
        from ._shared import apply_data_driven_interval_xlim

        apply_data_driven_interval_xlim(
            ax,
            estimates=estimates,
            lows=lows,
            highs=highs,
            multiplicative=bool(scale_contract.multiplicative),
            null_value=null_value,
            extra_values=[anchor_value] if anchor_value is not None else (),
        )
        # The anchor the specifications are compared against. Drawn whenever the
        # plan bound it, because binding it is what asks for it to be shown.
        if anchor_value is not None:
            ax.axvline(
                anchor_value,
                color=palette["blue"],
                linewidth=1.0,
                zorder=0,
                label="primary estimate",
            )
            # Sensitivity rows and their intervals occupy the lower/right region;
            # keep the anchor key in the otherwise empty upper-left quadrant so it
            # cannot obscure a result marker or confidence interval.
            fig.legend(loc="upper left", bbox_to_anchor=(0.42, 1), frameon=False, fontsize=6.1)
        ax.set_yticks(positions)
        ax.set_yticklabels(forest_labels)
        ax.set_ylim(len(positions) - 0.5, -0.5)
        ax.set_xlabel(f"{effect_measure_label(effect_scale)} (95% CI)")
        style_category_axis(ax)
        style_value_axis(ax, grid=True, palette=palette)
        for index, ok in enumerate(rows["__drawable"]):
            if restatement_flags[index]:
                ax.text(
                    0.5,
                    index,
                    "Restates the primary analysis",
                    transform=ax.get_yaxis_transform(),
                    va="center",
                    ha="center",
                    fontsize=6.1,
                    color=palette["neutral"],
                )
                continue
            if ok:
                continue
            # Named, not dropped.
            ax.text(
                0.5,
                index,
                "not estimable",
                transform=ax.get_yaxis_transform(),
                va="center",
                ha="center",
                fontsize=6.1,
                color=palette["neutral"],
            )
        # A REAL INTERVAL THAT CANNOT BE SEEN READS AS NO INTERVAL.
        #
        # The grid puts every specification on one axis, so its span is set by the
        # widest contrast. A specification whose interval is orders of magnitude
        # tighter then renders inside its own marker: a recorded run drew
        # OR 0.9999976 [0.9999782, 1.0000170] beside contrasts spanning 1.60-1.72,
        # and the reader saw a bare point. Left alone that says "this variant has
        # no interval", which is the opposite of what the matrix recorded. So the
        # values are printed for exactly those rows -- the figure keeps its shape
        # and stops asserting a precision claim it did not measure.
        x_low, x_high = ax.get_xlim()
        transform = math.log if scale_contract.multiplicative else float
        axis_span = abs(transform(x_high) - transform(x_low))
        narrow_rows: list[str] = []
        if axis_span > 0:
            for index, drawable in enumerate(rows["__drawable"]):
                if not drawable:
                    continue
                low = rows["__low"].iloc[index]
                high = rows["__high"].iloc[index]
                if (transform(high) - transform(low)) / axis_span >= 0.02:
                    continue
                estimate = rows["__estimate"].iloc[index]
                narrow_rows.append(forest_labels[index])
                ax.annotate(
                    _interval_text(estimate, low, high),
                    xy=(estimate, index),
                    xytext=(6, 0),
                    textcoords="offset points",
                    va="center",
                    ha="left",
                    fontsize=5.8,
                    color=palette["neutral"],
                )
    if complete_case_bound:
        ax.set_title(
            "Complete-case n: "
            + (
                f"{int(complete_case_n):,}"
                if complete_case_n is not None
                else "not reported"
            ),
            loc="left",
            pad=4,
            fontsize=6.4,
        )
    if chart_type == "specification_grid":
        fig.subplots_adjust(left=0.02, right=0.98, bottom=0.08, top=0.9)
    else:
        from matplotlib.font_manager import FontProperties

        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        tick_font = FontProperties(size=6.5)
        widest_raw = max(
            (float(renderer.get_text_width_height_descent(lbl, tick_font, False)[0]) for lbl in forest_labels),
            default=0.0,
        )
        width_mm = 120.0
        if widest_raw > fig.bbox.width * 0.40:
            width_mm = min(180.0, max(148.0, 120.0 + (widest_raw - fig.bbox.width * 0.40) / fig.dpi * 25.4 * 0.6))
            fig.set_size_inches(width_mm / 25.4, height_mm / 25.4, forward=False)
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
        max_label_px = min(float(fig.bbox.width) * 0.32, float(fig.dpi) * 1.38)
        wrapped_spec = [
            wrap_figure_label(lbl, renderer=renderer, font=tick_font, width=max_label_px)
            for lbl in forest_labels
        ]
        ax.set_yticklabels(wrapped_spec, fontsize=6.5)
        max_lines = max((len(lbl.splitlines()) for lbl in wrapped_spec), default=1)
        if max_lines > 1:
            row_pitch_mm = max(6.0, 3.8 * max_lines + 2.8)
            height_mm = max(height_mm, 24.0 + row_pitch_mm * len(rows))
            fig.set_size_inches(width_mm / 25.4, height_mm / 25.4, forward=False)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        widest_left = max(
            (float(lbl.get_window_extent(renderer).width) for lbl in ax.get_yticklabels()),
            default=0.0,
        )
        left_frac = min(0.54, max(0.42, (widest_left + 14.0) / float(fig.bbox.width)))
        figure_mm = fig.get_figheight() * 25.4
        top_mm = 10.0 if chart_type == "sensitivity_forest" and anchor_bound else 6.0
        fig.subplots_adjust(left=left_frac, right=0.96, bottom=12.0 / figure_mm,
                            top=1.0 - top_mm / figure_mm)
        for leg in fig.legends:
            leg.set_bbox_to_anchor((left_frac, 1.0))

    contract = make_figure_contract(
        figure_id=figure_product,
        title=f"Sensitivity variants and primary references ({_reader_label(effect_scale)})",
        # Stated, not inferred: the claim a robustness figure makes is about
        # agreement across the locked grid, never about the effect itself.
        core_claim=(
            "Estimates, uncertainty and estimability for the primary contrasts and sensitivity variants. "
            "direct effect comparison requires a verified common estimand."
        ),
        panels=[
            {
                "panel_id": panel_template.panel_id,
                "title": ROBUSTNESS_PANEL_TITLE,
                "role": "robustness",
                "claim": (
                    "Rows give the primary reference estimates and the sensitivity variants, showing each "
                    "point estimate and confidence interval on the declared "
                    "effect scale, in a specification table unless a common axis is authorized. Specifications whose refit did not converge "
                    "are labelled rather than omitted."
                ),
                "evidence_ids": list(source_data_names),
                "metadata": {
                    "article_role": panel_template.article_role,
                    "chart_type": chart_type,
                    "source_products": list(panel_template.source_products),
                    "source_data": list(source_data_names),
                    "effect_axis_comparability_authorized": bool(
                        comparability.authorized
                    ),
                    "effect_axis_reason_code": comparability.reason_code,
                    "effect_axis_missing_identity_columns": list(
                        comparability.missing_columns
                    ),
                    "sub_axis_resolution_rows": list(narrow_rows),
                    # Declared so the figure strategy does not credit the
                    # robustness role to a grid with no independent variant.
                    **({} if variant_evidence else {"role_evidence_absent": True}),
                },
            }
        ],
        source_data=list(source_data_names),
        reader_caption=_reader_legend(
            panel_title=ROBUSTNESS_PANEL_TITLE,
            chart_type=chart_type,
            effect_scale=effect_scale,
            declared_identity=_declared_identity_present(rows),
            multiplicative_axis=bool(scale_contract.multiplicative),
            null_value_shown=null_value is not None,
            anchor_line_shown=(
                chart_type == "sensitivity_forest" and anchor_value is not None
            ),
            has_nonestimable_row=has_gap,
            narrow_rows=narrow_rows,
            axis_authorized=bool(comparability.authorized),
            complete_case_n=complete_case_n,
            rows=rows,
        ),
        statistics_note=[
            (
                "Estimates and intervals are reproduced from the bound "
                "robustness matrix without recomputation. The executor "
                "introduces no cohort, exposure, outcome, specification, "
                "missing-data or modeling decision, and draws every locked "
                "specification."
            ),
            *(
                ()
                if comparability.authorized
                else (
                    "These specifications are not authorized as directly comparable; "
                    "a table preserves their results without a common effect axis. "
                    + str(comparability.message),
                )
            ),
            *(
                (
                    "Intervals narrower than the axis resolution are printed "
                    "beside their marker so a tight interval is not read as a "
                    "missing one: " + ", ".join(_reader_label(name) for name in narrow_rows) + ".",
                )
                if narrow_rows
                else ()
            ),
            *_specification_notes(specification_grid),
        ],
    )
    outputs = save_publication_figure(
        fig,
        out_dir / figure_product,
        contract=contract,
        formats=("png", "svg", "pdf", "tiff"),
        dpi=300,
        pad_inches=0.12,
    )
    plt.close(fig)
    figure_files = [path.name for key, path in outputs.items() if key != "contract"]
    summary = {
        "step_id": step_id,
        "status": "ok",
        "analysis_status": "ok",
        "method": "deterministic_robustness_figure",
        "analysis_family": "robustness",
        "deterministic_standard_analysis": "robustness_figure",
        "rendering_only": True,
        "source_input": ROBUSTNESS_FIGURE_INPUT,
        "source_evidence_id": binding.get("evidence_id"),
        "source_sha256": binding.get("sha256"),
        "source_rows_consumed": int(len(frame)),
        "source_table": "robustness_matrix.csv",
        "effect_scale": effect_scale,
        # Whether the figure carries a line at no effect. Recorded because its
        # absence is exactly what a reader of the figure cannot see: an
        # unrecognised scale spelling silently removed the anchor every
        # interval is judged against, and nothing said so.
        "null_line_drawn": null_value is not None,
        "specifications_drawn": int(len(drawn)),
        "specifications_not_estimable": int(len(rows) - len(drawn)),
        "any_specification_not_estimable": bool(has_gap),
        # Named for what they describe -- whether the anchor input was bound
        # and whether its line reached the plot -- not for the estimate itself.
        # As ``primary_estimate_*`` they read to ``declared_product_contract``
        # as effect-bearing products registered by a rendering-only step, and
        # it refused the step for "unauthorized_effect_product".  That gate is
        # deliberately fail-closed on positive flags (its own docstring says
        # ``effect_estimates_created=True`` must stay refused), so the honest
        # repair is here: a boolean about the drawing is not an estimate, and
        # should not be spelled as one.
        "anchor_input_bound": bool(anchor_bound),
        "anchor_line_drawn": chart_type == "sensitivity_forest" and anchor_value is not None,
        "chart_type": chart_type,
        "complete_case_n_bound": bool(complete_case_bound),
        "complete_case_n": complete_case_n,
        "source_data_files": list(source_data_names),
        "figure_files": figure_files,
        "figure_path": f"{figure_product}.png",
        "figure_contract": f"{figure_product}.figure_contract.json",
        "contract_files": [f"{figure_product}.figure_contract.json"],
        "output_files": {f"figure:{figure_product}": f"{figure_product}.png"},
    }
    (out_dir / "step_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary
