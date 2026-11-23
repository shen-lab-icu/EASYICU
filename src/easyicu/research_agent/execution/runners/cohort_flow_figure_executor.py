"""Deterministic rendering of one digest-bound cohort-flow table.

The cohort-definition owner has already fixed every eligibility predicate and
count.  This renderer verifies those exact bytes and draws the sequential
flow, with a side box for every exclusion, the share its stage retained
and, where the ledger counts them, the excluded records its criterion read
without a recorded value; it never reloads the cohort or invents another
inclusion rule.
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

from ...figures.display_labels import figure_language_labels, label_lookup
from ...contracts.figure_plan import (
    COHORT_FLOW_FIGURE_PANELS,
    COHORT_FLOW_INPUT,
    cohort_flow_figure_executor_declares_step,
    population_flow_input as _population_flow_input,
)
from ...contracts.landmark_spline_validation import (
    LandmarkEligibilityPredicate, LandmarkObservationClock,
    landmark_eligibility_text, landmark_observation_label,
)
from ...figures.publication import (
    PALETTE_CLINICAL,
    apply_publication_style,
    make_figure_contract,
    save_publication_figure,
)
from ...numeric_scalars import coerce_optional_finite_float as _finite
from ...schema import AnalysisStep
from ._shared import figure_product as _figure_product
from .bound_variable_display import load_bound_variable_descriptions

__all__ = [
    "cohort_flow_figure_executor_declares_step",
    "COHORT_FLOW_INPUT",
    "COHORT_ACCOUNTING_COMPLETE",
    "COHORT_ACCOUNTING_DENOMINATOR_ONLY",
    "cohort_flow_figure_executor_code",
    "cohort_flow_figure_executor_owns_step",
    "render_cohort_flow_axis",
    "run_cohort_flow_figure",
]


COHORT_ACCOUNTING_COMPLETE = "sequential_attrition_ledger"
COHORT_ACCOUNTING_DENOMINATOR_ONLY = "analysis_denominator_only"
_REQUIRED_COLUMNS = (
    "step_order",
    "predicate_kind",
    "n_before",
    "n_excluded",
    "n_remaining",
)
_MODEL_FLOW_REQUIRED_COLUMNS = (
    "stage",
    "n",
    "excluded_from_previous",
    "population_rule",
)
_LANDMARK_STAGES = {
    "alive_at_landmark", "observed_at_landmark", "alive_and_under_observation_at_landmark",
}
#: The trajectory representation owner's window-eligibility flow is ``metric,n``:
#: the input cohort, the rows meeting the minimum of observed windows and the
#: rows clustered are its stages, and one row counts the rows excluded for too
#: few windows (trajectory/contract.py, ``cohort_flow.csv``).
_TRAJECTORY_FLOW_COLUMNS = ("metric", "n")
_TRAJECTORY_FLOW_STAGES = (
    "input_cohort",
    "meets_min_observed_windows",
    "included_in_clustering",
)
_TRAJECTORY_FLOW_EXCLUSION = "excluded_insufficient_windows"
#: Of a stage's exclusions, the records its criterion read without a
#: recorded value (``cohort/schema.py``). A ledger written before the count
#: existed has no such column, and its stages draw no such line.
_EXCLUDED_MISSING = "n_excluded_missing"
_MISSING_CAPTION = (
    ' Under an exclusion, "of which N missing" counts the excluded records '
    "whose criterion had no recorded value, or no recorded event time for an "
    "event read within a time window."
)


def _is_trajectory_flow_contract(contract: Mapping[str, Any]) -> bool:
    """Does the typed contract name exactly the trajectory flow's rows?"""

    categories = contract.get("categorical_values")
    metrics = categories.get("metric") if isinstance(categories, Mapping) else None
    return bool(
        list(contract.get("columns") or []) == list(_TRAJECTORY_FLOW_COLUMNS)
        and isinstance(metrics, list)
        and sorted(metrics)
        == sorted((*_TRAJECTORY_FLOW_STAGES, _TRAJECTORY_FLOW_EXCLUSION))
    )


def _binding_is_cohort_flow(binding: Any, *, input_key: str) -> bool:
    if not isinstance(binding, Mapping):
        return False
    contract = binding.get("product_contract")
    consumption = binding.get("consumption_contract")
    columns = contract.get("columns") if isinstance(contract, Mapping) else None
    product = input_key.partition(":")[2]
    supported_columns = bool(
        isinstance(columns, list)
        and (
            set(_REQUIRED_COLUMNS).issubset(set(columns))
            or set(_MODEL_FLOW_REQUIRED_COLUMNS).issubset(set(columns))
            or _is_trajectory_flow_contract(contract)
        )
    )
    return bool(
        binding.get("declared_kind") == "table"
        and binding.get("evidence_kind") == "table"
        and binding.get("product") == product
        and supported_columns
        and isinstance(consumption, Mapping)
        and consumption.get("mode") == "all_rows"
    )


def cohort_flow_figure_executor_owns_step(
    step: AnalysisStep,
    *,
    resolved_bindings: Mapping[str, Any] | None = None,
) -> bool:
    """Return whether the exact typed parent fully fixes the figure."""

    source_input = _population_flow_input(step)
    return bool(
        cohort_flow_figure_executor_declares_step(step)
        and isinstance(resolved_bindings, Mapping)
        and set(resolved_bindings) == {source_input}
        and _binding_is_cohort_flow(
            resolved_bindings.get(source_input), input_key=source_input
        )
    )


def cohort_flow_figure_executor_code(
    step: AnalysisStep, *, display_labels: Mapping[str, str] | None = None,
) -> str:
    source_input = _population_flow_input(step)
    if source_input is None or len(step.expected_outputs) != 1:
        raise ValueError("cohort-flow figure requires its one exact input and output")
    product = _figure_product(step.expected_outputs[0])
    if product is None:
        raise ValueError("cohort-flow figure output is not a typed figure")
    return textwrap.dedent(
        f"""
        import os
        from pathlib import Path

        from easyicu.research_agent.execution.runners.cohort_flow_figure_executor import (
            run_cohort_flow_figure,
        )

        run_cohort_flow_figure(
            out_dir=Path(os.environ["STEP_OUT_DIR"]),
            run_dir=Path(os.environ["EASYICU_RUN_DIR"]),
            resolved_inputs=Path(os.environ["EASYICU_RESOLVED_INPUTS_JSON"]),
            step_id={step.step_id!r},
            figure_product={product!r},
            source_input={source_input!r},
            display_labels={dict(display_labels or {})!r},
        )
        """
    ).strip()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_binding(
    *,
    run_dir: Path,
    resolved_inputs: Path | Mapping[str, Any],
    step_id: str,
    source_input: str,
) -> tuple[Path, Mapping[str, Any]]:
    payload = (
        dict(resolved_inputs)
        if isinstance(resolved_inputs, Mapping)
        else json.loads(Path(resolved_inputs).read_text(encoding="utf-8"))
    )
    inputs = payload.get("inputs") if isinstance(payload, Mapping) else None
    if payload.get("step_id") != step_id or not isinstance(inputs, Mapping):
        raise ValueError("resolved-input manifest does not belong to this step")
    if set(inputs) != {source_input}:
        raise ValueError("cohort-flow input binding is absent or widened")
    binding = inputs[source_input]
    if not _binding_is_cohort_flow(binding, input_key=source_input):
        raise ValueError("cohort-flow input has no supported host contract")
    expected_sha = str(binding.get("sha256") or "")
    relative_path = binding.get("relative_path")
    identity = binding.get("identity_row")
    if (
        not re.fullmatch(r"[0-9a-f]{64}", expected_sha)
        or not isinstance(relative_path, str)
        or not relative_path
        or not isinstance(identity, Mapping)
        or identity.get("input_key") != source_input
        or identity.get("product") != source_input.partition(":")[2]
        or identity.get("sha256") != expected_sha
    ):
        raise ValueError("cohort-flow authority binding is incomplete")
    base = Path(run_dir).resolve()
    path = (base / relative_path).resolve()
    try:
        path.relative_to(base)
    except ValueError as exc:
        raise ValueError("cohort-flow input escapes the run directory") from exc
    if path.is_symlink() or not path.is_file() or path.suffix.lower() != ".csv":
        raise ValueError("cohort-flow input is not a safe CSV file")
    if _sha256(path) != expected_sha:
        raise ValueError("cohort-flow input digest verification failed")
    return path, binding


def _trajectory_flow_stages(frame: pd.DataFrame) -> pd.DataFrame:
    """The trajectory eligibility flow as a three-stage ledger.

    The exclusion row is the one exclusion between the first two stages.  The
    trajectory contract's identities must hold: input minus excluded is the
    eligible count, and every eligible row is clustered.  Stage rows keep their
    CSV row coordinates; the exclusion row stays out of the ledger.
    """

    metrics = frame["metric"].fillna("").astype(str).str.strip()
    counts = pd.to_numeric(frame["n"], errors="coerce")
    if (
        metrics.duplicated().any()
        or set(metrics) != {*_TRAJECTORY_FLOW_STAGES, _TRAJECTORY_FLOW_EXCLUSION}
        or counts.isna().any()
        or (counts < 0).any()
        or not (counts % 1 == 0).all()
    ):
        raise ValueError("trajectory eligibility flow contains invalid rows")
    count = dict(zip(metrics, counts.astype("int64")))
    source, eligible, clustered = (int(count[name]) for name in _TRAJECTORY_FLOW_STAGES)
    excluded = int(count[_TRAJECTORY_FLOW_EXCLUSION])
    if source - excluded != eligible or clustered != eligible:
        raise ValueError("trajectory eligibility flow denominator arithmetic failed")
    rows = [metrics.index[metrics == name][0] for name in _TRAJECTORY_FLOW_STAGES]
    return frame.loc[rows].assign(
        step_order=range(len(rows)),
        predicate_kind=list(_TRAJECTORY_FLOW_STAGES),
        n_before=[source, source, eligible],
        n_excluded=[0, excluded, 0],
        n_remaining=[source, eligible, clustered],
    )


def _verified_flow(path: Path, binding: Mapping[str, Any]) -> pd.DataFrame:
    frame = pd.read_csv(path)
    contract = binding["product_contract"]
    expected_rows = contract.get("row_count")
    if (
        list(frame.columns) != list(contract.get("columns") or [])
        or isinstance(expected_rows, bool)
        or not isinstance(expected_rows, int)
        or expected_rows < 1
        or len(frame) != expected_rows
    ):
        raise ValueError("cohort-flow bytes disagree with their contract")
    if list(frame.columns) == list(_TRAJECTORY_FLOW_COLUMNS):
        frame = _trajectory_flow_stages(frame)
    if set(_MODEL_FLOW_REQUIRED_COLUMNS).issubset(frame.columns):
        counts = pd.to_numeric(frame["n"], errors="coerce")
        excluded = pd.to_numeric(frame["excluded_from_previous"], errors="coerce")
        if (
            counts.isna().any()
            or excluded.isna().any()
            or (counts < 0).any()
            or (excluded < 0).any()
            or not (counts % 1 == 0).all()
            or not (excluded % 1 == 0).all()
        ):
            raise ValueError("model population flow contains invalid counts")
        counts = counts.astype("int64")
        excluded = excluded.astype("int64")
        labels = frame["stage"].fillna("").astype(str).str.strip()
        rules = frame["population_rule"].fillna("").astype(str).str.strip()
        if labels.eq("").any() or rules.eq("").any() or labels.duplicated().any():
            raise ValueError("model population flow contains invalid stage semantics")
        before = counts.shift(1, fill_value=int(counts.iloc[0])).astype("int64")
        if int(excluded.iloc[0]) != 0 or not (before - excluded).eq(counts).all():
            raise ValueError("model population flow denominator arithmetic failed")
        frame = frame.assign(
            step_order=range(len(frame)),
            predicate_kind=labels,
            n_before=before,
            n_excluded=excluded,
            n_remaining=counts,
        )

    numeric: dict[str, pd.Series] = {}
    for column in ("step_order", "n_before", "n_excluded", "n_remaining"):
        values = pd.to_numeric(frame[column], errors="coerce")
        if values.isna().any() or (values < 0).any() or not (values % 1 == 0).all():
            raise ValueError(f"cohort-flow has invalid {column} values")
        numeric[column] = values.astype("int64")
    if _EXCLUDED_MISSING in frame:
        numeric[_EXCLUDED_MISSING] = pd.Series(
            _excluded_missing_counts(frame, numeric["n_excluded"].tolist()),
            index=frame.index,
            dtype="int64",
        )
    if numeric["step_order"].duplicated().any():
        raise ValueError("cohort-flow step_order values are not unique")
    frame = frame.assign(**numeric).sort_values("step_order", kind="stable")
    if frame["step_order"].tolist() != list(range(len(frame))):
        raise ValueError("cohort-flow step_order values are not contiguous from zero")
    labels = frame["predicate_kind"].fillna("").astype(str).str.strip()
    if labels.eq("").any():
        raise ValueError("cohort-flow has an empty predicate label")
    if not (frame["n_before"] - frame["n_excluded"]).eq(frame["n_remaining"]).all():
        raise ValueError("cohort-flow denominator arithmetic failed")
    if (
        len(frame) > 1
        and not frame["n_before"]
        .iloc[1:]
        .reset_index(drop=True)
        .eq(frame["n_remaining"].iloc[:-1].reset_index(drop=True))
        .all()
    ):
        raise ValueError("cohort-flow denominator sequence is discontinuous")
    # Keep CSV row coordinates through display sorting for source-data joins.
    return frame


def _accounting_completeness(frame: pd.DataFrame) -> str:
    """Classify only what the bound ledger itself can prove.

    A singleton row proves one denominator, not upstream eligibility or
    attrition. A landmark eligibility count also does not prove the analysis
    denominator. Neither can be promoted to complete participant-flow accounting.
    """

    return (
        COHORT_ACCOUNTING_COMPLETE
        if len(frame) > 1
        else "eligibility_denominator_only"
        if _landmark_flow_scope(frame) == "eligibility_only"
        else COHORT_ACCOUNTING_DENOMINATOR_ONLY
    )


def _unfiltered_universe(frame: pd.DataFrame) -> bool:
    """Is the single stage the whole bound universe, with nothing excluded?

    A one-row ledger has two very different causes and the figure used to
    report only the pessimistic one. When the row IS the universe row and it
    excluded nobody, the ledger is not missing upstream attrition -- it is
    recording that no eligibility filter was applied, so every bound input row
    is the analysis cohort. Saying "upstream attrition unavailable" there
    reports a gap that does not exist and hides the fact a reader most needs:
    this study declared no inclusion or exclusion criterion.
    """

    if len(frame) != 1:
        return False
    row = frame.iloc[0]
    if str(row.get("predicate_kind") or "").strip().casefold() != "universe":
        return False
    try:
        return int(row.get("n_excluded") or 0) == 0
    except (TypeError, ValueError):
        return False


def _humanize_token(value: Any) -> str:
    """Format a bound predicate/concept token for readers, without inventing.

    ``str.title()`` over ``first_icu_stay`` produced mechanical
    ``First_Icu_Stay`` labels on a manuscript figure.  Only whitespace and
    underscore normalisation plus sentence capitalisation happen here; no
    clinical word is added or translated.
    """

    text = re.sub(r"\s+", " ", str(value or "").replace("_", " ")).strip()
    return f"{text[:1].upper()}{text[1:]}" if text else ""


_PREDICATE_SYMBOLS = {">=": "≥", "<=": "≤", ">": ">", "<": "<", "==": "=", "!=": "≠"}


def _predicate_text(row: Mapping[str, Any]) -> str:
    """`` ≥ 18`` for a bound comparison; nothing when the ledger has none."""

    symbol = _PREDICATE_SYMBOLS.get(str(row.get("op") or "").strip())
    value = _finite(row.get("value")) if symbol else None
    if value is None:
        return ""
    return f" {symbol} {value:g}"


def _landmark_hours(frame: pd.DataFrame) -> float | None:
    """Read time only from the digest-bound table, never a nearby summary."""

    if "landmark_hours" not in frame:
        return None
    values = pd.to_numeric(frame["landmark_hours"], errors="coerce")
    if (
        pd.api.types.is_bool_dtype(values)
        or values.isna().any()
        or values.nunique() != 1
        or not all(math.isfinite(value) and value > 0 for value in values)
    ):
        raise ValueError("cohort-flow landmark time is invalid or inconsistent")
    return float(values.iloc[0])


def _landmark_flow_scope(frame: pd.DataFrame) -> str:
    """An eligibility endpoint does not establish model-specific selection.

    A model population ledger already binds its count, excluded count and
    population rule. It can display that transition without joining an
    unbound model summary or subtracting an unrelated analysis denominator.
    """

    predicates = frame["predicate_kind"].astype(str).str.strip()
    if predicates.iloc[-1] in _LANDMARK_STAGES:
        return "eligibility_only"
    if (
        predicates.isin(_LANDMARK_STAGES).any()
        and set(_MODEL_FLOW_REQUIRED_COLUMNS).issubset(frame.columns)
        and predicates.iloc[-1] == "complete_case_model_population"
    ):
        return "analysis_selection"
    return "recorded_stages"


def _flow_observation_clock(frame: pd.DataFrame) -> LandmarkObservationClock | None:
    fields = ("observation_clock", "observation_unit")
    if not any(field in frame for field in fields):
        return None
    if not all(field in frame and frame[field].nunique(dropna=False) == 1 for field in fields):
        raise ValueError("cohort-flow eligibility predicate is inconsistent")
    return LandmarkEligibilityPredicate.model_validate(frame.loc[:, list(fields)].iloc[0].to_dict()).observation_clock


def _landmark_scope_caption(frame: pd.DataFrame, scope: str) -> str | None:
    if scope == "recorded_stages":
        return None
    hours = _landmark_hours(frame)
    clock = _flow_observation_clock(frame)
    if hours is not None and clock is not None:
        timing = f"{landmark_eligibility_text(hours, clock)}. "
    elif hours is not None:
        timing = f"Eligibility is assessed at the {hours:g} h landmark. "
    else:
        timing = "The landmark time is not recorded. " if scope == "eligibility_only" else ""
    eligible = int(frame.loc[
        frame["predicate_kind"].astype(str).str.strip().isin(_LANDMARK_STAGES),
        "n_remaining",
    ].iloc[-1])
    if scope == "eligibility_only":
        return (
            f"Eligibility flow only. The ledger ends at {eligible:,} eligible records. "
            + timing
            + "Analysis selection is not shown; the analysis denominator is reported "
            "separately with the model results. No additional exclusions are inferred."
        )
    analyzed = int(frame["n_remaining"].iloc[-1])
    rule = _humanize_token(frame["population_rule"].iloc[-1])
    return (
        "Cohort eligibility and analysis selection. " + timing
        + f"The bound flow records {eligible:,} eligible records and "
        f"{analyzed:,} analyzed records. Analysis selection: {rule}. "
        "Counts and exclusions reproduce the bound population ledger."
    )


def _display_labels(
    frame: pd.DataFrame, *, complete: bool, reader_labels: Mapping[str, str] | None = None,
    reader_projection: bool = False,
) -> list[str]:
    """Reader names for each stage, from the ledger's own predicates.

    The first stage is the ledger's source cohort whatever its predicate is
    called. Landmark stages name their bound time and distinguish the eligible
    population from a separately established model population.
    """
    hours = _landmark_hours(frame)
    clock = _flow_observation_clock(frame)
    landmark = (
        f"the {hours:g} h landmark" if hours is not None
        else "the landmark" if reader_projection else "landmark (time not recorded)"
    )
    scope = _landmark_flow_scope(frame)
    if not complete:
        return [
            f"Eligible at {landmark}" if scope == "eligibility_only" else
            "All bound input rows" if _unfiltered_universe(frame) else
            "Analysis denominator only"
        ]
    labels: list[str] = []
    for index, (_, row) in enumerate(frame.iterrows()):
        kind = str(row.get("predicate_kind") or "").strip()
        if index == 0:
            labels.append("Source cohort")
            continue
        code = row.get("concept_id")
        concept = label_lookup(code, reader_labels) or _humanize_token(code)
        label = (
            f"{_humanize_token(kind)} · {concept}{_predicate_text(row)}"
            if concept and kind.casefold() in {"inclusion", "exclusion"}
            else _humanize_token(kind)
        )
        if kind in _LANDMARK_STAGES:
            state = {
                "alive_at_landmark": "Alive",
                "observed_at_landmark": "Observed",
                "alive_and_under_observation_at_landmark": "Alive and under observation",
            }[kind]
            if kind == "alive_and_under_observation_at_landmark" and clock is not None:
                state = f"Alive and under {landmark_observation_label(clock)}"
            if index == len(frame) - 1 and scope == "eligibility_only":
                state = "Eligible"
            label = f"{state} at {landmark}"
        elif kind == "valid_exposure_primary_population":
            label = "Valid exposure"
        elif kind == "complete_case_model_population":
            label = "Analyzed (complete cases)"
        labels.append(label)
    return labels


def _retention_text(numerator: int, denominator: int) -> str | None:
    """Display-only retained share; ``None`` when the share is unprovable.

    A numerator above its denominator would print a misleading >100% share, so
    a non-monotone series keeps its counts and makes no share claim.
    """

    if denominator <= 0 or numerator > denominator:
        return None
    value = 100.0 * numerator / denominator
    # Rounding must not contradict the exclusion printed beside it: two stays
    # excluded from 48,971 is not "retained 100%", and one stay kept of many
    # is not "retained 0%".
    if numerator < denominator and value >= 99.95:
        return ">99.9%"
    if 0 < numerator and value < 0.05:
        return "<0.1%"
    if abs(value - round(value)) < 0.05:
        return f"{round(value)}%"
    return f"{value:.1f}%"


def _share_parts(count: int, previous: int, universe: int) -> list[str]:
    """The provable retained shares of one stage, each naming its base."""

    return [
        f"{share} of {scope}"
        for share, scope in (
            (_retention_text(count, previous), "previous"),
            (_retention_text(count, universe), "universe"),
        )
        if share
    ]


def _share_note(parts: Sequence[str], *, separator: str) -> str:
    """The grey note drawn under an exclusion, stating what the share is.

    It sits directly beneath a red "-N excluded" line, so a bare "95.3% of
    previous" reads as the excluded share -- the opposite of what it is.  The
    fit pass measures and the draw pass prints this same string, so the two
    can never disagree about its width.
    """

    return "retained " + separator.join(parts) if parts else ""


def _excluded_missing_counts(frame: pd.DataFrame, excluded: Sequence[int]) -> list[int]:
    """Each stage's excluded records read without a recorded value.

    Part of the exclusion beside it, so a whole number from zero to that
    exclusion; zeros for a ledger that does not count them.
    """

    if _EXCLUDED_MISSING not in frame:
        return [0] * len(excluded)
    values = pd.to_numeric(frame[_EXCLUDED_MISSING], errors="coerce")
    if (
        values.isna().any()
        or (values < 0).any()
        or not (values % 1 == 0).all()
        or any(value > limit for value, limit in zip(values, excluded))
    ):
        raise ValueError(f"cohort-flow has invalid {_EXCLUDED_MISSING} values")
    return [int(value) for value in values]


def _missing_note(count: int, *, wrap: int) -> str:
    """The line under an exclusion counting its records without a value.

    Short enough for one side-column line at most counts: a longer line
    wraps and grows the canvas, and the caption says what "missing"
    covers. Empty when there are none. The fit pass measures and the draw
    pass prints this same wrapped string.
    """

    if count <= 0:
        return ""
    return textwrap.fill(f"of which {count:,} missing", wrap)


def _axes_size_pt(ax: Any) -> tuple[float, float]:
    """The axes' drawable rectangle in points, for legibility arithmetic."""

    figure = ax.get_figure()
    box = ax.get_position()
    width_in, height_in = figure.get_size_inches()
    return box.width * float(width_in) * 72.0, box.height * float(height_in) * 72.0


def _wrapped_lines(label: str, wrap: int) -> int:
    return max(1, len(textwrap.wrap(str(label), wrap, break_long_words=False, break_on_hyphens=False)))


def _flow_type_scale(
    *,
    labels: Sequence[str],
    counts: Sequence[int],
    excluded: Sequence[int],
    missing: Sequence[int],
    panel_width_pt: float,
    panel_height_pt: float,
    step: float,
    width: float,
    side_x: float,
    compact: bool,
    base_label: float,
    base_count: float,
    base_note: float,
    base_wrap: int,
) -> tuple[float, int, float, int, int] | None:
    """Largest type scale at which every stage still clears its neighbours.

    Each stage owns a vertical pitch band of ``step`` axes units. The node
    block (wrapped label + count line) must stay inside its band and the
    side annotations (exclusion count, retained-share notes) inside their own
    column's pitch band. Type shrinks toward a legible floor; below it the stage
    set cannot be drawn without overlap at this height. Return ``None`` so
    the caller can enlarge the canvas before drawing the stage set.
    """

    box_width_pt = width * panel_width_pt
    side_width_pt = max(0.0, (1.0 - side_x - 0.02)) * panel_width_pt
    scale = 1.0
    while True:
        label_fs = base_label * scale
        count_fs = base_count * scale
        note_fs = base_note * scale
        if label_fs < 4.5 or count_fs < 5.0 or note_fs < 4.0:
            return None
        wrap = min(
            max(14, int(round(base_wrap / scale))),
            max(14, int(box_width_pt * 0.92 / (label_fs * 0.5))),
        )
        label_line_pt = label_fs * 1.25
        count_line_pt = count_fs * 1.25
        note_line_pt = note_fs * 1.25
        # Characters per side-column line, by the share note's width rule.
        side_wrap = max(12, int(side_width_pt * 0.92 / (note_fs * 0.5)))
        max_node_pt = 0.0
        for label in labels:
            node_pt = (
                _wrapped_lines(label, wrap) * label_line_pt + count_line_pt + 3.0
            )
            max_node_pt = max(max_node_pt, node_pt)
        node_frac = max_node_pt / panel_height_pt
        if node_frac > step * 0.85:
            scale -= 0.05
            continue
        # The band leftover after the node text is what the inter-stage
        # annotations may use; the box stays a visual container sized to the
        # text so it never pretends the text is smaller than it is.
        height = min(0.24, max(step * 0.62, node_frac * 1.12))
        height = min(height, step * 0.9)
        # Notes sit to the right of the boxes, so they may share vertical
        # coordinates with node text. Only neighbouring note blocks compete
        # for the same column. Charging them to the narrow gap between boxes
        # needlessly stretches even a six-stage composite to a very tall page.
        note_offset = min(0.008, step * 0.05)
        note_band_pt = (step * 0.95 - 2 * note_offset) * panel_height_pt
        # Annotation tiers, least load-bearing first: derived retained-share
        # notes may be dropped under space pressure because every count stays
        # on the nodes and in the source data; the per-stage exclusion note is
        # bound-ledger arithmetic and never degrades silently.
        for draw_shares in (True, False):
            shares_lines = 2 if compact else 1
            max_up_pt = 0.0
            max_down_pt = 0.0
            for index in range(1, len(labels)):
                max_up_pt = max(
                    max_up_pt, note_line_pt if excluded[index] else 0.0
                )
                # Ledger arithmetic like the exclusion above it, so its
                # lines are kept in both tiers.
                missing_note = _missing_note(missing[index], wrap=side_wrap)
                down_pt = note_line_pt * len(missing_note.splitlines())
                if draw_shares and excluded[index]:
                    parts = _share_parts(
                        counts[index], counts[index - 1], counts[0]
                    )
                    if parts:
                        joined = _share_note(parts, separator=" \u00b7 ")
                        if (
                            not compact
                            and shares_lines == 1
                            and len(joined) * note_fs * 0.5 > side_width_pt * 0.92
                        ):
                            shares_lines = 2
                        down_pt += note_line_pt * (
                            shares_lines if len(parts) == 2 else 1
                        )
                max_down_pt = max(max_down_pt, down_pt)
            if max_up_pt + max_down_pt + 2 * _NOTE_BOX_PAD_PT <= note_band_pt:
                shares = shares_lines if draw_shares else 0
                return scale, wrap, height, shares, side_wrap
        scale -= 0.05


def _add_flow_node(
    ax: Any,
    y: float,
    label: str,
    count: int,
    *,
    height: float,
    x: float,
    width: float,
    label_fontsize: float = 8.5,
    count_fontsize: float = 9.0,
    wrap: int = 36,
    final: bool = False,
) -> None:
    from matplotlib.patches import FancyBboxPatch

    ax.add_patch(
        FancyBboxPatch(
            (x - width / 2, y - height / 2),
            width,
            height,
            boxstyle=(
                f"round,pad={min(0.006, height * 0.05)},"
                f"rounding_size={min(0.012, height * 0.15)}"
            ),
            # Stages read as quiet grey cards; the analysed population is the
            # one accented box.
            linewidth=1.0 if final else 0.6,
            edgecolor=PALETTE_CLINICAL["blue"] if final else PALETTE_CLINICAL["rule"],
            facecolor=_FINAL_NODE_FILL if final else PALETTE_CLINICAL["track"],
            zorder=2,
        )
    )
    wrapped = textwrap.fill(str(label), wrap, break_long_words=False, break_on_hyphens=False)
    _panel_w, panel_h_pt = _axes_size_pt(ax)
    label_block = _wrapped_lines(label, wrap) * label_fontsize * 1.25 / panel_h_pt
    count_block = count_fontsize * 1.25 / panel_h_pt
    inner_gap = 2.0 / panel_h_pt
    text_block = label_block + inner_gap + count_block
    ax.text(
        x,
        y + text_block / 2 - label_block / 2,
        wrapped,
        ha="center",
        va="center",
        fontsize=label_fontsize,
        color=PALETTE_CLINICAL["baseline"],
        zorder=3,
    )
    ax.text(
        x,
        y - text_block / 2 + count_block / 2,
        f"n = {int(count):,}",
        ha="center",
        va="center",
        fontsize=count_fontsize,
        fontweight="bold",
        color=PALETTE_CLINICAL["blue"] if final else PALETTE_CLINICAL["baseline"],
        zorder=3,
    )


# Space between a side box's edge and its text, in points.
_NOTE_BOX_PAD_PT = 3.0
#: The analysed population's box: a light tint of the accent blue.
_FINAL_NODE_FILL = "#E4EBF5"


def _add_exclusion_box(
    ax: Any,
    *,
    middle: float,
    hub_x: float,
    side_x: float,
    note_offset: float,
    excluded: int,
    missing_note: str,
    shares: str,
    fontsize: float,
) -> None:
    """A participant-flow side box: the exclusion count over the retained shares.

    Between them, when the ledger counts any, the excluded records read
    without a recorded value.

    A line joins it to the arrow between the two stages it separates.  The
    text keeps the coordinates the fit pass measured; the box only frames it.
    """

    from matplotlib.patches import FancyBboxPatch

    _panel_w, panel_h_pt = _axes_size_pt(ax)
    line = fontsize * 1.25 / panel_h_pt
    pad = _NOTE_BOX_PAD_PT / panel_h_pt
    missing_lines = missing_note.count("\n") + 1 if missing_note else 0
    share_lines = shares.count("\n") + 1 if shares else 0
    top = middle + note_offset + line + pad
    bottom = middle - note_offset - (missing_lines + share_lines) * line - pad
    left = side_x - 0.012
    ax.plot(
        [hub_x, left],
        [middle, middle],
        color=PALETTE_CLINICAL["rule"],
        linewidth=0.6,
        zorder=0,
    )
    ax.add_patch(
        FancyBboxPatch(
            (left, bottom),
            0.995 - left,
            top - bottom,
            boxstyle="round,pad=0,rounding_size=0.006",
            linewidth=0.6,
            edgecolor=PALETTE_CLINICAL["rule"],
            facecolor="white",
            zorder=1,
        )
    )
    ax.text(
        side_x,
        middle + note_offset,
        f"Excluded (n = {excluded:,})",
        ha="left",
        va="bottom",
        fontsize=fontsize,
        fontweight="bold",
        color=PALETTE_CLINICAL["baseline"],
        zorder=3,
    )
    if missing_note:
        ax.text(
            side_x,
            middle - note_offset,
            missing_note,
            ha="left",
            va="top",
            fontsize=fontsize,
            color=PALETTE_CLINICAL["ink_2"],
            zorder=3,
        )
    if shares:
        ax.text(
            side_x,
            middle - note_offset - missing_lines * line,
            shares,
            ha="left",
            va="top",
            fontsize=fontsize,
            color=PALETTE_CLINICAL["ink_3"],
            zorder=3,
        )


def render_cohort_flow_axis(
    ax: Any,
    frame: pd.DataFrame,
    labels: list[str],
    *,
    complete: bool = True,
    compact: bool = False,
) -> None:
    """Draw the bound ledger as a top-to-bottom participant-flow diagram.

    Every box height, arrow, exclusion count and percentage is computed from
    the verified frame; the axis carries no prose claim of its own.  A lone
    denominator is drawn with the same node grammar instead of a caption card.
    ``compact`` shrinks type and shortens the share notes for the small
    sub-panel of a multi-panel publication figure; ``n_excluded`` is optional
    because composite contracts guarantee only ``n_remaining``.
    """

    from matplotlib.patches import FancyArrowPatch

    ax.set_axis_off()
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    counts = [int(value) for value in frame["n_remaining"].tolist()]
    if not counts:
        return
    if "n_excluded" in frame:
        excluded = [int(value) for value in frame["n_excluded"].tolist()]
    else:
        # Composite contracts guarantee only ``n_remaining``. The drop between
        # adjacent bound counts is the same arithmetic the ledger itself
        # proves, so it may be annotated; an increase makes no exclusion claim.
        excluded = [0]
        for previous, current in zip(counts, counts[1:]):
            drop = previous - current
            excluded.append(drop if drop > 0 else 0)
    # A composite's small panel keeps its summary grammar and its canvas;
    # the cohort flow figure itself carries the records read without a value.
    missing = (
        [0] * len(counts) if compact else _excluded_missing_counts(frame, excluded)
    )
    body_fontsize = 6.0 if compact else 7.5
    count_fontsize = 6.4 if compact else 8.0
    note_fontsize = 5.4 if compact else 7.5
    wrap = 24 if compact else 40
    hub_x = 0.36 if compact else 0.40
    side_x = 0.66 if compact else 0.70
    width = 0.56 if compact else 0.44
    if not any(excluded[1:]) and not any(missing):
        # Nothing leaves the flow, so no side column: the stages sit centred.
        hub_x = 0.5
    if not complete:
        _add_flow_node(
            ax,
            0.55,
            labels[0],
            counts[0],
            height=0.26,
            x=0.5,
            width=width,
            label_fontsize=body_fontsize,
            count_fontsize=count_fontsize,
            wrap=wrap,
        )
        return
    stages = len(frame)
    top, bottom = 0.93, 0.07
    step = (top - bottom) / stages
    note_offset = min(0.008, step * 0.05)
    while True:
        panel_width_pt, panel_height_pt = _axes_size_pt(ax)
        if panel_width_pt <= 0 or panel_height_pt <= 0:
            raise ValueError("cohort-flow panel must have positive dimensions")
        fitted = _flow_type_scale(
            labels=labels,
            counts=counts,
            excluded=excluded,
            missing=missing,
            panel_width_pt=panel_width_pt,
            panel_height_pt=panel_height_pt,
            step=step,
            width=width,
            side_x=side_x,
            compact=compact,
            base_label=body_fontsize,
            base_count=count_fontsize,
            base_note=note_fontsize,
            base_wrap=wrap,
        )
        if fitted is not None and fitted[0] == 1.0 and fitted[3]:
            break
        # A valid ledger must not fail just because a composite panel started
        # too short. Grow the shared canvas before drawing any flow artists;
        # all axes keep their grid positions and every stage keeps its count
        # and intended font size. Callers record the resulting canvas height.
        figure = ax.get_figure()
        figure.set_size_inches(
            figure.get_figwidth(), figure.get_figheight() * 1.25, forward=False
        )
    scale, wrap, height, shares_lines, side_wrap = fitted
    body_fontsize *= scale
    count_fontsize *= scale
    note_fontsize *= scale
    universe = counts[0]
    node_x = 0.5 if stages == 1 else hub_x
    for index, count in enumerate(counts):
        y = top - step * (index + 0.5)
        _add_flow_node(
            ax,
            y,
            labels[index],
            count,
            height=height,
            x=node_x,
            width=width,
            label_fontsize=body_fontsize,
            count_fontsize=count_fontsize,
            wrap=wrap,
            final=stages > 1 and index == stages - 1,
        )
        if index == 0:
            continue
        y_previous = top - step * (index - 0.5)
        ax.add_patch(
            FancyArrowPatch(
                (hub_x, y_previous - height / 2),
                (hub_x, y + height / 2),
                arrowstyle="-|>",
                mutation_scale=9 if not compact else 7,
                linewidth=0.7 if not compact else 0.6,
                color=PALETTE_CLINICAL["ink_2"],
                shrinkA=0.0,
                shrinkB=0.0,
                zorder=1,
            )
        )
        if not excluded[index]:
            # A stage that excluded nobody has no exclusion to report.
            continue
        # A one-line share note that would overflow the axes edge is stacked;
        # the fit pass already proved the taller block still clears the gap.
        separator = "\n" if compact or shares_lines == 2 else " \u00b7 "
        _add_exclusion_box(
            ax,
            middle=(y_previous + y) / 2,
            hub_x=hub_x,
            side_x=side_x,
            note_offset=note_offset,
            excluded=excluded[index],
            missing_note=_missing_note(missing[index], wrap=side_wrap),
            shares=(
                _share_note(
                    _share_parts(count, counts[index - 1], universe),
                    separator=separator,
                )
                if shares_lines
                else ""
            ),
            fontsize=note_fontsize,
        )


def run_cohort_flow_figure(
    *,
    out_dir: Path,
    run_dir: Path,
    resolved_inputs: Path | Mapping[str, Any],
    step_id: str,
    figure_product: str,
    source_input: str = COHORT_FLOW_INPUT,
    display_labels: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Verify and render every row in the canonical cohort-flow artifact."""

    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path, binding = _load_binding(
        run_dir=Path(run_dir),
        resolved_inputs=resolved_inputs,
        step_id=step_id,
        source_input=source_input,
    )
    frame = _verified_flow(path, binding)
    completeness = _accounting_completeness(frame)
    complete = completeness == COHORT_ACCOUNTING_COMPLETE
    scope = _landmark_flow_scope(frame)
    scope_caption = _landmark_scope_caption(frame, scope)
    paper_grade = complete and scope != "eligibility_only"
    unfiltered_universe = (not complete) and _unfiltered_universe(frame)
    missing_drawn = (
        complete
        and _EXCLUDED_MISSING in frame
        and bool(frame[_EXCLUDED_MISSING].iloc[1:].gt(0).any())
    )
    descriptions = load_bound_variable_descriptions(run_dir=run_dir, resolved_inputs=resolved_inputs)
    labels = _display_labels(
        frame, complete=complete,
        reader_labels=figure_language_labels({**descriptions, **(display_labels or {})}, descriptions),
        reader_projection=scope != "eligibility_only",
    )
    # The normalized columns above are plotting coordinates, not new emitted
    # results. Preserve the upstream value columns exactly so every exported
    # number remains independently verifiable against its bound source.
    source = frame.loc[:, list(binding["product_contract"]["columns"])].copy()
    if "row_role" not in source:
        source["row_role"] = "cohort_stage"
    source.insert(0, "accounting_completeness", completeness)
    source.insert(0, "display_label", labels)
    source.insert(0, "source_step_id", binding.get("produced_by_step"))
    source.insert(0, "source_table", path.name)
    source.insert(0, "source_row_index", frame.index.tolist())
    # A bound row drawn as no stage is an exclusion count (the trajectory
    # flow's); export it too, so the drawn exclusion verifies against its row.
    exclusions = pd.read_csv(path).drop(index=frame.index)
    if len(exclusions):
        excluded_rows = exclusions.loc[:, list(binding["product_contract"]["columns"])]
        excluded_rows = excluded_rows.assign(row_role="exclusion")
        excluded_rows.insert(0, "accounting_completeness", completeness)
        excluded_rows.insert(0, "display_label", "Excluded")
        excluded_rows.insert(0, "source_step_id", binding.get("produced_by_step"))
        excluded_rows.insert(0, "source_table", path.name)
        excluded_rows.insert(0, "source_row_index", exclusions.index.tolist())
        source = pd.concat([source, excluded_rows], ignore_index=True)
    source_path = out_dir / f"{figure_product}_source_data.csv"
    source.to_csv(source_path, index=False)

    apply_publication_style()
    # The caption names the figure, so the canvas holds only the flow.
    height = max(1.7, 0.62 * len(frame) + 0.55)
    fig, ax = plt.subplots(figsize=(7.2, height))
    render_cohort_flow_axis(ax, frame, labels, complete=complete)
    fig.tight_layout(pad=0.4)
    contract = make_figure_contract(
        figure_id=f"figure:{figure_product}",
        core_claim=(
            scope_caption if scope_caption else
            "The figure reproduces the sequential source-to-final denominator "
            "ledger from the digest-verified cohort-flow table."
            if complete
            else (
                "The bound cohort-flow table records one stage: no eligibility "
                "filter was applied, so every bound input row is the analysis "
                "cohort. Attrition upstream of the bound universe is outside "
                "this ledger."
                if unfiltered_universe
                else "The bound cohort-flow table proves only the final "
                "analysis denominator; upstream eligibility and attrition are "
                "unavailable."
            )
        ),
        archetype="quantitative_grid",
        width_mm=183.0,
        height_mm=float(fig.get_figheight()) * 25.4,
        panels=[
            {
                "panel_id": COHORT_FLOW_FIGURE_PANELS[0].panel_id,
                "title": (
                    "Cohort eligibility" if scope == "eligibility_only" else
                    "Cohort accounting"
                    if complete
                    else (
                        "Cohort accounting · single stage"
                        if unfiltered_universe
                        else "Analysis denominator only"
                    )
                ),
                "role": COHORT_FLOW_FIGURE_PANELS[0].article_role,
                "claim": (
                    scope_caption if scope_caption else
                    "Every displayed source, eligibility, and final count comes "
                    "from the bound sequential cohort flow."
                    if complete
                    else "The single displayed count is the bound analysis "
                    "denominator and does not establish upstream attrition."
                ),
                "evidence_ids": [str(binding.get("evidence_id") or "")],
                "review_risk": (
                    "Analysis selection is not included; use the analysis denominator "
                    "reported with the model results."
                    if scope == "eligibility_only" else
                    None
                    if complete
                    else "Upstream attrition is unavailable; this panel must not "
                    "be described as complete participant-flow accounting."
                ),
                "metadata": {
                    "article_role": COHORT_FLOW_FIGURE_PANELS[0].article_role,
                    "chart_type": COHORT_FLOW_FIGURE_PANELS[0].chart_type,
                    "source_products": list((source_input,)),
                    "source_data": [source_path.name],
                    "accounting_completeness": completeness,
                    "cohort_flow_scope": scope,
                    "landmark_hours": _landmark_hours(frame) if scope != "recorded_stages" else None,
                    "paper_grade_cohort_accounting": paper_grade,
                },
            }
        ],
        source_data=[source_path.name],
        reader_caption=(
            scope_caption + (_MISSING_CAPTION if missing_drawn else "")
            if scope_caption else
            "Cohort accounting. Counts reproduce the bound sequential ledger of "
            "records entering, excluded from, and remaining after each recorded "
            "eligibility stage; no additional selection is applied by the figure. "
            "The ledger begins at the bound input universe, not necessarily the "
            "entire source database." + (_MISSING_CAPTION if missing_drawn else "")
            if complete
            else (
                "Analysis denominator. The single bar shows all bound input "
                "records; no eligibility filter was applied within this ledger. "
                if unfiltered_universe
                else "Analysis denominator. The single bar "
                "shows the final number of bound analysis records. "
            )
            + "Earlier eligibility stages and exclusions are unavailable; "
            "this is not a complete participant-flow diagram."
        ),
        statistics_note=(
            "All bound attrition rows are preserved. The renderer introduces no "
            "cohort filter, imputation, or denominator change."
            if complete
            else "Only one bound denominator row was available. No exclusion "
            "counts or upstream eligibility stages were inferred."
        ),
    )
    outputs = save_publication_figure(
        fig,
        out_dir / figure_product,
        contract=contract,
        formats=("png", "svg", "pdf", "tiff"),
        dpi=300,
    )
    plt.close(fig)
    if _sha256(path) != binding.get("sha256"):
        raise ValueError("cohort-flow input changed while it was rendered")
    figure_files = [item.name for key, item in outputs.items() if key != "contract"]
    summary = {
        "step_id": step_id,
        "status": "ok",
        "analysis_status": "ok",
        "method": "deterministic_cohort_flow_figure",
        "analysis_family": "descriptive",
        "deterministic_standard_analysis": "cohort_flow_figure",
        "rendering_only": True,
        "source_input": source_input,
        "source_step_id": binding.get("produced_by_step"),
        "source_evidence_id": binding.get("evidence_id"),
        "source_sha256": binding.get("sha256"),
        "source_rows_consumed": len(frame) + len(exclusions),
        "cohort_accounting_completeness": completeness,
        "cohort_flow_scope": scope,
        "paper_grade_cohort_accounting": paper_grade,
        "upstream_attrition_available": complete,
        "rendering_mode": (
            "sequential_attrition_flow" if complete else "denominator_only_node"
        ),
        "input_bindings": [
            {
                "input_key": source_input,
                "evidence_id": binding.get("evidence_id"),
                "sha256": binding.get("sha256"),
                "loaded": True,
                "row_count": len(frame) + len(exclusions),
            }
        ],
        "source_data_files": [source_path.name],
        "figure_files": figure_files,
        "figure_path": f"{figure_product}.png",
        "figure_contract": f"{figure_product}.figure_contract.json",
        "contract_files": [f"{figure_product}.figure_contract.json"],
        "output_files": {f"figure:{figure_product}": f"{figure_product}.png"},
    }
    (out_dir / "step_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary
