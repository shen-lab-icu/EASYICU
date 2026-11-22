"""Data-foundation agent (L2): the agent picks its own concepts + cohort.

This closes the gap the user flagged: a real EasyICU user provides only a
database export and a question — nobody hand-writes the per-question
concept list or cohort filter. So the *agent* must:

* read the catalog of what is actually available (see :mod:`.catalog`);
* **select** the concepts the question needs — for both the analysis and the
  cohort definition (纳排) — using clinical judgement (the LLM call here);
* have that selection checked for coverage (sufficient? else advise
  re-extraction) and then materialised by the trusted, deterministic
  extractor (:mod:`..cohort.materializer`) into the wide universe the sandbox
  consumes.

The selection (judgement) is the model's; the extraction (execution) stays
deterministic and reproducible. The actual inclusion/exclusion *thresholds*
and preprocessing are applied by the agent's in-sandbox analysis code — here
we only make sure the concepts those steps need are extracted in the first
place.

This works with any provider (DeepSeek, OpenRouter, …): the selection is a
plain plan/JSON call, so there is no per-model integration.
"""

from __future__ import annotations

import json
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Tuple, Union

from .catalog import (
    AvailableCatalog,
    CoverageReport,
    assess_coverage,
    build_available_catalog,
)
from .first_icu_stay import FirstObservedIcuCoordinate
from .first_icu_stay import FirstIcuStayBinding
from .first_icu_stay import FirstIcuStayPerHospitalizationBinding
from .patient_grouping import PatientGroupingBinding
from ..canonical_json import extract_json_object as _extract_json_object
from ..contracts.trajectory_design import longitudinal_capability_note
from ..providers.protocol import LLMClient, LLMMessage
from ..providers.structured_retry import (
    StructuredResponseFailure, automatic_retry_scope, call_llm_with_structured_retry,
)
from ..contracts.endpoint import EndpointSpec
from ..intake.materialized_metadata import (
    MaterializedCohortAuthorityRef,
    MaterializedMetadataError,
    load_verified_materialized_cohort_authority,
)
from ..intake.materialized_trajectory import (
    MaterializedTrajectoryAuthorityRef,
    MaterializedTrajectoryError,
    load_verified_materialized_trajectory_authority,
)
from ...scores.sofa2_aggregate import SOFA2_COMPONENT_NAMES

_SELECTION_SYSTEM = (
    "You are the data-foundation step of an ICU research agent. You are given "
    "a research question and a catalog of the concepts that are actually "
    "available in the user's prepared data. Your job is to SELECT which "
    "concepts the analysis will need — covering BOTH the cohort definition "
    "(inclusion/exclusion, e.g. concepts needed to require adults, a first "
    "ICU stay, a minimum length of stay) AND the statistical analysis "
    "(exposure, outcome, and a defensible set of adjustment covariates). "
    "Select only concepts that appear in the catalog. Be parsimonious: do not "
    "request every concept, but do not omit the outcome, the demographics "
    "needed for the cohort, or any concept your stated inclusion/exclusion "
    "criteria depend on. Reply with a single JSON object and nothing else."
)


ConceptSelectionAuthority = Literal["agent_selectable", "host_exact"]
_CONCEPT_SELECTION_AUTHORITIES = frozenset({"agent_selectable", "host_exact"})
SelectionOutcome = Literal[
    "concept_selection_invalid_json", "concept_selection_invalid_shape", "concept_selection_empty",
]


class _SelectionResponseError(ValueError):
    def __init__(self, outcome: SelectionOutcome, message: str) -> None:
        super().__init__(message)
        self.outcome = outcome


@dataclass(frozen=True)
class ConceptSelectionFailure:
    attempt_count: int
    provider_outcome: SelectionOutcome


def _extract_json(raw: str) -> Optional[dict]:
    """Tolerant JSON extraction (fenced block or first {...} object).

    Thin wrapper over :func:`..canonical_json.extract_json_object` — the
    canonical owner of fence-stripping/balanced-scan semantics.  Kept under
    the local name so existing callers and tests keep working.
    """
    return _extract_json_object(raw)


def _canonicalize_catalog_selection(
    values: Sequence[object], catalog: AvailableCatalog
) -> List[str]:
    """Bind model-returned concept ids to the catalog's canonical spelling.

    Concept ids are host-owned identifiers. A model may return a clinically
    conventional spelling such as ``pH`` even though the catalog exposes
    ``ph``. Accept an unambiguous case-only variant, while preserving unknown
    or ambiguous values so the coverage owner can still fail closed.
    """

    exact = {concept.concept_id for concept in catalog.concepts}
    folded: Dict[str, List[str]] = {}
    for concept_id in exact:
        folded.setdefault(concept_id.casefold(), []).append(concept_id)
    canonical: List[str] = []
    for raw in values:
        value = str(raw).strip()
        if not value:
            continue
        matches = folded.get(value.casefold(), [])
        resolved = value if value in exact or len(matches) != 1 else matches[0]
        if resolved not in canonical:
            canonical.append(resolved)
    return canonical


@dataclass
class ConceptSelection:
    """The agent's chosen concepts + its intended cohort, plus the verdict."""

    selected_concepts: List[str]
    inclusion_exclusion: List[str] = field(default_factory=list)
    rationale: str = ""
    coverage: Optional[CoverageReport] = None
    raw_response: str = ""
    selection_error: str = ""
    selection_authority: ConceptSelectionAuthority = "agent_selectable"
    failure: ConceptSelectionFailure | None = None

    @property
    def selection_succeeded(self) -> bool:
        """Whether the model returned a parseable selection contract."""
        return not self.selection_error

    def to_dict(self) -> Dict[str, Any]:
        return {
            "selected_concepts": list(self.selected_concepts),
            "inclusion_exclusion": list(self.inclusion_exclusion),
            "rationale": self.rationale,
            "coverage": self.coverage.to_dict() if self.coverage else None,
            "selection_succeeded": self.selection_succeeded,
            "selection_error": self.selection_error or None,
            "selection_authority": self.selection_authority,
        }


class DataFoundationAgent:
    """LLM-driven concept selection over an available-data catalog."""

    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    def select_concepts(
        self,
        *,
        question: str,
        catalog: AvailableCatalog,
        target_outcome: Optional[str] = None,
        planning_context: str = "",
        retry: bool = False,
    ) -> ConceptSelection:
        # Only the SOFA-2 components carry the per-window receipts that the
        # signed trajectory owner counts; the aggregate and its receipt or
        # sensitivity variants share the prefix but not the receipts.
        offered = set(catalog.ids())
        capability = longitudinal_capability_note(
            concept for concept in SOFA2_COMPONENT_NAMES if concept in offered
        )
        user = (
            f"RESEARCH QUESTION:\n{question}\n\n"
            + (
                f"TARGET OUTCOME concept: {target_outcome}\n\n"
                if target_outcome
                else ""
            )
            + (f"PLAN REVISION CONTEXT (not execution authority):\n{planning_context}\n\n"
               if planning_context else "")
            + catalog.render_for_prompt()
            + (f"\n\n{capability}" if capability else "")
            + '\n\nReturn JSON: {"selected_concepts": [concept_id, ...], '
            '"inclusion_exclusion": ["plain-text criterion", ...], '
            '"rationale": "why these concepts"}. '
            "selected_concepts MUST be a subset of the catalog above."
        )
        def parse(raw: str) -> ConceptSelection:
            return self._parse_selection(raw, catalog)

        try:
            with automatic_retry_scope(disabled=not retry):
                return call_llm_with_structured_retry(
                    self.llm,
                    [LLMMessage(role="system", content=_SELECTION_SYSTEM),
                     LLMMessage(role="user", content=user)],
                    parse,
                    role="data_foundation",
                    temperature=0.1,
                    include_failed_response_on_retry=False,
                    retryable_parse_error=lambda exc: isinstance(exc, _SelectionResponseError),
                )
        except StructuredResponseFailure as exc:
            failure = exc.__cause__
            if not isinstance(failure, _SelectionResponseError):
                raise
            return ConceptSelection(
                selected_concepts=[], coverage=assess_coverage([], catalog),
                selection_error=str(failure),
                failure=ConceptSelectionFailure(len(exc.attempts), failure.outcome),
            )

    @staticmethod
    def _parse_selection(raw: str, catalog: AvailableCatalog) -> ConceptSelection:
        data = _extract_json(raw)
        if not isinstance(data, dict):
            raise _SelectionResponseError(
                "concept_selection_invalid_json",
                "Concept selection response was not a parseable JSON object.",
            )
        raw_selected = data.get("selected_concepts")
        if not isinstance(raw_selected, list) or any(not isinstance(value, str) for value in raw_selected):
            raise _SelectionResponseError(
                "concept_selection_invalid_shape",
                "Concept selection JSON must contain a selected_concepts list of catalog IDs.",
            )
        selected = _canonicalize_catalog_selection(raw_selected, catalog)
        if not selected:
            raise _SelectionResponseError(
                "concept_selection_empty", "Select at least one applicable concept from the catalog.",
            )
        raw_inclusion = data.get("inclusion_exclusion") or []
        if not isinstance(raw_inclusion, list):
            raise _SelectionResponseError(
                "concept_selection_invalid_shape", "Concept selection inclusion_exclusion must be a list.",
            )
        incl = [str(x) for x in raw_inclusion if str(x).strip()]
        rationale = str(data.get("rationale") or "")
        coverage = assess_coverage(selected, catalog)
        return ConceptSelection(
            selected_concepts=selected,
            inclusion_exclusion=incl,
            rationale=rationale,
            coverage=coverage,
            raw_response=raw if isinstance(raw, str) else "",
        )


@dataclass
class AcquisitionResult:
    """Outcome of acquiring a question's universe from a user's export."""

    universe_path: Optional[Path]
    provenance_path: Optional[Path]
    selection: ConceptSelection
    materialized_concepts: List[str]
    coverage: CoverageReport
    blocked: bool = False
    note: str = ""
    #: Stable machine reason for ``blocked`` (empty when not blocked).  The
    #: prose in ``note`` is for the host log; a browser projection carries only
    #: this code and ``missing_concepts`` so the user learns *which* concept the
    #: export lacks without the projection widening to free text.
    blocked_reason_code: str = ""
    missing_concepts: Tuple[str, ...] = ()
    # Token usage + estimated USD of the concept-SELECTION LLM call. The
    # selection runs as a pre-sandbox data-foundation stage (like extraction,
    # it needs data access), so its cost is recorded here rather than in the
    # in-sandbox analysis run's cost_summary.json.
    selection_usage: Optional[Dict[str, int]] = None
    selection_cost_usd: Optional[float] = None
    selection_model: Optional[str] = None
    cohort_authority_path: Optional[Path] = None
    cohort_authority_ref: Optional[MaterializedCohortAuthorityRef] = None
    trajectory_path: Optional[Path] = None
    trajectory_provenance_path: Optional[Path] = None
    trajectory_authority_path: Optional[Path] = None
    trajectory_authority_ref: Optional[MaterializedTrajectoryAuthorityRef] = None
    endpoint: Optional[EndpointSpec] = None
    analysis_columns: Dict[str, str] = field(default_factory=dict)
    materialized_columns: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if (self.cohort_authority_path is None) != (self.cohort_authority_ref is None):
            raise MaterializedMetadataError(
                "cohort authority path and reference must be present together"
            )
        if (self.trajectory_path is None) != (self.trajectory_provenance_path is None):
            raise MaterializedTrajectoryError(
                "trajectory path and provenance must be present together"
            )
        if (self.trajectory_authority_path is None) != (
            self.trajectory_authority_ref is None
        ):
            raise MaterializedTrajectoryError(
                "trajectory authority path and reference must be present together"
            )
        if self.trajectory_authority_ref is not None and self.trajectory_path is None:
            raise MaterializedTrajectoryError(
                "trajectory authority requires the selected trajectory artifact"
            )

    def to_dict(self) -> Dict[str, Any]:
        payload = {
            "universe_path": str(self.universe_path) if self.universe_path else None,
            "provenance_path": (
                str(self.provenance_path) if self.provenance_path else None
            ),
            "selection": self.selection.to_dict(),
            "materialized_concepts": list(self.materialized_concepts),
            "coverage": self.coverage.to_dict(),
            "blocked": self.blocked,
            "note": self.note,
            "selection_usage": self.selection_usage,
            "selection_cost_usd": self.selection_cost_usd,
            "selection_model": self.selection_model,
            "endpoint": (
                self.endpoint.model_dump(mode="json")
                if self.endpoint is not None
                else None
            ),
            "analysis_columns": dict(self.analysis_columns),
            "materialized_columns": list(self.materialized_columns),
        }
        if (self.cohort_authority_path is None) != (self.cohort_authority_ref is None):
            raise MaterializedMetadataError(
                "cohort authority path and reference must be present together"
            )
        if self.cohort_authority_path is not None:
            payload["cohort_authority_path"] = str(self.cohort_authority_path)
            payload["cohort_authority_ref"] = self.cohort_authority_ref.to_dict()
        if self.trajectory_path is not None:
            payload["trajectory_path"] = str(self.trajectory_path)
            payload["trajectory_provenance_path"] = str(self.trajectory_provenance_path)
        if self.trajectory_authority_path is not None:
            payload["trajectory_authority_path"] = str(self.trajectory_authority_path)
            payload["trajectory_authority_ref"] = (
                self.trajectory_authority_ref.to_dict()
            )
        return payload


def _selection_cost(llm: LLMClient) -> tuple:
    """Best-effort (usage, estimated_usd, model) for the last selection call."""
    usage = getattr(llm, "last_usage", None)
    # OpenAIClient stores the model id privately as ``_model``; accept either.
    model = getattr(llm, "model", None) or getattr(llm, "_model", None)
    cost: Optional[float] = None
    if isinstance(usage, dict) and model:
        try:
            from ..providers.cost import CostMeter

            cost = CostMeter().estimate_cost(
                str(model),
                int(usage.get("prompt_tokens", 0) or 0),
                int(usage.get("completion_tokens", 0) or 0),
            )
        except Exception:
            cost = None
    return (
        usage if isinstance(usage, dict) else None,
        cost,
        str(model) if model else None,
    )


def acquire_universe_for_question(
    *,
    export_dir: Union[str, Path],
    question: str,
    llm: LLMClient,
    output_dir: Union[str, Path],
    stem: str = "universe",
    target_outcome: Optional[str],
    target_outcome_aggregation: Optional[str] = None,
    primary_exposure_concept: Optional[str] = None,
    outcome_concepts: Sequence[str],
    required_feature_concepts: Sequence[str] = (),
    static_concepts: Sequence[str] = (),
    allowed_modules: Sequence[str] = (),
    concept_selection_authority: ConceptSelectionAuthority = "agent_selectable",
    cohort_window: tuple = (0.0, 24.0),
    database: str = "miiv",
    require_outcome: bool = True,
    emit_trajectory: bool = True,
    trajectory_window: Optional[tuple] = None,
    patient_grouping: Optional[PatientGroupingBinding] = None,
    host_derivations: Sequence[str] = (),
    first_icu_stay: Optional[FirstIcuStayBinding] = None,
    first_icu_stay_per_hospitalization: Optional[FirstIcuStayPerHospitalizationBinding] = None,
    first_observed_icu_coordinate: Optional[FirstObservedIcuCoordinate] = None,
    event_onset_windows: Optional[Mapping[str, Tuple[float, float]]] = None,
    source_time_axis=None,
    retry_concept_selection: bool = False,
) -> AcquisitionResult:
    """Agent selects concepts, we check coverage, then materialise the universe.

    The materialised table is the WIDE universe (no question-specific 纳排 —
    the agent applies inclusion/exclusion in-sandbox); it carries the
    agent-selected feature concepts plus the explicitly declared outcome and
    static concepts. When the user's data does not cover the selection, the
    coverage report's advice tells them what to re-extract; we still
    materialise the available subset so our own (full-export) experiments
    proceed, and flag ``blocked`` only if the outcome itself is missing.
    """
    from ..cohort.materializer import materialize_to_parquet
    from ..contracts.host_derivations import host_derivation, host_derivation_producing

    if first_observed_icu_coordinate is not None and (
        not isinstance(first_observed_icu_coordinate, FirstObservedIcuCoordinate)
        or concept_selection_authority != "host_exact"
        or first_icu_stay is not None
        or first_icu_stay_per_hospitalization is not None
        or patient_grouping is not None
    ):
        raise MaterializedMetadataError(
            "first observed ICU requires exact host concept selection and an unconflicted stay identity"
        )

    # A declared cross-concept reading can arrive in any concept slot: to the
    # design it IS a variable, so the planner names it like one.  It is not
    # extractable, so route it to the derivation request instead of the concept
    # loader, which would correctly report it unavailable.
    requested_derivations: List[str] = list(host_derivations)

    def _route_host_derivations(names: Sequence[str]) -> List[str]:
        kept: List[str] = []
        for name in names:
            declared = host_derivation_producing(name)
            if declared is None:
                kept.append(str(name))
                continue
            if declared[0].derivation_id not in requested_derivations:
                requested_derivations.append(declared[0].derivation_id)
        return kept

    static_concepts = _route_host_derivations(static_concepts)
    required_feature_concepts = _route_host_derivations(required_feature_concepts)

    catalog = build_available_catalog(export_dir)
    normalized_modules = {
        str(module).strip().lower()
        for module in allowed_modules
        if isinstance(module, str) and str(module).strip()
    }
    if normalized_modules:
        catalog = AvailableCatalog(
            source=catalog.source,
            concepts=[
                concept
                for concept in catalog.concepts
                if Path(concept.file_name).stem.lower() in normalized_modules
            ],
            enrichment_degraded=catalog.enrichment_degraded,
        )
    if concept_selection_authority not in _CONCEPT_SELECTION_AUTHORITIES:
        raise ValueError(
            "concept_selection_authority must be agent_selectable or host_exact"
        )
    if concept_selection_authority == "host_exact":
        # The caller has already compiled the exact exposure, outcome,
        # adjustment, sensitivity, and structured cohort requirements.  Do not
        # let a second model call silently widen that scientific universe.
        selected = list(
            dict.fromkeys(
                [
                    *static_concepts,
                    *required_feature_concepts,
                    *outcome_concepts,
                ]
            )
        )
        selection = ConceptSelection(
            selected_concepts=selected,
            rationale=(
                "Host-compiled from the exact configured concept authority."
            ),
            coverage=assess_coverage(selected, catalog),
            selection_authority="host_exact",
        )
        sel_usage = None
        sel_cost = None
        sel_model = None
    else:
        selection = DataFoundationAgent(llm).select_concepts(
            question=question, catalog=catalog, target_outcome=target_outcome,
            retry=retry_concept_selection,
        )
        sel_usage, sel_cost, sel_model = _selection_cost(llm)
    coverage = selection.coverage
    if first_observed_icu_coordinate is not None:
        # This path must not silently discard required static or derivation
        # inputs when a typed export lacks them. Coverage is checked before
        # materialization; the Web host still separately authorizes all I/O.
        exact_inputs = list(dict.fromkeys([
            *static_concepts, *required_feature_concepts, *outcome_concepts,
            *(source for name in requested_derivations
              for source in host_derivation(name).source_concepts),
        ]))
        exact_coverage = assess_coverage(exact_inputs, catalog)
        if not exact_coverage.sufficient:
            return AcquisitionResult(
                universe_path=None, provenance_path=None, selection=selection,
                materialized_concepts=[], coverage=exact_coverage, blocked=True,
                blocked_reason_code="required_concepts_unavailable",
                missing_concepts=tuple(exact_coverage.missing),
                note=f"Required host-exact inputs are unavailable: {list(exact_coverage.missing)}",
                selection_usage=sel_usage, selection_cost_usd=sel_cost, selection_model=sel_model,
            )
    if not selection.selection_succeeded:
        return AcquisitionResult(
            universe_path=None,
            provenance_path=None,
            selection=selection,
            materialized_concepts=[],
            coverage=coverage,
            blocked=True,
            blocked_reason_code="concept_selection_failed",
            note=(
                "Concept selection failed before data materialization: "
                f"{selection.selection_error}"
            ),
            selection_usage=sel_usage,
            selection_cost_usd=sel_cost,
            selection_model=sel_model,
        )

    # Only the available, resolved concepts can be materialised as features;
    # outcome + demographics are passed via the dedicated args below.
    available_selected = [
        c for c in selection.selected_concepts if c in coverage.available
    ]
    feature_concepts = _route_host_derivations(
        [
            c
            for c in available_selected
            if c not in set(outcome_concepts) | set(static_concepts)
        ]
    )
    required_feature_coverage = assess_coverage(
        list(required_feature_concepts), catalog
    )
    if required_feature_concepts and not required_feature_coverage.sufficient:
        return AcquisitionResult(
            universe_path=None,
            provenance_path=None,
            selection=selection,
            materialized_concepts=[],
            coverage=coverage,
            blocked=True,
            blocked_reason_code="required_concepts_unavailable",
            missing_concepts=tuple(required_feature_coverage.missing),
            note=(
                "Required analysis concepts are not available in the prepared "
                f"export: {list(required_feature_coverage.missing)}"
            ),
            selection_usage=sel_usage,
            selection_cost_usd=sel_cost,
            selection_model=sel_model,
        )
    feature_concepts = list(
        dict.fromkeys(
            [
                *feature_concepts,
                *[
                    concept
                    for concept in required_feature_concepts
                    if concept not in set(outcome_concepts) | set(static_concepts)
                ],
            ]
        )
    )
    typed_catalog = any(item.typed_metadata for item in catalog.concepts)
    catalog_by_id = {item.concept_id: item for item in catalog.concepts}
    event_status_feature_concepts = [
        concept
        for concept in feature_concepts
        if catalog_by_id.get(concept) is not None
        and catalog_by_id[concept].column_role == "event_status"
    ]
    positive_only_event_concepts = (
        [] if typed_catalog else event_status_feature_concepts
    )
    if typed_catalog:
        static_coverage = assess_coverage(list(static_concepts), catalog)
        effective_static_concepts = [
            concept
            for concept in static_concepts
            if concept in static_coverage.available
        ]
    else:
        effective_static_concepts = list(static_concepts)

    # Hard block only when the outcome itself cannot be sourced — every other
    # gap is advisory (re-extract) and we proceed on what is present.
    #
    # ``require_outcome`` asserts that this study *has* an outcome, so an empty
    # ``outcome_concepts`` cannot satisfy it.  ``assess_coverage`` derives
    # ``missing`` from ``requested``, so a request that names nothing has an
    # empty ``missing`` list and reads ``sufficient`` — the same shape as a
    # fully covered one.  Naming no outcome is not the same as needing none.
    outcome_ok = (
        bool(outcome_concepts)
        and assess_coverage(list(outcome_concepts), catalog).sufficient
    )
    if require_outcome and not outcome_ok:
        return AcquisitionResult(
            universe_path=None,
            provenance_path=None,
            selection=selection,
            materialized_concepts=[],
            coverage=coverage,
            blocked=True,
            blocked_reason_code=(
                "outcome_concept_undeclared"
                if not outcome_concepts
                else "outcome_concept_unavailable"
            ),
            missing_concepts=tuple(
                assess_coverage(list(outcome_concepts), catalog).missing
                if outcome_concepts
                else ()
            ),
            note=(
                "This study requires an outcome but named no outcome concept; "
                "cannot build the cohort."
                if not outcome_concepts
                else (
                    f"Target outcome {list(outcome_concepts)} is not in the "
                    "provided data; cannot build the cohort. Re-extract the "
                    "outcome concept."
                )
            ),
            selection_usage=sel_usage,
            selection_cost_usd=sel_cost,
            selection_model=sel_model,
        )

    identity_kwargs = (
        patient_grouping.materializer_kwargs()
        if patient_grouping is not None
        else {}
    )
    # A host-verified first-stay restriction applies to the universe itself, so
    # the analysis cohort and any trajectory cut from it inherit it.
    if first_icu_stay is not None:
        identity_kwargs = {**identity_kwargs, **first_icu_stay.materializer_kwargs()}
    if first_icu_stay_per_hospitalization is not None:
        if first_icu_stay is not None:
            raise MaterializedMetadataError("patient-first and hospital-first restrictions cannot be combined")
        identity_kwargs = {**identity_kwargs, **first_icu_stay_per_hospitalization.materializer_kwargs()}
    # A longitudinal artifact must not silently widen the user-reviewed
    # materialization window.  Callers that need a different trajectory span
    # must declare it explicitly.
    effective_trajectory_window = (
        cohort_window if trajectory_window is None else trajectory_window
    )
    # This coordinate is only an input to materialization; it is not an
    # approval. The Web host must verify the consumed preparation grant and
    # separately authorize the complete research execution before calling us.
    with ExitStack() as stack:
        first_observed_kwargs: dict[str, Any] = {}
        if first_observed_icu_coordinate is not None:
            from ..intake.export_package import open_export_package
            package = stack.enter_context(open_export_package(export_dir))
            first_observed_kwargs = {
                "source_package": package,
                "first_observed_icu_coordinate": first_observed_icu_coordinate,
            }
        paths = materialize_to_parquet(
            output_dir=output_dir,
            stem=stem,
            feature_concepts=feature_concepts,
            database=database,
            data_path=str(export_dir),
            outcome_concepts=list(outcome_concepts),
            static_concepts=effective_static_concepts,
            positive_only_event_concepts=positive_only_event_concepts,
            cohort_window=cohort_window,
            # no cohort_definition => wide universe; agent does 纳排 in-sandbox
            # Also emit the long-format trajectory for the analysis concepts so the
            # agent can build threshold-crossing onsets / incident-after-exposure
            # endpoints / landmark designs the wide summary cannot express. Written
            # as <stem>_trajectory.parquet next to the universe; the runner
            # auto-discovers it and exposes TRAJECTORY_PARQUET.
            emit_trajectory=emit_trajectory,
            trajectory_concepts=[*feature_concepts, *outcome_concepts],
            trajectory_window=effective_trajectory_window,
            # Fresh concept extraction applies dictionary bounds before
            # aggregation. Legacy export packages predate typed sidecars, so the
            # formal pipeline applies the same canonical bounds here and records
            # every excluded source value in materialization provenance.
            bounds_violation_policy="exclude_with_receipt",
            # Declared cross-concept readings the plan asked for.  They are named,
            # not inferred: a column whose value depends on several concepts at
            # once must be requested by the design that will use it.
            host_derivations=list(dict.fromkeys(requested_derivations)),
            # A design that times an event past the cohort window (a treatment
            # start inside a grace period) names the window its onset is read over.
            event_onset_windows=event_onset_windows,
            **({"source_time_axis": source_time_axis} if source_time_axis is not None else {}),
            **({"last_value_concepts": [target_outcome]} if target_outcome_aggregation == "last" else {}),
            **identity_kwargs,
            **first_observed_kwargs,
        )
    try:
        materialized_provenance = json.loads(
            Path(paths["provenance"]).read_text(encoding="utf-8")
        )
    except (KeyError, OSError, UnicodeDecodeError, json.JSONDecodeError):
        materialized_provenance = {}
    materialized_columns = {
        str(column)
        for column in materialized_provenance.get("columns", [])
        if isinstance(column, str) and column
    }
    analysis_columns: Dict[str, str] = {}
    for concept in [*outcome_concepts, *effective_static_concepts]:
        if concept in materialized_columns:
            analysis_columns[concept] = concept
    # Typed exports already carry the event-status semantics used by the
    # materializer, so they do not need the legacy ``positive_only`` hint.
    # They still need the same public analysis-column projection after
    # materialization; otherwise a valid event-status exposure is silently
    # treated as an unaggregated repeated measure and Web planning stops.
    stay_level_concepts = materialized_provenance.get("stay_level_concepts")
    if isinstance(stay_level_concepts, dict):
        for concept, record in stay_level_concepts.items():
            if record.get("source") == "stay_level_value" and concept in materialized_columns:
                analysis_columns[concept] = concept
    for concept in event_status_feature_concepts:
        canonical_event_column = f"{concept}_max"
        if canonical_event_column in materialized_columns:
            # All positive-only summaries encode the same stay-level 0/1 event
            # status after owner normalization. ``_max`` is the stable public
            # coordinate, not a newly inferred scientific aggregation.
            analysis_columns[concept] = canonical_event_column
        elif (
            isinstance(stay_level_concepts, dict)
            and concept in stay_level_concepts
            and concept in materialized_columns
        ):
            # An event the export records at stay level is materialized as
            # its whole-stay status, as an outcome is: the bare column.
            analysis_columns[concept] = concept
    # A declared host derivation publishes cohort columns that are not concept
    # projections, so they need their own public coordinate.  The column name
    # IS the analysis coordinate: there is no aggregation left to choose, the
    # derivation already summarized its window.
    for derivation_id in dict.fromkeys(requested_derivations):
        for output in host_derivation(derivation_id).outputs:
            # The receipts travel in the artifact for audit; only the declared
            # design variables become public analysis coordinates.
            if output.selectable and output.column in materialized_columns:
                analysis_columns[output.column] = output.column

    from .catalog import catalog_endpoint

    endpoint: Optional[EndpointSpec] = None
    target_catalog = catalog_by_id.get(str(target_outcome or ""))
    if target_outcome and target_outcome_aggregation:
        # This is the materializer's explicit projection vocabulary, selected
        # by the reviewed question; it is not inferred from a suffix or dtype.
        from ..cohort.materializer import summary_column_name

        try:
            selected_column = summary_column_name(target_outcome, target_outcome_aggregation)
        except ValueError as exc:
            raise MaterializedMetadataError(
                "The requested summary statistic is not one the host materializes "
                "(max, min, mean, first, last). [windowed_summary_statistic_unsupported]"
            ) from exc
        if selected_column not in materialized_columns:
            raise MaterializedMetadataError(
                "The summary column is not in the prepared data: " + selected_column
                + " [windowed_summary_column_unavailable]"
            )
        analysis_columns[target_outcome] = selected_column
    target_column = analysis_columns.get(str(target_outcome or ""))
    if (
        target_catalog is not None
        and target_column is not None
    ):
        endpoint = catalog_endpoint(
            target_catalog, column=target_column, aggregation=target_outcome_aggregation,
        )
    if primary_exposure_concept and primary_exposure_concept not in analysis_columns:
        # Continuous/repeated concepts require a user- or protocol-selected
        # aggregation.  Do not silently choose first/max/mean here.
        analysis_columns.pop(primary_exposure_concept, None)
    verified_authority = load_verified_materialized_cohort_authority(
        Path(paths["parquet"])
    )
    if "cohort_authority" in paths and verified_authority is None:
        raise MaterializedMetadataError(
            "typed materializer declared an authority but acquisition could not "
            "verify it"
        )
    trajectory_path = Path(paths["trajectory"]) if "trajectory" in paths else None
    typed_trajectory_declared = "trajectory_authority" in paths
    verified_trajectory = (
        load_verified_materialized_trajectory_authority(
            trajectory_path,
            expected_universe_authority=(
                verified_authority.reference if verified_authority is not None else None
            ),
        )
        if trajectory_path is not None and typed_trajectory_declared
        else None
    )
    if typed_trajectory_declared and verified_trajectory is None:
        raise MaterializedTrajectoryError(
            "typed materializer declared a trajectory authority but acquisition "
            "could not verify it"
        )
    if (
        verified_authority is not None
        and trajectory_path is not None
        and (verified_trajectory is None)
    ):
        raise MaterializedTrajectoryError(
            "typed acquisition trajectory is missing its sealed authority"
        )
    note = ""
    if not coverage.sufficient:
        note = (
            "Some selected concepts are not in the provided data; "
            "proceeding on the available subset. Advice: " + " ".join(coverage.advice)
        )
    return AcquisitionResult(
        universe_path=Path(paths["parquet"]),
        provenance_path=Path(paths["provenance"]),
        cohort_authority_path=(
            Path(paths["parquet"]).parent / verified_authority.reference.file
            if verified_authority is not None
            else None
        ),
        cohort_authority_ref=(
            verified_authority.reference if verified_authority is not None else None
        ),
        trajectory_path=trajectory_path,
        trajectory_provenance_path=(
            Path(paths["trajectory_provenance"])
            if trajectory_path is not None
            else None
        ),
        trajectory_authority_path=(
            trajectory_path.parent / verified_trajectory.reference.file
            if verified_trajectory is not None and trajectory_path is not None
            else None
        ),
        trajectory_authority_ref=(
            verified_trajectory.reference if verified_trajectory is not None else None
        ),
        selection=selection,
        materialized_concepts=feature_concepts,
        coverage=coverage,
        blocked=False,
        note=note,
        selection_usage=sel_usage,
        selection_cost_usd=sel_cost,
        selection_model=sel_model,
        endpoint=endpoint,
        analysis_columns=analysis_columns,
        materialized_columns=tuple(sorted(materialized_columns)),
    )
