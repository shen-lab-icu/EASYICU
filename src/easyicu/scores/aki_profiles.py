"""Versioned public-reference and source-native AKI phenotype profiles.

Current renal exports use a pinned MIT-LCP semantic reference port alongside
an explicitly selected database-maintainer or study-author profile.  The
historical EasyICU strict phenotype remains callable for sealed-release
reproduction and evidence-quality receipts, but is not emitted as the current
disease definition.  A source-native profile never replaces reference columns
and never silently turns an unavailable implementation into an EasyICU-defined
AKI stage.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import resources
import json
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Optional

import numpy as np
import pandas as pd

from ..utils.thresholds import ge, gt, le, lt

from .kdigo_aki import (
    KDIGOComponentSchemaError,
    KDIGOComponentSources,
    kdigo_component_sources_for_path,
    detect_id_col,
    detect_time_col,
    detect_value_col,
    resolve_time_unit,
    strict_numeric_component,
    kdigo_creatinine,
    kdigo_stages,
    kdigo_uo,
)


_REGISTRY_FILE = "aki-profile-registry.json"
_PROFILE_PREFIX = "aki_source_native"
_REFERENCE_PROFILE_ID = "MIT_LCP_KDIGO_REFERENCE_PORT_V1"

RENAL_AKI_BUNDLE_OUTPUTS = (
    "aki_reference",
    "aki_stage_reference",
    "aki_severe_reference",
    "aki_stage_creat_reference",
    "aki_stage_uo_reference",
    "aki_stage_rrt_reference",
    "aki_stage_reference_smoothed_6h",
    "aki_reference_profile",
    "aki_reference_status",
    "aki_reference_authority",
    "aki_reference_reliability_grade",
    "aki_reference_fidelity",
    "aki_reference_rrt_scope",
    "aki_reference_uses_future",
    "aki_source_native",
    "aki_stage_source_native",
    "aki_severe_source_native",
    "aki_stage_creat_source_native",
    "aki_stage_uo_source_native",
    "aki_stage_crrt_source_native",
    "aki_stage_source_native_smoothed",
    "aki_source_native_profile",
    "aki_source_native_status",
    "aki_source_native_authority",
    "aki_source_native_reliability_grade",
    "aki_source_native_fidelity",
    "aki_source_native_ascertainment",
    "aki_source_native_reason",
    "aki_source_native_time_scale",
    "aki_source_native_uses_future",
    "kidney_observation_window_coverage",
    "creatinine_evidence_status",
    "creatinine_evidence_reason",
    "urine_evidence_status",
    "rrt_evidence_status",
    "rrt_evidence_reason",
    "creat_low_past_48hr",
    "creat_low_past_7day",
    "creat_baseline_n_48h",
    "creat_baseline_n_7d",
    "creat_baseline_source",
    "creat_pre_icu_history_observed",
    "uo_rt_6hr",
    "uo_rt_12hr",
    "uo_rt_24hr",
    "uo_rt_6hr_covered_h",
    "uo_rt_12hr_covered_h",
    "uo_rt_24hr_covered_h",
    "aki_stage_uo_reference_available_at",
)

#: Bundle outputs whose presence depends on the database's registered
#: source-native profile.  Everything else in the bundle belongs to the
#: cross-database reference layer or the evidence receipts and is published for
#: every database.
SOURCE_NATIVE_BUNDLE_OUTPUTS: tuple[str, ...] = tuple(
    column for column in RENAL_AKI_BUNDLE_OUTPUTS if "source_native" in column
)

#: Source-native outputs :func:`build_renal_aki_bundle` publishes for every
#: registered profile: the stage spine, its severity projection, and the
#: profile stamp that names the authority behind them.  A profile with no
#: official stage still publishes the spine, as an all-missing column whose
#: status and ascertainment say why.
_UNIVERSAL_SOURCE_NATIVE_OUTPUTS = frozenset(
    {
        "aki_stage_source_native",
        "aki_severe_source_native",
        "aki_source_native_profile",
        "aki_source_native_status",
        "aki_source_native_authority",
        "aki_source_native_reliability_grade",
        "aki_source_native_fidelity",
        "aki_source_native_ascertainment",
        "aki_source_native_time_scale",
        "aki_source_native_uses_future",
    }
)

#: ``profile_id -> {mode: the further source-native outputs that mode emits}``.
#: One bundle runs exactly one mode of its profile's adapter.  A column absent
#: from every mode is structurally absent for every database the profile
#: serves: the upstream implementation has no such component, so the bundle
#: must not invent an all-missing column that would read as one.  A column of
#: another mode is absent because the adapter took the other branch, which the
#: columns that mode did emit prove.  Declaring a column the adapter never
#: emits is fail-closed -- the export reports it as an unexplained gap instead
#: of silently dropping it.
_PROFILE_SOURCE_NATIVE_MODES: Mapping[str, Mapping[str, frozenset[str]]] = (
    MappingProxyType(
        {
            "MIMIC_IV_MIT_LCP_KDIGO_D20B49A7": MappingProxyType(
                {
                    # Creatinine, urine and CRRT components with a smoothed
                    # stage.
                    "components": frozenset(
                        {
                            "aki_source_native",
                            "aki_stage_creat_source_native",
                            "aki_stage_uo_source_native",
                            "aki_stage_crrt_source_native",
                            "aki_stage_source_native_smoothed",
                        }
                    ),
                    # The upstream stage needs the CRRT-mode source; without it
                    # the adapter publishes why instead of the components.
                    "crrt_source_unavailable": frozenset(
                        {"aki_source_native_reason"}
                    ),
                }
            ),
            # MIMIC-III's pinned implementation has no RRT component.
            "MIMIC_III_MIT_LCP_KDIGO_D20B49A7": MappingProxyType(
                {
                    "components": frozenset(
                        {
                            "aki_source_native",
                            "aki_stage_creat_source_native",
                            "aki_stage_uo_source_native",
                        }
                    )
                }
            ),
            # A published event annotation: one stage, no component columns.
            "HIRID_AKI_EWS_2024_BTAE212": MappingProxyType(
                {
                    "event_annotation": frozenset(
                        {"aki_source_native", "aki_source_native_reason"}
                    )
                }
            ),
            # Case-level endpoints are not broadcast onto the hourly table.
            "SICDB_NATIVE_KDIGO_AKI_168_44A27CC8": MappingProxyType(
                {
                    "case_level": frozenset(
                        {"aki_source_native", "aki_source_native_reason"}
                    )
                }
            ),
            "AUMC_LEGACY_ACUTE_RENAL_FAILURE_8906394D": MappingProxyType(
                {
                    "case_level": frozenset(
                        {"aki_source_native", "aki_source_native_reason"}
                    )
                }
            ),
            # Urine components only; the pinned maintainer tree publishes no
            # official eICU AKI stage, so there is nothing further to emit.
            "EICU_OFFICIAL_RENAL_COMPONENTS_34CECE8C": MappingProxyType(
                {"urine_components_only": frozenset()}
            ),
        }
    )
)


class AKIProfileError(ValueError):
    """Base error for an invalid source-native profile request."""


class AKIProfilePrerequisiteError(AKIProfileError):
    """Raised when an exact source-native profile lacks required inputs."""


@dataclass(frozen=True)
class AKIProfile:
    """One immutable profile definition from the packaged registry."""

    profile_id: str
    database: str
    authority_level: str
    reliability_grade: str
    fidelity: str
    output_kind: str
    recommended_role: str
    payload: Mapping[str, Any]


def load_aki_profile_registry() -> Mapping[str, Any]:
    """Return the packaged, versioned AKI profile registry."""

    resource = resources.files("easyicu.data").joinpath(_REGISTRY_FILE)
    payload = json.loads(resource.read_text(encoding="utf8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("profiles"), dict):
        raise RuntimeError("Packaged AKI profile registry is malformed")
    return payload


def list_aki_profiles(database: Optional[str] = None) -> tuple[AKIProfile, ...]:
    """List profiles, optionally restricted to a database or alias.

    An official ``*_demo`` release is a row subset of its parent database with
    the same schema, so it resolves the parent's source-native profile.  This
    mirrors the data-source owner's declared demo rule
    (:mod:`easyicu.databases.profiles`); it never invents a profile for a
    database whose parent has none.
    """

    profiles = tuple(
        _profile_from_payload(profile_id, payload)
        for profile_id, payload in load_aki_profile_registry()["profiles"].items()
    )
    if database is None:
        return profiles
    needle = _normalize_database(database)
    candidates = {needle}
    if needle.endswith("_demo"):
        candidates.add(_normalize_database(needle.removesuffix("_demo")))
    return tuple(
        profile
        for profile in profiles
        if profile.database == "all"
        or candidates
        & {
            _normalize_database(profile.database),
            *{
                _normalize_database(alias)
                for alias in profile.payload.get("aliases", [])
            },
        }
    )


def get_aki_profile(profile_id: str) -> AKIProfile:
    """Resolve one profile by its stable identifier."""

    payload = load_aki_profile_registry()["profiles"].get(profile_id)
    if payload is None:
        known = ", ".join(sorted(load_aki_profile_registry()["profiles"]))
        raise KeyError(f"Unknown AKI profile {profile_id!r}; known profiles: {known}")
    return _profile_from_payload(profile_id, payload)


def default_source_native_profile(database: str) -> AKIProfile:
    """Return the single non-harmonized profile registered for ``database``."""

    candidates = tuple(
        profile for profile in list_aki_profiles(database) if profile.database != "all"
    )
    if len(candidates) != 1:
        raise AKIProfileError(
            f"Expected one source-native profile for {database!r}, found "
            f"{[profile.profile_id for profile in candidates]!r}"
        )
    return candidates[0]


@dataclass(frozen=True, slots=True)
class RenalBundleColumnUnavailability:
    """A renal bundle column the database's profile structurally cannot publish.

    This is an owner declaration, not an observation about missing values:
    either the pinned upstream implementation has no such component, so no
    extraction of this database can produce the column, or ``source_native_mode``
    names the adapter branch this export took, which does not emit it.
    """

    concept_id: str
    database: str
    profile_id: str
    output_kind: str
    reason_code: str
    supported_databases: tuple[str, ...]
    source_native_mode: Optional[str] = None


def source_native_output_modes(profile_id: str) -> Mapping[str, frozenset[str]]:
    """Return ``{mode: optional source-native columns}`` for ``profile_id``."""

    get_aki_profile(profile_id)  # reject an unregistered identifier
    modes = _PROFILE_SOURCE_NATIVE_MODES.get(profile_id)
    if not modes:
        raise AKIProfileError(
            f"{profile_id!r} declares no source-native output set; register one "
            "beside its adapter before exporting the renal module"
        )
    return modes


def published_source_native_outputs(profile_id: str) -> frozenset[str]:
    """Return the source-native bundle columns ``profile_id`` may publish."""

    optional: frozenset[str] = frozenset().union(
        *source_native_output_modes(profile_id).values()
    )
    return frozenset(_UNIVERSAL_SOURCE_NATIVE_OUTPUTS | optional)


def source_native_mode_emitted(
    profile_id: str, columns: Iterable[str]
) -> Optional[str]:
    """Name the one declared mode ``columns`` show the adapter ran, if any.

    ``None`` when the columns carry none of the profile's optional outputs or
    fit no single mode, so a caller cannot tell which branch ran.
    """

    modes = source_native_output_modes(profile_id)
    optional = frozenset().union(*modes.values())
    emitted = optional & {str(column) for column in columns}
    if not emitted:
        return None
    matching = [name for name, outputs in modes.items() if emitted <= outputs]
    return matching[0] if len(matching) == 1 else None


def _databases_publishing(concept_id: str) -> tuple[str, ...]:
    databases = {
        _normalize_database(profile.database)
        for profile in list_aki_profiles()
        if profile.database != "all"
        and concept_id in published_source_native_outputs(profile.profile_id)
    }
    return tuple(sorted(databases))


def renal_bundle_column_unavailability(
    concept_id: str,
    database: str,
    *,
    published_columns: Optional[Iterable[str]] = None,
) -> Optional[RenalBundleColumnUnavailability]:
    """Return a receipt only for a column this database's profile cannot emit.

    ``published_columns`` are the columns the export actually carries.  With
    them, a column of another adapter mode is explained by the mode those
    columns prove ran; without them only a column no mode emits is.

    ``None`` means the absence is not explained here -- either the column is
    not part of the source-native layer, or the profile does publish it in the
    mode that ran (or the mode cannot be told) and its absence is a real
    extraction failure the caller must surface.
    """

    concept = str(concept_id).strip()
    if concept not in SOURCE_NATIVE_BUNDLE_OUTPUTS:
        return None
    try:
        profile = default_source_native_profile(database)
    except AKIProfileError:
        return None
    receipt = {
        "concept_id": concept,
        "database": _normalize_database(database),
        "profile_id": profile.profile_id,
        "output_kind": profile.output_kind,
        "supported_databases": _databases_publishing(concept),
    }
    if concept not in published_source_native_outputs(profile.profile_id):
        return RenalBundleColumnUnavailability(
            **receipt,
            reason_code="source_native_profile_publishes_no_such_component",
        )
    if concept in _UNIVERSAL_SOURCE_NATIVE_OUTPUTS or published_columns is None:
        return None
    mode = source_native_mode_emitted(profile.profile_id, published_columns)
    if mode is None or concept in source_native_output_modes(profile.profile_id)[mode]:
        return None
    return RenalBundleColumnUnavailability(
        **receipt,
        reason_code="source_native_profile_mode_emits_no_such_column",
        source_native_mode=mode,
    )


def apply_source_native_aki(
    database: str,
    **kwargs: Any,
) -> pd.DataFrame:
    """Apply the frozen source-native profile registered for ``database``.

    This convenience entry point is intentionally explicit about the requested
    database.  It does not replace :func:`kdigo_stages`, alter EasyICU's
    canonical columns, or fall back to the harmonized phenotype when the
    source-native implementation is unavailable.
    """

    profile = default_source_native_profile(database)
    return apply_aki_profile(profile.profile_id, **kwargs)


def apply_reference_aki(**kwargs: Any) -> pd.DataFrame:
    """Apply the registry-selected cross-database public reference profile."""

    profile_id = str(load_aki_profile_registry()["default_profile"])
    if profile_id != _REFERENCE_PROFILE_ID:
        raise AKIProfileError(
            "The registry default is not the supported public reference profile: "
            f"{profile_id!r}"
        )
    return apply_aki_profile(profile_id, **kwargs)


def build_renal_aki_bundle(
    database: str,
    *,
    crea_df: Optional[pd.DataFrame] = None,
    urine_df: Optional[pd.DataFrame] = None,
    weight_df: Optional[pd.DataFrame] = None,
    rrt_df: Optional[pd.DataFrame] = None,
    crrt_df: Optional[pd.DataFrame] = None,
    id_col: Optional[str] = None,
    time_col: Optional[str] = None,
    crea_col: str = "crea",
    urine_col: str = "urine",
    weight_col: str = "weight",
    urine_source_is_rate: Optional[bool] = None,
    time_unit: Optional[str] = None,
    interval: Optional[pd.Timedelta] = None,
    observation_window_coverage: Optional[Mapping[Any, str]] = None,
    rrt_source_complete: bool = False,
    native_case_labels: Optional[pd.DataFrame] = None,
    component_sources: Optional[KDIGOComponentSources] = None,
) -> pd.DataFrame:
    """Build the renal export's reference, quality, and native AKI layers.

    Future-looking case-level native profiles (AUMC and SICdb) remain in the
    explicit profile API but are not broadcast onto a dynamic hourly table.
    This prevents a first-168-hour endpoint from silently becoming an early
    predictor.  Their profile and non-embedding reason are still exported.

    ``native_case_labels`` carries SICdb's own ``KDIGO_AKI_168`` field
    (:mod:`easyicu.scores.sicdb_native_aki`): each case's stage is published
    once, on the hour its 168-hour window closes, and nowhere earlier.

    ``component_sources`` is the installation's source receipt
    (:class:`~easyicu.scores.kdigo_aki.KDIGOComponentSources`).  Extraction
    batches pass it so that evidence reasons and the source-native status
    never depend on which stays share a batch.
    """

    normalized_database = _normalize_database(database)
    # The normalized HiRID urine concept is rate × extraction-bin width,
    # whereas the other sources contain volume events. Preserve this semantic
    # distinction in the reference layer as well as the quality receipts.
    # An explicit flag remains available for deliberate historical replay.
    if urine_source_is_rate is None:
        urine_source_is_rate = normalized_database == "hirid"
    common_kwargs = {
        "crea_df": crea_df,
        "urine_df": urine_df,
        "weight_df": weight_df,
        "rrt_df": rrt_df,
        "id_col": id_col,
        "time_col": time_col,
        "crea_col": crea_col,
        "urine_col": urine_col,
        "weight_col": weight_col,
        "time_unit": time_unit,
    }
    reference = apply_reference_aki(
        **common_kwargs,
        urine_source_is_rate=urine_source_is_rate,
        interval=interval,
    )
    if rrt_df is not None and rrt_df.attrs.get("crrt_only"):
        return reference.assign(aki_reference_rrt_scope="crrt_only")
    resolved_id, resolved_time = _component_keys(
        (crea_df, urine_df, rrt_df), id_col, time_col
    )

    # Keep evidence receipts, but do not publish the historical strict disease
    # label or its assessable/non-assessable cohort split.
    quality = kdigo_stages(
        crea_df=crea_df,
        urine_df=urine_df,
        weight_df=weight_df,
        rrt_df=rrt_df,
        id_col=resolved_id,
        time_col=resolved_time,
        crea_col=crea_col,
        urine_col=urine_col,
        weight_col=weight_col,
        urine_source_is_rate=urine_source_is_rate,
        time_unit=time_unit,
        interval=interval,
        observation_window_coverage=observation_window_coverage,
        rrt_source_complete=rrt_source_complete,
        component_sources=component_sources,
    )
    quality_columns = {
        "observation_window_coverage": "kidney_observation_window_coverage",
        "creatinine_ascertainment": "creatinine_evidence_status",
        "creatinine_ascertainment_reason": "creatinine_evidence_reason",
        "urine_ascertainment": "urine_evidence_status",
        "rrt_ascertainment": "rrt_evidence_status",
        "rrt_ascertainment_reason": "rrt_evidence_reason",
        "creat_low_past_48hr": "creat_low_past_48hr",
        "creat_low_past_7day": "creat_low_past_7day",
        "creat_baseline_n_48h": "creat_baseline_n_48h",
        "creat_baseline_n_7d": "creat_baseline_n_7d",
        "creat_baseline_source": "creat_baseline_source",
        "creat_pre_icu_history_observed": "creat_pre_icu_history_observed",
        "uo_rt_6hr": "uo_rt_6hr",
        "uo_rt_12hr": "uo_rt_12hr",
        "uo_rt_24hr": "uo_rt_24hr",
        "uo_rt_6hr_covered_h": "uo_rt_6hr_covered_h",
        "uo_rt_12hr_covered_h": "uo_rt_12hr_covered_h",
        "uo_rt_24hr_covered_h": "uo_rt_24hr_covered_h",
        "aki_stage_uo_available_at": "aki_stage_uo_reference_available_at",
    }
    if quality.empty and not {resolved_id, resolved_time} <= set(quality.columns):
        # No component rows: kdigo_stages has no frame to key. The quality
        # layer adds nothing, and the bundle keeps the reference's keys.
        quality = reference[[resolved_id, resolved_time]].iloc[0:0]
    available_quality = [
        column for column in quality_columns if column in quality.columns
    ]
    result = reference.merge(
        quality[[resolved_id, resolved_time, *available_quality]].rename(
            columns=quality_columns
        ),
        on=[resolved_id, resolved_time],
        how="outer",
        validate="one_to_one",
        sort=False,
    )
    # These full-cohort evidence frames have been consumed. Keeping them in
    # local variables through the native merge and final sort doubles the
    # live working set even though only ``result`` is used from here onward.
    del reference, quality

    native_profile = default_source_native_profile(normalized_database)
    if normalized_database in {"aumc", "sic"}:
        result["aki_stage_source_native"] = pd.Series(
            pd.NA, index=result.index, dtype="Int64"
        )
        result["aki_source_native"] = pd.Series(
            pd.NA, index=result.index, dtype="boolean"
        )
        result["aki_source_native_profile"] = native_profile.profile_id
        result["aki_source_native_status"] = (
            "case_level_future_endpoint_not_embedded_in_dynamic_renal"
        )
        result["aki_source_native_authority"] = native_profile.authority_level
        result["aki_source_native_reliability_grade"] = (
            native_profile.reliability_grade
        )
        result["aki_source_native_fidelity"] = native_profile.fidelity
        result["aki_source_native_ascertainment"] = "not_embedded"
        result["aki_source_native_reason"] = (
            "source-native profile remains available through apply_aki_profile; "
            "it is not repeated across earlier hourly rows"
        )
        if (
            normalized_database == "sic"
            and native_case_labels is not None
            and not native_case_labels.empty
        ):
            result = _place_case_labels_at_window_close(
                result, native_case_labels, resolved_id, resolved_time
            )
    else:
        native_kwargs = dict(common_kwargs, component_sources=component_sources)
        if normalized_database == "miiv":
            native_kwargs["rrt_df"] = crrt_df
            if crrt_df is None:
                native = _unavailable_profile_frame(
                    crea_df,
                    urine_df,
                    rrt_df,
                    id_col=resolved_id,
                    time_col=resolved_time,
                    reason="mimic_iv_crrt_mode_source_unavailable",
                )
                native = _stamp_profile(
                    native,
                    native_profile,
                    status="not_evaluable_required_crrt_source_missing",
                    ascertainment="indeterminate",
                )
            else:
                native = apply_source_native_aki(
                    normalized_database, **native_kwargs
                )
        else:
            native = apply_source_native_aki(
                normalized_database, **native_kwargs
            )
        stamp = _native_stamp_of(native, native_profile)
        result = result.merge(
            native,
            on=[resolved_id, resolved_time],
            how="outer",
            validate="one_to_one",
            sort=False,
        )
        del native
        # The stamp describes the profile run on this installation, so every
        # row carries it.  It is assigned, never filled from a neighbouring
        # row: a forward/backward fill across the outer-joined keys carried
        # one stay's status onto another and made it depend on which stays
        # shared a batch (delta7k NB-AKI-STATUS, ruled B 2026-11-06).
        for column, value in stamp.items():
            result[column] = value

    result["aki_source_native_time_scale"] = native_profile.output_kind
    result["aki_source_native_uses_future"] = bool(
        native_profile.payload["uses_future_information"]
    )
    if "aki_stage_source_native" not in result:
        result["aki_stage_source_native"] = pd.Series(
            pd.NA, index=result.index, dtype="Int64"
        )
    native_stage = result["aki_stage_source_native"].astype("Int64")
    result["aki_severe_source_native"] = (
        native_stage.ge(2).where(native_stage.notna()).astype("boolean")
    )
    # The declared output set is load-bearing: the export explains a missing
    # source-native column to the user from it.  Fail here rather than let an
    # adapter publish a column the declaration does not cover, which would make
    # that explanation silently wrong for every other database.
    published = published_source_native_outputs(native_profile.profile_id)
    undeclared = sorted(
        column
        for column in result.columns
        if column in SOURCE_NATIVE_BUNDLE_OUTPUTS and column not in published
    )
    if undeclared:
        raise AKIProfileError(
            f"{native_profile.profile_id} published undeclared source-native "
            "columns: " + ", ".join(undeclared)
        )
    # The export tells which adapter branch ran from the optional columns it
    # carries; a bundle mixing two modes would make that reading wrong.
    optional_emitted = sorted(
        column
        for column in result.columns
        if column in published and column not in _UNIVERSAL_SOURCE_NATIVE_OUTPUTS
    )
    if optional_emitted and source_native_mode_emitted(
        native_profile.profile_id, optional_emitted
    ) is None:
        raise AKIProfileError(
            f"{native_profile.profile_id} published source-native columns that "
            "fit no single declared mode: " + ", ".join(optional_emitted)
        )

    # The profile adapters carry internal compatibility columns.  The renal
    # module is a versioned physical contract, so never leak those columns (or
    # the deprecated strict phenotype) into current exports.
    keep = [
        resolved_id,
        resolved_time,
        *[column for column in RENAL_AKI_BUNDLE_OUTPUTS if column in result],
    ]
    return result[keep].sort_values(
        [resolved_id, resolved_time], kind="stable", ignore_index=True,
    )


def _place_case_labels_at_window_close(
    result: pd.DataFrame,
    labels: pd.DataFrame,
    id_col: str,
    time_col: str,
) -> pd.DataFrame:
    """Publish a case-level native stage on its window-close hour only.

    Every other row keeps the not-embedded receipt; a labelled row may be a
    new hour the dynamic components never reached.
    """
    from .sicdb_native_aki import NATIVE_STAGE, WINDOW_CLOSE_HOURS

    case_id = "CaseID" if "CaseID" in labels else id_col
    placed = pd.DataFrame(
        {
            id_col: labels[case_id].to_numpy(),
            time_col: labels[WINDOW_CLOSE_HOURS].to_numpy(),
            "_native_stage": pd.array(labels[NATIVE_STAGE], dtype="Int64"),
        }
    )
    if id_col in result and pd.api.types.is_numeric_dtype(result[id_col]):
        placed[id_col] = placed[id_col].astype(result[id_col].dtype)
    if time_col in result and pd.api.types.is_numeric_dtype(result[time_col]):
        placed[time_col] = placed[time_col].astype(result[time_col].dtype)
    stamp = {
        column: result[column].iloc[0]
        for column in (
            "aki_source_native_profile",
            "aki_source_native_authority",
            "aki_source_native_reliability_grade",
            "aki_source_native_fidelity",
        )
    }
    merged = result.merge(
        placed, on=[id_col, time_col], how="outer", validate="one_to_one", sort=False
    )
    for column, value in stamp.items():
        merged[column] = value
    labelled = merged["_native_stage"].notna()
    merged["aki_stage_source_native"] = merged["_native_stage"].astype("Int64")
    merged["aki_source_native"] = (
        merged["aki_stage_source_native"].gt(0).where(labelled).astype("boolean")
    )
    merged["aki_source_native_status"] = (
        "case_level_native_field_published_at_window_close"
    )
    merged["aki_source_native_ascertainment"] = np.where(
        labelled, "native_field", "not_embedded_before_window_close"
    )
    merged["aki_source_native_reason"] = np.where(
        labelled,
        "SICdb KDIGO_AKI_168 (data_ref FieldID 3113): maximum stage over the "
        "first 168 ICU hours, published on the hour that window closes",
        "the case-level native label is published only on its window-close hour",
    )
    return merged.drop(columns="_native_stage")


#: Databases whose ``rrt`` concept maps every RRT modality the source records --
#: continuous, intermittent and peritoneal -- so a complete search that finds
#: no event is a negative.  The mappings follow the audited concept dictionary:
#: MIMIC-IV reads mimic-code ``rrt.sql`` (chartevents and procedureevents),
#: eICU its treatment and intake/output records, AmsterdamUMCdb its CVVH and
#: haemodialysis processes.  SICdb and HiRID map CRRT or haemofiltration only,
#: and MIMIC-III's CareVue era has no dialysis chart items, so an RRT-free
#: stay there may still have had intermittent dialysis and stays
#: indeterminate.
_RRT_ALL_MODALITY_DATABASES = frozenset({"miiv", "eicu", "aumc"})


def rrt_modalities_complete(database: str) -> bool:
    """Whether this database's ``rrt`` mapping covers every RRT modality."""

    family = _normalize_database(str(database or "")).removesuffix("_demo")
    return family in _RRT_ALL_MODALITY_DATABASES


def rrt_sources_resolved(data_source: Any) -> bool:
    """Whether the data source resolves every table defined for ``rrt`` on it."""

    from easyicu.resources import load_dictionary

    config = getattr(data_source, "config", None)
    resolve = getattr(data_source, "resolve_loader_from_disk", None)
    definition = load_dictionary().get("rrt")
    if config is None or resolve is None or definition is None:
        return False
    try:
        sources = definition.for_data_source(config)
    except (AttributeError, TypeError):
        return False
    tables = sorted({str(s.table) for s in sources if getattr(s, "table", None)})
    return bool(tables) and all(resolve(table) is not None for table in tables)


def rrt_source_receipt(
    database: str,
    *,
    data_path: str,
    patient_ids: Optional[list[Any]] = None,
    max_patients: Optional[int] = None,
    verbose: bool = False,
) -> bool:
    """Whether an RRT-free stay in this cohort is a searched negative.

    Active RRT is positive-event encoded, so a stay without an event is a
    negative only if every RRT modality was searched.  Three things must hold:
    the database's ``rrt`` mapping covers every modality
    (:func:`rrt_modalities_complete`); the data source resolves every table the
    concept dictionary defines for it (:func:`rrt_sources_resolved`); and the
    concept loader's availability record for ``rrt`` reports none of them
    missing.  A loaded frame alone proves nothing: the loader skips a defined
    table it cannot find or read and still returns the rest -- on the MIMIC-IV
    demo without procedureevents it loaded 8 of about 560 RRT rows and its record
    listed no missing table.  Anything less keeps the component indeterminate.
    """

    from easyicu.api import load_concepts
    from easyicu.datasource import ICUDataSource
    from easyicu.resources import load_data_sources

    if not rrt_modalities_complete(database):
        return False
    try:
        config = load_data_sources().get(database)
    except KeyError:
        return False
    if not rrt_sources_resolved(ICUDataSource(config, base_path=data_path)):
        return False

    sink: dict[str, Any] = {}
    load_concepts(
        concepts=["rrt"],
        database=database,
        data_path=data_path,
        patient_ids=patient_ids,
        max_patients=max_patients,
        verbose=verbose,
        availability_sink=sink,
    )
    record = sink.get("rrt")
    return bool(
        record is not None
        and not getattr(record, "missing_tables", ())
        and getattr(record, "reason", None) in {"mapped_present", "data_missing"}
    )


def load_native_case_labels(
    database: str,
    data_path: Any,
    *,
    patient_ids: Optional[Iterable[Any]] = None,
) -> Optional[pd.DataFrame]:
    """The database's own case-level AKI field, where the source ships one.

    Only SICdb does (``KDIGO_AKI_168``); every other database returns ``None``.
    """
    if _normalize_database(str(database or "")) != "sic" or data_path is None:
        return None
    from .sicdb_native_aki import load_sicdb_native_case_labels

    return load_sicdb_native_case_labels(data_path, patient_ids=patient_ids)


def load_renal_aki_bundle(
    database: str,
    *,
    data_path: Optional[str] = None,
    patient_ids: Optional[list[Any]] = None,
    max_patients: Optional[int] = None,
    verbose: bool = True,
    preloaded_data: Optional[Mapping[str, pd.DataFrame]] = None,
    rrt_source_complete: Optional[bool] = None,
) -> pd.DataFrame:
    """Load normalized inputs and build the current renal AKI contract.

    ``load_kdigo_aki`` remains available for historical reproduction.  New
    physical renal exports call this loader and therefore cannot silently
    inherit the deprecated strict phenotype columns.

    ``rrt_source_complete`` left as ``None`` is read from the loader's
    availability receipt for the bound source (:func:`rrt_source_receipt`);
    without a ``data_path`` there is no such receipt and the RRT component
    stays indeterminate.  A caller that holds a stronger receipt may pass an
    explicit bool.
    """

    from easyicu.api import load_concepts

    preloaded = dict(preloaded_data or {})
    aliases = {
        "kdigo_creatinine_input": ("kdigo_creatinine_input", "crea"),
        "kdigo_urine_input": ("kdigo_urine_input", "urine"),
        "weight": ("weight",),
        "acute_rrt_input": ("acute_rrt_input", "rrt"),
        "crrt_mode_input": ("crrt_mode_input", "crrt"),
    }

    def load_component(name: str) -> Optional[pd.DataFrame]:
        for alias in aliases[name]:
            frame = preloaded.get(alias)
            if isinstance(frame, pd.DataFrame):
                return frame
        try:
            frame = load_concepts(
                concepts=[name],
                database=database,
                data_path=data_path,
                patient_ids=patient_ids,
                max_patients=max_patients,
                verbose=verbose,
                r_compatible=name != "kdigo_urine_input",
            )
            if name == "kdigo_urine_input" and isinstance(frame, pd.DataFrame):
                # Keep the raw-record receipt while matching the other inputs'
                # public hourly clock. R-compatible projection drops sidecars.
                clock = detect_time_col(frame)
                if clock is not None:
                    frame = frame.rename(columns={clock: "charttime"})
        except (KeyError, FileNotFoundError, ValueError):
            if name == "crrt_mode_input":
                return None
            raise
        return frame if isinstance(frame, pd.DataFrame) else None

    crea_df = load_component("kdigo_creatinine_input")
    urine_df = load_component("kdigo_urine_input")
    weight_df = load_component("weight")
    rrt_df = load_component("acute_rrt_input")
    crrt_df = load_component("crrt_mode_input")

    def rename_value(
        frame: Optional[pd.DataFrame], source: str, target: str
    ) -> Optional[pd.DataFrame]:
        if frame is None or target in frame or source not in frame:
            return frame
        return frame.rename(columns={source: target})

    crea_df = rename_value(crea_df, "kdigo_creatinine_input", "crea")
    urine_df = rename_value(urine_df, "kdigo_urine_input", "urine")
    rrt_df = rename_value(rrt_df, "acute_rrt_input", "rrt")
    crrt_df = rename_value(crrt_df, "crrt_mode_input", "rrt")
    native_case_labels = load_native_case_labels(
        database, data_path, patient_ids=patient_ids
    )
    if rrt_source_complete is None:
        rrt_source_complete = data_path is not None and rrt_source_receipt(
            database,
            data_path=data_path,
            patient_ids=patient_ids,
            max_patients=max_patients,
            verbose=verbose,
        )

    return build_renal_aki_bundle(
        database=database,
        crea_df=crea_df,
        urine_df=urine_df,
        weight_df=weight_df,
        rrt_df=rrt_df,
        crrt_df=crrt_df,
        urine_source_is_rate=_normalize_database(database) == "hirid",
        time_unit="hours",
        interval=pd.Timedelta(hours=1),
        rrt_source_complete=rrt_source_complete,
        native_case_labels=native_case_labels,
        component_sources=kdigo_component_sources_for_path(database, data_path),
    )


def apply_aki_profile(
    profile_id: str,
    *,
    crea_df: Optional[pd.DataFrame] = None,
    urine_df: Optional[pd.DataFrame] = None,
    weight_df: Optional[pd.DataFrame] = None,
    rrt_df: Optional[pd.DataFrame] = None,
    native_endpoint_df: Optional[pd.DataFrame] = None,
    id_col: Optional[str] = None,
    time_col: Optional[str] = None,
    crea_col: str = "crea",
    urine_col: str = "urine",
    weight_col: str = "weight",
    time_unit: Optional[str] = None,
    urine_source_is_rate: bool = False,
    interval: Optional[pd.Timedelta] = None,
    observation_window_coverage: Optional[Mapping[Any, str]] = None,
    rrt_source_complete: bool = False,
    strict_prerequisites: bool = False,
    component_sources: Optional[KDIGOComponentSources] = None,
) -> pd.DataFrame:
    """Apply a frozen canonical or source-native AKI profile.

    Parameters use the normalized EasyICU component boundary.  HiRID's
    published profile additionally requires the author-produced endpoint table
    because the public HiRID 1.1.1 release does not contain all HiRID-II
    auxiliaries.  With ``strict_prerequisites=False`` that profile returns an
    explicit unavailable receipt rather than inventing an approximate stage.
    """

    profile = get_aki_profile(profile_id)
    kwargs = {
        "crea_df": crea_df,
        "urine_df": urine_df,
        "weight_df": weight_df,
        "rrt_df": rrt_df,
        "id_col": id_col,
        "time_col": time_col,
        "crea_col": crea_col,
        "urine_col": urine_col,
        "weight_col": weight_col,
        "time_unit": time_unit,
    }

    if profile_id == _REFERENCE_PROFILE_ID:
        result = _mimic_iv_profile(
            **kwargs,
            urine_source_is_rate=urine_source_is_rate,
            interval=interval,
        ).rename(
            columns={
                "aki_stage_creat": "aki_stage_creat_reference",
                "aki_stage_uo": "aki_stage_uo_reference",
                "aki_stage_crrt": "aki_stage_rrt_reference",
                "aki_stage_source_native": "aki_stage_reference",
                "aki_source_native": "aki_reference",
                "aki_stage_source_native_smoothed": (
                    "aki_stage_reference_smoothed_6h"
                ),
                "aki_source_native_ascertainment": (
                    "aki_reference_ascertainment"
                ),
            }
        )
        result["aki_severe_reference"] = result["aki_stage_reference"].ge(2)
        result["aki_reference_profile"] = profile.profile_id
        result["aki_reference_status"] = "evaluated_semantic_port"
        result["aki_reference_authority"] = profile.authority_level
        result["aki_reference_reliability_grade"] = profile.reliability_grade
        result["aki_reference_fidelity"] = profile.fidelity
        result["aki_reference_rrt_scope"] = (
            "all_active_rrt_cross_database_port"
        )
        result["aki_reference_uses_future"] = bool(
            profile.payload["uses_future_information"]
        )
        return result
    if profile_id == "EASYICU_KDIGO_STRICT_PRIOR_V1":
        result = kdigo_stages(
            crea_df=crea_df,
            urine_df=urine_df,
            weight_df=weight_df,
            rrt_df=rrt_df,
            id_col=id_col,
            time_col=time_col,
            crea_col=crea_col,
            urine_col=urine_col,
            weight_col=weight_col,
            urine_source_is_rate=urine_source_is_rate,
            time_unit=time_unit,
            interval=interval,
            observation_window_coverage=observation_window_coverage,
            rrt_source_complete=rrt_source_complete,
            component_sources=component_sources,
        )
        result = result.copy()
        result["aki_stage_canonical"] = result["aki_stage"]
        result["aki_canonical"] = result["aki"]
        result["aki_canonical_profile"] = profile.profile_id
        result["aki_canonical_status"] = "evaluated"
        result["aki_canonical_authority"] = profile.authority_level
        result["aki_canonical_reliability_grade"] = profile.reliability_grade
        result["aki_canonical_ascertainment"] = result["aki_ascertainment"]
        return result
    if profile.database == "miiv":
        result = _mimic_iv_profile(**kwargs)
    elif profile.database == "mimic":
        result = _mimic_iii_profile(**kwargs)
    elif profile.database == "sic":
        result = _sicdb_profile(**kwargs)
    elif profile.database == "aumc":
        result = _aumc_profile(**kwargs)
    elif profile.database == "eicu":
        urine_rows = urine_df is not None and not urine_df.empty
        if not urine_rows and component_sources is not None and component_sources.urine:
            # The urine source exists; these stays have no urine rows.  A
            # whole-cohort run gives such stays no component row, so neither
            # does a batch in which no stay has one.
            result = _eicu_components_frame_without_rows(
                (crea_df, rrt_df), id_col=id_col, time_col=time_col
            )
        elif not urine_rows and not strict_prerequisites:
            # The eICU component profile is a urine-output definition: a batch
            # without urine rows is not evaluable, not a failed extraction.
            result = _unavailable_profile_frame(
                crea_df,
                urine_df,
                rrt_df,
                id_col=id_col,
                time_col=time_col,
                reason="eicu_component_urine_rows_absent",
            )
            # The profile's declared mode publishes no source-native columns
            # (urine_components_only); the status stamp carries the reason.
            result = result.drop(columns=[f"{_PROFILE_PREFIX}_reason"])
            return _stamp_profile(
                result,
                profile,
                status="not_evaluable_required_source_missing",
                ascertainment="indeterminate",
            )
        else:
            result = _eicu_components_profile(**kwargs)
    elif profile.database == "hirid":
        if native_endpoint_df is None or native_endpoint_df.empty:
            if strict_prerequisites:
                raise AKIProfilePrerequisiteError(
                    "HIRID_AKI_EWS_2024_BTAE212 requires the author-produced "
                    "HiRID-II endpoint table and publication-only auxiliaries"
                )
            result = _unavailable_profile_frame(
                crea_df,
                urine_df,
                rrt_df,
                id_col=id_col,
                time_col=time_col,
                reason="required_hirid_ii_author_endpoint_unavailable",
            )
            return _stamp_profile(
                result,
                profile,
                status="not_evaluable_required_source_missing",
                ascertainment="indeterminate",
            )
        result = _hirid_author_endpoint_profile(
            native_endpoint_df, id_col=id_col, time_col=time_col
        )
    else:
        raise AKIProfileError(f"No implementation is registered for {profile_id}")

    return _stamp_profile(result, profile, status=_evaluated_status(profile))


def _native_stamp_of(native: pd.DataFrame, profile: AKIProfile) -> dict[str, str]:
    """The single profile stamp one source-native call wrote.

    One call stamps every row it returns with one value per column.  A call
    that returns no rows can only be the evaluated path (the unavailable
    receipts span every component row), whose stamp is the profile's.
    """

    expected = _profile_stamp_values(profile, status=_evaluated_status(profile))
    if native.empty:
        return expected
    stamp: dict[str, str] = {}
    for column in expected:
        values = native[column].dropna().unique() if column in native else ()
        if len(values) != 1:
            raise AKIProfileError(
                f"source-native output must carry exactly one {column} value; "
                f"found {len(values)}"
            )
        stamp[column] = values[0]
    return stamp


def _evaluated_status(profile: AKIProfile) -> str:
    """The status stamp of a profile that was evaluated on its inputs."""

    return "components_only" if profile.database == "eicu" else "evaluated"


def _profile_stamp_values(profile: AKIProfile, *, status: str) -> dict[str, str]:
    """The profile-level stamp columns :func:`_stamp_profile` writes."""

    return {
        f"{_PROFILE_PREFIX}_profile": profile.profile_id,
        f"{_PROFILE_PREFIX}_status": status,
        f"{_PROFILE_PREFIX}_authority": profile.authority_level,
        f"{_PROFILE_PREFIX}_reliability_grade": profile.reliability_grade,
        f"{_PROFILE_PREFIX}_fidelity": profile.fidelity,
    }


def compare_aki_profiles(
    canonical: pd.DataFrame,
    source_native: pd.DataFrame,
    *,
    id_col: str,
    time_col: Optional[str] = None,
) -> pd.DataFrame:
    """Build an explicit canonical-versus-native comparison table."""

    keys = [id_col] + ([time_col] if time_col is not None else [])
    canonical_stage = _first_existing(canonical, "aki_stage_canonical", "aki_stage")
    native_stage = _first_existing(
        source_native, "aki_stage_source_native", "aki_stage"
    )
    left = canonical[keys].copy()
    left["aki_stage_canonical"] = canonical[canonical_stage].astype("Int64")
    right = source_native[keys].copy()
    right["aki_stage_source_native"] = source_native[native_stage].astype("Int64")
    for column in (
        "aki_source_native_profile",
        "aki_source_native_status",
        "aki_source_native_ascertainment",
    ):
        if column in source_native:
            right[column] = source_native[column]
    result = left.merge(right, on=keys, how="outer")
    comparable = (
        result[["aki_stage_canonical", "aki_stage_source_native"]].notna().all(axis=1)
    )
    result["stage_comparable"] = comparable
    result["stage_agreement"] = pd.Series(pd.NA, index=result.index, dtype="boolean")
    result.loc[comparable, "stage_agreement"] = (
        result.loc[comparable, "aki_stage_canonical"]
        == result.loc[comparable, "aki_stage_source_native"]
    )
    result["stage_difference_native_minus_canonical"] = (
        result["aki_stage_source_native"] - result["aki_stage_canonical"]
    ).astype("Int64")
    return result


def _profile_from_payload(profile_id: str, payload: Mapping[str, Any]) -> AKIProfile:
    return AKIProfile(
        profile_id=profile_id,
        database=str(payload["database"]),
        authority_level=str(payload["authority_level"]),
        reliability_grade=str(payload["reliability_grade"]),
        fidelity=str(payload["fidelity"]),
        output_kind=str(payload["output_kind"]),
        recommended_role=str(payload["recommended_role"]),
        payload=payload,
    )


def _normalize_database(database: str) -> str:
    aliases = {
        "mimiciii": "mimic",
        "mimic_iii": "mimic",
        "mimic-iii": "mimic",
        "mimiciv": "miiv",
        "mimic_iv": "miiv",
        "mimic-iv": "miiv",
        "sicdb": "sic",
        "amsterdamumcdb": "aumc",
    }
    normalized = database.strip().lower()
    return aliases.get(normalized, normalized)


def _first_existing(frame: pd.DataFrame, *columns: str) -> str:
    for column in columns:
        if column in frame:
            return column
    raise AKIProfileError(f"None of {columns!r} exist in the supplied table")


def _stamp_profile(
    frame: pd.DataFrame,
    profile: AKIProfile,
    *,
    status: str,
    ascertainment: Optional[str] = None,
    ascertainment_column: Optional[str] = None,
) -> pd.DataFrame:
    result = frame.copy()
    if "aki_stage" in result and "aki_stage_source_native" not in result:
        result = result.rename(columns={"aki_stage": "aki_stage_source_native"})
    if "aki" in result and "aki_source_native" not in result:
        result = result.rename(columns={"aki": "aki_source_native"})
    result = result.rename(
        columns={
            "aki_stage_creat": "aki_stage_creat_source_native",
            "aki_stage_uo": "aki_stage_uo_source_native",
            "aki_stage_crrt": "aki_stage_crrt_source_native",
        }
    )
    for column, value in _profile_stamp_values(profile, status=status).items():
        result[column] = value
    if ascertainment_column and ascertainment_column in result:
        result[f"{_PROFILE_PREFIX}_ascertainment"] = result[ascertainment_column]
    elif f"{_PROFILE_PREFIX}_ascertainment" not in result:
        result[f"{_PROFILE_PREFIX}_ascertainment"] = (
            ascertainment or "observed_component_engineering_stage"
        )
    return result


def _component_keys(
    frames: tuple[Optional[pd.DataFrame], ...],
    id_col: Optional[str],
    time_col: Optional[str],
) -> tuple[str, str]:
    anchor = next(
        (
            frame
            for frame in frames
            if isinstance(frame, pd.DataFrame) and not frame.empty
        ),
        None,
    )
    if anchor is None:
        # A batch whose stays have no creatinine, urine or RRT rows has no AKI
        # evidence: its keys come from the components' schema and the profile
        # publishes no rows. Only a call without any component frame lacks
        # the prerequisite.
        anchor = next(
            (
                frame
                for frame in frames
                if isinstance(frame, pd.DataFrame) and len(frame.columns)
            ),
            None,
        )
    if anchor is None:
        raise AKIProfilePrerequisiteError(
            "At least one non-empty component is required"
        )
    resolved_id = detect_id_col(anchor, id_col)
    resolved_time = detect_time_col(anchor, time_col)
    if resolved_id is None or resolved_time is None:
        raise KDIGOComponentSchemaError(
            component="source_native_aki",
            reason_code="source_native_keys_unresolved",
            message="Could not resolve source-native AKI ID/time columns",
        )
    return resolved_id, resolved_time


def _time_hours(
    series: pd.Series, time_col: str, time_unit: Optional[str]
) -> pd.Series:
    unit = resolve_time_unit(series, time_col, time_unit)
    if unit == "datetime":
        return (series - series.min()) / pd.Timedelta(hours=1)
    if unit == "timedelta":
        return series / pd.Timedelta(hours=1)
    scale = {"seconds": 3600.0, "minutes": 60.0, "hours": 1.0}[unit]
    return pd.to_numeric(series, errors="raise").astype(float) / scale


def _native_spine(
    frames: tuple[Optional[pd.DataFrame], ...], id_col: str, time_col: str
) -> pd.DataFrame:
    keys = []
    for frame in frames:
        if frame is None or frame.empty:
            continue
        source_id = detect_id_col(frame, id_col)
        source_time = detect_time_col(frame, time_col)
        if source_id is None or source_time is None:
            continue
        keys.append(
            frame[[source_id, source_time]].rename(
                columns={source_id: id_col, source_time: time_col}
            )
        )
    if not keys:
        return pd.DataFrame(columns=[id_col, time_col])
    return (
        pd.concat(keys, ignore_index=True)
        .dropna()
        .drop_duplicates()
        .sort_values([id_col, time_col], kind="stable")
        .reset_index(drop=True)
    )


def _mimic_iv_profile(
    *,
    crea_df: Optional[pd.DataFrame],
    urine_df: Optional[pd.DataFrame],
    weight_df: Optional[pd.DataFrame],
    rrt_df: Optional[pd.DataFrame],
    id_col: Optional[str],
    time_col: Optional[str],
    crea_col: str,
    urine_col: str,
    weight_col: str,
    time_unit: Optional[str],
    urine_source_is_rate: bool = False,
    interval: Optional[pd.Timedelta] = None,
) -> pd.DataFrame:
    resolved_id, resolved_time = _component_keys(
        (crea_df, urine_df, rrt_df), id_col, time_col
    )
    spine = _native_spine((crea_df, urine_df, rrt_df), resolved_id, resolved_time)
    result = spine.copy()
    surviving_components = []
    creat = pd.DataFrame()
    if crea_df is not None and not crea_df.empty:
        creat = kdigo_creatinine(
            crea_df,
            id_col=resolved_id,
            time_col=resolved_time,
            value_col=crea_col,
            time_unit=time_unit,
        )
    if not creat.empty:
        surviving_components.append(creat)
        result = result.merge(
            creat[[resolved_id, resolved_time, "aki_stage_creat"]],
            on=[resolved_id, resolved_time],
            how="left",
        )
    else:
        result["aki_stage_creat"] = pd.Series(pd.NA, index=result.index, dtype="Int64")
    uo = pd.DataFrame()
    # Stage whenever urine rows exist: a stay without weight is <NA> either
    # way, and its window receipts must not depend on whether another stay in
    # the batch has a weight.
    if urine_df is not None and not urine_df.empty:
        uo = kdigo_uo(
            urine_df,
            weight_df if isinstance(weight_df, pd.DataFrame) else pd.DataFrame(),
            id_col=resolved_id,
            time_col=resolved_time,
            urine_col=urine_col,
            weight_col=weight_col,
            time_unit=time_unit,
            source_is_rate=urine_source_is_rate,
            interval=interval,
        )
    if not uo.empty:
        # A calculation row can survive with no eligible window or weight.
        # Such a row must not renew a normal display after a rejected gap.
        surviving_components.append(uo.loc[uo["aki_stage_uo"].notna()])
        result = result.merge(
            uo[[resolved_id, resolved_time, "aki_stage_uo"]],
            on=[resolved_id, resolved_time],
            how="left",
        )
    else:
        result["aki_stage_uo"] = pd.Series(pd.NA, index=result.index, dtype="Int64")
    result["aki_stage_crrt"] = _event_stage_at_exact_rows(
        result, rrt_df, resolved_id, resolved_time
    )
    result["aki_stage_source_native"] = (
        result[["aki_stage_creat", "aki_stage_uo", "aki_stage_crrt"]]
        .fillna(0)
        .max(axis=1)
        .astype("Int64")
    )
    result["aki_source_native"] = result["aki_stage_source_native"].gt(0)
    # Keep the pinned point-stage coalescing, but a derived display cannot
    # manufacture a normal observation from an all-missing component row.
    # Valid first measurements still support a zero even without a baseline.
    evidence_spine = _native_spine(
        (*surviving_components, result.loc[
            result["aki_stage_crrt"].notna(), [resolved_id, resolved_time]
        ]),
        resolved_id, resolved_time,
    )
    observed = pd.MultiIndex.from_frame(result[[resolved_id, resolved_time]]).isin(
        pd.MultiIndex.from_frame(evidence_spine)
    )
    display = result[[resolved_id, resolved_time]].copy()
    # Reserve zero for absent support. Shifting supported stages by one lets
    # the existing maximum kernel retain both normal zero and unavailable.
    display["stage"] = (result["aki_stage_source_native"] + 1).where(observed, 0)
    smoothed = _rolling_stage_max(
        display,
        resolved_id,
        resolved_time,
        stage_col="stage",
        hours=6.0,
        time_unit=time_unit,
    )
    result["aki_stage_source_native_smoothed"] = (smoothed - 1).where(smoothed.gt(0))
    result[f"{_PROFILE_PREFIX}_ascertainment"] = np.where(
        result["aki_stage_source_native"].gt(0),
        "positive",
        "component_negative_or_unobserved_coalesced",
    )
    if rrt_df is not None and rrt_df.attrs.get("crrt_only"):
        result.loc[~observed, "aki_stage_source_native"] = pd.NA
        result.loc[~observed, "aki_source_native"] = pd.NA
        result.loc[~observed, f"{_PROFILE_PREFIX}_ascertainment"] = "indeterminate"
    return result


def _mimic_iii_profile(
    *,
    crea_df: Optional[pd.DataFrame],
    urine_df: Optional[pd.DataFrame],
    weight_df: Optional[pd.DataFrame],
    rrt_df: Optional[pd.DataFrame],
    id_col: Optional[str],
    time_col: Optional[str],
    crea_col: str,
    urine_col: str,
    weight_col: str,
    time_unit: Optional[str],
) -> pd.DataFrame:
    del rrt_df
    resolved_id, resolved_time = _component_keys((crea_df, urine_df), id_col, time_col)
    filtered_crea = crea_df
    if crea_df is not None and not crea_df.empty:
        filtered_crea = crea_df.copy()
        hours = _time_hours(filtered_crea[resolved_time], resolved_time, time_unit)
        if not pd.api.types.is_datetime64_any_dtype(filtered_crea[resolved_time]):
            # Inclusive window on derived hours (MIMIC-III kdigo_creatinine.sql, lead-r13 A8).
            filtered_crea = filtered_crea.loc[ge(hours, -6.0) & le(hours, 162.0)].copy()
    spine = _native_spine((filtered_crea, urine_df), resolved_id, resolved_time)
    result = spine.copy()
    creat = pd.DataFrame()
    if filtered_crea is not None and not filtered_crea.empty:
        creat = kdigo_creatinine(
            filtered_crea,
            id_col=resolved_id,
            time_col=resolved_time,
            value_col=crea_col,
            time_unit=time_unit,
        )
    if not creat.empty:
        result = result.merge(
            creat[[resolved_id, resolved_time, "aki_stage_creat"]],
            on=[resolved_id, resolved_time],
            how="left",
        )
    else:
        result["aki_stage_creat"] = pd.Series(pd.NA, index=result.index, dtype="Int64")
    uo = pd.DataFrame()
    # The port stages a urine row without a usable weight as 0, so it must
    # run whenever urine rows exist: gating it on this batch's weight rows
    # made such a stay 0 beside weighed stays and <NA> in a batch without.
    if urine_df is not None and not urine_df.empty:
        uo = _mimic_iii_uo(
            urine_df,
            weight_df,
            id_col=resolved_id,
            time_col=resolved_time,
            urine_col=urine_col,
            weight_col=weight_col,
            time_unit=time_unit,
        )
    if not uo.empty:
        result = result.merge(uo, on=[resolved_id, resolved_time], how="left")
    else:
        result["aki_stage_uo"] = pd.Series(pd.NA, index=result.index, dtype="Int64")
    result["aki_stage_source_native"] = (
        result[["aki_stage_creat", "aki_stage_uo"]]
        .fillna(0)
        .max(axis=1)
        .astype("Int64")
    )
    result["aki_source_native"] = result["aki_stage_source_native"].gt(0)
    result[f"{_PROFILE_PREFIX}_ascertainment"] = np.where(
        result["aki_stage_source_native"].gt(0),
        "positive",
        "component_negative_or_unobserved_coalesced",
    )
    return result


def _mimic_iii_uo(
    urine_df: pd.DataFrame,
    weight_df: Optional[pd.DataFrame],
    *,
    id_col: str,
    time_col: str,
    urine_col: str,
    weight_col: str,
    time_unit: Optional[str],
) -> pd.DataFrame:
    frame = urine_df[[id_col, time_col, urine_col]].copy()
    frame[urine_col] = strict_numeric_component(
        frame[urine_col],
        component="mimic_iii_urine",
        reason_code="mimic_iii_urine_non_numeric",
        field_name="urine",
    )
    frame = frame.dropna().sort_values([id_col, time_col]).reset_index(drop=True)
    if isinstance(weight_df, pd.DataFrame) and not weight_df.empty:
        weights = _one_weight_per_entity(weight_df, id_col, weight_col)
    else:
        weights = pd.DataFrame(
            {
                id_col: pd.Series(dtype=frame[id_col].dtype),
                weight_col: pd.Series(dtype="float64"),
            }
        )
    frame = frame.merge(weights, on=id_col, how="left")
    output = []
    for _, group in frame.groupby(id_col, sort=False):
        group = group.copy()
        group["_hours"] = _time_hours(group[time_col], time_col, time_unit).to_numpy()
        times = group["_hours"].to_numpy(float)
        values = group[urine_col].to_numpy(float)
        patient_weight = group[weight_col].to_numpy(float)
        stages = np.zeros(len(group), dtype=int)
        for row_index, current in enumerate(times):
            windows = {}
            for label, width in (("6", 5.0), ("12", 11.0), ("24", 23.0)):
                mask = (times <= current) & ge(times, current - width)
                if not mask.any() or not np.isfinite(patient_weight[row_index]):
                    windows[label] = (np.nan, np.nan)
                    continue
                duration = current - times[mask].min() + 1.0
                rate = values[mask].sum() / patient_weight[row_index] / duration
                windows[label] = (rate, duration)
            rate6, duration6 = windows["6"]
            rate12, duration12 = windows["12"]
            rate24, duration24 = windows["24"]
            stage = 0
            # Hours and rates come from float arithmetic; decide the decimal
            # cut-offs as written (utils.thresholds).
            if ge(duration6, 2) and lt(rate6, 0.5):
                stage = 1
            if ge(duration12, 5) and lt(rate12, 0.5):
                stage = 2
            if (ge(duration24, 11) and lt(rate24, 0.3)) or (ge(duration12, 5) and le(rate12, 0.0)):
                stage = 3
            stages[row_index] = stage
        group["aki_stage_uo"] = pd.Series(stages, index=group.index, dtype="Int64")
        output.append(group[[id_col, time_col, "aki_stage_uo"]])
    return (pd.concat(output, ignore_index=True) if output
            else pd.DataFrame(columns=[id_col, time_col, "aki_stage_uo"]))


def _event_stage_at_exact_rows(
    result: pd.DataFrame,
    rrt_df: Optional[pd.DataFrame],
    id_col: str,
    time_col: str,
) -> pd.Series:
    stage = pd.Series(pd.NA, index=result.index, dtype="Int64")
    if rrt_df is None or rrt_df.empty:
        return stage
    source_id = detect_id_col(rrt_df, id_col)
    source_time = detect_time_col(rrt_df, time_col)
    value_col = detect_value_col(rrt_df, "rrt")
    if source_id is None or source_time is None or value_col is None:
        raise AKIProfileError("RRT source has no ID/time/value contract")
    active = rrt_df.loc[
        rrt_df[value_col].fillna(False).astype(bool), [source_id, source_time]
    ]
    active_keys = set(map(tuple, active.to_numpy()))
    # Preserve the joint key coercion of the old row reader (e.g. numeric
    # ID/time columns), while probing the complete spine in compiled pandas.
    keys = result[[id_col, time_col]].to_numpy()
    index = pd.MultiIndex.from_arrays([keys[:, 0], keys[:, 1]])
    if rrt_df.attrs.get("crrt_only"):
        observed = rrt_df.dropna(subset=[value_col])[[source_id, source_time]]
        stage.loc[index.isin(pd.MultiIndex.from_frame(observed))] = 0
    stage.loc[index.isin(active_keys)] = 3
    return stage


def _rolling_stage_max(
    frame: pd.DataFrame,
    id_col: str,
    time_col: str,
    *,
    stage_col: str,
    hours: float,
    time_unit: Optional[str],
) -> pd.Series:
    output = pd.Series(pd.NA, index=frame.index, dtype="Int64")
    if frame.empty:
        return output
    from ..io.ts_utils import _grouped_window_bounds

    ordered = frame.loc[frame[id_col].notna(), [id_col, time_col, stage_col]].sort_values([id_col, time_col])
    unit = resolve_time_unit(ordered[time_col], time_col, time_unit)
    times = (
        ordered[time_col].to_numpy(dtype="datetime64[ns]").view("int64")
        if unit == "datetime" else _time_hours(ordered[time_col], time_col, unit).to_numpy()
    )
    stages = ordered[stage_col].fillna(0).to_numpy(int)
    groups = ordered.groupby(id_col, sort=False).ngroup().to_numpy()
    if unit == "datetime" and len(ordered):
        starts = np.r_[0, np.flatnonzero(groups[1:] != groups[:-1]) + 1]
        times = (times - times[starts][groups]) / 3.6e12
    # Unlike component slides, stage smoothing includes every equal-time peer,
    # including later rows. Keep that owner-specific upper bound explicit.
    bounds = _grouped_window_bounds(times, groups, hours, include_future_peers=True)
    maxima = pd.Series(stages).rolling(bounds, min_periods=1).max().to_numpy(dtype=int)
    output.loc[ordered.index] = pd.array(maxima, dtype="Int64")
    return output


def _one_weight_per_entity(
    weight_df: pd.DataFrame, id_col: str, weight_col: str
) -> pd.DataFrame:
    source_id = detect_id_col(weight_df, id_col)
    source_value = (
        weight_col
        if weight_col in weight_df
        else detect_value_col(weight_df, weight_col)
    )
    if source_id is None or source_value is None:
        raise AKIProfileError("Weight source has no ID/value contract")
    frame = weight_df[[source_id, source_value]].rename(
        columns={source_id: id_col, source_value: weight_col}
    )
    frame[weight_col] = pd.to_numeric(frame[weight_col], errors="coerce")
    frame = frame.loc[frame[weight_col].gt(0)].drop_duplicates()
    conflicts = frame.groupby(id_col)[weight_col].nunique().gt(1)
    if conflicts.any():
        raise AKIProfileError(
            "Source-native adapter requires a pre-resolved weight when multiple "
            "weight values exist for one entity"
        )
    return frame.drop_duplicates(id_col)


def _sicdb_profile(
    *,
    crea_df: Optional[pd.DataFrame],
    urine_df: Optional[pd.DataFrame],
    weight_df: Optional[pd.DataFrame],
    rrt_df: Optional[pd.DataFrame],
    id_col: Optional[str],
    time_col: Optional[str],
    crea_col: str,
    urine_col: str,
    weight_col: str,
    time_unit: Optional[str],
) -> pd.DataFrame:
    del weight_df, weight_col
    resolved_id, resolved_time = _component_keys(
        (crea_df, urine_df, rrt_df), id_col, time_col
    )
    entity_ids = sorted(
        set().union(
            *(
                set(frame[detect_id_col(frame, resolved_id)].dropna())
                for frame in (crea_df, urine_df, rrt_df)
                if frame is not None and not frame.empty
            )
        )
    )
    rows = []
    for entity_id in entity_ids:
        stage = 0
        creat_assessable = False
        if crea_df is not None and not crea_df.empty:
            c = crea_df.loc[
                crea_df[resolved_id] == entity_id, [resolved_time, crea_col]
            ].copy()
            c["_hours"] = _time_hours(c[resolved_time], resolved_time, time_unit)
            c[crea_col] = pd.to_numeric(c[crea_col], errors="coerce")
            c = c.dropna().sort_values("_hours")
            baseline_rows = c.loc[gt(c["_hours"], -24.0) & lt(c["_hours"], 168.0)]
            baseline = (
                baseline_rows.iloc[0][crea_col] if not baseline_rows.empty else np.nan
            )
            max48 = c.loc[ge(c["_hours"], 0.0) & lt(c["_hours"], 48.0), crea_col].max()
            max168 = c.loc[ge(c["_hours"], 0.0) & lt(c["_hours"], 168.0), crea_col].max()
            if np.isfinite(baseline) and np.isfinite(max168):
                creat_assessable = True
                # SICdb's own definition is strict (>): an exact +0.3 or
                # exactly 1.5x is not a stage, whatever the float noise.
                if np.isfinite(max48) and gt(max48, baseline + 0.3):
                    stage = max(stage, 1)
                if gt(max168, baseline * 1.5):
                    stage = max(stage, 1)
                if gt(max168, baseline * 2):
                    stage = max(stage, 2)
                if gt(max168, baseline * 3):
                    stage = max(stage, 3)
                if gt(max168, 4.0) and gt(max168 - baseline, 0.5):
                    stage = max(stage, 3)
        urine_stage, urine_assessable = _sicdb_urine_stage(
            urine_df,
            entity_id,
            id_col=resolved_id,
            time_col=resolved_time,
            urine_col=urine_col,
            time_unit=time_unit,
        )
        stage = max(stage, urine_stage)
        rrt_positive = _entity_has_event(
            rrt_df, entity_id, resolved_id, resolved_time, time_unit, 0.0, 168.0
        )
        if rrt_positive:
            stage = 3
        rows.append(
            {
                resolved_id: entity_id,
                "aki_stage_source_native": stage,
                "aki_source_native": stage > 0,
                "aki_stage_creat_assessable_source_native": creat_assessable,
                "aki_stage_uo_assessable_source_native": urine_assessable,
                "aki_stage_rrt_positive_source_native": rrt_positive,
                f"{_PROFILE_PREFIX}_ascertainment": (
                    "positive"
                    if stage > 0
                    else "stage_zero_including_unobserved_components"
                ),
            }
        )
    return pd.DataFrame(rows)


def _sicdb_urine_stage(
    urine_df: Optional[pd.DataFrame],
    entity_id: Any,
    *,
    id_col: str,
    time_col: str,
    urine_col: str,
    time_unit: Optional[str],
) -> tuple[int, bool]:
    if urine_df is None or urine_df.empty:
        return 0, False
    frame = urine_df.loc[urine_df[id_col] == entity_id, [time_col, urine_col]].copy()
    frame["_hours"] = np.floor(
        _time_hours(frame[time_col], time_col, time_unit)
    ).astype(int)
    frame[urine_col] = pd.to_numeric(frame[urine_col], errors="coerce")
    values = dict(
        frame.loc[ge(frame["_hours"], 0.0) & lt(frame["_hours"], 168.0)]
        .dropna()[["_hours", urine_col]]
        .itertuples(index=False, name=None)
    )
    if not values:
        return 0, False
    stage = 0
    for hour in range(0, 168):
        for width, threshold, candidate in (
            (6, 0.5, 1),
            (12, 0.5, 2),
            (24, 0.3, 3),
        ):
            if hour <= width or hour - width not in values or hour not in values:
                continue
            observed = [values[h] for h in range(hour - width, hour + 1) if h in values]
            if observed and lt(sum(observed) / (width + 1) / 70.0, threshold):
                stage = max(stage, candidate)
    return stage, True


def _entity_has_event(
    frame: Optional[pd.DataFrame],
    entity_id: Any,
    id_col: str,
    time_col: str,
    time_unit: Optional[str],
    start: float,
    stop: float,
) -> bool:
    if frame is None or frame.empty:
        return False
    value_col = detect_value_col(frame, "rrt")
    if value_col is None:
        return False
    subset = frame.loc[frame[id_col] == entity_id].copy()
    hours = _time_hours(subset[time_col], time_col, time_unit)
    active = subset[value_col].fillna(False).astype(bool)
    return bool((active & hours.ge(start) & hours.lt(stop)).any())


def _aumc_profile(
    *,
    crea_df: Optional[pd.DataFrame],
    urine_df: Optional[pd.DataFrame],
    weight_df: Optional[pd.DataFrame],
    rrt_df: Optional[pd.DataFrame],
    id_col: Optional[str],
    time_col: Optional[str],
    crea_col: str,
    urine_col: str,
    weight_col: str,
    time_unit: Optional[str],
) -> pd.DataFrame:
    del urine_df, weight_df, rrt_df, urine_col, weight_col
    if crea_df is None or crea_df.empty:
        raise AKIProfilePrerequisiteError("AUMC legacy profile requires creatinine")
    resolved_id, resolved_time = _component_keys((crea_df,), id_col, time_col)
    rows = []
    for entity_id, group in crea_df.groupby(resolved_id, sort=False):
        group = group[[resolved_time, crea_col]].copy()
        group["_hours"] = _time_hours(group[resolved_time], resolved_time, time_unit)
        group[crea_col] = pd.to_numeric(group[crea_col], errors="coerce")
        group = group.dropna()
        baseline = group.loc[
            gt(group["_hours"], -365.0 * 24) & lt(group["_hours"], 24.0), crea_col
        ].min()
        maximum = group.loc[
            gt(group["_hours"], 0.0) & lt(group["_hours"], 168.0), crea_col
        ].max()
        assessable = bool(np.isfinite(baseline) and np.isfinite(maximum))
        positive = bool(
            assessable
            and (
                (baseline > 0 and gt(maximum / baseline, 3.0))
                or (ge(maximum, 354 / 88.4) and ge(maximum - baseline, 44 / 88.4))
            )
        )
        rows.append(
            {
                resolved_id: entity_id,
                "acute_renal_failure_source_native": positive,
                "aki_binary_source_native": positive,
                "aki_stage_source_native": 3 if positive else 0,
                f"{_PROFILE_PREFIX}_ascertainment": (
                    "positive"
                    if positive
                    else "negative"
                    if assessable
                    else "unobserved_coalesced_negative"
                ),
            }
        )
    result = pd.DataFrame(rows)
    result["aki_stage_source_native"] = result["aki_stage_source_native"].astype(
        "Int64"
    )
    return result


def _eicu_components_profile(
    *,
    crea_df: Optional[pd.DataFrame],
    urine_df: Optional[pd.DataFrame],
    weight_df: Optional[pd.DataFrame],
    rrt_df: Optional[pd.DataFrame],
    id_col: Optional[str],
    time_col: Optional[str],
    crea_col: str,
    urine_col: str,
    weight_col: str,
    time_unit: Optional[str],
) -> pd.DataFrame:
    del crea_df, weight_df, rrt_df, crea_col, weight_col, time_unit
    if urine_df is None or urine_df.empty:
        raise AKIProfilePrerequisiteError("eICU component profile requires urine data")
    resolved_id, resolved_time = _component_keys((urine_df,), id_col, time_col)
    source_value = (
        urine_col
        if urine_col in urine_df
        else detect_value_col(urine_df, "cellvaluenumeric")
    )
    if source_value is None:
        raise AKIProfileError("eICU urine component has no numeric value column")
    result = urine_df.copy()
    if "cellpath" in result:
        result = result.loc[
            result["cellpath"].astype(str).str.startswith("I&O|Output (ml)")
        ].copy()
    result["urine_output_source_native"] = pd.to_numeric(
        result[source_value], errors="coerce"
    )
    result["aki_stage_source_native"] = pd.Series(
        pd.NA, index=result.index, dtype="Int64"
    )
    result[f"{_PROFILE_PREFIX}_ascertainment"] = "not_available_components_only"
    keep = [
        resolved_id,
        resolved_time,
        "urine_output_source_native",
        "aki_stage_source_native",
        f"{_PROFILE_PREFIX}_ascertainment",
    ]
    return result[keep].reset_index(drop=True)


def _eicu_components_frame_without_rows(
    frames: Iterable[Optional[pd.DataFrame]],
    *,
    id_col: Optional[str],
    time_col: Optional[str],
) -> pd.DataFrame:
    """The eICU component frame for stays that have no urine rows: no rows.

    Columns and key dtypes match :func:`_eicu_components_profile`, so merging
    it adds the same all-missing cells a whole-cohort run gives these stays.
    """

    frames = tuple(frames)
    resolved_id, resolved_time = _component_keys(frames, id_col, time_col)
    keys = next(
        (
            frame[[resolved_id, resolved_time]].iloc[0:0].reset_index(drop=True)
            for frame in frames
            if isinstance(frame, pd.DataFrame)
            and {resolved_id, resolved_time} <= set(frame.columns)
        ),
        pd.DataFrame(columns=[resolved_id, resolved_time]),
    )
    keys["urine_output_source_native"] = pd.Series(dtype="float64")
    keys["aki_stage_source_native"] = pd.Series(dtype="Int64")
    # The populated profile writes a scalar label, i.e. pandas' default
    # string dtype; match it so an empty batch publishes the same type.
    keys[f"{_PROFILE_PREFIX}_ascertainment"] = pd.Series(
        dtype=pd.Series(["x"]).dtype
    )
    return keys


def _hirid_author_endpoint_profile(
    endpoint: pd.DataFrame,
    *,
    id_col: Optional[str],
    time_col: Optional[str],
) -> pd.DataFrame:
    resolved_id = detect_id_col(endpoint, id_col)
    resolved_time = detect_time_col(endpoint, time_col)
    if resolved_id is None or resolved_time is None:
        raise AKIProfileError("HiRID author endpoint has no ID/time columns")
    result = endpoint.copy()
    if "endpoint_status" in result:
        raw = result["endpoint_status"].astype("string").str.lower()
        numeric = pd.to_numeric(raw, errors="coerce")
        result["aki_stage_source_native"] = numeric.where(
            numeric.between(0, 3), pd.NA
        ).astype("Int64")
        result[f"{_PROFILE_PREFIX}_ascertainment"] = np.where(
            result["aki_stage_source_native"].notna(), "observed", "indeterminate"
        )
    elif all(column in result for column in ("geq1", "geq2", "geq3")):
        stage = pd.Series(pd.NA, index=result.index, dtype="Int64")
        known = result[["geq1", "geq2", "geq3"]].isin([0, 1]).all(axis=1)
        stage.loc[known] = 0
        stage.loc[result["geq1"].eq(1)] = 1
        stage.loc[result["geq2"].eq(1)] = 2
        stage.loc[result["geq3"].eq(1)] = 3
        result["aki_stage_source_native"] = stage
        result[f"{_PROFILE_PREFIX}_ascertainment"] = np.where(
            stage.notna(), "observed", "indeterminate"
        )
    else:
        raise AKIProfileError(
            "HiRID author endpoint requires endpoint_status or geq1/geq2/geq3"
        )
    result["aki_source_native"] = (
        result["aki_stage_source_native"].gt(0).astype("boolean")
    )
    return result


def _unavailable_profile_frame(
    crea_df: Optional[pd.DataFrame],
    urine_df: Optional[pd.DataFrame],
    rrt_df: Optional[pd.DataFrame],
    *,
    id_col: Optional[str],
    time_col: Optional[str],
    reason: str,
) -> pd.DataFrame:
    frames = (crea_df, urine_df, rrt_df)
    try:
        resolved_id, resolved_time = _component_keys(frames, id_col, time_col)
        result = _native_spine(frames, resolved_id, resolved_time)
    except AKIProfilePrerequisiteError:
        resolved_id = id_col or "stay_id"
        resolved_time = time_col or "charttime"
        result = pd.DataFrame(columns=[resolved_id, resolved_time])
    result["aki_stage_source_native"] = pd.Series(
        pd.NA, index=result.index, dtype="Int64"
    )
    result[f"{_PROFILE_PREFIX}_reason"] = reason
    return result
