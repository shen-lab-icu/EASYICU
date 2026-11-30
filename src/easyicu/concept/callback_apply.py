"""Concept-source callback application (extracted 2026-05-17, Phase 2).

This module hosts ``_apply_callback`` — the dispatcher that maps a
``ConceptSource.callback`` expression string to an inline DataFrame
transform. It used to live at the tail of :mod:`easyicu.concept`
(former lines ~7676-10147, ~2,470 LOC) before Phase 2 of the
``concept.py`` split documented in CLAUDE.md.

Three-layer callback dispatch
-----------------------------
``_apply_callback`` is only one of THREE callback dispatchers in
EasyICU; it handles **source-level** data-shape transforms. The
other two live elsewhere and must not be confused with this one:

1. ``_apply_callback`` (this module) — ``transform_fun(...)``,
   ``convert_unit(...)``, ``apply_map(...)``, the per-database rate /
   duration callbacks (``aumc_rate_kg``, ``hirid_rate``, ...), and a
   handful of identity-style passthroughs (~100 distinct callback
   strings in the shipped dictionaries).
2. :data:`easyicu.concept_callbacks.CALLBACK_REGISTRY` — the
   **concept-level** registry for derived / composite scores
   (``sofa_score``, ``kdigo_aki``, ``qsofa_score``, ``sep3``, ...).
3. :meth:`easyicu.concept.ConceptResolver._load_single_concept` — the
   **single-concept loader** which special-cases ``los_callback`` and
   any callback containing ``fwd_concept(...)`` because those need
   access to other concepts at load time.

If you're adding a new callback, decide which layer it belongs to and
add it there — do NOT replicate the dispatch logic.

Public surface
--------------
The function is re-exported from :mod:`easyicu.concept` as
``_apply_callback`` so existing callers (notably ``easyicu.base`` at
former L833) keep working. When a future deprecation cycle opens, the
underscore prefix can be shed.

Tests
-----
See ``tests/core/test_apply_callback.py`` for the dispatch-surface tripwire
that runs every callback string in ``concept-dict.json`` /
``sofa2-dict.json`` through this function. Phase 2's safe-extraction
property relies on that tripwire to detect any branch that goes
missing during the move.
"""

from __future__ import annotations

from easyicu.runtime import duckdb_spill
import logging
import operator
import re
from dataclasses import replace
from typing import TYPE_CHECKING, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from ..value_failures import TYPED_VALUE_FAILURES
from ..storage_layout import StorageIntegrityError
from ..utils.thresholds import gt, lt
from .schema import ConceptSource
from .minute_resolution import active_minute_rate_grid
from .blood_gas_specimen import (
    parse_arterial_specimen_callback,
    parse_mixed_venous_specimen_callback,
    restrict_to_arterial_specimens,
    restrict_to_mixed_venous_specimens,
)
from .eicu_sedation_scale import RASS_SCALE_CALLBACK, restrict_to_rass_scale
from .errors import ConceptExtractionUnavailable
from .lab_family_c import GAP_CALLBACKS, prepare_gap
from .value_kind import parse_source_numeric
from .loader import _get_concept_bounds
from .expr_parser import (
    _apply_binary_op,
    _parse_binary_op,
    _parse_literal,
    _parse_mapping,
    _parse_r_value,
    _split_arguments,
    _strip_quotes,
)
from ..hospital_mortality import EICU_HOSPITAL_STATUS_BINDING, hospital_mortality_status_from_discharge

if TYPE_CHECKING:
    from ..datasource import ICUDataSource
    from . import ConceptResolver

DEBUG_MODE = False
logger = logging.getLogger(__name__)


_PATIENT_ID_PRIORITY = {
    "mimic": ("icustay_id", "hadm_id", "subject_id"),
    "mimic_demo": ("icustay_id", "hadm_id", "subject_id"),
    "miiv": ("stay_id", "hadm_id", "subject_id"),
    "eicu": ("patientunitstayid", "patienthealthsystemstayid", "uniquepid"),
    "eicu_demo": ("patientunitstayid", "patienthealthsystemstayid", "uniquepid"),
    "aumc": ("admissionid", "patientid"),
    "hirid": ("patientid",),
    "sic": ("CaseID", "caseid"),
}


def _patient_id_column(frame: pd.DataFrame, data_source=None) -> Optional[str]:
    """Choose a real cohort identifier and never a technical ``row_id``."""

    name = getattr(getattr(data_source, "config", None), "name", "")
    candidates = list(_PATIENT_ID_PRIORITY.get(str(name).lower(), ()))
    candidates.extend(
        (
            "stay_id",
            "icustay_id",
            "patientunitstayid",
            "admissionid",
            "patientid",
            "CaseID",
            "caseid",
            "hadm_id",
            "subject_id",
        )
    )
    by_lower = {str(column).lower(): str(column) for column in frame.columns}
    for candidate in candidates:
        actual = by_lower.get(candidate.lower())
        if actual is not None:
            return actual
    return None


_SIC_SINGLE_DOSE_FLAG = "IsSingleDose"


def _declared_extra_vars(source: ConceptSource) -> list:
    params = getattr(source, "params", None) or {}
    extra_vars = params.get("extra_vars", [])
    return [extra_vars] if isinstance(extra_vars, str) else list(extra_vars or [])


def _without_single_dose_flag(source: ConceptSource) -> ConceptSource:
    params = dict(source.params or {})
    params["extra_vars"] = [v for v in _declared_extra_vars(source) if v != _SIC_SINGLE_DOSE_FLAG]
    params["sic_continuous_filtered"] = True
    return replace(source, params=params)


def _drop_sic_single_doses(frame: pd.DataFrame, source: ConceptSource, concept_name: str) -> pd.DataFrame:
    """Keep only SICdb continuous-infusion rows when the source declares the flag.

    SICdb ``medication`` single doses (``IsSingleDose`` = 1) are one-minute
    pushes whose ``AmountPerMinute`` equals the whole bolus ``Amount``; only
    continuous rows (``IsSingleDose`` = 0, ``Amount`` = rate x minutes) carry
    a pump rate. A source opts in through ``extra_vars``; a declared flag that
    did not reach the callback is a loader failure, not "all continuous".
    """
    if _SIC_SINGLE_DOSE_FLAG not in _declared_extra_vars(source):
        return frame
    if _SIC_SINGLE_DOSE_FLAG not in frame.columns:
        raise ValueError(
            f"sic_single_dose_flag_missing: {concept_name} declares "
            f"{_SIC_SINGLE_DOSE_FLAG} but the loaded medication rows lack it"
        )
    flag = pd.to_numeric(frame[_SIC_SINGLE_DOSE_FLAG].astype("object").replace({True: 1, False: 0}), errors="coerce")
    return frame.loc[flag == 0].drop(columns=[_SIC_SINGLE_DOSE_FLAG])


def _duckdb_sql_path_literal(path) -> str:
    """Quote a filesystem path for a DuckDB SQL string literal."""

    normalized = str(path).replace("\\", "/")
    return "'" + normalized.replace("'", "''") + "'"


def hirid_observation_read_exprs(
    source,
) -> Optional[Tuple[str, str, str]]:
    """Return DuckDB read expressions for either supported HiRID layout.

    ``source`` is the caller's ``ICUDataSource``: its own configuration
    (attached or custom observation mapping included) and its own root.  The
    files come from that source's storage resolution; a configuration is
    never re-loaded by name here, where a packaged mapping under a custom
    root could read the wrong files without failing.

    Converted HiRID data may use item buckets (``observations_bucket``) or
    the public archive's native numbered shards (``observations/N.parquet``).
    Both contain the same observation schema and can time deaths.
    """
    from ..storage_layout import parquet_relation

    if source is None or not hasattr(source, "resolve_target_files"):
        raise TypeError("hirid_observation_read_exprs needs the caller's ICUDataSource")
    files = source.resolve_target_files("observations")
    if not files:
        return None
    # Every caller takes MAX(datetime) per patient: row order cannot matter,
    # and an ordered relation sorts all observations before the cohort filter.
    relation = parquet_relation(files, ordered=False)
    return relation, relation, "observations"


def cohort_patient_ids(patient_ids) -> Optional[set]:
    """Normalize a caller's cohort selector to a set, or ``None`` for "all".

    ``patient_ids`` reaches the concept layer as a list, as a ``{id_col: ids}``
    mapping, or absent. **Only the top-level absence means "every patient".** An
    explicitly empty selector is an empty cohort, which is a different question
    with a different answer, and the package's own normalizers
    (``api.concepts._patient_filter_values``, ``scores.outcomes._patient_values``)
    already keep the two apart. Collapsing ``[]`` into "all" here made this
    helper answer for the whole database when the caller had asked about
    nobody -- the same class of mistake as the guard it was written to fix.

    ``{id_col: None}`` is refused rather than read as either one. It has no
    settled meaning: read as "all" it widens a filtered request to the whole
    database, read as "none" it empties it, and the two reference normalizers
    above accept neither -- both reach ``list(None)`` and raise. Guessing here
    would make this helper the one place in the package where that shape
    silently acquires a population.
    """

    if patient_ids is None:
        return None
    if isinstance(patient_ids, dict):
        if not patient_ids:
            return set()
        column, values = next(iter(patient_ids.items()))
        if values is None:
            raise ValueError(
                f"patient_ids={{{column!r}: None}} does not select a cohort: "
                "pass patient_ids=None for every patient, or an explicit "
                "sequence (possibly empty) for a filtered one."
            )
    else:
        values = patient_ids
    if isinstance(values, (str, bytes, int)):
        return {values}
    try:
        return set(values)
    except TypeError:
        return {values}


def deaths_within_cohort(dead_pids, patient_ids) -> set:
    """The recorded deaths that fall inside the cohort actually being asked about.

    An outcome concept must fail closed when it cannot see deaths that exist —
    but "exist" has to mean *in this cohort*. A guard written against every
    death in the source answers a different question than the caller asked:
    for a cohort of survivors it reports a failure while the correct answer,
    zero, was available. Narrowing first keeps both halves honest — a real
    zero stays a zero, and an unreadable death still raises.
    """

    cohort = cohort_patient_ids(patient_ids)
    if cohort is None:
        return set(dead_pids)
    return {pid for pid in dead_pids if pid in cohort}


def _refuse_untimed_deaths(
    *, database: str, concept_id: str, timing_ids, timed: int, untimed
) -> None:
    """Refuse a mortality that silently omits deaths it could not place in time.

    A death that cannot be timed does not come back from the query, so it is
    absent from the result and the mortality computed downstream is lower than
    the source says -- with nothing anywhere to show a number was lost. That is
    the defect this module exists to refuse, and a partial loss is the same
    defect as a total one: only the size differs.

    An earlier version warned instead, on the assumption that a patient could
    legitimately lack the observation that times their death. Measured against
    the real HiRID export that assumption is false: all about 2,060 recorded deaths
    are timeable from variables 110/200, so the shortfall is 0 and this raise
    costs a correct run nothing. If a future source does carry untimed deaths,
    the answer is to widen the timing variables for that source, not to let a
    quiet undercount through.
    """

    if not untimed:
        return
    total = timed + len(untimed)
    shown = sorted(untimed)[:10]
    raise ConceptExtractionUnavailable(
        concept_id=concept_id,
        database=database,
        stage='last_observation',
        detail=(
            f'{len(untimed)} of {total} recorded deaths in this cohort have no '
            f'observation of variable(s) {sorted(timing_ids)} to time them'
            + (' (none of them could be timed)' if not timed else '')
            + f'. Omitting them would report a mortality of {timed}/{total} of '
            f'the deaths the source records. Untimed patient ids: {shown}'
            + ('...' if len(untimed) > 10 else '')
        ),
    )


def _preserve_callback_dur_var_unit(
    before: pd.DataFrame,
    after: pd.DataFrame,
) -> pd.DataFrame:
    """Carry an unchanged duration contract across a callback projection."""

    if "dur_var" not in before.columns or "dur_var" not in after.columns:
        return after
    from ..table.duration import get_dur_var_unit, set_dur_var_unit

    previous_unit = get_dur_var_unit(before)
    if previous_unit and not get_dur_var_unit(after):
        set_dur_var_unit(after, previous_unit)
    return after


_MIMICIII_INVASIVE_VENT_SETTING_ITEMIDS = frozenset(
    {
        1,
        60,
        218,
        221,
        223,
        437,
        436,
        444,
        445,
        448,
        449,
        450,
        459,
        501,
        502,
        503,
        505,
        506,
        535,
        543,
        639,
        654,
        667,
        668,
        669,
        670,
        671,
        672,
        681,
        682,
        683,
        684,
        686,
        720,
        1211,
        1340,
        1486,
        1600,
        1655,
        2000,
        3459,
        5865,
        5866,
        220339,
        223848,
        223849,
        224419,
        224684,
        224685,
        224686,
        224687,
        224695,
        224696,
        224697,
        224700,
        224701,
        224702,
        224705,
        224706,
        224707,
        224709,
        224738,
        224746,
        224747,
        224750,
        226873,
        227187,
    }
)
_MIMICIII_VENT_CLASSIFICATION_ITEMIDS = frozenset(
    {
        *_MIMICIII_INVASIVE_VENT_SETTING_ITEMIDS,
        467,
        640,
        226732,
    }
)
_MIMICIII_METAVISION_OXYGEN_VALUES = frozenset(
    {
        "Nasal cannula",
        "Face tent",
        "Aerosol-cool",
        "Trach mask ",
        "High flow neb",
        "Non-rebreather",
        "Venti mask ",
        "Medium conc mask ",
        "T-piece",
        "High flow nasal cannula",
        "Ultrasonic neb",
        "Vapomist",
    }
)
_MIMICIII_CAREVUE_OXYGEN_VALUES = frozenset(
    {
        "Cannula",
        "Nasal Cannula",
        "Face Tent",
        "Aerosol-Cool",
        "Trach Mask",
        "Hi Flow Neb",
        "Non-Rebreather",
        "Venti Mask",
        "Medium Conc Mask",
        "Vapotherm",
        "T-Piece",
        "Hood",
        "Hut",
        "TranstrachealCat",
        "Heated Neb",
        "Ultrasonic Neb",
    }
)


def _mimiciii_ventilation_interval_rows(
    events: pd.DataFrame,
    *,
    id_column: str,
    time_column: str,
    concept_name: str,
) -> pd.DataFrame:
    """Collapse official MIMIC-III ventilation flags into IMV episodes.

    This is the pandas equivalent of the MIT-LCP MIMIC-III
    ``ventilation_durations.sql`` state machine: an invasive ventilator
    setting starts support, settings no more than eight hours apart continue
    it, and oxygen therapy or extubation closes it. A single isolated setting
    is not promoted to a duration because the reference query also requires
    distinct start and end times.
    """

    output_columns = [id_column, time_column, concept_name, "dur_var"]
    if events.empty:
        return pd.DataFrame(columns=output_columns)

    ordered = events.sort_values(
        [id_column, time_column, "extubated"], kind="mergesort"
    )
    episodes: list[dict[str, object]] = []

    def append_episode(stay_id, start, end) -> None:
        if pd.isna(start) or pd.isna(end) or end <= start:
            return
        if isinstance(start, (pd.Timestamp, np.datetime64)):
            duration_minutes = (
                pd.Timestamp(end) - pd.Timestamp(start)
            ).total_seconds() / 60.0
        else:
            # Numeric chart times at this callback boundary are ICU-relative
            # hours (used by synthetic/custom data sources).
            duration_minutes = (float(end) - float(start)) * 60.0
        if not np.isfinite(duration_minutes) or duration_minutes <= 0:
            return
        episodes.append(
            {
                id_column: stay_id,
                time_column: start,
                concept_name: "invasive",
                "dur_var": duration_minutes,
            }
        )

    for stay_id, group in ordered.groupby(id_column, sort=False, dropna=False):
        start = None
        end = None
        last_setting = None
        require_new_episode = False

        for row in group.itertuples(index=False):
            values = row._asdict()
            time = values[time_column]
            mech_vent = bool(values["mech_vent"])
            oxygen = bool(values["oxygen_therapy"])
            extubated = bool(values["extubated"])

            if mech_vent:
                if last_setting is None:
                    gap_hours = np.inf
                elif isinstance(time, (pd.Timestamp, np.datetime64)):
                    gap_hours = (
                        pd.Timestamp(time) - pd.Timestamp(last_setting)
                    ).total_seconds() / 3600.0
                else:
                    gap_hours = float(time) - float(last_setting)

                if start is None or require_new_episode or gt(gap_hours, 8.0):
                    append_episode(stay_id, start, end)
                    start = time
                end = time
                last_setting = time
                require_new_episode = False

                if extubated:
                    append_episode(stay_id, start, time)
                    start = end = last_setting = None
                    require_new_episode = True
                continue

            if oxygen:
                append_episode(stay_id, start, end)
                start = end = last_setting = None
                require_new_episode = True

            if extubated:
                append_episode(stay_id, start, time)
                start = end = last_setting = None
                require_new_episode = True

        append_episode(stay_id, start, end)

    result = pd.DataFrame.from_records(episodes, columns=output_columns)
    if not result.empty:
        from ..table.duration import UNIT_MINUTES, set_dur_var_unit

        set_dur_var_unit(result, UNIT_MINUTES)
    return result


def _load_mimic_icu_outtimes(
    data_source: Optional["ICUDataSource"],
    frame: pd.DataFrame,
    id_cols: Optional[List[str]],
) -> Optional[pd.DataFrame]:
    """Load the small ICU-discharge lookup required by duration callbacks."""

    if data_source is None:
        return None
    id_col = id_cols[0] if id_cols else None
    if not id_col or id_col not in frame.columns:
        raise ValueError("MIMIC duration callback requires an ICU stay identifier")
    try:
        table = data_source.load_table(
            "icustays",
            columns=[id_col, "intime", "outtime", "los"],
            verbose=False,
        )
        bounds = table.data if hasattr(table, "data") else table
    except TYPED_VALUE_FAILURES:
        raise  # a typed failure keeps its type (D10D)
    except Exception as exc:
        raise ValueError(
            "MIMIC duration callback could not load ICU outtime for clipping"
        ) from exc
    if not isinstance(bounds, pd.DataFrame):
        bounds = pd.DataFrame(bounds)
    if id_col not in bounds.columns or "outtime" not in bounds.columns:
        raise ValueError(
            "MIMIC icustays must expose the stay identifier and outtime"
        )
    stay_ids = frame[id_col].dropna().unique()
    bounds = bounds.loc[bounds[id_col].isin(stay_ids)].copy()
    # pandas 3 preserves source datetime units (for example datetime64[s]).
    # The LOS fallback may contain sub-second rounding, so normalize both
    # columns before assigning it rather than relying on an implicit lossy cast.
    bounds["outtime"] = pd.to_datetime(
        bounds["outtime"], errors="coerce"
    ).astype("datetime64[ns]")
    if "intime" in bounds.columns:
        bounds["intime"] = pd.to_datetime(
            bounds["intime"], errors="coerce"
        ).astype("datetime64[ns]")
    missing_outtime = bounds["outtime"].isna()
    if missing_outtime.any() and {"intime", "los"}.issubset(bounds.columns):
        fallback = pd.to_datetime(
            bounds.loc[missing_outtime, "intime"], errors="coerce"
        ) + pd.to_timedelta(
            pd.to_numeric(bounds.loc[missing_outtime, "los"], errors="coerce"),
            unit="D",
        )
        bounds.loc[missing_outtime, "outtime"] = fallback
    unresolved = set(stay_ids) - set(
        bounds.loc[bounds["outtime"].notna(), id_col].unique()
    )
    # Keep unresolved stays out of the lookup.  The clipping utility drops all
    # their duration episodes fail-closed and logs the affected count; it must
    # never infer discharge from a medication event.
    if unresolved:
        bounds = bounds.loc[~bounds[id_col].isin(unresolved)].copy()
    keep_columns = [id_col]
    if "intime" in bounds.columns:
        keep_columns.append("intime")
    keep_columns.append("outtime")
    return bounds.loc[
        bounds["outtime"].notna(), keep_columns
    ].drop_duplicates()


def _parse_eicu_age(values: pd.Series) -> pd.Series:
    """Parse eICU's numeric strings and ``> 89`` sentinel onto years."""

    text = values.astype("string").str.strip()
    age = pd.to_numeric(text.str.extract(r"(\d+(?:\.\d+)?)", expand=False), errors="coerce")
    over_89 = text.str.startswith(">").fillna(False) & age.eq(89).fillna(False)
    return age.mask(over_89, 90.0)


def _load_eicu_tidal_volume_ages(
    frame: pd.DataFrame,
    *,
    id_column: str,
    data_source: Optional["ICUDataSource"],
) -> pd.Series:
    """Return age aligned to a respiratoryCharting source frame.

    The lookup is restricted to the current extraction batch.  Failure is
    represented by missing age rather than an assumed adult age; the caller
    then quarantines unit-ambiguous values instead of guessing their scale.
    """

    if "age" in frame.columns:
        return _parse_eicu_age(frame["age"])
    result = pd.Series(np.nan, index=frame.index, dtype="float64")
    if data_source is None or id_column not in frame.columns:
        return result

    stay_ids = frame[id_column].dropna().unique().tolist()
    if not stay_ids:
        return result
    try:
        from ..datasource import FilterOp, FilterSpec

        patient = data_source.load_table(
            "patient",
            columns=[id_column, "age"],
            filters=[FilterSpec(column=id_column, op=FilterOp.IN, value=stay_ids)],
            verbose=False,
        )
        demographics = patient.data if hasattr(patient, "data") else patient
        if not isinstance(demographics, pd.DataFrame):
            demographics = pd.DataFrame(demographics)
        if id_column not in demographics.columns or "age" not in demographics.columns:
            raise KeyError(f"patient table lacks {id_column!r} or 'age'")
        demographics = demographics[[id_column, "age"]].drop_duplicates(
            subset=[id_column], keep="first"
        )
        age_lookup = pd.Series(
            _parse_eicu_age(demographics["age"]).to_numpy(),
            index=demographics[id_column],
        )
        return pd.to_numeric(frame[id_column].map(age_lookup), errors="coerce")
    except StorageIntegrityError:
        raise
    except Exception as exc:
        logger.warning(
            "eICU tidal-volume age lookup failed; ambiguous values will be "
            "quarantined (stays=%d, error=%s)",
            len(stay_ids),
            exc,
        )
        return result


def _normalize_eicu_tidal_volume_frame(
    frame: pd.DataFrame,
    *,
    concept_name: str,
    value_column: Optional[str] = None,
    id_column: Optional[str] = None,
    label_column: Optional[str] = None,
    ages: Optional[pd.Series] = None,
    force_liters: bool = False,
    force_milliliters: bool = False,
) -> pd.DataFrame:
    """Normalize eICU respiratory tidal volume to mL before aggregation.

    ``respiratoryCharting`` has no unit column.  Most tidal-volume labels are
    recorded in mL, but some interfaces emit L-scale decimals under the same
    label; ``Set Vt (Drager)`` is a separately identified L-scale source.  The
    mixed-label rule therefore uses within-stay evidence first, then adult age,
    and fails closed for ambiguous paediatric/unknown-age values.  The eICU
    ``lab.TV`` source declares mL semantics but contains a sparse implausible
    low-value tail; ``force_milliliters`` preserves credible values without
    interpreting those entries as litres.  Zero is a valid ventilator setting
    and is deliberately never rescaled.
    """

    out = frame.copy()
    value_column = value_column or (
        concept_name if concept_name in out.columns else None
    )
    if value_column is None or value_column not in out.columns:
        raise ValueError(
            f"eICU tidal-volume callback requires value column for {concept_name!r}"
        )
    id_column = id_column or next(
        (
            candidate
            for candidate in ("patientunitstayid", "stay_id")
            if candidate in out.columns
        ),
        None,
    )
    label_column = label_column or next(
        (
            candidate
            for candidate in ("respchartvaluelabel", "respChartValueLabel")
            if candidate in out.columns
        ),
        None,
    )

    raw = parse_source_numeric(out[value_column], frame=out)
    normalized = raw.copy()
    if ages is None:
        ages = pd.Series(np.nan, index=out.index, dtype="float64")
    else:
        ages = pd.to_numeric(ages.reindex(out.index), errors="coerce")
    adult = ages.ge(18)

    if label_column and label_column in out.columns:
        labels = out[label_column].astype("string").str.strip()
    else:
        labels = pd.Series(pd.NA, index=out.index, dtype="string")
    explicit_ml = labels.eq("Vt Spontaneous (mL)").fillna(False)
    if force_milliliters:
        explicit_ml = pd.Series(True, index=out.index)
    drager = labels.eq("Set Vt (Drager)").fillna(False)
    if force_liters:
        drager = pd.Series(True, index=out.index)

    positive = raw.gt(0)
    low = positive & raw.le(2)
    if id_column and id_column in out.columns:
        has_ml_reference = raw.ge(100).groupby(out[id_column], dropna=False).transform(
            "any"
        )
    else:
        has_ml_reference = pd.Series(False, index=out.index)

    # Drager is predominantly L-scale below 2, but a tiny tail is already mL
    # (250--650 in the real source).  Convert only the evidenced L range.
    drager_convert = drager & low
    contextual_convert = low & ~drager & ~explicit_ml & has_ml_reference
    adult_pure_convert = low & ~drager & ~explicit_ml & ~has_ml_reference & adult
    convert = drager_convert | contextual_convert | adult_pure_convert
    normalized.loc[convert] = raw.loc[convert] * 1000.0

    # A low value with neither an explicit unit nor contextual/adult evidence
    # cannot safely be interpreted as L or mL.  Preserve only explicit mL.
    ambiguous_low = low & ~drager & ~explicit_ml & ~contextual_convert & ~adult_pure_convert
    normalized.loc[ambiguous_low] = np.nan

    # Values between 2 and 50 are not credible adult tidal volumes.  For an
    # unlabelled paediatric/unknown-age record they are equally unit-ambiguous,
    # while an explicitly mL-labelled paediatric record remains admissible.
    raw_mid = raw.gt(2) & raw.lt(50)
    ambiguous_mid = raw_mid & ~explicit_ml
    normalized.loc[ambiguous_mid] = np.nan
    adult_small_ml = adult & normalized.gt(0) & normalized.lt(50)
    normalized.loc[adult_small_ml] = np.nan
    unknown_small_ml = ages.isna() & explicit_ml & normalized.gt(0) & normalized.lt(50)
    normalized.loc[unknown_small_ml] = np.nan

    out[value_column] = normalized
    audit = {
        "rows": int(len(out)),
        "zero_rows_preserved": int(raw.eq(0).sum()),
        "drager_l_to_ml_rows": int(drager_convert.sum()),
        "same_stay_l_to_ml_rows": int(contextual_convert.sum()),
        "adult_pure_low_l_to_ml_rows": int(adult_pure_convert.sum()),
        "ambiguous_low_quarantined_rows": int(ambiguous_low.sum()),
        "ambiguous_mid_quarantined_rows": int(ambiguous_mid.sum()),
        "adult_small_ml_quarantined_rows": int(adult_small_ml.sum()),
        "unknown_small_ml_quarantined_rows": int(unknown_small_ml.sum()),
        "age_missing_rows": int(ages.isna().sum()),
    }
    out.attrs["eicu_tidal_volume_unit_audit"] = audit
    logger.info(
        "eICU tidal-volume normalization concept=%s audit=%s",
        concept_name,
        audit,
    )
    return out



def _aumc_infusion_rows(frame: pd.DataFrame, source, *, value_column: str) -> pd.DataFrame:
    """Exclude AUMC line flushes and, when declared, intermittent doses.

    R5C-AUMC-004: bag totals are handled by aumc_dextrose after unit and
    concentration conversion. An infusion filter never changes source times.
    """
    params = getattr(source, "params", None) or {}
    out = frame
    if "action" in out.columns:
        flush = out["action"].astype("string").str.strip().str.casefold().eq("flush").fillna(False)
        out = out.loc[~flush]
    mode = str(params.get("intermittent", "keep"))
    if mode == "keep" or out.empty:
        return out
    if mode != "drop":
        raise ValueError("intermittent bags require the aumc_dextrose callback")
    if "iscontinuous" not in out.columns:
        raise ValueError("intermittent='drop' requires iscontinuous")
    intermittent = pd.to_numeric(out["iscontinuous"], errors="coerce").eq(0)
    return out.loc[~intermittent]


def _drop_excluded_statuses(frame: pd.DataFrame, source) -> pd.DataFrame:
    """Drop rows whose status a source excludes (``excluded_statuses``).

    Audit round 2 (V8, F2): MetaVision ``Rewritten`` rows are superseded
    orders.  The duration sources already dropped them, but the rate and
    volume sources kept them, so rates disagreed with durations and MIMIC-III
    total intake was 38% too high.  (D3): eICU ``medication`` orders with
    ``drugordercancelled`` true were never given.  Statuses compare as
    lower-case text, and boolean spellings are one status: the raw eICU CSV
    writes the flag as ``Yes``/``No`` while a converted parquet may hold a
    boolean, so ``"true"`` also excludes ``Yes`` (2026-11-04 audit round 3,
    R3-03: 0 of 5,085 cancelled orders were dropped).
    A declared ``cancel_var`` also excludes nonzero procedure cancellation
    codes; missing and zero codes retain the existing procedure semantics.
    """

    params = getattr(source, "params", None) or {}
    excluded = params.get("excluded_statuses")
    status_var = str(params.get("status_var", "statusdescription"))
    if frame is None:
        return frame
    if excluded and status_var in frame.columns:
        excluded_lower = {_status_token(value) for value in excluded}
        status = frame[status_var].astype("string").str.strip().str.lower()
        status = status.map(_status_token, na_action="ignore")
        frame = frame.loc[~status.isin(excluded_lower).fillna(False)]
    # Procedure cancellation codes are independent of statusdescription.
    cancel_var = params.get("cancel_var")
    if cancel_var and cancel_var in frame.columns:
        cancelled = pd.to_numeric(frame[cancel_var], errors="coerce").fillna(0).ne(0)
        frame = frame.loc[~cancelled]
    return frame


def _declared_filter_column(frame: pd.DataFrame, source, column: str, concept_name):
    """Return the column a row filter names, after the loader's renaming.

    The loader renames a source's value column to the concept name, so a filter
    on ``val_var`` (MIMIC 223849 'Standby') reads the concept column.
    """
    if column in frame.columns:
        return frame[column]
    if concept_name and column == getattr(source, "value_var", None) and concept_name in frame.columns:
        return frame[concept_name]
    return None


_KEEP_UNMAPPED = object()


_EICU_GCS_CODED = re.compile(r"^\s*([1-6])\s*-->\s*(?:\(\s*([EMVemv])\s*([1-6])\s*\))?")
_EICU_GCS_ITEM_LETTER = {"egcs": "E", "mgcs": "M", "motor_response": "M", "vgcs": "V"}
#: GCS charting that says the item was not scored (not a result, not a loss):
#: "Unable to score due to medication", "not assessed", a verbal "T"/"1T"
#: (intubated). Missing on purpose; counted as ``intentional_missing_rows``.
_EICU_GCS_NOT_ASSESSED = re.compile(
    r"^\s*(?:unable\s+to\s+(?:score|assess|evaluate|test)"
    r"|not\s+(?:assessed|scored|testable|evaluated|able\s+to\s+(?:score|assess))"
    r"|untestable|intubated|(?:[1-5]\s*)?t(?:\s*[-(:].*)?$|nt\s*$)",
    re.IGNORECASE,
)


def eicu_gcs_not_assessed(values: pd.Series) -> pd.Series:
    """Rows whose GCS charting says the item was not scored."""
    return values.astype("string").str.contains(_EICU_GCS_NOT_ASSESSED, na=False).astype(bool)


def _eicu_gcs_score(values: pd.Series, letter: str | None = None) -> pd.Series:
    """Numeric GCS item scores, including eICU coded text ('4-->(E4) ...').

    A coded value counts only when the (E/M/V) code, if present, names the
    expected item and repeats the leading score.
    """
    numeric = pd.to_numeric(values, errors="coerce")
    text = values.astype("string")
    parts = text.str.extract(_EICU_GCS_CODED)
    lead = pd.to_numeric(parts[0], errors="coerce")
    item = parts[1].str.upper()
    code = pd.to_numeric(parts[2], errors="coerce")
    agrees = code.isna() | code.eq(lead)
    if letter is not None:
        agrees &= item.isna() | item.eq(letter)
    coded = lead.where(agrees.fillna(False).astype(bool))
    return numeric.fillna(coded)


def _drop_declared_row_exclusions(frame: pd.DataFrame, source, concept_name=None) -> pd.DataFrame:
    """Apply a source's declared row filters before any value callback.

    ``require_empty_var`` keeps rows whose named column is empty: an eICU HICL
    source adds orders without a drugname, and HICL 1694 is also the code of
    1,324 named warfarin orders.  ``exclude_regex`` maps a column to a pattern;
    a row matching any pattern is dropped (eICU potassium given by mouth or tube
    is not intravenous replacement).  2026-11-04 audit round 3, F-12/F-13.
    ``require_regex`` maps a column to a pattern every kept row must match; an
    empty value does not match (MIMIC-III 640 'Significant Events' is an
    extubation only when it says so; an eICU differential is a percentage only
    in rows reported in %).
    ``deduplicate_by`` supplies native observation keys; equal numeric values
    on those keys count once before hourly pooling or signed volume netting.
    """
    params = getattr(source, "params", None) or {}
    empty_var = params.get("require_empty_var")
    patterns = params.get("exclude_regex") or {}
    required = params.get("require_regex") or {}
    deduplicate_by = params.get("deduplicate_by") or []
    if frame is None or frame.empty or (not empty_var and not patterns and not required and not deduplicate_by):
        return frame
    keep = pd.Series(True, index=frame.index)
    if empty_var:
        if empty_var not in frame.columns:
            raise KeyError(f"require_empty_var {empty_var!r} needs that column in extra_vars")
        text = frame[empty_var].astype("string").str.strip()
        keep &= (text.isna() | text.eq("")).fillna(True)
    for column, pattern in dict(patterns).items():
        values = _declared_filter_column(frame, source, column, concept_name)
        if values is None:
            raise KeyError(f"exclude_regex column {column!r} needs that column in extra_vars")
        hit = values.astype("string").str.contains(str(pattern), regex=True, na=False)
        keep &= ~hit.fillna(False)
    for column, pattern in dict(required).items():
        values = _declared_filter_column(frame, source, column, concept_name)
        if values is None:
            raise KeyError(f"require_regex column {column!r} needs that column in extra_vars")
        hit = values.astype("string").str.contains(str(pattern), regex=True, na=False)
        keep &= hit.fillna(False)
    frame = frame.loc[keep.to_numpy()]
    if deduplicate_by:
        if not isinstance(deduplicate_by, list) or not all(isinstance(c, str) for c in deduplicate_by):
            raise TypeError("deduplicate_by must be a list of column names")
        frame = frame.copy()
        frame[concept_name] = parse_source_numeric(frame[concept_name], frame=frame)
        frame = frame.drop_duplicates(subset=[*deduplicate_by, concept_name])
    return frame


_TRUE_STATUS = frozenset({"true", "yes", "y", "t", "1", "1.0"})
_FALSE_STATUS = frozenset({"false", "no", "n", "f", "0", "0.0"})


def _status_token(value) -> str:
    token = str(value).strip().lower()
    if token in _TRUE_STATUS:
        return "true"
    if token in _FALSE_STATUS:
        return "false"
    return token

def _apply_callback(
    frame: pd.DataFrame,
    source: ConceptSource,
    concept_name: str,
    unit_column: Optional[str] = None,
    resolver: Optional['ConceptResolver'] = None,
    patient_ids: Optional[List] = None,
    data_source: Optional['ICUDataSource'] = None,
    interval: Optional[Union[str, pd.Timedelta]] = None,
    *,
    _source_rows_validated: bool = False,
    _capture_dose_spans: bool = False,
) -> pd.DataFrame:
    """Apply ``source``'s callback with its source and effective declaration in context.

    Every first parse of the concept's raw values inside the callback goes
    through :func:`~easyicu.concept.value_kind.parse_source_numeric`, which
    counts (and, for a classless concept, refuses) values that are not
    numbers before they become NaN (D23V-RAW-EARLY).
    """
    from .value_kind import SourceParseContext, current_parse_context, source_parse_context

    table = str(getattr(source, "table", "") or "")
    context = current_parse_context()
    if context is not None and context.concept == concept_name and context.table == table:
        return _apply_callback_body(
            frame, source, concept_name, unit_column, resolver, patient_ids, data_source,
            interval, _source_rows_validated=_source_rows_validated,
        )
    dictionary = getattr(resolver, "dictionary", None)
    definition = dictionary.get(concept_name) if dictionary is not None else None
    context = SourceParseContext(
        database=str(getattr(getattr(data_source, "config", None), "name", "") or ""),
        concept=str(concept_name),
        table=table,
        definition=definition,
        id_column=_patient_id_column(frame, data_source) if isinstance(frame, pd.DataFrame) else None,
    )
    value_column = (
        concept_name if isinstance(frame, pd.DataFrame) and concept_name in frame.columns
        else (getattr(source, "value_var", None) or "value")
    )
    contract = _callback_parse_contract(source)
    # The boundary net judges the column the callback parses, which its
    # owner may declare (eICU iv_exposure reads dosage, not drugname).
    parsed_column = (
        contract.parsed_column
        if contract.parsed_column and isinstance(frame, pd.DataFrame)
        and contract.parsed_column in frame.columns
        else value_column
    )
    raw = None
    if (
        definition is not None
        and getattr(source, "callback", None)
        and isinstance(frame, pd.DataFrame)
        and parsed_column in frame.columns
        and (
            contract.categorical_map
            or not pd.api.types.is_numeric_dtype(frame[parsed_column])
        )
    ):
        raw = frame[parsed_column].copy()
        raw_frame = frame[[c for c in (context.id_column,) if c and c in frame.columns]].copy()
    from .dose_rate import source_rate_scope

    with source_parse_context(context), source_rate_scope(concept_name, interval, capture=_capture_dose_spans):
        result = _apply_callback_body(
            frame, source, concept_name, unit_column, resolver, patient_ids, data_source,
            interval, _source_rows_validated=_source_rows_validated,
        )
        if raw is not None:
            from .value_kind import count_callback_losses

            output_column = (
                concept_name if isinstance(result, pd.DataFrame) and concept_name in result.columns
                else value_column
            )
            count_callback_losses(raw, raw_frame, result, output_column, contract)
    return result


def _callback_parse_contract(source):
    """The parse contract of ``source``'s callback (its owner's declaration, or a map's)."""
    from .eicu_source_callbacks import PARSE_CONTRACTS
    from .value_kind import CallbackParseContract

    expr = str(getattr(source, "callback", "") or "").strip()
    if expr in PARSE_CONTRACTS:
        return PARSE_CONTRACTS[expr]
    if expr.startswith("apply_map("):
        return CallbackParseContract(categorical_map=True)
    return CallbackParseContract()


def _apply_callback_body(
    frame: pd.DataFrame,
    source: ConceptSource,
    concept_name: str,
    unit_column: Optional[str] = None,
    resolver: Optional['ConceptResolver'] = None,
    patient_ids: Optional[List] = None,
    data_source: Optional['ICUDataSource'] = None,
    interval: Optional[Union[str, pd.Timedelta]] = None,
    *,
    _source_rows_validated: bool = False,
) -> pd.DataFrame:
    if not _source_rows_validated and getattr(source, "table", None) == "pharma" and getattr(getattr(data_source, "config", None), "name", "") == "hirid":
        from ..utils.callback_utils import _hirid_valid_pharma_rows

        frame = _hirid_valid_pharma_rows(frame)
    # A source's excluded statuses (MIMIC Rewritten orders, eICU cancelled
    # medication orders) are never data, whatever the value callback.
    frame = _drop_excluded_statuses(frame, source)
    frame = _drop_declared_row_exclusions(frame, source, concept_name)
    callback = source.callback
    if not callback:
        return frame

    expr = callback.strip()
    if expr in GAP_CALLBACKS:
        return prepare_gap(frame, expr)

    if expr == "crrt_state":
        values = frame.get(source.value_var, frame.get(concept_name))
        mode = frame[source.sub_var].eq(227290) & values.notna()
        off = frame[source.sub_var].eq(224146) & values.isin(
            ["Discontinued", "Recirculating"]
        )
        return frame.loc[mode | off].assign(**{concept_name: mode})
    if expr == "family_c_eicu_calcium":
        from .lab_family_c import normalize_eicu_calcium

        value = concept_name if concept_name in frame else "labresult"
        return normalize_eicu_calcium(frame, value, unit_column) if value in frame else frame


    from .eicu_source_callbacks import (
        CALLBACKS as eicu_qc_callbacks, apply as apply_eicu_qc,
        cached_auxiliary_source,
    )

    data_source = cached_auxiliary_source(data_source, resolver, interval)

    if expr in eicu_qc_callbacks:
        return apply_eicu_qc(frame, source, concept_name, data_source)
    if expr == "mimic_prescription_exposure":
        from .mimic_prescription_time import prescription_exposure

        bounds = None if frame.empty else _load_mimic_icu_outtimes(data_source, frame, [_patient_id_column(frame, data_source)])
        return prescription_exposure(frame, source, concept_name, icu_stays=bounds)
    if expr in {"mimic_ecmo_evidence", "mimic_antibacterial_inputs", "mimic_other_vaso", "mimic_rrt_procedures", "mimic_fentanyl_cv_mass", "mimic_positive_dose", "mimic_support_evidence"}:
        from .mimic_support import antibacterial_inputs, ecmo_evidence, fentanyl_cv_mass_rate, other_vaso_points, rrt_procedure_hours, source_values, support_evidence

        if expr == "mimic_ecmo_evidence":
            return ecmo_evidence(frame, source, concept_name)
        if expr == "mimic_support_evidence":
            return support_evidence(frame, source, concept_name)
        if expr == "mimic_positive_dose":
            amount = parse_source_numeric(source_values(frame, source, "amount", concept_name), frame=frame)
            rate = parse_source_numeric(source_values(frame, source, "rate", concept_name), frame=frame)
            return frame.loc[amount.gt(0) | rate.gt(0)].assign(**{concept_name: True})
        if expr == "mimic_antibacterial_inputs":
            return antibacterial_inputs(frame, source, concept_name, data_source)
        if expr in {"mimic_other_vaso", "mimic_rrt_procedures"}:
            id_col = _patient_id_column(frame, data_source)
            bounds = _load_mimic_icu_outtimes(data_source, frame, [id_col])
            owner = rrt_procedure_hours if expr == "mimic_rrt_procedures" else other_vaso_points
            return owner(frame, source, concept_name, icu_stays=bounds)
        normalized = fentanyl_cv_mass_rate(frame, source, concept_name, resolver=resolver, data_source=data_source)
        audit = normalized.attrs["mimic_mass_rate_audit"]
        result = _apply_callback(normalized, replace(source, callback="mimic_rate_cv"), concept_name,
                                 unit_column, resolver=resolver, data_source=data_source, interval=interval)
        result.attrs["mimic_mass_rate_audit"] = audit
        return result

    # Declared SIC flags normally admit continuous rows only. The volume
    # allocator alone owns both bolus and continuous amounts. Nested rate
    # callbacks see the flag removed and do not filter (or fail) again.
    if (
        _SIC_SINGLE_DOSE_FLAG in _declared_extra_vars(source)
        and expr != "sicdb_volume_allocate"
    ):
        frame = _drop_sic_single_doses(frame, source, concept_name)
        source = _without_single_dose_flag(source)

    if expr == "miiv_specimen_site":
        from .blood_gas_specimen import restrict_to_specimen_site

        return restrict_to_specimen_site(frame, source, concept_name, data_source)

    arterial_only, inner_callback = parse_arterial_specimen_callback(expr)
    mixed_venous_only, mixed_inner = parse_mixed_venous_specimen_callback(expr)
    if arterial_only or mixed_venous_only:
        # The specimen rule is owned by blood_gas_specimen; the wrapped value
        # callback (for example a kPa conversion) then runs on the kept rows.
        restrict = (
            restrict_to_arterial_specimens if arterial_only
            else restrict_to_mixed_venous_specimens
        )
        inner_callback = inner_callback if arterial_only else mixed_inner
        frame = restrict(frame, data_source=data_source, concept_name=concept_name)
        if inner_callback is None:
            return frame
        return _apply_callback(
            frame,
            replace(source, callback=inner_callback),
            concept_name,
            unit_column,
            resolver=resolver,
            patient_ids=patient_ids,
            data_source=data_source,
            interval=interval,
        )

    if expr in {
        "aumc_tidal_volume_set", "aumc_rrt_evidence", "aumc_central_saturation",
        "aumc_dextrose", "aumc_respiratory_modes", "aumc_positive_dose",
    }:
        from .aumc_sources import apply_source_rule

        return apply_source_rule(frame, source, concept_name, data_source, unit_column)

    if expr == RASS_SCALE_CALLBACK:
        # eICU sedation scores keep RASS-scale rows only (owner: eicu_sedation_scale).
        return restrict_to_rass_scale(frame, data_source=data_source, concept_name=concept_name)

    if expr == "sicdb_airway_attributed_ventilation":
        # SICdb ventilator settings count as invasive ventilation only next to
        # a documented airway; the rule lives in sicdb_ventilation.
        from .sicdb_ventilation import apply_sicdb_attributed_ventilation

        return apply_sicdb_attributed_ventilation(
            frame, concept_name=concept_name, data_source=data_source
        )

    if expr.startswith("sicdb_"):
        from .sicdb_sources import apply_source

        return apply_source(frame, source=source, concept_name=concept_name, data_source=data_source)

    if expr == "emar_nsaid_administration":
        from .emar_nsaid import apply_emar_nsaid

        return apply_emar_nsaid(frame, concept_name, data_source)

    if expr == "emar_furosemide_equivalent":
        # MIMIC-IV eMAR loop-diuretic doses, deduplicated against inputevents
        # (owner: emar_diuretics; conversion: diuretics).
        from .emar_diuretics import apply_emar_furosemide_equivalent

        return apply_emar_furosemide_equivalent(
            frame, source=source, concept_name=concept_name, data_source=data_source
        )

    if expr == "eicu_order_exposure_duration":
        # eICU vasopressor orders of stays that chart no infusion are exposure
        # spans (owner: eicu_vasopressor_orders).
        from .eicu_vasopressor_orders import apply_order_exposure

        return apply_order_exposure(
            frame, source=source, concept_name=concept_name, data_source=data_source
        )

    if expr == "hirid_apache_admission":
        # HiRID admission type from the APACHE group (owner: hirid_admission).
        from .hirid_admission import apply_apache_admission

        return apply_apache_admission(
            frame, source=source, concept_name=concept_name,
            id_col="patientid", time_col=source.index_var or "datetime",
        )

    # sic_exclude_admission_years(<year>, ...): a SICdb item whose meaning
    # changed with the charting system.  In 2013 admissions about 720 'TV (exp)'
    # holds the minute volume (median 7.9 L/min; about 280 rows of 100-2000 mL/min
    # survived the tidal-volume bounds) (2026-11-04 audit round 3, M P6).
    match = re.fullmatch(r"sic_exclude_admission_years\(([\d,\s]+)\)", expr)
    if match:
        years = {int(y) for y in re.findall(r"\d+", match.group(1))}
        if frame.empty or "CaseID" not in frame.columns:
            return frame
        if data_source is None:
            raise ValueError("sic_exclude_admission_years requires a data source for cases.AdmissionYear")
        cases = data_source.load_table("cases", columns=["CaseID", "AdmissionYear"], verbose=False)
        cases = getattr(cases, "data", cases)
        by_case = cases.drop_duplicates(subset=["CaseID"], keep="last").set_index("CaseID")["AdmissionYear"]
        year = pd.to_numeric(frame["CaseID"].map(by_case), errors="coerce")
        return frame.loc[~year.isin(years).to_numpy()]

    if expr == "emar_administered":
        from .emar_administration import keep_administered

        return keep_administered(frame, concept_name=concept_name)

    if expr == "furosemide_equivalent":
        # Loop-diuretic dose equivalence is owned by concept/diuretics.py
        # (2026-11-03 extraction audit #19).
        from .diuretics import furosemide_equivalent

        definition = getattr(resolver, "dictionary", {}).get(concept_name)
        return furosemide_equivalent(
            frame,
            concept_name=concept_name,
            value_var=source.value_var,
            unit_var=source.unit_var,
            params=source.params,
            data_source=data_source,
            maximum=definition.maximum if definition is not None else _get_concept_bounds(concept_name, 'max'),
        )

    if expr == "transform_fun(miiv_age)":
        from .callbacks import miiv_age

        value_column = concept_name if concept_name in frame else source.value_var
        return miiv_age(frame, data_source=data_source, value_column=value_column)

    if expr == EICU_HOSPITAL_STATUS_BINDING:
        value_column = concept_name if concept_name in frame else source.value_var
        return frame.assign(**{concept_name: hospital_mortality_status_from_discharge(frame[value_column])})

    if expr == "identity_callback":
        return frame

    if expr == "mimiciii_oxygen_device_event":
        # 467 "O2 Delivery Device" ends ventilation only when it records an
        # oxygen-therapy device, using the same reference classification as
        # mimiciii_chart_ventilation_intervals. "Ventilator" and other values
        # are not an end (11-03 extraction audit: any value counted).
        value_column = (
            concept_name
            if concept_name in frame.columns
            else source.value_var
            if source.value_var and source.value_var in frame.columns
            else None
        )
        if value_column is None:
            raise KeyError("mimiciii_oxygen_device_event requires the VALUE column")
        values = frame[value_column].astype("string")
        oxygen = values.isin(
            _MIMICIII_CAREVUE_OXYGEN_VALUES | _MIMICIII_METAVISION_OXYGEN_VALUES
        ).fillna(False)
        return frame.loc[oxygen.to_numpy()].assign(**{concept_name: True})

    if expr == "mimiciii_chart_ventilation_intervals":
        value_column = (
            concept_name
            if concept_name in frame.columns
            else source.value_var
            if source.value_var and source.value_var in frame.columns
            else None
        )
        id_column = next(
            (
                candidate
                for candidate in ("icustay_id", "stay_id")
                if candidate in frame.columns
            ),
            None,
        )
        time_column = source.index_var or "charttime"
        item_column = source.sub_var or "itemid"
        required = {
            value_column,
            id_column,
            time_column,
            item_column,
        }
        if None in required or not required.issubset(frame.columns):
            raise KeyError(
                "mimiciii_chart_ventilation_intervals requires ICU stay, "
                "chart time, ITEMID and VALUE columns"
            )

        itemids = pd.to_numeric(frame[item_column], errors="coerce")
        values = frame[value_column].astype("string")
        valid = itemids.isin(_MIMICIII_VENT_CLASSIFICATION_ITEMIDS)
        valid &= values.notna() & frame[time_column].notna()
        # Inactive mode rows neither initiate nor bridge an invasive episode.
        inactive = values.str.strip().str.casefold().isin({"standby", "stand by", "ambient", "off", "not applicable"})
        valid &= ~(itemids.isin([720, 223848, 223849]) & inactive)
        if "error" in frame.columns:
            valid &= pd.to_numeric(frame["error"], errors="coerce").ne(1)

        itemids = itemids.loc[valid]
        values = values.loc[valid]
        classified = frame.loc[valid, [id_column, time_column]].copy()
        classified["mech_vent"] = itemids.isin(
            _MIMICIII_INVASIVE_VENT_SETTING_ITEMIDS
        )
        classified.loc[
            itemids.eq(720) & values.eq("Other/Remarks"), "mech_vent"
        ] = False
        classified.loc[
            itemids.eq(223848) & values.eq("Other"), "mech_vent"
        ] = False
        classified.loc[itemids.eq(467), "mech_vent"] = values.eq("Ventilator")
        classified["oxygen_therapy"] = (
            itemids.eq(226732) & values.isin(_MIMICIII_METAVISION_OXYGEN_VALUES)
        ) | (
            itemids.eq(467) & values.isin(_MIMICIII_CAREVUE_OXYGEN_VALUES)
        )
        classified["extubated"] = itemids.eq(640) & values.isin(
            {"Extubated", "Self Extubation"}
        )

        # The MIT-LCP reference classification unions explicit MetaVision
        # extubation procedures before constructing episodes. Restrict this
        # small auxiliary read to stays that already have relevant chart
        # evidence so a cohort extraction cannot widen into a whole-table read.
        if data_source is not None and not classified.empty:
            from ..datasource import FilterOp, FilterSpec

            stay_ids = classified[id_column].dropna().unique().tolist()
            try:
                extubation_table = data_source.load_table(
                    "procedureevents_mv",
                    columns=[id_column, "starttime", "itemid", "statusdescription", "cancelreason"],
                    filters=[
                        FilterSpec(
                            column="itemid",
                            op=FilterOp.IN,
                            value=[227194, 225468, 225477],
                        ),
                        FilterSpec(
                            column=id_column,
                            op=FilterOp.IN,
                            value=stay_ids,
                        ),
                    ],
                    verbose=False,
                )
                extubation = (
                    extubation_table.data
                    if hasattr(extubation_table, "data")
                    else extubation_table
                )
            except TYPED_VALUE_FAILURES:
                raise  # a typed failure keeps its type (D10D)
            except Exception as exc:
                database = getattr(
                    getattr(data_source, "config", None), "name", "mimic"
                )
                raise ConceptExtractionUnavailable(
                    concept_id=concept_name,
                    database=str(database),
                    stage="load_procedure_extubation",
                    detail=(
                        "MIMIC-III reference ventilation episodes require "
                        f"procedure extubation markers ({exc})"
                    ),
                    cause=exc,
                ) from exc

            if not extubation.empty:
                extubation = _drop_excluded_statuses(extubation, ConceptSource(params={
                    "excluded_statuses": ["Rewritten", "Cancelled", "Canceled"],
                    "status_var": "statusdescription", "cancel_var": "cancelreason",
                }))
                extubation = extubation.loc[
                    extubation[id_column].isin(stay_ids)
                    & extubation["starttime"].notna(),
                    [id_column, "starttime"],
                ].rename(columns={"starttime": time_column})
                extubation["mech_vent"] = False
                extubation["oxygen_therapy"] = False
                extubation["extubated"] = True
                classified = pd.concat(
                    [classified, extubation], ignore_index=True, sort=False
                )

        classified = (
            classified.groupby([id_column, time_column], as_index=False)
            [["mech_vent", "oxygen_therapy", "extubated"]]
            .max()
        )
        return _mimiciii_ventilation_interval_rows(
            classified,
            id_column=id_column,
            time_column=time_column,
            concept_name=concept_name,
        )

    if expr == "mimiciii_explicit_ventilation_interval":
        # MIMIC-III MetaVision records delivered invasive/non-invasive
        # ventilation as explicit procedure intervals (ITEMID 225792/225794).
        # Cancelled orders and zero-length rows do not establish exposure.
        value_column = (
            concept_name
            if concept_name in frame.columns
            else source.value_var
            if source.value_var and source.value_var in frame.columns
            else source.sub_var
            if source.sub_var and source.sub_var in frame.columns
            else None
        )
        if value_column is None:
            raise KeyError(
                "mimiciii_explicit_ventilation_interval requires an ITEMID value column"
            )

        itemids = pd.to_numeric(frame[value_column], errors="coerce")
        valid = itemids.isin({225792, 225794})
        cancel_var = str(source.params.get("cancel_var", "cancelreason"))
        if cancel_var in frame.columns:
            cancelled = (
                pd.to_numeric(frame[cancel_var], errors="coerce")
                .fillna(0)
                .ne(0)
            )
            valid &= ~cancelled
        status_var = str(source.params.get("status_var", "statusdescription"))
        if status_var in frame.columns:
            valid &= ~frame[status_var].astype("string").str.strip().str.lower().eq(
                "rewritten"
            ).fillna(False)
        if "dur_var" in frame.columns:
            valid &= pd.to_numeric(
                frame["dur_var"], errors="coerce"
            ).gt(0)

        out = frame.loc[valid].copy()
        out[value_column] = pd.to_numeric(
            out[value_column], errors="coerce"
        ).map({225792: "invasive", 225794: "noninvasive"})
        if "dur_var" in out.columns:
            from ..table.duration import UNIT_MINUTES, set_dur_var_unit

            set_dur_var_unit(out, UNIT_MINUTES)
        return out

    if expr == "eicu_invasive_airway_evidence":
        # respiratoryCare is a history table. ventstartoffset is evidence of
        # initiation, while respCareStatusOffset is only the time at which the
        # history row was entered. Emit a left-censored start point and never
        # manufacture a continuous interval from those two different claims.
        value_column = (
            concept_name
            if concept_name in frame.columns
            else source.value_var
            if source.value_var and source.value_var in frame.columns
            else source.sub_var
            if source.sub_var and source.sub_var in frame.columns
            else None
        )
        if value_column is None:
            raise KeyError(
                "eicu_invasive_airway_evidence requires an airway value column"
            )
        start_column = source.index_var or "ventstartoffset"
        if start_column not in frame.columns:
            raise KeyError(
                "eicu_invasive_airway_evidence requires ventstartoffset"
            )
        id_column = next(
            (
                candidate
                for candidate in ("patientunitstayid", "stay_id")
                if candidate in frame.columns
            ),
            None,
        )

        start = pd.to_numeric(frame[start_column], errors="coerce")
        effective_start = start.clip(lower=0)
        invasive_airways = {
            "Oral ETT",
            "Nasal ETT",
            "Double-Lumen Tube",
            "Cricothyrotomy",
        }
        valid = start.notna() & frame[value_column].isin(invasive_airways)
        out = frame.loc[valid].copy()
        out[start_column] = effective_start.loc[valid]
        out[value_column] = "invasive"

        # Successive respiratoryCare history rows repeat the same start.
        if id_column and id_column in out.columns:
            out = (
                out.drop_duplicates(
                    subset=[id_column, start_column, value_column], keep="first"
                )
                .sort_index()
            )
        return out

    if expr == "eicu_respiratory_device_ventilation_evidence":
        value_column = (
            concept_name
            if concept_name in frame.columns
            else source.value_var
            if source.value_var and source.value_var in frame.columns
            else None
        )
        if value_column is None:
            raise KeyError(
                "eicu_respiratory_device_ventilation_evidence requires a value column"
            )
        normalized = frame[value_column].astype("string").str.strip().str.lower()
        mapped = normalized.map(
            {
                "ventilator": "invasive",
                "mechanical ventilator": "invasive",
                "ett": "invasive",
                "bi-pap": "noninvasive",
                "bipap": "noninvasive",
                "cpap": "noninvasive",
            }
        )
        out = frame.loc[mapped.notna()].copy()
        out[value_column] = mapped.loc[mapped.notna()]
        return out

    if expr == "eicu_ventilator_setting_evidence":
        from .eicu_ventilation_windows import setting_evidence

        value_column = (
            concept_name
            if concept_name in frame.columns
            else source.value_var
            if source.value_var and source.value_var in frame.columns
            else None
        )
        label_column = source.sub_var or "respchartvaluelabel"
        if value_column is None or label_column not in frame.columns:
            raise KeyError(
                "eicu_ventilator_setting_evidence requires respchartvaluelabel and a value column"
            )
        return setting_evidence(
            frame, label_column=label_column, value_column=value_column,
            id_column=next((c for c in ("patientunitstayid",) if c in frame.columns), None),
            time_column=source.index_var or "respchartoffset",
            data_source=data_source,
        )

    if expr == "eicu_gcs_coded":
        # eICU per-item GCS forms chart '4-->(E4) spontaneous'; numeric
        # conversion lost about 251,120 such rows (about 7,420 stays).  The leading score
        # is kept when it agrees with the (E/M/V) code that follows it
        # (2026-11-04 audit round 4, R4-043/048/055).
        value_column = (
            concept_name if concept_name in frame.columns
            else source.value_var if source.value_var and source.value_var in frame.columns
            else "nursingchartvalue"
        )
        if value_column not in frame.columns:
            raise KeyError("eicu_gcs_coded requires the nursecharting value column")
        frame = frame.copy()
        letter = _EICU_GCS_ITEM_LETTER.get(concept_name or "")
        # The real parse point: "not scored" charting is missing on purpose.
        frame[value_column] = parse_source_numeric(
            frame[value_column], frame=frame,
            parser=lambda raw: _eicu_gcs_score(raw, letter),
            intentional_missing=eicu_gcs_not_assessed(frame[value_column]),
        )
        return frame

    if expr == "eicu_treatment_ventilation_evidence":
        value_column = (
            concept_name
            if concept_name in frame.columns
            else source.value_var
            if source.value_var and source.value_var in frame.columns
            else None
        )
        if value_column is None:
            raise KeyError(
                "eicu_treatment_ventilation_evidence requires treatmentstring"
            )
        normalized = frame[value_column].astype("string").str.strip().str.lower()
        noninvasive = normalized.str.contains(
            r"non[- ]?invasive ventilation", regex=True, na=False
        )
        invasive = normalized.str.contains(
            "mechanical ventilation", regex=False, na=False
        ) & ~noninvasive
        out = frame.loc[invasive | noninvasive].copy()
        out.loc[invasive, value_column] = "invasive"
        out.loc[noninvasive, value_column] = "noninvasive"
        return out

    if expr in {
        "eicu_tidal_volume_mixed_scale",
        "eicu_tidal_volume_drager_l_to_ml",
        "eicu_tidal_volume_explicit_ml",
    }:
        value_column = (
            concept_name
            if concept_name in frame.columns
            else source.value_var
            if source.value_var and source.value_var in frame.columns
            else None
        )
        id_column = next(
            (
                candidate
                for candidate in ("patientunitstayid", "stay_id")
                if candidate in frame.columns
            ),
            None,
        )
        if id_column is None:
            ages = pd.Series(np.nan, index=frame.index, dtype="float64")
        else:
            ages = _load_eicu_tidal_volume_ages(
                frame,
                id_column=id_column,
                data_source=data_source,
            )
        result = _normalize_eicu_tidal_volume_frame(
            frame,
            concept_name=concept_name,
            value_column=value_column,
            id_column=id_column,
            label_column=source.sub_var,
            ages=ages,
            force_liters=expr == "eicu_tidal_volume_drager_l_to_ml",
            force_milliliters=expr == "eicu_tidal_volume_explicit_ml",
        )
        # The deprecated ConceptLoader invokes callbacks before its standard
        # value/time projection.  Preserve that compatibility route without
        # changing the main resolver, which already presents concept_name.
        if concept_name not in frame.columns and value_column in result.columns:
            result = result.rename(columns={value_column: "value"})
            if "respchartoffset" in result.columns and "time" not in result.columns:
                result = result.rename(columns={"respchartoffset": "time"})
        return result

    if expr in ("vent_mode_control", "vent_mode_seq"):
        # Harmonise a native ventilator-mode label/code onto one axis (control | seq)
        # via the per-DB map in data/vent_mode_map.json. See apply_vent_mode_frame.
        from .callbacks import apply_vent_mode_frame
        axis = "control" if expr == "vent_mode_control" else "seq"
        out_column = "vent_mode" if expr == "vent_mode_control" else "vent_breath_seq"
        val_col = concept_name if concept_name in frame.columns else (source.value_var or "value")
        db_name = getattr(getattr(data_source, "config", None), "name", None)
        result = apply_vent_mode_frame(frame, val_col, db_name, axis, out_column)
        # rename the harmonised column to concept_name if the loader expects it there
        if out_column in result.columns and concept_name != out_column:
            result = result.rename(columns={out_column: concept_name})
        return result

    if expr == "aumc_death":
        # In-hospital mortality, matching ricu's aumc_death:
        #   x[, val_var := is_true(dateofdeath - dischargedat < hours(72L))]
        # i.e. died within 72h of ICU discharge. AmsterdamUMCdb has no hospital discharge
        # date, so ricu uses this 72h-of-ICU-discharge window as its in-hospital proxy
        # (it captures in-ICU deaths plus early post-ICU-discharge deaths). We keep this
        # ricu-faithful; the proxy nature is documented in Table 1's footnote.
        #   index_var = dateofdeath, value_var = dischargedat (renamed to concept_name by
        #   the loader). Both are in MINUTES as delivered by the loader.
        #
        # BUG HISTORY (fixed 2026-07-16): the threshold was hard-coded as 72h in
        # MILLISECONDS (259,200,000) while the loader delivers minutes, so the window was a
        # no-op and every patient with a registry `dateofdeath` was flagged. The declared
        # source contract is now applied deterministically in minutes. Endpoint semantics
        # must never switch based on the mortality prevalence of the requested cohort.
        df = frame.copy()
        dod_col = (source.index_var if (source.index_var and source.index_var in df.columns)
                   else ('dateofdeath' if 'dateofdeath' in df.columns else None))
        dis_col = (concept_name if concept_name in df.columns
                   else ('dischargedat' if 'dischargedat' in df.columns else None))
        if dod_col is None or dis_col is None:
            raise ValueError(
                "aumc_death requires dateofdeath and dischargedat in loader-minute units"
            )
        dod = pd.to_numeric(df[dod_col], errors='coerce')
        dis = pd.to_numeric(df[dis_col], errors='coerce')
        from ..source_death_times import aumc_registry_death_after_discharge

        dod = aumc_registry_death_after_discharge(dod, dis, day=24 * 60)
        # Minute offsets from ms clocks: a difference of exactly 72 h is not < 72 h (lead-r13 A8).
        died = (dod.notna() & lt(dod - dis, 72 * 60)).fillna(False)
        # 2026-11-03 audit round 2 (R2-03): an ICU discharge to 'Overleden'
        # is a death in the ICU, also without a dateofdeath (57 stays), and
        # its time is the ICU discharge: dateofdeath is a date and fell
        # before ICU admission for 12.6% of these deaths.
        in_icu = pd.Series(False, index=df.index)
        for c in ('destination', 'Destination'):
            if c in df.columns:
                in_icu = df[c].astype('string').str.strip().str.lower().eq('overleden').fillna(False)
                break
        died = died | (in_icu & dis.notna())
        dod = dod.where(~in_icu, dis)
        # 2026-11-03 extraction audit 2: a stay with a recorded ICU discharge
        # and no death within 72h of it is a survivor of this endpoint and is
        # False, as hospital_expire_flag = 0 is on MIMIC and eICU.  The
        # previous ricu convention (survivors NA) left AUMC death all-TRUE.
        # Without a discharge time the endpoint stays unknown (NA).  A
        # survivor's row is timed at ICU discharge, where its status is
        # established (as eICU's rows are timed at hospital discharge):
        # an untimed row would be dropped by the hourly grid.
        survived = ~died & dis.notna()
        death_values = pd.Series(index=df.index, dtype=object)
        death_values[died] = True
        death_values[survived] = False
        df[concept_name] = death_values
        df[dod_col] = dod.where(~survived, dis)
        return df

    # 🔧 SICdb death callback — in-hospital mortality via HospitalDischargeType.
    if expr == "sic_death":
        df = frame.copy()
        # In-hospital mortality: a HospitalDischargeType labelled Deceased
        # (1.0.6) or Sterbefall (1.0.8) in d_references.
        #
        # PREVIOUS BUG (fixed 2026-07-16): death was flagged whenever OffsetOfDeath was
        # non-null. OffsetOfDeath carries registry deaths up to ~1yr of follow-up (median
        # 43 days post-admission), so this reported ~annual mortality (18.6%, == mort_365d)
        # rather than in-hospital mortality (7.8%). ricu does not define SICdb `death`;
        # HospitalDischargeType is the source's hospital discharge disposition.
        #
        # OffsetOfDeath (val_var==index_var) is renamed to concept_name before this
        # callback; reuse it as the death charttime (seconds -> hours) where present.
        offset_secs = None
        for c in ['OffsetOfDeath', 'offsetofdeath', concept_name]:
            if c in df.columns:
                offset_secs = pd.to_numeric(df[c], errors='coerce')
                break
        disp_col = None
        for c in ['HospitalDischargeType', 'hospitaldischargetype']:
            if c in df.columns:
                disp_col = c
                break
        if disp_col is None:
            raise ValueError(
                "sic_death requires HospitalDischargeType; OffsetOfDeath alone "
                "cannot identify in-hospital mortality"
            )
        from ..source_death_times import (
            SicReferenceUnavailable, sic_discharge_codes, sic_recorded_death,
        )

        if data_source is None:
            raise SicReferenceUnavailable("sic_death needs d_references to read discharge types")
        references = data_source.load_table(
            "d_references", columns=["ReferenceGlobalID", "ReferenceValue", "ReferenceName"],
            verbose=False,
        )
        codes = sic_discharge_codes(references.data if hasattr(references, "data") else references)
        disp = pd.to_numeric(df[disp_col], errors='coerce')
        state = next(
            (df[c] for c in ('DischargeState', 'dischargestate') if c in df.columns),
            pd.Series(np.nan, index=df.index),
        )
        # Deceased / Sterbefall in hospital, or verstorben at ICU discharge.
        died = sic_recorded_death(disp, state, codes)
        # 2026-11-03 audit round 2 (R2-03): any surviving discharge type is
        # False, timed at ICU discharge (cases.TimeOfStay); an unrecorded
        # disposition stays NA.
        survived = disp.isin(codes.survived) & ~died
        death_values = pd.Series(index=df.index, dtype=object)
        death_values[died] = True
        death_values[survived] = False
        df[concept_name] = death_values
        stay_secs = None
        for c in ['TimeOfStay', 'timeofstay']:
            if c in df.columns:
                stay_secs = pd.to_numeric(df[c], errors='coerce')
                break
        # A death recorded without any OffsetOfDeath is timed at ICU discharge
        # (R3-15); a non-finite offset is unusable and stays untimed.
        offset_missing = (
            offset_secs.isna() if offset_secs is not None else pd.Series(True, index=df.index)
        )
        if stay_secs is None and bool(survived.any() or (died & offset_missing).any()):
            raise ValueError(
                "sic_death requires cases.TimeOfStay to time a survivor, or a "
                "death without OffsetOfDeath, at ICU discharge"
            )
        df['charttime'] = np.nan
        if bool(survived.any()) or bool(died.any()):
            # Official SICdb semantics: OffsetOfDeath counts seconds from the
            # primary admission. cases.ICUOffset is the first transfer to an
            # intensive or intermediate care unit; subtract it to express
            # death on that source clock, without claiming an ICU-only origin.
            icu_offset = None
            for c in ['ICUOffset', 'icuoffset']:
                if c in df.columns:
                    icu_offset = pd.to_numeric(df[c], errors='coerce')
                    break
            if icu_offset is None and data_source is not None:
                id_col = next(
                    (c for c in ('CaseID', 'caseid') if c in df.columns), None
                )
                if id_col is not None:
                    try:
                        cases = data_source.load_table(
                            "cases", columns=[id_col, "ICUOffset"], verbose=False
                        )
                        cases_df = cases.data if hasattr(cases, "data") else cases
                        origins = cases_df[[id_col, "ICUOffset"]].drop_duplicates(
                            subset=[id_col], keep="last"
                        )
                        icu_offset = pd.to_numeric(
                            df[id_col].map(
                                origins.set_index(id_col)["ICUOffset"]
                            ),
                            errors="coerce",
                        )
                    except StorageIntegrityError:
                        raise
                    except Exception:
                        icu_offset = None
            if icu_offset is None or not bool((np.isfinite(icu_offset) & (icu_offset >= 0)).fillna(False).any()):
                raise ValueError(
                    "sic_death requires cases.ICUOffset to express the death "
                    "time on the ICU clock"
                )
            usable_origin = (np.isfinite(icu_offset) & (icu_offset >= 0)).fillna(False)
            missing_origin = died & ~usable_origin
            if bool(missing_origin.any()):
                raise ValueError(
                    "sic_death found in-hospital death(s) without a usable "
                    "cases.ICUOffset"
                )
            valid_event = pd.Series(False, index=df.index)
            if offset_secs is not None:
                valid_event = np.isfinite(offset_secs).fillna(False)
                # A recorded death a little before the ICU transfer is a
                # death of this stay at its start (2026-11-04 audit round 3).
                death_hours = ((offset_secs - icu_offset) / 3600.0).clip(lower=0)
                df.loc[died & valid_event, 'charttime'] = death_hours[died & valid_event]
            if stay_secs is not None:
                # The ICU episode ends at TimeOfStay on the ICUOffset clock,
                # as the loader's episode bound does.  A death without
                # OffsetOfDeath is timed there too (R3-15).
                discharge_hours = (stay_secs - icu_offset) / 3600.0
                timed_at_discharge = (survived | (died & offset_missing)) & usable_origin
                df.loc[timed_at_discharge, 'charttime'] = discharge_hours[timed_at_discharge]
        known = (died | (survived & pd.to_numeric(df['charttime'], errors='coerce').notna())).to_numpy()
        df = df.loc[known].copy()
        df[concept_name] = died.to_numpy()[known]
        # charttime is already on the ICU clock in hours.  Undeclared, the SICdb
        # alignment fallback reads any column whose batch maximum exceeds 5000
        # as raw seconds and subtracts ICUOffset again, so a batch holding one
        # registry death after hour 5000 moved every death in it earlier, and
        # the result depended on the batch (lead-r13).
        df.attrs["easyicu_time_columns"] = {
            **df.attrs.get("easyicu_time_columns", {}),
            "charttime": "icu_relative_hours",
        }
        return df

    # 🔧 HiRID death callback — matches R ricu hirid_death (callback-itm.R:197)
    # R ricu flow:
    #   1. Load observations for variableid IN [110, 200]
    #   2. dt_gforce(x, "last", by=idc, vars=idx) → last observation time per patient
    #   3. load_id(env[["general"]], cols="discharge_status") → load general table
    #   4. merge with dead patients → keep only patients who died
    #   5. Set val_var = TRUE
    # 🚀 优化: variableids 110, 200 有 115M 行（高频数据），
    #    直接在 DuckDB 中 GROUP BY patientid → MAX(datetime) 避免加载全量。
    if expr == "hirid_death":
        id_col = 'patientid'
        
        # Step 1: Load general table and find dead patients
        #
        # Every failure below used to be swallowed into ``dead_pids = set()``,
        # which returns an empty frame — indistinguishable from "nobody in this
        # cohort died". A missing file, a permission change, an upstream rename
        # of ``discharge_status`` or a DuckDB error therefore reported HiRID
        # mortality as zero, and the analysis downstream ran normally on it.
        # An outcome concept must not have a silent zero as its failure mode.
        if data_source is None:
            raise ConceptExtractionUnavailable(
                concept_id=concept_name,
                database='hirid',
                stage='load_general',
                detail=(
                    'no data source was supplied, so discharge status could '
                    'not be read'
                ),
            )
        try:
            general_tbl = data_source.load_table('general', columns=[id_col, 'discharge_status'])
            general_df = general_tbl.data if hasattr(general_tbl, 'data') else general_tbl
            if not isinstance(general_df, pd.DataFrame):
                general_df = pd.DataFrame(general_df)
            if 'discharge_status' not in general_df.columns:
                raise KeyError("general table has no 'discharge_status' column")
            status = general_df['discharge_status'].astype(str).str.lower()
            dead_pids = set(general_df.loc[status == 'dead', id_col].unique())
            # 2026-11-03 audit round 2 (R2-03): survivors are False at their
            # last observation, not missing (death was all-TRUE).
            alive_pids = set(general_df.loc[status == 'alive', id_col].unique())
        except TYPED_VALUE_FAILURES:
            raise  # a typed failure keeps its type (D10D)
        except Exception as exc:
            raise ConceptExtractionUnavailable(
                concept_id=concept_name,
                database='hirid',
                stage='load_general',
                detail=f'the general table could not be read ({exc})',
                cause=exc,
            ) from exc

        # Narrow to the cohort before deciding anything. `dead_pids` is every
        # death in the source; the caller asked about `patient_ids`. Guarding
        # on the wider set made a cohort of survivors raise, because the
        # database recorded a death somewhere else.
        cohort_dead = deaths_within_cohort(dead_pids, patient_ids)
        cohort_alive = deaths_within_cohort(alive_pids, patient_ids)

        # Reached only after a successful read: the source was legible and
        # nobody in this cohort has a known discharge status.
        if not cohort_dead and not cohort_alive:
            return frame.head(0) if hasattr(frame, 'head') else pd.DataFrame()
        
        # Step 2: 🚀 使用 DuckDB 直接聚合获取最后观测时间（避免加载 115M 行）
        last_obs = None
        aggregation_error: Optional[BaseException] = None
        if data_source is not None and hasattr(data_source, 'base_path'):
            read_exprs = hirid_observation_read_exprs(data_source)
            if read_exprs is not None:
                try:
                    conn = duckdb_spill.connect()
                    conn.execute("SET memory_limit = '2GB'")
                    # 🚀 perf B1 + B2 (hirid_death secondary callback path):
                    # same union_by_name + inline IN list issue as the primary
                    # fast path in load_concepts. Drop union_by_name=true
                    # (same-dir bucket parquets share schema) and register
                    # dead_pids as a DuckDB view rather than a giant inline
                    # IN list. Try/except falls back to safe union_by_name.
                    (
                        _ldd_read_expr_fast,
                        _ldd_read_expr_safe,
                        _ldd_layout,
                    ) = read_exprs
                    conn.register(
                        "_ldd_dead_pids",
                        pd.DataFrame({"patientid": list(cohort_dead | cohort_alive)}),
                    )
                    _ldd_q_tpl = """
                        SELECT obs.patientid, MAX(obs.datetime) AS datetime
                        FROM {read_expr} AS obs
                        WHERE obs.variableid IN (110, 200)
                          AND obs.patientid IN (SELECT patientid FROM _ldd_dead_pids)
                        GROUP BY obs.patientid
                    """
                    try:
                        last_obs = conn.execute(
                            _ldd_q_tpl.format(read_expr=_ldd_read_expr_fast)
                        ).fetchdf()
                    except Exception:
                        last_obs = conn.execute(
                            _ldd_q_tpl.format(read_expr=_ldd_read_expr_safe)
                        ).fetchdf()
                    finally:
                        try:
                            conn.unregister("_ldd_dead_pids")
                        except Exception:
                            pass
                    conn.close()
                except TYPED_VALUE_FAILURES:
                    raise
                except Exception as exc:
                    # Kept as a fallback, not as a result: the in-memory frame
                    # below may still be able to answer. Remembered so that if
                    # it cannot, the raise reports the real cause instead of
                    # an empty table.
                    aggregation_error = exc

        # Fallback: 使用已加载的 frame（旧行为）
        if last_obs is None or last_obs.empty:
            df = frame.copy() if hasattr(frame, 'copy') else pd.DataFrame()
            if id_col in df.columns:
                time_col = 'datetime' if 'datetime' in df.columns else ('charttime' if 'charttime' in df.columns else None)
                if time_col:
                    last_obs = df.groupby(id_col, as_index=False).agg({time_col: 'max'})
                    last_obs = last_obs[last_obs[id_col].isin(cohort_dead | cohort_alive)]

        if cohort_dead and (last_obs is None or last_obs.empty):
            # ``cohort_dead`` is non-empty here — the general table says these
            # patients died. Returning an empty frame would report zero deaths
            # while the source we just read says otherwise, so the emptiness is
            # a failure to time the deaths, not an absence of them.
            raise ConceptExtractionUnavailable(
                concept_id=concept_name,
                database='hirid',
                stage='last_observation',
                detail=(
                    f'{len(cohort_dead)} patient(s) in this cohort are recorded '
                    'as deceased in the general table, but no last observation '
                    'time could be obtained for any of them'
                    + (
                        f' (aggregation failed: {aggregation_error})'
                        if aggregation_error is not None
                        else ''
                    )
                ),
                cause=aggregation_error,
            )

        if last_obs is None or last_obs.empty:
            # Survivors only, none timed: their status stays missing.
            return frame.head(0) if hasattr(frame, 'head') else pd.DataFrame()

        # Some deaths timed, some not: the result under-reports mortality by
        # exactly the shortfall, and nothing downstream can see it happened.
        _refuse_untimed_deaths(
            database='hirid',
            concept_id=concept_name,
            timing_ids=(110, 200),
            timed=len(set(last_obs[id_col]) & cohort_dead),
            untimed=cohort_dead - set(last_obs[id_col]),
        )

        # Step 3: death = TRUE for the deceased, FALSE for survivors
        result = last_obs.copy()
        result[concept_name] = result[id_col].isin(cohort_dead)
        
        return result

    # Handle eicu_age - process eICU age data (convert '> 89' to 90)
    if re.fullmatch(r"transform_fun\(eicu_age\)", expr):
        from ..utils.callback_utils import eicu_age
        return eicu_age(frame, val_col=concept_name)

    # Handle eicu_adx - process eICU admission diagnosis to categorize as med/surg/other
    if expr == "eicu_adx":
        """
        Map eICU admitdxpath to admission type (med/surg/other).
        
        The admitdxpath contains hierarchical diagnosis path like:
        "admission diagnosis|All Diagnosis|Operative|Diagnosis|Cardiovascular|..."
        "admission diagnosis|All Diagnosis|Non-operative|Diagnosis|Genitourinary|..."
        
        Rules from R ricu (callback-itm.R eicu_adx):
        1. Split path by "|"
        2. Keep only rows where parts[1] == "All Diagnosis"
        3. If parts[4] in ["Genitourinary", "Transplant"] -> "other"
        4. Else if parts[2] == "Operative" -> "surg"
        5. Else -> "med"
        """
        frame = frame.copy()
        
        # Get the diagnosis path column
        # 🔧 FIX: 回调在重命名后调用，所以 value_var (admitdxpath) 已变为 concept_name (adm)
        # 优先使用 concept_name，然后再尝试 source.value_var
        val_col = None
        # 1. 优先使用 concept_name（重命名后的列名）
        if concept_name in frame.columns:
            val_col = concept_name
        # 2. 如果 concept_name 不存在，尝试 source.value_var
        elif source.value_var and source.value_var in frame.columns:
            val_col = source.value_var
        # 3. 最后尝试常见列名
        else:
            for col in ['admitdxpath', 'diagnosispath', 'diagnosis']:
                if col in frame.columns:
                    val_col = col
                    break
        
        if val_col is None:
            # No diagnosis column found, return empty
            frame[concept_name] = pd.Series(dtype='object')
            return frame
        
        def classify_adm_type(path):
            if pd.isna(path):
                return None  # Will be filtered out
            
            parts = str(path).split('|')
            
            # Require at least 3 segments (0, 1, 2) and check parts[1] == "All Diagnosis"
            if len(parts) < 3:
                return None
            
            if parts[1].strip() != "All Diagnosis":
                return None
            
            # Check parts[4] for Genitourinary or Transplant (if exists)
            if len(parts) > 4:
                seg4 = parts[4].strip()
                if seg4 in ["Genitourinary", "Transplant"]:
                    return 'other'
            
            # Check parts[2] for Operative
            seg2 = parts[2].strip()
            if seg2 == "Operative":
                return 'surg'
            
            # Default to med (Non-operative)
            return 'med'
        
        frame[concept_name] = frame[val_col].apply(classify_adm_type)
        
        # Filter out None values (rows that didn't match "All Diagnosis" criteria)
        frame = frame[frame[concept_name].notna()].copy()
        
        # Drop the original diagnosis path column if it's different from concept_name
        if val_col != concept_name and val_col in frame.columns:
            frame = frame.drop(columns=[val_col])
        
        return frame

    # Handle percent_as_numeric - remove '%' and convert to numeric
    if re.fullmatch(r"transform_fun\(percent_as_numeric\)", expr):
        series = frame[concept_name]

        def _scale_fractional_percent(values: pd.Series) -> pd.Series:
            numeric = pd.to_numeric(values, errors='coerce')
            fraction_mask = numeric.gt(0) & numeric.le(1)
            if fraction_mask.any():
                numeric = numeric.copy()
                numeric.loc[fraction_mask] = numeric.loc[fraction_mask] * 100.0
            return numeric

        # 🚀 Fast path: if already numeric (DuckDB pre-processed), skip all string ops
        if pd.api.types.is_numeric_dtype(series):
            na_mask = series.isna()
            if na_mask.any():
                for fallback_col in ("value", "valuetext"):
                    if fallback_col in frame.columns and fallback_col != concept_name:
                        fallback = parse_source_numeric(
                            frame.loc[na_mask, fallback_col], frame=frame, rows=na_mask.to_numpy()
                        )
                        series = series.where(~na_mask, fallback)
                        na_mask = series.isna()
                        if not na_mask.any():
                            break
            frame.loc[:, concept_name] = _scale_fractional_percent(series)
            return frame

        # 🚀 Optimized slow path: try to_numeric first, only strip '%' on failures
        # Most string values are plain numbers ('50', '0.21') that pd.to_numeric handles directly.
        # Only actual percent strings ('50%') need the rstrip. This reduces _str_map calls from
        # 2 (strip+rstrip on ALL 12.9M rows) to at most 1 (rstrip on the small failed subset).
        na_mask = series.isna()
        if na_mask.any():
            for fallback_col in ("value", "valuetext"):
                if fallback_col in frame.columns and fallback_col != concept_name:
                    series = series.where(~na_mask, frame[fallback_col])
                    na_mask = series.isna()
                    if not na_mask.any():
                        break

        def _parse_percent(raw: pd.Series) -> pd.Series:
            parsed = pd.to_numeric(raw, errors='coerce')
            failed_mask = parsed.isna() & raw.notna()
            if failed_mask.any():
                fixed = pd.to_numeric(
                    raw[failed_mask].astype(str).str.rstrip('%'), errors='coerce'
                )
                parsed = parsed.copy()
                parsed.loc[failed_mask] = fixed
            return parsed

        result = parse_source_numeric(series, frame=frame, parser=_parse_percent)
        result = _scale_fractional_percent(result)
        # Cast to object first so pandas 2.x string-backed columns accept float values.
        if hasattr(frame[concept_name], 'dtype') and str(frame[concept_name].dtype) in ('string', 'str'):
            frame = frame.copy()
            frame[concept_name] = frame[concept_name].astype(object)
        frame.loc[:, concept_name] = result
        return frame

    if re.fullmatch(r"transform_fun\(extract_leading_number\)", expr):
        frame = frame.copy()
        val_col = (
            concept_name
            if concept_name in frame.columns
            else (source.value_var or "value")
        )
        if val_col in frame.columns:
            frame[val_col] = parse_source_numeric(
                frame[val_col], frame=frame,
                parser=lambda raw: pd.to_numeric(
                    raw.astype("string").str.extract(r"^\s*(-?\d+(?:\.\d+)?)", expand=False),
                    errors="coerce",
                ),
            )
        return frame

    if expr in {"community_vent_mode_control", "community_vent_mode_seq"}:
        frame = frame.copy()
        val_col = (
            concept_name
            if concept_name in frame.columns
            else (source.value_var or "value")
        )
        if val_col not in frame.columns:
            return frame

        native = (
            frame[val_col]
            .astype("string")
            .str.strip()
            .str.upper()
            .str.replace("\\", "/", regex=False)
            .str.replace("—", "-", regex=False)
        )
        high_flow = native.str.contains("高流|HIGH.?FLOW", regex=True, na=False)
        standby = native.str.contains("STANDBY|STAND BY", regex=True, na=False)
        if expr.endswith("control"):
            mapped = pd.Series("unspecified", index=frame.index, dtype="string")
            mapped.loc[native.str.contains("PRVC|APV|ASV", regex=True, na=False)] = (
                "dual_adaptive"
            )
            mapped.loc[
                native.str.contains(
                    r"(?:^|[^A-Z])(?:VC|V/C|VOL|IPPV|VCV)(?:[^A-Z]|$)",
                    regex=True,
                    na=False,
                )
            ] = "volume"
            mapped.loc[
                native.str.contains(
                    r"(?:^|[^A-Z])(?:PC|P/C|PCV|CPAP|BIPAP|PS|IPAP|S/T)(?:[^A-Z]|$)",
                    regex=True,
                    na=False,
                )
            ] = "pressure"
            mapped.loc[standby] = "standby"
        else:
            mapped = pd.Series(pd.NA, index=frame.index, dtype="string")
            mapped.loc[
                native.str.contains("CMV|IPPV", regex=True, na=False)
            ] = "controlled"
            mapped.loc[
                native.str.fullmatch(r"(PC|PCV|VC|VCV|V/C)", na=False)
            ] = "controlled"
            mapped.loc[
                native.str.contains(
                    r"A/C|ASSIST|(?:^|[-/])AC(?:$|[-/])", regex=True, na=False
                )
            ] = "assisted"
            mapped.loc[native.str.contains("SIMV", regex=False, na=False)] = "simv"
            mapped.loc[
                native.str.contains("BIPAP|S/T|BILEVEL", regex=True, na=False)
            ] = "simv"
            mapped.loc[
                native.str.contains(
                    r"CPAP|SPONT|(?:^|[-/])PS(?:$|[-/])", regex=True, na=False
                )
            ] = "spontaneous"
            mapped.loc[standby] = "standby"
        mapped.loc[high_flow | native.isna()] = pd.NA
        frame[val_col] = mapped
        return frame

    if expr == "community_jinhua_mech_vent":
        frame = frame.copy()
        val_col = (
            concept_name
            if concept_name in frame.columns
            else (source.value_var or "value")
        )
        if val_col in frame.columns:
            labels = frame[val_col].astype("string")
            frame[val_col] = labels.str.contains(
                "non-invasive", case=False, regex=False, na=False
            ).map({True: "noninvasive", False: "invasive"})
        return frame

    match = re.fullmatch(r"transform_fun\(set_val\((.+)\)\)", expr, flags=re.DOTALL)
    if match:
        value = _parse_literal(match.group(1))
        frame = frame.copy()
        if concept_name in frame.columns:
            frame.drop(columns=[concept_name], inplace=True)
        dtype = "boolean" if isinstance(value, bool) else None
        result_series = pd.Series([value] * len(frame), index=frame.index, dtype=dtype)
        frame[concept_name] = result_series
        return frame

    # Handle comp_na() without arguments - check if value is not NA
    if re.fullmatch(r"transform_fun\(comp_na\(\)\)", expr):
        # 🔧 FIX: 确定要检查的列 - 优先使用 source.value_var，否则用 concept_name
        # MIMIC-III 的列名是大写的，需要智能匹配
        val_col = source.value_var if source.value_var else concept_name
        if val_col not in frame.columns:
            # 尝试大写/小写匹配
            col_map = {c.lower(): c for c in frame.columns}
            if val_col.lower() in col_map:
                val_col = col_map[val_col.lower()]
            elif concept_name.lower() in col_map:
                val_col = col_map[concept_name.lower()]
            else:
                # 最后尝试用原始列名
                for col in frame.columns:
                    if 'itemid' in col.lower() or 'org' in col.lower():
                        val_col = col
                        break
        series = frame[val_col]
        # Convert to boolean: True if not NA, False if NA
        frame.loc[:, concept_name] = series.notna().astype(float)
        return frame

    match = re.fullmatch(r"transform_fun\(comp_na\(`(.+?)`,\s*(.+)\)\)", expr, flags=re.DOTALL)
    if match:
        op_token = match.group(1)
        value = _parse_literal(match.group(2))
        op_map = {
            "==": operator.eq,
            "!=": operator.ne,
            "<": operator.lt,
            "<=": operator.le,
            ">": operator.gt,
            ">=": operator.ge,
        }
        if op_token not in op_map:
            raise NotImplementedError(
                f"Unsupported comparison operator '{op_token}' in callback '{expr}'."
            )
        # 🔧 FIX: 确定要比较的列 - 优先使用 concept_name，如果不存在则使用 source.value_var
        # 这修复了 ett_gcs 等概念在 callback 执行前 value_column 尚未重命名的情况
        compare_col = concept_name
        if compare_col not in frame.columns:
            # 尝试使用 source.value_var
            if source.value_var and source.value_var in frame.columns:
                compare_col = source.value_var
            # 或者尝试常见的值列名
            elif 'value' in frame.columns:
                compare_col = 'value'
            elif 'valuenum' in frame.columns:
                compare_col = 'valuenum'
        
        if compare_col not in frame.columns:
            # 如果仍然找不到列，返回原始 frame（不做任何处理）
            return frame
        
        series = frame[compare_col]
        if isinstance(value, (int, float)) and not pd.api.types.is_numeric_dtype(series):
            series = parse_source_numeric(series, frame=frame)
        comparator = op_map[op_token]
        # 🚀 Vectorized comparison instead of .apply(lambda) — avoids N python calls
        na_mask = series.isna()
        comparison = comparator(series, value)
        comparison = comparison.where(~na_mask, False).astype("boolean")
        frame = frame.copy()
        # 如果比较的是 concept_name 列，删除它；否则保留原列
        if compare_col == concept_name:
            frame.drop(columns=[concept_name], inplace=True)
        frame[concept_name] = comparison
        return frame

    match = re.fullmatch(r"transform_fun\(binary_op\(`(.+?)`,\s*(.+)\)\)", expr, flags=re.DOTALL)
    if match:
        symbol = match.group(1)
        value = _parse_literal(match.group(2))
        frame = frame.copy()
        series = parse_source_numeric(frame[concept_name], frame=frame)
        result = _apply_binary_op(symbol, series, value)
        frame.loc[:, concept_name] = result
        return frame

    if expr == "mimic_urine_output":
        # MIT-LCP/mimic-code, mimic-iv/concepts/measurement/urine_output.sql:
        # GU irrigant in (227488) is a negative volume and is summed with
        # urine/irrigant out (227489) at the same chart time.
        frame = frame.copy()
        value_col = (
            concept_name
            if concept_name in frame.columns
            else (source.value_var or "value")
        )
        item_col = source.sub_var or "itemid"
        if value_col not in frame.columns or item_col not in frame.columns:
            return frame
        values = parse_source_numeric(frame[value_col], frame=frame)
        itemids = pd.to_numeric(frame[item_col], errors="coerce")
        irrigant_in = itemids.eq(227488) & values.gt(0)
        frame[value_col] = values.where(~irrigant_in, -values)
        return frame

    if expr == "aumc_urine_output":
        # AmsterdamUMCdb/amsterdamumcdb/scores.py repairs likely decimal-entry
        # errors (>2500 mL -> /10) before excluding values still >4500 mL.
        frame = frame.copy()
        value_col = (
            concept_name
            if concept_name in frame.columns
            else (source.value_var or "value")
        )
        if value_col not in frame.columns:
            return frame
        values = parse_source_numeric(frame[value_col], frame=frame)
        values = values.where(values <= 2500, values / 10.0)
        frame[value_col] = values.where(values <= 4500)
        return frame

    # Handle transform_fun(floor) - apply floor function to values
    if re.fullmatch(r"transform_fun\(floor\)", expr):
        frame = frame.copy()
        val_col = concept_name if concept_name in frame.columns else (source.value_var or 'value')
        if val_col in frame.columns:
            frame[val_col] = parse_source_numeric(frame[val_col], frame=frame).apply(np.floor)
        return frame

    # Handle transform_fun(ceiling) or transform_fun(ceil) - apply ceiling function
    if re.fullmatch(r"transform_fun\(ceil(ing)?\)", expr):
        frame = frame.copy()
        val_col = concept_name if concept_name in frame.columns else (source.value_var or 'value')
        if val_col in frame.columns:
            frame[val_col] = parse_source_numeric(frame[val_col], frame=frame).apply(np.ceil)
        return frame

    # Handle transform_fun(round) - apply round function
    if re.fullmatch(r"transform_fun\(round\)", expr):
        frame = frame.copy()
        val_col = concept_name if concept_name in frame.columns else (source.value_var or 'value')
        if val_col in frame.columns:
            frame[val_col] = parse_source_numeric(frame[val_col], frame=frame).round()
        return frame

    # Handle transform_fun(na_below(<threshold>)) - map sentinel values below a
    # threshold to NaN (e.g. eICU/SICdb store -1 for "score not computed"). Kept
    # generic so any native-score concept can declare its own sentinel floor.
    match = re.fullmatch(r"transform_fun\(na_below\(\s*(-?\d+(?:\.\d+)?)\s*\)\)", expr)
    if match:
        threshold = float(match.group(1))
        frame = frame.copy()
        val_col = concept_name if concept_name in frame.columns else (source.value_var or 'value')
        if val_col in frame.columns:
            series = parse_source_numeric(frame[val_col], frame=frame)
            frame[val_col] = series.where(series >= threshold)
        return frame

    # transform_fun(fahr_between(<lo>, <hi>)): a Celsius column that also holds
    # Fahrenheit readings; a value in [lo, hi] cannot be Celsius and is
    # converted (eICU temperature 85-110: about 400,540 vitalperiodic rows in 462
    # stays were dropped by the 42 C bound; 2026-11-04 audit round 4, R4-152).
    match = re.fullmatch(
        r"transform_fun\(fahr_between\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)\)", expr
    )
    if match:
        low, high = float(match.group(1)), float(match.group(2))
        frame = frame.copy()
        val_col = concept_name if concept_name in frame.columns else (source.value_var or 'value')
        if val_col in frame.columns:
            series = parse_source_numeric(frame[val_col], frame=frame)
            fahrenheit = series.between(low, high)
            frame[val_col] = series.mask(fahrenheit, (series - 32.0) * 5.0 / 9.0)
        return frame

    # transform_fun(na_above(<threshold>)): values above a ceiling are a device
    # sentinel (e.g. a knob parked at its maximum), not a measurement.
    match = re.fullmatch(r"transform_fun\(na_above\(\s*(-?\d+(?:\.\d+)?)\s*\)\)", expr)
    if match:
        threshold = float(match.group(1))
        frame = frame.copy()
        val_col = concept_name if concept_name in frame.columns else (source.value_var or 'value')
        if val_col in frame.columns:
            series = parse_source_numeric(frame[val_col], frame=frame)
            frame[val_col] = series.where(series <= threshold)
        return frame

    # transform_fun(divide_above(<threshold>, <factor>)): a column that mixes two
    # scales separated by a gap; values above the threshold are on the larger
    # scale and are divided by the factor (2026-11-04 audit round 3, F-09: eICU
    # ionized calcium is mostly in mg/dL whatever its interface label says).
    match = re.fullmatch(
        r"transform_fun\(divide_above\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\)\)", expr
    )
    if match:
        threshold, factor = float(match.group(1)), float(match.group(2))
        frame = frame.copy()
        val_col = concept_name if concept_name in frame.columns else (source.value_var or 'value')
        if val_col in frame.columns:
            series = parse_source_numeric(frame[val_col], frame=frame)
            frame[val_col] = series.where(~series.gt(threshold), series / factor)
        return frame

    # transform_fun(multiply_below(<threshold>, <factor>)): the mirror case, a
    # column on the smaller scale with some rows already on the larger one;
    # values at or below the threshold are multiplied (2026-11-04 audit round
    # 3, M NEW-5: AUMC 8871 VTe is in litres except about 1,080 rows charted in mL).
    match = re.fullmatch(
        r"transform_fun\(multiply_below\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\)\)", expr
    )
    if match:
        threshold, factor = float(match.group(1)), float(match.group(2))
        frame = frame.copy()
        val_col = concept_name if concept_name in frame.columns else (source.value_var or 'value')
        if val_col in frame.columns:
            series = parse_source_numeric(frame[val_col], frame=frame)
            frame[val_col] = series.where(~series.le(threshold), series * factor)
        return frame

    # Handle aggregate_fun('sum', 'units') - aggregate by sum and set unit
    match = re.fullmatch(r"aggregate_fun\(['\"](\w+)['\"],\s*['\"](.+?)['\"]\)", expr)
    if match:
        agg_func = match.group(1)  # e.g., 'sum'
        new_unit = match.group(2)  # e.g., 'units'
        
        frame = frame.copy()
        val_col = concept_name if concept_name in frame.columns else (source.value_var or 'value')
        unit_col = source.unit_var
        
        # Identify ID and time columns
        id_col = None
        for cand in ['patientid', 'stay_id', 'admissionid', 'patientunitstayid', 'subject_id']:
            if cand in frame.columns:
                id_col = cand
                break
        
        time_col = None
        for cand in ['datetime', 'charttime', 'time', 'givenat']:
            if cand in frame.columns:
                time_col = cand
                break
        
        if id_col and time_col and val_col in frame.columns:
            # Convert to numeric
            frame[val_col] = parse_source_numeric(frame[val_col], frame=frame)
            
            # Group by id and time, apply aggregation
            group_cols = [id_col, time_col]
            if agg_func in ('sum', 'mean'):
                from ..utils.exact_sum import exact_groupby_agg

                result = exact_groupby_agg(frame, group_cols, {val_col: agg_func}, sort=True)
            elif agg_func == 'max':
                result = frame.groupby(group_cols, as_index=False)[val_col].max()
            elif agg_func == 'min':
                result = frame.groupby(group_cols, as_index=False)[val_col].min()
            else:
                result = frame  # Unknown aggregation, return as-is
            
            # Set unit
            if unit_col:
                result[unit_col] = new_unit
            
            return result
        
        return frame

    # 匹配 mimic_sampling (R ricu callback-itm.R)
    # mimic_sampling(x, val_var, aux_time, ...)
    # 功能：1) combine_date_time(x, aux_time, hours(12L))
    #      2) 将每个 microbiology row 标记为一次采样事件。
    #
    # ``org_itemid`` 是否缺失描述培养结果是否检出微生物，而不是标本是否
    # 已采集。把 ``!is.na(org_itemid)`` 暴露为 ``samp`` 会使 MIMIC 的阴性
    # 培养变成 False，但 eICU/AUMC 的同一概念仍为 True，破坏跨库语义。
    # 阳性结果由独立的 culture_positive 输出承担。
    if expr == "mimic_sampling":
        frame = frame.copy()
        val_var = source.value_var or concept_name
        aux_time = source.params.get("aux_time") if source.params else None
        
        # 1. combine_date_time: 如果aux_time是NA，使用index_column + 12小时
        if aux_time and aux_time in frame.columns:
            # 找到实际的index列（通常是charttime, starttime等）
            # 检查是否有明确的index_var
            index_col = source.index_var
            if not index_col:
                # 尝试从表配置中获取
                time_cols = [col for col in frame.columns if pd.api.types.is_datetime64_any_dtype(frame[col])]
                if time_cols:
                    # 优先使用非aux_time的datetime列
                    index_col = next((col for col in time_cols if col != aux_time), time_cols[0])
            
            if index_col and index_col in frame.columns:
                # 如果aux_time是NA，使用index_col + 12小时
                mask = frame[aux_time].isna()
                if mask.any():
                    frame.loc[mask, aux_time] = pd.to_datetime(frame.loc[mask, index_col], errors='coerce') + pd.Timedelta(hours=12)
                # 更新index_column为aux_time（使用aux_time作为时间索引）
                if index_col != aux_time:
                    # 将aux_time的值复制到index_col，然后删除aux_time
                    frame[index_col] = pd.to_datetime(frame[aux_time], errors='coerce')
                    frame = frame.drop(columns=[aux_time])
        
        # 2. microbiologyevents 中每一行都来自一个已采集标本。即使
        # org_itemid 为空（阴性培养），也必须是 samp=True。
        if val_var in frame.columns:
            frame[concept_name] = True
            if val_var != concept_name:
                frame = frame.drop(columns=[val_var])
        else:
            frame[concept_name] = True
        
        return frame
    
    # 匹配 apply_map(c(...), var = 'sub_var') 或 apply_map(c(...))
    match = re.fullmatch(
        r"apply_map\(\s*c\((.+?)\)\s*"
        r"(?:,\s*var\s*=\s*['\"](.+?)['\"])?\s*"
        r"(?:,\s*strict\s*=\s*(TRUE|FALSE))?\s*\)",
        expr, flags=re.DOTALL,
    )
    if match:
        mapping = _parse_mapping(match.group(1))
        var_param = match.group(2) if match.group(2) else None
        # A logical map (every target TRUE/FALSE) leaves an unmapped value
        # missing, as ricu's map[x] does: eICU 'NO', 'CAM-ICU' or an ICDSC
        # score reached delirium_positive as text (2026-11-04 audit round 4,
        # R4-041). Other maps preserve unknowns unless strict = TRUE is set.
        logical_map = bool(mapping) and all(isinstance(v, (bool, np.bool_)) for v in mapping.values())
        unmapped = None if logical_map or match.group(3) == "TRUE" else _KEEP_UNMAPPED

        frame = frame.copy()
        
        # 解析 var_param，如果是 'sub_var'，使用 source.sub_var 的实际值
        target_col = None
        if var_param:
            if var_param == 'sub_var' and source.sub_var:
                # var='sub_var' 表示映射 sub_var 列（如 itemid）
                target_col = source.sub_var
            elif var_param == 'val_col' and concept_name in frame.columns:
                # var='val_col' 表示映射值列（concept_name）
                target_col = concept_name
            elif var_param in frame.columns:
                # 直接使用 var_param 作为列名
                target_col = var_param
        
        # 如果指定了目标列且存在，映射该列；否则映射concept_name列
        if target_col and target_col in frame.columns:
            # 映射指定的列
            series = frame[target_col]
            def mapper(val):
                if pd.isna(val):
                    return val
                # 尝试直接匹配，然后尝试字符串匹配
                result = mapping.get(val, mapping.get(str(val), unmapped))
                return val if result is _KEEP_UNMAPPED else result
            
            # 显式转换为 object 类型以避免 FutureWarning
            # 当映射值的类型与原列类型不兼容时（如字符串映射到 int32），需要先转换类型
            mapped_series = series.map(mapper)
            if frame[target_col].dtype != mapped_series.dtype:
                frame[target_col] = frame[target_col].astype(object)
            frame.loc[:, target_col] = mapped_series
        elif concept_name in frame.columns:
            # 默认映射concept_name列
            series = frame[concept_name]
            def mapper(val):
                if pd.isna(val):
                    return val
                result = mapping.get(val, mapping.get(str(val), unmapped))
                return val if result is _KEEP_UNMAPPED else result
            
            # 同样处理类型不兼容问题
            mapped_series = series.map(mapper)
            if frame[concept_name].dtype != mapped_series.dtype:
                frame[concept_name] = frame[concept_name].astype(object)
            frame.loc[:, concept_name] = mapped_series
        
        return frame

    match = re.fullmatch(r"convert_unit\((.+)\)", expr, flags=re.DOTALL)
    if match:
        arguments = _split_arguments(match.group(1))
        if not arguments:
            raise NotImplementedError(f"Callback '{callback}' is empty.")

        symbol, value = _parse_binary_op(arguments[0])
        new_unit = _strip_quotes(arguments[1]) if len(arguments) > 1 else None
        old_unit = _strip_quotes(arguments[2]) if len(arguments) > 2 else None

        frame = frame.copy()
        
        # 如果 source.unit_var 未指定，尝试自动检测单位列
        actual_unit_var = source.unit_var or unit_column
        
        # 如果仍然没有，尝试常见的单位列名
        if not actual_unit_var and 'valueuom' in frame.columns:
            actual_unit_var = 'valueuom'
        elif not actual_unit_var and 'unit' in frame.columns:
            actual_unit_var = 'unit'
        
        if actual_unit_var and actual_unit_var in frame.columns:
            unit_series = frame[actual_unit_var].fillna('').astype(str)
            if old_unit:
                case_flag = False
                try:
                    mask = unit_series.str.contains(old_unit, case=case_flag, na=False, regex=True)
                except re.error:
                    mask = unit_series.str.contains(re.escape(old_unit), case=case_flag, na=False, regex=True)
                # Fahrenheit-only source item IDs remain Fahrenheit even when
                # their unit cell is blank. DuckDB already applies this rule;
                # keep the Python fallback semantically identical so 98.6 is
                # converted instead of later being discarded by the 42 C cap.
                if symbol == "fahr_to_cels":
                    mask = mask | unit_series.str.strip().eq("")
            else:
                # 如果old_unit为None，转换所有行（R ricu行为）
                mask = pd.Series(True, index=frame.index)
        else:
            mask = pd.Series(True, index=frame.index)

        if concept_name not in frame.columns and frame.empty:
            # An empty source (e.g. the CareVue view's MetaVision table) has
            # nothing to convert; rows without the value column still fail.
            return frame
        numeric = parse_source_numeric(
            frame.loc[mask, concept_name], frame=frame, rows=np.asarray(mask, dtype=bool)
        )
        transformed = _apply_binary_op(symbol, numeric, value)
        
        # 明确转换类型以避免 dtype 不兼容警告
        frame.loc[mask, concept_name] = transformed.astype('float64')

        # 更新单位列
        if new_unit and actual_unit_var and actual_unit_var in frame.columns:
            frame.loc[mask, actual_unit_var] = new_unit

        return frame

    match = re.fullmatch(r"combine_callbacks\((.+)\)", expr, flags=re.DOTALL)
    if match:
        frame_result = frame
        for arg in _split_arguments(match.group(1)):
            nested = arg.strip()
            if not nested:
                continue
            # Eligibility was decided on raw rows above. Grouped callbacks
            # can consume route/status columns (HiRID dex, R5C-HIRID-023).
            nested_source = replace(source, callback=nested, params={
                key: value for key, value in source.params.items()
                if key not in {"excluded_statuses", "exclude_regex", "require_regex", "require_empty_var", "cancel_var"}
            })
            previous_frame = frame_result
            frame_result = _apply_callback(
                frame_result, nested_source, concept_name, unit_column,
                resolver=resolver, patient_ids=patient_ids, data_source=data_source,
                interval=interval, _source_rows_validated=True,
            )
            frame_result = _preserve_callback_dur_var_unit(
                previous_frame,
                frame_result,
            )
        return frame_result
    
    # Handle dex_to_10 callback (convert different dextrose concentrations to D10 equivalent)
    # Format: dex_to_10(ids, factors) or dex_to_10(c(...), c(...)) or dex_to_10(list(...), c(...))
    match = re.fullmatch(r"dex_to_10\((.+)\)", expr, flags=re.DOTALL)
    if match:
        if frame.empty:
            return frame
        args = _split_arguments(match.group(1))
        if len(args) < 2:
            raise ValueError("dex_to_10 requires item IDs and conversion factors")

        try:
            itemids = _parse_r_value(args[0].strip())
            factors = _parse_r_value(args[1].strip())
            if not isinstance(itemids, (list, tuple)):
                itemids = [itemids]
            if not isinstance(factors, (list, tuple)):
                factors = [factors]

            sub_var = source.sub_var
            if not sub_var or sub_var not in frame.columns:
                raise ValueError(
                    "dex_to_10 requires the configured sub_var to survive "
                    "upstream aggregation"
                )

            val_col = None
            candidates = [
                source.value_var,
                concept_name,
                "dose",
                "rate",
                "amount",
                "givendose",
                "pharmavalue",
                "valuenum",
            ]
            for candidate in candidates:
                if (
                    candidate
                    and candidate in frame.columns
                    and frame[candidate].notna().any()
                ):
                    val_col = candidate
                    break
            if val_col is None:
                raise ValueError("dex_to_10 could not identify a value column")

            from ..utils.callback_utils import dex_to_10 as dex_to_10_fn

            return dex_to_10_fn(itemids, factors)(
                frame,
                sub_var=sub_var,
                val_col=val_col,
            )
        except TYPED_VALUE_FAILURES:
            raise  # a typed failure keeps its type (D10D)
        except Exception as exc:
            raise ValueError(f"dex_to_10 conversion failed: {exc}") from exc
    
    # Handle grp_mount_to_rate callback (convert grouped amounts to rates)
    # Format: grp_mount_to_rate(mins(1L), hours(1L)) or similar
    match = re.fullmatch(r"grp_mount_to_rate\((.+)\)", expr, flags=re.DOTALL)
    if match:
        args = _split_arguments(match.group(1))
        if len(args) < 2:
            raise ValueError(
                "grp_mount_to_rate requires minimum and extra durations"
            )
        try:
            min_dur_expr = args[0].strip()
            extra_dur_expr = args[1].strip()

            def _parse_duration_expr(dur_expr: str) -> pd.Timedelta:
                """Parse R duration expressions such as ``mins(1L)``."""
                duration_match = re.fullmatch(
                    r"(mins|hours|secs)\(\s*(\d+)L?\s*\)",
                    dur_expr,
                )
                if duration_match is None:
                    raise ValueError(
                        f"unsupported duration expression {dur_expr!r}"
                    )
                amount = int(duration_match.group(2))
                unit = {
                    "mins": "minutes",
                    "hours": "hours",
                    "secs": "seconds",
                }[duration_match.group(1)]
                return pd.Timedelta(**{unit: amount})

            min_dur = _parse_duration_expr(min_dur_expr)
            extra_dur = _parse_duration_expr(extra_dur_expr)

            grp_var = None
            if getattr(source, "grp_var", None):
                grp_var = source.grp_var
            elif source.params and "grp_var" in source.params:
                grp_var = source.params["grp_var"]

            val_col = source.value_var
            if not val_col:
                for candidate in [
                    "val",
                    "value",
                    "amount",
                    "dose",
                    "givendose",
                    "pharmavalue",
                ]:
                    if candidate in frame.columns:
                        val_col = candidate
                        break
            if not val_col:
                val_col = concept_name

            unit_col = source.unit_var
            if not unit_col:
                for candidate in [
                    "unit",
                    "unit_var",
                    "amountuom",
                    "doserateunit",
                    "doseunit",
                ]:
                    if candidate in frame.columns:
                        unit_col = candidate
                        break

            index_var = source.index_var
            if not index_var:
                for candidate in [
                    "datetime",
                    "givenat",
                    "starttime",
                    "charttime",
                    "time",
                ]:
                    if candidate in frame.columns:
                        index_var = candidate
                        break

            standard_id_cols = [
                "patientid",
                "stay_id",
                "admissionid",
                "patientunitstayid",
                "subject_id",
                "hadm_id",
                "icustay_id",
            ]
            id_cols = [col for col in standard_id_cols if col in frame.columns]

            from ..utils.callback_utils import grp_mount_to_rate as grp_mount_fn

            callback_fn = grp_mount_fn(
                min_dur=min_dur,
                extra_dur=extra_dur,
                grp_var=grp_var,
            )
            resolved_val_col = (
                val_col
                if val_col in frame.columns
                else concept_name
                if concept_name in frame.columns
                else "value"
            )
            return callback_fn(
                frame,
                val_col=resolved_val_col,
                unit_col=(
                    unit_col
                    if unit_col and unit_col in frame.columns
                    else "unit"
                ),
                index_var=index_var,
                id_cols=id_cols,
                sub_var=source.sub_var,
            )
        except TYPED_VALUE_FAILURES:
            raise  # a typed failure keeps its type (D10D)
        except Exception as exc:
            raise ValueError(
                f"grp_mount_to_rate conversion failed: {exc}"
            ) from exc
    
    # Handle ts_to_win_tbl callback
    match = re.fullmatch(r"ts_to_win_tbl\((.+)\)", expr, flags=re.DOTALL)
    if match:
        # Parse the duration expression (e.g., "mins(1L)")
        dur_expr = match.group(1).strip()
        # Simple parsing for common duration patterns
        if 'mins(' in dur_expr:
            mins_match = re.search(r'mins\((\d+)', dur_expr)
            if mins_match:
                duration = pd.Timedelta(minutes=int(mins_match.group(1)))
            else:
                duration = pd.Timedelta(minutes=1)  # default
        elif 'hours(' in dur_expr:
            hours_match = re.search(r'hours\((\d+)', dur_expr)
            if hours_match:
                duration = pd.Timedelta(hours=int(hours_match.group(1)))
            else:
                duration = pd.Timedelta(hours=1)  # default
        else:
            duration = pd.Timedelta(minutes=1)  # default fallback
        
        # Add duration column
        frame = frame.copy()
        
        # 🔧 FIX: 检测时间列的类型，确保dur_var与其兼容
        # 如果时间列是数值型（小时），则dur_var也应该是数值型（小时）
        # 🔧 FIX 2026-02-15: 添加 measuredat 支持 AUMC
        index_col = None
        for col in ['charttime', 'starttime', 'start', 'time', 'measuredat', 'measuredat_minutes', 'datetime']:
            if col in frame.columns:
                index_col = col
                break
        
        from ..table.duration import UNIT_MINUTES, set_dur_var_unit

        if index_col and index_col in frame.columns and pd.api.types.is_numeric_dtype(frame[index_col]):
            # 时间列是数值型（小时或分钟），dur_var用分钟数值
            # R ricu: ts_to_win_tbl(mins(1L)) → dur_var = difftime(1, units="mins")
            # 写入CSV时序列化为数值 1.0（分钟）
            frame['dur_var'] = duration.total_seconds() / 60.0  # 转换为分钟
            set_dur_var_unit(frame, UNIT_MINUTES)
        else:
            # 🔧 FIX: 始终使用数值分钟，而非 Timedelta 对象
            # 原因：后续 _align_to_admission_time 会将 datetime → 相对小时数，
            # 但 Timedelta dur_var 会被转为 int64 纳秒（而非分钟），
            # 导致 _expand_public_numeric_win_tbl_output 中 duration 被误解为
            # 60 000 000 000 小时 → 无限循环。
            # R ricu 的 dur_var 也是数值型（分钟），所以统一用分钟。
            frame['dur_var'] = duration.total_seconds() / 60.0  # 转换为分钟
            set_dur_var_unit(frame, UNIT_MINUTES)

        return frame
    
    if expr == "miiv_angiotensin_rate":
        from .miiv_angiotensin import angiotensin_rate

        return angiotensin_rate(frame, source, concept_name, data_source)

    # Handle mimic_rate_mv callback (for infusion rates)
    if expr.strip() == "mimic_rate_mv":
        from ..utils.callback_utils import mimic_rate_mv
        frame = _drop_excluded_statuses(frame, source)
        # Only the PRIMARY ICU-stay identifier aligns an infusion with its
        # admission clock.  MIMIC-III inputevents_mv also carries row_id,
        # subject_id, hadm_id, itemid, cgid, orderid and linkorderid; icustays
        # shares row_id/subject_id/hadm_id, so picking the first "id" column
        # joined intime by row number (MIMIC-III) -- or, for a frame carrying
        # subject_id, by patient across stays -- dropping or misaligning rows.
        primary_id_candidates = ['icustay_id', 'stay_id', 'patientunitstayid', 'admissionid', 'patientid', 'CaseID']
        id_cols = None
        for cand in primary_id_candidates:
            if cand in frame.columns:
                id_cols = [cand]
                break
        if id_cols is None:
            if frame.empty:
                return frame
            raise ValueError("mimic_rate_mv requires an ICU stay identifier")
        # stop_var is stored in params dict
        stop_var = source.params.get('stop_var', None) if source.params else None
        unit_col = source.unit_var or ('rateuom' if 'rateuom' in frame else unit_column)
        # 🔧 FIX: mimic_rate_mv 应使用表的 'rate' 列，而不是 concept_name
        # R ricu 中 mimic_rate_mv 使用 inputevents 表的 'rate' 列作为输出值
        # 原始数据中 'rate' 是速率 (mcg/kg/min)，'amount' 是总量 (mg)
        val_col = 'rate' if 'rate' in frame.columns else concept_name
        from ..utils.callback_utils import normalize_mv_rate
        frame = normalize_mv_rate(frame, concept_name, val_col, unit_col)
        
        # 🔧 CRITICAL FIX 2024-11-30: Get admission times for R ricu-compatible floor behavior
        # R ricu converts datetime to relative time BEFORE callbacks (in load_mihi).
        # This affects floor() behavior in expand().
        admission_times = None
        if data_source is not None:
            try:
                # Load icustays to get admission times
                icustays_result = data_source.load_table('icustays')
                # Handle ICUTable or DataFrame result
                if hasattr(icustays_result, 'data'):
                    icustays = icustays_result.data
                else:
                    icustays = icustays_result
                    
                if icustays is not None and len(icustays) > 0:
                    id_col = id_cols[0]
                    if id_col in icustays.columns:
                        # Filter to stays in the current frame
                        patient_ids_in_frame = frame[id_col].unique()
                        admission_times = icustays[icustays[id_col].isin(patient_ids_in_frame)][[id_col, 'intime']].drop_duplicates()
            except StorageIntegrityError:
                raise
            except Exception:
                pass  # Fail silently - will use fallback floor behavior
        
        result = mimic_rate_mv(
            frame,
            val_col=val_col,
            unit_col=unit_col,
            stop_var=stop_var,
            id_cols=id_cols,
            admission_times=admission_times,  # 🔧 Pass admission times for proper floor behavior
        )
        # 🔧 FIX: 将 'rate' 列重命名为 concept_name（如果不同）
        if val_col != concept_name and val_col in result.columns:
            result = result.rename(columns={val_col: concept_name})
        return result
    
    # Handle mimic_dur_inmv callback (for infusion durations)
    if expr.strip() == "mimic_dur_inmv":
        from ..utils.callback_utils import mimic_dur_inmv
        # 🔧 FIX 2025-02-10: Only use the PRIMARY patient ID column, not all "id" columns
        primary_id_candidates = ['icustay_id', 'stay_id', 'patientunitstayid', 'admissionid', 'patientid', 'CaseID']
        id_cols = None
        for cand in primary_id_candidates:
            if cand in frame.columns:
                id_cols = [cand]
                break
        # stop_var and grp_var are stored in params dict
        stop_var = source.params.get('stop_var', None) if source.params else None
        grp_var = source.params.get('grp_var', None) if source.params else None
        # ``rateuom`` describes the input rate, not the derived elapsed time.
        # The concept dictionary owns the canonical output unit (hours), so do
        # not propagate a medication-rate unit onto a duration value.
        unit_col = None
        val_col = concept_name
        
        icu_stays = _load_mimic_icu_outtimes(data_source, frame, id_cols)
        status_var = source.params.get("status_var", "statusdescription")
        cancel_var = source.params.get("cancel_var")
        excluded_statuses = source.params.get("excluded_statuses")
        merge_gap_minutes = source.params.get("merge_gap_minutes", 5.0)

        return mimic_dur_inmv(
            frame,
            val_col=val_col,
            grp_var=grp_var,
            stop_var=stop_var,
            id_cols=id_cols,
            unit_col=unit_col,
            icu_stays=icu_stays,
            status_var=str(status_var),
            cancel_var=str(cancel_var) if cancel_var else None,
            excluded_statuses=excluded_statuses,
            merge_gap_minutes=merge_gap_minutes,
        )
    
    # Handle mimic_dur_incv callback (for CareVue durations)
    if expr.strip() == "mimic_dur_incv":
        from ..utils.callback_utils import mimic_dur_incv
        # 🔧 FIX 2025-02-10: Only use the PRIMARY patient ID column, not all "id" columns
        # R ricu's calc_dur uses id_vars(x) which returns only the patient ID (e.g., icustay_id)
        primary_id_candidates = ['icustay_id', 'stay_id', 'patientunitstayid', 'admissionid', 'patientid', 'CaseID']
        id_cols = None
        for cand in primary_id_candidates:
            if cand in frame.columns:
                id_cols = [cand]
                break
        # grp_var is stored in params dict
        grp_var = source.params.get('grp_var', None) if source.params else None
        # CareVue's source unit is likewise the rate unit, not a duration unit.
        unit_col = None
        val_col = concept_name
        icu_stays = _load_mimic_icu_outtimes(data_source, frame, id_cols)
        boundary_var = source.params.get("boundary_var", "stopped")
        merge_gap_hours = source.params.get("merge_gap_hours", 5.0)
        rate_var = source.params.get("rate_var", "rate")

        return mimic_dur_incv(
            frame,
            val_col=val_col,
            grp_var=grp_var,
            id_cols=id_cols,
            unit_col=unit_col,
            icu_stays=icu_stays,
            boundary_var=str(boundary_var),
            merge_gap_hours=merge_gap_hours,
            rate_var=str(rate_var),
        )
    
    # Handle mimic_rate_cv callback (for CareVue infusion rates)
    if expr.strip() == "mimic_rate_cv":
        from ..utils.callback_utils import mimic_rate_cv
        # 🔧 FIX 2025-02-10: Only use the PRIMARY patient ID column, not all "id" columns
        primary_id_candidates = ['icustay_id', 'stay_id', 'patientunitstayid', 'admissionid', 'patientid', 'CaseID']
        id_cols = None
        for cand in primary_id_candidates:
            if cand in frame.columns:
                id_cols = [cand]
                break
        # grp_var is stored in params dict
        grp_var = source.params.get('grp_var', None) if source.params else None
        unit_col = source.unit_var if hasattr(source, 'unit_var') else None
        val_col = concept_name
        
        # 🔧 FIX: Load admission_times for R ricu-compatible relative time flooring
        # R ricu converts datetime to relative difftime BEFORE callbacks (in load_difftime).
        # CareVue expand_intervals needs this to correctly floor to hour boundaries.
        admission_times = None
        if data_source is not None:
            try:
                icustays_result = data_source.load_table('icustays')
                if hasattr(icustays_result, 'data'):
                    icustays = icustays_result.data
                else:
                    icustays = icustays_result
                if icustays is not None and len(icustays) > 0:
                    id_col = id_cols[0] if id_cols else None
                    if id_col and id_col in icustays.columns:
                        patient_ids_in_frame = frame[id_col].unique() if id_col in frame.columns else None
                        if patient_ids_in_frame is not None:
                            admission_times = icustays[icustays[id_col].isin(patient_ids_in_frame)][[id_col, 'intime']].drop_duplicates()
            except StorageIntegrityError:
                raise
            except Exception:
                pass
        
        return mimic_rate_cv(
            frame,
            val_col=val_col,
            grp_var=grp_var,
            unit_col=unit_col,
            id_cols=id_cols,
            admission_times=admission_times,
        )

    if expr.strip() == "vent_flag":
        from ..utils.callback_utils import vent_flag

        id_cols = [col for col in frame.columns if 'id' in col.lower()]
        index_var = source.index_var
        
        # 🔥 FIX: 如果 source.index_var 是 None，尝试从表配置获取默认 index_var
        # eICU vent_start 源有 index_var: None，但表 respiratorycare 的默认是 respcarestatusoffset
        if index_var is None and data_source is not None:
            try:
                table_cfg = data_source.config.get_table(source.table)
                if table_cfg and table_cfg.defaults:
                    index_var = table_cfg.defaults.index_var
                    if DEBUG_MODE:
                        print(f"   🔧 vent_flag: source.index_var=None，使用表默认 index_var='{index_var}'")
            except Exception:
                pass
        
        # 🔥 R ricu vent_flag: val_var 是原始列名（如 ventstartoffset），不是概念名
        # vent_flag 会将 val_var 的值作为新的时间索引，然后将 val_var 设为 TRUE
        # 🔧 FIX: 如果 value_var 已被重命名为 concept_name，使用 concept_name
        val_col = source.value_var if hasattr(source, 'value_var') and source.value_var else concept_name
        if val_col not in frame.columns and concept_name in frame.columns:
            val_col = concept_name
        return vent_flag(
            frame,
            val_col=val_col,
            index_var=index_var,
            id_cols=id_cols,
        )

    match = re.fullmatch(r"eicu_duration\(\s*gap_length\s*=\s*(.+)\)", expr, flags=re.DOTALL)
    if match:
        from ..utils.callback_utils import eicu_duration_callback

        gap_arg = match.group(1)
        # Parse interval expression directly
        gap_expr = gap_arg.strip()
        interval_match = re.fullmatch(r"([a-zA-Z]+)\((.+)\)", gap_expr)
        if interval_match:
            unit = interval_match.group(1).lower()
            value = _parse_literal(interval_match.group(2))
            if unit in {"min", "mins", "minute", "minutes"}:
                gap = pd.to_timedelta(value, unit="m")
            elif unit in {"hour", "hours"}:
                gap = pd.to_timedelta(value, unit="h")
            elif unit in {"sec", "secs", "second", "seconds"}:
                gap = pd.to_timedelta(value, unit="s")
            elif unit in {"day", "days"}:
                gap = pd.to_timedelta(value, unit="d")
            else:
                raise ValueError(f"Unsupported interval unit '{unit}' in expression '{gap_expr}'")
        else:
            raise ValueError(f"Unsupported interval expression '{gap_arg}'")
        
        database = getattr(getattr(data_source, "config", None), "name", "")
        callback_fn = eicu_duration_callback(gap, resolve_ties=database != "eicu_demo")
        # 只使用患者级别的ID列进行分组，不要使用行级别的唯一ID（如infusiondrugid）
        # 否则每组只有一行，duration计算会变成0
        patient_id_cols = ['patientunitstayid', 'stay_id', 'icustay_id', 'hadm_id', 'admissionid', 'patientid']
        id_cols = [col for col in patient_id_cols if col in frame.columns]
        if not id_cols:
            # 回退到通用检测，但排除明显的行级别ID
            excluded_patterns = ['infusion', 'drug', 'event', 'row', 'fluid']
            id_cols = [col for col in frame.columns 
                      if 'id' in col.lower() 
                      and not any(pat in col.lower() for pat in excluded_patterns)]
        index_var = source.index_var
        return callback_fn(
            frame,
            val_col=concept_name,
            index_var=index_var,
            id_cols=id_cols,
        )

    # Handle eicu_rate_kg(ml_to_mcg = VALUE) - eICU dose rate conversion with weight
    match = re.fullmatch(r"eicu_rate_kg(_literal)?\(\s*ml_to_mcg\s*=\s*(.+)\)", expr, flags=re.DOTALL)
    if match:
        from ..utils.callback_utils import eicu_rate_kg_callback, eicu_rate_kg_literal_callback
        
        # ``NA`` (2026-11-03 audit round 2, V2): ml/hr rows have no recorded
        # concentration, so they give no dose and stay exposure evidence.
        _ml_arg = match.group(2).strip()
        ml_to_mcg = float("nan") if _ml_arg.upper() == "NA" else float(_ml_arg)
        factory = eicu_rate_kg_literal_callback if match.group(1) else eicu_rate_kg_callback
        callback_fn = factory(ml_to_mcg)
        
        # Get necessary variables
        val_var = source.value_var or concept_name
        sub_var = source.sub_var
        weight_var = source.params.get('weight_var', 'admissionweight') if source.params else 'admissionweight'
        
        return callback_fn(
            frame,
            val_var=val_var,
            sub_var=sub_var,
            weight_var=weight_var,
            concept_name=concept_name,
            data_source=data_source,
            patient_ids=patient_ids,
        )
        
    match = re.fullmatch(r"eicu_rate_units\((.+)\)", expr, flags=re.DOTALL)
    if match:
        from ..utils.callback_utils import eicu_rate_units_callback

        args = _split_arguments(match.group(1))
        if len(args) < 2:
            raise ValueError(f"eicu_rate_units requires two arguments, got '{expr}'")

        def _arg_to_float(text: str) -> Optional[float]:
            # NA: no constant conversion; rows charted in that unit stay missing.
            part = text.split("=", 1)[1] if "=" in text else text
            value = _parse_literal(part.strip())
            return None if value is None or value is pd.NA else float(value)

        ml_to_mcg = _arg_to_float(args[0])
        mcg_to_units = _arg_to_float(args[1])
        callback_fn = eicu_rate_units_callback(ml_to_mcg, mcg_to_units)

        val_var = source.value_var or concept_name
        sub_var = source.sub_var

        return callback_fn(
            frame,
            val_var=val_var,
            sub_var=sub_var,
            concept_name=concept_name,
            value_min=_get_concept_bounds(concept_name, 'min'),
            value_max=_get_concept_bounds(concept_name, 'max'),
        )

    # Handle eicu_rate_mass(target_unit = "mcg/hour") - non-kg mass-rate drugs
    match = re.fullmatch(
        r"eicu_rate_mass\(\s*target_unit\s*=\s*['\"]?([^'\"\),]+?)['\"]?\s*"
        r"(?:,\s*mg_label_mcg_above\s*=\s*([0-9.]+)\s*)?\)",
        expr,
        flags=re.DOTALL,
    )
    if match:
        from ..utils.callback_utils import eicu_rate_mass_callback

        target_unit = match.group(1).strip()
        mcg_above = float(match.group(2)) if match.group(2) else None
        callback_fn = eicu_rate_mass_callback(target_unit, mg_label_mcg_above=mcg_above)

        val_var = source.value_var or concept_name
        sub_var = source.sub_var

        return callback_fn(
            frame,
            val_var=val_var,
            sub_var=sub_var,
            concept_name=concept_name,
            data_source=data_source,
            patient_ids=patient_ids,
        )

    if expr == "aumc_rate_kg":
        from ..utils.callback_utils import aumc_rate_kg

        val_var = source.value_var or concept_name
        unit_var = source.unit_var or unit_column
        rel_weight = source.params.get("rel_weight") if source.params else None
        rate_uom = source.params.get("rate_uom") if source.params else None
        if rate_uom is None and "rateunit" in frame.columns:
            rate_uom = "rateunit"
        stop_var = source.params.get("stop_var") if source.params else None
        index_var = source.index_var
        
        # source.index_var may be None, use table default as fallback
        # For AUMC drugitems, the index_var should be 'start'
        if not index_var and source.table == 'drugitems':
            index_var = 'start'
        frame = _aumc_infusion_rows(frame, source, value_column=val_var)

        # 🔧 FIX: 获取体重概念并合并到 frame 中
        # R ricu 在回调中使用 add_weight(res, env, "weight") 获取体重
        # easyicu 需要在调用回调前加载 weight 概念
        # 🔧 FIX 2: Only try to get weight if frame is not empty
        if not frame.empty and 'weight' not in frame.columns and resolver is not None and data_source is not None:
            try:
                # 获取患者ID列
                id_col = _patient_id_column(frame, data_source)
                if id_col:
                    unique_ids = frame[id_col].unique().tolist()
                    # 加载 weight 概念
                    weight_table = resolver._load_single_concept(
                        'weight',
                        data_source,
                        aggregator=False,  # 不聚合，保留原始值
                        patient_ids={id_col: unique_ids},
                        verbose=False,
                        _bypass_callback=True,  # 避免回调循环
                    )
                    if weight_table is not None and not weight_table.data.empty:
                        weight_df = weight_table.data
                        # 确保weight列是数值型
                        if 'weight' in weight_df.columns:
                            weight_df['weight'] = pd.to_numeric(weight_df['weight'], errors='coerce')
                            # One weight per stay; merging every recorded
                            # weight repeated each rate row once per weight.
                            if id_col in weight_df.columns:
                                per_stay = (
                                    weight_df.loc[weight_df['weight'] > 0]
                                    .groupby(id_col)['weight'].median()
                                    .rename('weight').reset_index()
                                )
                                frame = frame.merge(per_stay, on=id_col, how='left')
            except TYPED_VALUE_FAILURES:
                raise
            except Exception as exc:
                # A load failure is not "no weight" (see mimic_kg_rate).  The
                # former ``pass`` NA-ed every absolute-dose rate of the frame,
                # and whether the load failed depended on which stays shared
                # the batch (lead-r13 aumcwt).
                raise RuntimeError(
                    f"aumc_rate_kg_weight_load_failed: weight for {concept_name} "
                    f"could not be loaded ({type(exc).__name__}: {exc})"
                ) from exc

        return aumc_rate_kg(
            frame,
            concept_name=concept_name,
            val_col=val_var,
            unit_col=unit_var,
            rel_weight_col=rel_weight,
            rate_unit_col=rate_uom,
            index_col=index_var,
            stop_col=stop_var,
            data_source=data_source,
        )

    # Handle aumc_rate_mass(target_unit = "mcg/hour") — non-kg mass-rate
    match = re.fullmatch(
        r"aumc_rate_mass\(\s*target_unit\s*=\s*['\"]?([^'\"\)]+?)['\"]?\s*\)",
        expr,
        flags=re.DOTALL,
    )
    if match:
        from ..utils.callback_utils import aumc_rate_mass

        target_unit = match.group(1).strip()

        val_var = source.value_var or concept_name
        unit_var = source.unit_var or unit_column
        rate_uom = source.params.get("rate_uom") if source.params else None
        if rate_uom is None and "rateunit" in frame.columns:
            rate_uom = "rateunit"
        stop_var = source.params.get("stop_var") if source.params else None
        index_var = source.index_var
        if not index_var and source.table == "drugitems":
            index_var = "start"

        return aumc_rate_mass(
            frame,
            concept_name=concept_name,
            val_col=val_var,
            unit_col=unit_var,
            rate_unit_col=rate_uom,
            index_col=index_var,
            stop_col=stop_var,
            target_unit=target_unit,
            data_source=data_source,
        )

    # Handle hirid_duration callback - calculate infusion durations
    if expr == "hirid_duration":
        from ..utils.callback_utils import hirid_duration
        
        index_var = source.index_var or 'givenat'
        val_var = source.value_var
        grp_var = source.params.get("grp_var") if source.params else None
        if not grp_var:
            grp_var = getattr(source, 'grp_var', None)
        if not grp_var and 'infusionid' in frame.columns:
            grp_var = 'infusionid'
        
        return hirid_duration(
            frame,
            concept_name=concept_name,
            val_col=val_var,
            index_col=index_var,
            grp_var=grp_var,
        )

    # Handle hirid_vent callback - convert ventilation records to window table
    if expr == "hirid_vent":
        from ..utils.callback_utils import hirid_vent
        
        index_var = source.index_var or 'datetime'
        val_var = source.value_var
        
        return hirid_vent(
            frame,
            concept_name=concept_name,
            val_col=val_var,
            index_col=index_var,
            dur_var='dur_var',
            padding_hours=4.0,
            max_gap_hours=12.0,
            expand_to_hourly=False,  # Return win_tbl format, not expanded ts_tbl
        )

    if expr == "hirid_advanced_airway":
        from .hirid_ventilation import advanced_airway_hours

        return advanced_airway_hours(
            frame, concept_name=concept_name, value_col=source.value_var or concept_name,
            time_col=source.index_var or "datetime",
        )

    # HiRID 30005010/30005110 are daily (12:00) input/output counters; the
    # owner module derives hourly volumes from their increments.
    if expr in ("hirid_fluid_counter_hourly", "hirid_fluid_balance_counters"):
        from .hirid_fluid_counters import (
            hirid_counter_frame,
            load_hirid_admission_origins,
        )

        if data_source is None:
            raise ValueError("HiRID fluid counters require general.admissiontime")
        return hirid_counter_frame(
            frame,
            concept_name=concept_name,
            origins=load_hirid_admission_origins(data_source),
            value_col=source.value_var or "value",
            time_col=source.index_var or "datetime",
            item_col=source.sub_var or "variableid",
            net_balance=expr == "hirid_fluid_balance_counters",
        )

    # Handle HiRID's directly recorded hourly urine-rate source.
    if expr == "hirid_urine":
        from ..utils.callback_utils import hirid_urine
        
        val_var = source.value_var or 'value'
        unit_var = source.unit_var
        
        return hirid_urine(
            frame,
            concept_name=concept_name,
            val_col=val_var,
            unit_col=unit_var,
            interval=interval,
        )

    # Handle hirid_rate_kg callback - HiRID dose rate per kg
    if expr == "hirid_rate_kg":
        from ..utils.callback_utils import hirid_rate_kg

        val_var = source.value_var or 'givendose'
        unit_var = source.unit_var or 'doseunit'
        grp_var = source.params.get("grp_var") if source.params else None
        if not grp_var:
            grp_var = getattr(source, 'grp_var', None)
        if not grp_var and 'infusionid' in frame.columns:
            grp_var = 'infusionid'
        index_var = source.index_var or 'givenat'
        
        # 🔧 FIX: Only try to get weight if frame is not empty
        # Avoids reading huge observations table (70M rows) when there's no data
        if not frame.empty and 'weight' not in frame.columns and resolver is not None and data_source is not None:
            try:
                id_col = None
                for cand in ['patientid', 'stay_id', 'admissionid']:
                    if cand in frame.columns:
                        id_col = cand
                        break
                if id_col:
                    unique_ids = frame[id_col].unique().tolist()
                    weight_per_patient = None
                    
                    # Physical layouts share the existing weight concept owner,
                    # including its bounds, tie handling and per-patient median.
                    if weight_per_patient is None or weight_per_patient.empty:
                        # Fallback: use standard loading path
                        weight_table = resolver._load_single_concept(
                            'weight',
                            data_source,
                            aggregator=False,
                            patient_ids={id_col: unique_ids},
                            verbose=False,
                            _bypass_callback=True,
                        )
                        if weight_table is not None and not weight_table.data.empty:
                            weight_df = weight_table.data
                            if 'weight' in weight_df.columns:
                                weight_df['weight'] = pd.to_numeric(weight_df['weight'], errors='coerce')
                                weight_per_patient = weight_df.groupby(id_col)['weight'].median().reset_index()
                    
                    if weight_per_patient is not None and not weight_per_patient.empty:
                        frame = frame.merge(weight_per_patient, on=id_col, how='left')
            except TYPED_VALUE_FAILURES:
                raise  # a typed failure keeps its type (D10D)
            except Exception as e:
                # A load failure is not "no weight" (see mimic_kg_rate).
                raise RuntimeError(
                    f"hirid_rate_kg_weight_load_failed: weight for {concept_name} "
                    f"could not be loaded ({type(e).__name__}: {e})"
                ) from e

        # 🔧 FIX: Calculate interval_minutes from concept's interval
        # R ricu uses frac = 1 / interval(x), where interval(x) is the concept's interval.
        # For dobu_rate (no interval): default 60min (1 hour)
        # For dobu60 (interval="00:01:00"): 1min → rate is 60x higher
        interval_minutes = 60.0  # default
        if interval is not None:
            if isinstance(interval, str):
                # Parse string like "00:01:00" (1 minute) or "01:00:00" (1 hour)
                try:
                    td = pd.to_timedelta(interval)
                    interval_minutes = td.total_seconds() / 60.0
                except Exception:
                    pass
            elif isinstance(interval, pd.Timedelta):
                interval_minutes = interval.total_seconds() / 60.0
        # 2026-11-03 audit round 2 (V6): a HiRID givendose is the amount given
        # since the infusion's previous record, not per minute.  Dividing it by
        # a one-minute interval (the *60 concepts load their rates at
        # 00:01:00) inflated the SOFA cardiovascular doses about 20-fold over
        # the exported hourly rates.  The rate is the hourly mass over 60 min.
        interval_minutes = max(interval_minutes, 60.0)

        return hirid_rate_kg(
            frame,
            concept_name=concept_name,
            val_col=val_var,
            unit_col=unit_var,
            grp_var=grp_var,
            index_col=index_var,
            interval_minutes=interval_minutes,
            value_min=_get_concept_bounds(concept_name, 'min'),
            value_max=_get_concept_bounds(concept_name, 'max'),
            rate_grid=active_minute_rate_grid(),
        )

    # Handle hirid_rate callback - HiRID dose rate (no weight normalization)
    if expr == "hirid_rate":
        from ..utils.callback_utils import hirid_rate

        val_var = source.value_var or 'givendose'
        unit_var = source.unit_var or 'doseunit'
        grp_var = source.params.get("grp_var") if source.params else None
        if not grp_var:
            grp_var = getattr(source, 'grp_var', None)
        if not grp_var and 'infusionid' in frame.columns:
            grp_var = 'infusionid'
        index_var = source.index_var or 'givenat'

        return hirid_rate(
            frame,
            concept_name=concept_name,
            val_col=val_var,
            unit_col=unit_var,
            grp_var=grp_var,
            index_col=index_var,
            rate_grid=active_minute_rate_grid(),
        )

    # Handle hirid_rate_mass(target_unit = "mcg/hour") - HiRID mass-rate (non-kg)
    match = re.fullmatch(
        r"hirid_rate_mass\(\s*target_unit\s*=\s*['\"]?([^'\"\)]+?)['\"]?\s*\)",
        expr,
        flags=re.DOTALL,
    )
    if match:
        from ..utils.callback_utils import hirid_rate_mass

        target_unit = match.group(1).strip()

        val_var = source.value_var or 'givendose'
        unit_var = source.unit_var or 'doseunit'
        grp_var = source.params.get("grp_var") if source.params else None
        if not grp_var:
            grp_var = getattr(source, 'grp_var', None)
        if not grp_var and 'infusionid' in frame.columns:
            grp_var = 'infusionid'
        index_var = source.index_var or 'givenat'

        return hirid_rate_mass(
            frame,
            concept_name=concept_name,
            val_col=val_var,
            unit_col=unit_var,
            grp_var=grp_var,
            index_col=index_var,
            target_unit=target_unit,
        )

    # Handle aumc_rate callback - combine unit_var and rate_var into unit/rate format
    # R: x <- x[, c(unit_var) := do_call(.SD, paste, sep = "/"), .SDcols = c(unit_var, rate_var)]
    # 🔧 FIX 2025-02-03: Also normalize rate units (min -> hr conversion)
    if expr == "aumc_rate":
        rate_var = getattr(source, 'rate_var', None)
        if not rate_var and source.params:
            rate_var = source.params.get("rate_var")
        unit_var = source.unit_var or unit_column
        val_var = source.value_var or concept_name
        frame = _aumc_infusion_rows(frame, source, value_column=val_var)

        required_unit = source.params.get("required_volume_unit")
        if required_unit is not None:
            if not unit_var or unit_var not in frame.columns:
                raise ValueError("aumc_rate requires its declared volume-unit column")
            compatible = frame[unit_var].astype("string").str.strip().str.casefold().eq(
                str(required_unit).strip().casefold()
            ).fillna(False)
            if (~compatible).any():
                logger.warning("aumc_rate excluded %d rows without the required volume unit", int((~compatible).sum()))
            frame = frame.loc[compatible].copy()
        
        if rate_var and rate_var in frame.columns:
            frame = frame.copy()
            # Normalize rate units: 'min' means per-minute, need to multiply by 60 to get per-hour
            # R ricu does this in aumc_rate_kg with hr_to_min, but aumc_rate needs it too for dex
            rate_lower = frame[rate_var].astype(str).str.lower().str.strip()
            
            # If rate_var is 'min' (per minute), multiply value by 60 to get per hour
            mask_min = rate_lower.isin({'min', 'minute', 'minutes', 'm'})
            if mask_min.any() and val_var in frame.columns:
                frame.loc[mask_min, val_var] = frame.loc[mask_min, val_var] * 60.0
                frame.loc[mask_min, rate_var] = 'uur'  # Now it's per hour
            
            # Combine unit and rate into "unit/rate" format
            if unit_var and unit_var in frame.columns:
                frame[unit_var] = frame[unit_var].astype(str) + "/" + frame[rate_var].astype(str)
        return frame

    match = re.fullmatch(r"aumc_rate_units\(\s*([0-9eE+\-\.]+)\s*\)", expr)
    if match:
        from ..utils.callback_utils import aumc_rate_units_callback

        factor = float(match.group(1))
        callback_fn = aumc_rate_units_callback(factor)

        val_var = source.value_var or concept_name
        unit_var = source.unit_var or unit_column
        rate_uom = source.params.get("rate_uom") if source.params else None
        if rate_uom is None and "rateunit" in frame.columns:
            rate_uom = "rateunit"
        stop_var = source.params.get("stop_var") if source.params else None

        return callback_fn(
            frame,
            val_col=val_var,
            unit_col=unit_var,
            rate_unit_col=rate_uom,
            stop_col=stop_var,
            concept_name=concept_name,
        )

    if expr == "aumc_dur":
        from ..utils.callback_utils import aumc_dur

        val_var = source.value_var or concept_name
        # stop_var and grp_var can be direct attributes on source or in source.params
        stop_var = getattr(source, 'stop_var', None)
        if not stop_var and source.params:
            stop_var = source.params.get("stop_var")
        grp_var = getattr(source, 'grp_var', None)
        if not grp_var and source.params:
            grp_var = source.params.get("grp_var")
        index_var = source.index_var
        continuous_var = (
            source.params.get("continuous_var", "iscontinuous")
            if source.params
            else "iscontinuous"
        )
        action_var = (
            source.params.get("action_var", "action")
            if source.params
            else "action"
        )
        merge_gap_minutes = (
            source.params.get("merge_gap_minutes", 5.0)
            if source.params
            else 5.0
        )

        return aumc_dur(
            frame,
            val_col=val_var,
            stop_var=stop_var,
            grp_var=grp_var,
            index_var=index_var,
            concept_name=concept_name,
            continuous_var=continuous_var,
            action_var=action_var,
            merge_gap_minutes=merge_gap_minutes,
        )

    # Handle aumc_bxs callback - negate values where direction is '-'
    # R implementation: x[get(dir_var) == "-", val_var := -1L * get(val_var)]
    if expr == "aumc_bxs":
        dir_var = getattr(source, 'dir_var', None)
        if not dir_var and source.params:
            dir_var = source.params.get("dir_var")
        if not dir_var:
            dir_var = "tag"  # default for AUMC
        
        val_var = concept_name  # Value column has already been renamed to concept_name
        
        if dir_var in frame.columns and val_var in frame.columns:
            # Negate values where direction is '-'
            mask = frame[dir_var] == '-'
            if mask.any():
                frame = frame.copy()
                frame.loc[mask, val_var] = -1 * frame.loc[mask, val_var]
        return frame

    # Handle eicu_age callback
    if expr == "transform_fun(eicu_age)":
        from ..utils.callback_utils import eicu_age
        return eicu_age(frame, val_col=concept_name)

    # Handle aumc_rass callback
    if expr == "transform_fun(aumc_rass)":
        # Apply aumc_rass transformation: extract first 2 characters as integer
        # Similar to ricu's: as.integer(substr(x, 1L, 2L))
        series = frame[concept_name].copy()
        series = parse_source_numeric(
            series, frame=frame,
            parser=lambda raw: pd.to_numeric(raw.astype(str).str[:2], errors="coerce"),
        )
        frame[concept_name] = series
        return frame

    # Handle MIMIC-III mimic_age callback
    # R ricu logic:
    #   1. change_id mechanism converts dob column to (intime - dob) time difference
    #   2. mimic_age: x <- as.double(x, units = "days") / -365; ifelse(x > 90, 90, x)
    # EasyICU: need to manually join patients with icustays to get intime and calculate age
    if expr == "transform_fun(mimic_age)" or expr == "mimic_age":
        frame = frame.copy()
        val_col = source.value_var if source else 'dob'
        
        # Check if we have dob (birth date) that needs to be converted
        # Note: At this point, dob may have been renamed to concept_name (e.g., 'age')
        # So we check for either 'dob' column or concept_name column that was originally 'dob'
        has_dob = 'dob' in frame.columns
        dob_renamed_to_concept = (val_col == 'dob' and concept_name in frame.columns and 'dob' not in frame.columns)
        
        if has_dob or dob_renamed_to_concept:
            # Determine actual column name containing DOB data
            actual_dob_col = 'dob' if has_dob else concept_name
            # Need to load icustays to get intime for each patient
            if data_source is not None:
                try:
                    # For MIMIC-III: 
                    # frame's 'stay_id' column contains 'icustay_id' values (already joined/replaced)
                    # We need to merge with icustays on icustay_id to get intime
                    
                    restore_stay_id = 'stay_id' in frame.columns
                    
                    # Load icustays with intime
                    icustays = data_source.load_table(
                        'icustays',
                        columns=['icustay_id', 'intime'],
                        verbose=False
                    )
                    if hasattr(icustays, 'data'):
                        icustays = icustays.data
                    
                    # Determine the ID column in frame
                    # In MIMIC-III, frame's 'stay_id' contains icustay_id values
                    if 'stay_id' in frame.columns:
                        # Rename for consistent merge
                        frame = frame.rename(columns={'stay_id': 'icustay_id'})
                        merge_col = 'icustay_id'
                    elif 'icustay_id' in frame.columns:
                        merge_col = 'icustay_id'
                    else:
                        merge_col = None
                    if merge_col is None or merge_col not in icustays.columns:
                        raise KeyError(
                            "no ICU stay key to join date of birth to ICU admission"
                        )
                    
                    if merge_col is not None and merge_col in icustays.columns:
                        # Merge to get intime
                        frame = frame.merge(icustays[['icustay_id', 'intime']], on=merge_col, how='left')
                        
                        if len(frame) == 0:
                            logger.warning("[mimic_age] MERGE PRODUCED 0 ROWS!")
                            return frame
                        
                        # 2026-05-19 fix: MIMIC-III shifts dob to year 2300+
                        # for patients >=89 ("date_shift"). pandas Timestamps
                        # cap at year 2262 (datetime64[ns] window), so the
                        # naive (intime - dob) below blew up with
                        #   OverflowError: Overflow in int64 addition
                        # and lost the entire `age` concept for MIMIC-III.
                        # Parse Y/M/D from the string columns and do
                        # year-arithmetic age — never overflows, and the
                        # > 90 cap below makes the imprecise month/day shift
                        # for the obfuscated cohort moot.
                        def _ymd(series):
                            s = series.astype(str).str.extract(
                                r'^(?P<year>\d{4})-(?P<month>\d{2})-(?P<day>\d{2})'
                            )
                            return (
                                pd.to_numeric(s['year'], errors='coerce'),
                                pd.to_numeric(s['month'], errors='coerce'),
                                pd.to_numeric(s['day'], errors='coerce'),
                            )

                        d_y, d_m, d_d = _ymd(frame[actual_dob_col])
                        i_y, i_m, i_d = _ymd(frame['intime'])
                        year_diff = i_y - d_y
                        before_birthday = (
                            (i_m < d_m) | ((i_m == d_m) & (i_d < d_d))
                        ).fillna(False).astype(int)
                        age_years = (year_diff - before_birthday).astype(float)
                        # Cap at 90 (R ricu: ifelse(x > 90, 90, x))
                        age_years = np.where(age_years > 90, 90, age_years)
                        frame[concept_name] = age_years
                        
                        # Preserve the identifier supplied by the source owner.
                        if restore_stay_id and 'icustay_id' in frame.columns:
                            frame = frame.rename(columns={'icustay_id': 'stay_id'})
                        
                        # Clean up temporary columns
                        for col in ['intime', actual_dob_col, 'subject_id']:
                            if col in frame.columns and col != concept_name and col != 'stay_id':
                                frame = frame.drop(columns=[col])
                    
                except TYPED_VALUE_FAILURES:
                    raise  # a typed failure keeps its type (D10D)
                except Exception as e:
                    # The fallback coerced date-of-birth strings to numbers,
                    # which made every age missing without an error.
                    raise RuntimeError(
                        f"mimic_age_intime_load_failed: ({type(e).__name__}: {e})"
                    ) from e
            else:
                # No data_source - just cap at 90 if age already exists
                if concept_name in frame.columns:
                    frame[concept_name] = parse_source_numeric(frame[concept_name], frame=frame)
                    frame.loc[frame[concept_name] > 90, concept_name] = 90
        elif concept_name in frame.columns:
            # Age already calculated - just cap at 90
            frame[concept_name] = parse_source_numeric(frame[concept_name], frame=frame)
            frame.loc[frame[concept_name] > 90, concept_name] = 90
        
        return frame

    # Handle MIMIC-III mimic_abx_presc callback
    # R ricu logic: x[, c(idx, val_var) := list(get(idx) + mins(720L), TRUE)]
    from .mimic_prescription_time import PRESCRIPTION_NOON_CALLBACK

    # mimic_prescription_noon is the same placement for non-antibiotic orders
    # (2026-11-03 audit round 2, D5).
    if expr in ("mimic_abx_presc", PRESCRIPTION_NOON_CALLBACK):
        if source.params.get("exposure_kind") == "ordered":
            from .mimic_prescription_time import ordered_iv_proxy

            return ordered_iv_proxy(frame, source=source, concept_name=concept_name, data_source=data_source)
        frame = frame.copy()
        index_col = source.index_var
        if not index_col:
            for candidate in ["charttime", "starttime", "startdate"]:
                if candidate in frame.columns:
                    index_col = candidate
                    break
        # Move the date-only order to noon (720 minutes) in the index's own
        # type; see concept.mimic_prescription_time.
        if index_col and index_col in frame.columns:
            from .mimic_prescription_time import shift_index_minutes

            frame[index_col] = shift_index_minutes(frame[index_col])
        # Set value to TRUE
        frame[concept_name] = True
        return frame

    # Handle MIMIC-III mimic_kg_rate callback
    # R ricu logic: add_weight + divide by weight + update unit
    if expr == "mimic_kg_rate":
        val_var = source.value_var or concept_name
        unit_var = source.unit_var or unit_column
        
        # Try to add weight and divide
        if not frame.empty and 'weight' not in frame.columns and resolver is not None and data_source is not None:
            try:
                id_col = _patient_id_column(frame, data_source)
                if id_col:
                    unique_ids = frame[id_col].unique().tolist()
                    weight_table = resolver._load_single_concept(
                        'weight',
                        data_source,
                        aggregator=False,
                        patient_ids={id_col: unique_ids},
                        verbose=False,
                        _bypass_callback=True,
                    )
                    if weight_table is not None and not weight_table.data.empty:
                        weight_df = weight_table.data
                        if 'weight' in weight_df.columns:
                            weight_df['weight'] = pd.to_numeric(weight_df['weight'], errors='coerce')
                            if id_col in weight_df.columns:
                                # One weight per stay: merging every charted
                                # weight repeated each rate row once per weight.
                                per_stay = (
                                    weight_df.loc[weight_df['weight'] > 0]
                                    .groupby(id_col)['weight'].median()
                                    .rename('weight').reset_index()
                                )
                                frame = frame.merge(per_stay, on=id_col, how='left')
            except TYPED_VALUE_FAILURES:
                raise  # a typed failure keeps its type (D10D)
            except Exception as exc:
                # A load failure is not "no weight": NA-ing every rate of the
                # batch would silently drop data.  Stays genuinely without a
                # weight are handled below.
                raise RuntimeError(
                    f"mimic_kg_rate_weight_load_failed: weight for {concept_name} "
                    f"could not be loaded ({type(exc).__name__}: {exc})"
                ) from exc

        # Divide rate by weight.  A rate charted per minute without a weight is
        # not a per-kg rate and is NA (2026-11-04 audit round 3, R3-20: 22
        # CareVue stays, about 600 rows were passed through as mcg/kg/min).
        if val_var in frame.columns:
            frame = frame.copy()
            frame[val_var] = parse_source_numeric(frame[val_var], frame=frame)
            weight = pd.to_numeric(frame.get('weight', pd.Series(np.nan, index=frame.index)), errors='coerce')
            mask = weight > 0
            frame.loc[mask, val_var] = frame.loc[mask, val_var] / weight[mask]
            if bool((~mask).any()):
                logger.warning(
                    "mimic_kg_rate %s: %d row(s) without a weight; their per-kg rate is NA",
                    concept_name, int((~mask).sum()),
                )
                frame.loc[~mask, val_var] = np.nan
            # Update unit
            if unit_var and unit_var in frame.columns:
                frame[unit_var] = frame[unit_var].str.replace('mcgmin', 'mcg/kg/min', regex=False)
            frame = frame.drop(columns=['weight'], errors='ignore')
        return frame

    # Handle SICdb sic_dur callback: per-episode durations on the ICU clock,
    # the same contract as the other explicit-interval sources (aumc_dur,
    # mimic_dur_inmv).  See utils.callback_utils.sic_dur.
    if expr == "sic_dur":
        from ..utils.callback_utils import sic_dur

        index_var = source.index_var
        stop_var = source.params.get("stop_var") if source.params else None
        merge_gap_minutes = (
            source.params.get("merge_gap_minutes", 5.0) if source.params else 5.0
        )
        if not stop_var:
            for candidate in ["OffsetDrugEnd", "stop", "endtime"]:
                if candidate in frame.columns:
                    stop_var = candidate
                    break
        if not index_var:
            for candidate in ["Offset", "OffsetDrugStart", "start", "charttime"]:
                if candidate in frame.columns:
                    index_var = candidate
                    break

        icu_origins = None
        if not frame.empty and "CaseID" in frame.columns:
            if data_source is None:
                raise ValueError("sic_dur requires a data source for cases.ICUOffset")
            cases = data_source.load_table("cases", columns=["CaseID", "ICUOffset"], verbose=False)
            icu_origins = cases.data if hasattr(cases, "data") else cases

        return sic_dur(
            frame,
            concept_name=concept_name,
            index_var=index_var,
            stop_var=stop_var,
            icu_origins=icu_origins,
            merge_gap_minutes=merge_gap_minutes,
        )

    # Handle sic_rate_mass(target_unit = "mcg/hour") — SIC non-kg mass-rate
    # for sedatives/analgesics where AmountPerMinute is actually total dose
    match = re.fullmatch(
        r"sic_rate_mass\(\s*target_unit\s*=\s*['\"]?([^'\"\)]+?)['\"]?\s*\)",
        expr,
        flags=re.DOTALL,
    )
    if match:
        from ..utils.callback_utils import sic_rate_mass

        target_unit = match.group(1).strip()
        val_var = source.value_var or concept_name
        if val_var not in frame.columns and concept_name in frame.columns:
            val_var = concept_name
        stop_var = source.params.get("stop_var") if source.params else None
        if not stop_var:
            for candidate in ["OffsetDrugEnd", "stop", "endtime"]:
                if candidate in frame.columns:
                    stop_var = candidate
                    break
        index_var = source.index_var
        if not index_var:
            for candidate in ["Offset", "OffsetDrugStart", "start", "charttime"]:
                if candidate in frame.columns:
                    index_var = candidate
                    break

        return sic_rate_mass(
            frame,
            concept_name=concept_name,
            val_col=val_var,
            index_col=index_var,
            stop_col=stop_var,
            target_unit=target_unit,
            data_source=data_source,
            continuous_filtered=bool(source.params.get("sic_continuous_filtered")),
        )

    # Handle SICdb sic_rate_kg / sic_rate_units callbacks
    # R ricu logic: add_weight + multiply by 10^6 / weight + expand.
    # ``sic_rate_units`` is the same continuous-infusion path for drugs whose
    # AmountPerMinute is already a units/min rate (vasopressin, IE/min): no
    # mass conversion and no weight scaling.
    if expr in ("sic_rate_kg", "sic_rate_units"):
        val_var = source.value_var or concept_name
        # Fix: source.value_var may have been renamed to concept_name during loading
        if val_var not in frame.columns and concept_name in frame.columns:
            val_var = concept_name
        stop_var = source.params.get("stop_var") if source.params else None

        if not stop_var:
            for candidate in ["OffsetDrugEnd", "stop", "endtime"]:
                if candidate in frame.columns:
                    stop_var = candidate
                    break

        if expr == "sic_rate_units":
            if val_var in frame.columns:
                frame = frame.copy()
                frame[val_var] = parse_source_numeric(frame[val_var], frame=frame)
                frame = frame.drop(columns=['weight'], errors='ignore')
        # Try to add weight
        elif (
            'weight' not in frame.columns and not frame.empty
            and resolver is not None and data_source is not None
        ):  # no drug rows: no rate needs a weight
            try:
                _PATIENT_ID_COLS_W = ['CaseID', 'stay_id', 'icustay_id', 'patientunitstayid', 'admissionid', 'patientid']
                id_cols = [c for c in _PATIENT_ID_COLS_W if c in frame.columns]
                if id_cols:
                    unique_ids = frame[id_cols[0]].unique().tolist()
                    weight_table = resolver._load_single_concept(
                        'weight',
                        data_source,
                        aggregator=False,
                        patient_ids={id_cols[0]: unique_ids},
                        verbose=False,
                        _bypass_callback=True,
                    )
                    if weight_table is not None and not weight_table.data.empty:
                        weight_df = weight_table.data
                        if 'weight' in weight_df.columns:
                            weight_df['weight'] = pd.to_numeric(weight_df['weight'], errors='coerce')
                            # Get first weight per patient
                            weight_id_col = id_cols[0] if id_cols[0] in weight_df.columns else (
                                'CaseID' if 'CaseID' in weight_df.columns else None
                            )
                            if weight_id_col:
                                weight_agg = weight_df.groupby(weight_id_col)['weight'].first().reset_index()
                                frame = frame.merge(weight_agg, on=weight_id_col, how='left')
            except TYPED_VALUE_FAILURES:
                raise  # a typed failure keeps its type (D10D)
            except Exception as exc:
                raise RuntimeError(
                    f"sic_rate_kg_weight_load_failed: weight for {concept_name} "
                    f"could not be loaded ({type(exc).__name__}: {exc})"
                ) from exc

        # Convert source grams/min to mcg/kg/min using the weight concept's kg.
        # A row without a usable weight has no mcg/kg/min value: keeping the raw
        # g/min number would publish a ~1e-5 "rate" under the kg unit.
        if expr == "sic_rate_kg" and val_var in frame.columns:
            frame = frame.copy()
            frame[val_var] = parse_source_numeric(frame[val_var], frame=frame)
            weight = (
                pd.to_numeric(frame['weight'], errors='coerce')
                if 'weight' in frame.columns
                else pd.Series(np.nan, index=frame.index)
            )
            mask = weight > 0
            frame.loc[mask, val_var] = frame.loc[mask, val_var] * 1e6 / weight[mask]
            frame.loc[~mask, val_var] = np.nan
            frame = frame.drop(columns=['weight'], errors='ignore')
        if val_var in frame.columns:
            frame = frame[frame[val_var].notna()]
        
        # Expand time range: convert each (start, stop) interval into hourly rows
        index_var = source.index_var
        if not index_var:
            for candidate in ["Offset", "OffsetDrugStart", "start", "charttime"]:
                if candidate in frame.columns:
                    index_var = candidate
                    break
        
        from .sicdb_sources import materialize_intervals

        if not (stop_var and index_var):
            raise ValueError("SICdb rates require explicit start and stop columns")
        frame = frame.loc[parse_source_numeric(frame[val_var], frame=frame).gt(0)].copy()
        frame = materialize_intervals(
            frame, start=index_var, stop=stop_var, data_source=data_source,
            grid=active_minute_rate_grid(), rate_value=concept_name,
        )

        return frame

    if expr.strip() == "distribute_amount":
        from ..utils.callback_utils import distribute_amount
        end_col = source.params.get("end_var") if source.params else None
        if not end_col:
            end_col = source.params.get("dur_var") if source.params else None
        if not end_col and "endtime" in frame.columns:
            end_col = "endtime"
        index_col = source.index_var
        # 🔧 FIX: 添加 starttime 作为 fallback，用于 inputevents 表的数据 (如 ins)
        if not index_col:
            for candidate in ["charttime", "starttime", "time"]:
                if candidate in frame.columns:
                    index_col = candidate
                    break
        unit_col = unit_column or source.unit_var
        if not unit_col:
            if "rateuom" in frame.columns:
                unit_col = "rateuom"
            elif "valueuom" in frame.columns:
                unit_col = "valueuom"
        if not end_col or end_col not in frame.columns:
            return frame
        if not index_col or index_col not in frame.columns:
            return frame
        
        # 🔧 FIX 2025-01: Get admission times for R ricu-compatible floor behavior
        # R ricu converts datetime to relative time BEFORE callbacks (in load_mihi).
        # This affects floor() behavior in expand().
        admission_times = None
        if data_source is not None:
            try:
                # 🔧 FIX 2026-02-09: 正确检测 ID 列
                # MIMIC-III 使用 icustay_id，需要明确指定
                db_name = data_source.config.name if hasattr(data_source, 'config') and hasattr(data_source.config, 'name') else ''
                if db_name in ['mimic', 'mimic_demo']:
                    id_cols_for_icustays = ['icustay_id']
                else:
                    id_cols_for_icustays = ['stay_id', 'icustay_id', 'hadm_id', 'admissionid', 'patientid', 'patientunitstayid']
                
                # Load icustays to get admission times
                icustays_result = data_source.load_table('icustays')
                # Handle ICUTable or DataFrame result
                if hasattr(icustays_result, 'data'):
                    icustays = icustays_result.data
                else:
                    icustays = icustays_result
                    
                if icustays is not None and len(icustays) > 0:
                    # Find ID column
                    id_col = None
                    for col in id_cols_for_icustays:
                        if col in icustays.columns:
                            id_col = col
                            break
                    if id_col is not None:
                        # Filter to patients in the current frame
                        patient_ids_in_frame = frame[id_col].unique() if id_col in frame.columns else None
                        if patient_ids_in_frame is not None:
                            admission_times = icustays[icustays[id_col].isin(patient_ids_in_frame)][[id_col, 'intime']].drop_duplicates()
            except StorageIntegrityError:
                raise
            except Exception:
                pass  # Fail silently - will use fallback floor behavior
        
        return distribute_amount(
            frame,
            val_col=concept_name,
            unit_col=unit_col,
            end_col=end_col,
            index_col=index_col,
            admission_times=admission_times,  # 🔧 Pass admission times for proper floor behavior
        )

    if expr.strip() == "distribute_volume_hourly":
        from ..utils.callback_utils import (
            distribute_volume_hourly,
            normalize_volume_to_ml,
        )

        params = source.params or {}
        frame = _drop_excluded_statuses(frame, source)
        end_col = params.get("end_var")
        if not end_col:
            end_col = "endtime" if "endtime" in frame.columns else "stop"
        index_col = source.index_var
        if not index_col:
            index_col = next(
                (
                    candidate
                    for candidate in ("starttime", "start", "charttime")
                    if candidate in frame.columns
                ),
                None,
            )
        if not index_col or index_col not in frame.columns:
            return frame

        db_name = ""
        if data_source is not None:
            db_name = getattr(getattr(data_source, "config", None), "name", "")
        id_preferences = {
            "aumc": ("admissionid",),
            "mimic": ("icustay_id",),
            "mimic_demo": ("icustay_id",),
            "miiv": ("stay_id",),
        }.get(db_name, ("stay_id", "icustay_id", "admissionid"))
        id_col = next((column for column in id_preferences if column in frame.columns), None)
        if id_col is None:
            raise ValueError(
                f"{db_name or 'unknown database'} total-input allocation has no "
                "stay-level identifier"
            )

        alternate_value_col = params.get("alternate_value_var")
        if alternate_value_col and alternate_value_col in frame.columns:
            frame = frame.copy()
            frame[concept_name] = pd.concat(
                [
                    parse_source_numeric(frame[concept_name], frame=frame),
                    parse_source_numeric(frame[alternate_value_col], frame=frame),
                ],
                axis=1,
            ).max(axis=1, skipna=True)

        # Some source values are already volumes in mL even when the table's
        # default unit column describes a different quantity. AmsterdamUMCdb
        # drugitems.fluidin is mL; drugitems.doseunit is the prescribed dose
        # unit (often mg), so applying it to fluidin silently drops fluids.
        # https://github.com/AmsterdamUMC/AmsterdamUMCdb/wiki/drugitems
        value_unit = params.get("value_unit")
        if value_unit not in (None, "mL"):
            raise ValueError(f"Unsupported volume value_unit: {value_unit!r}")
        volume_unit_col = source.unit_var or unit_column
        native_aumc_volume = value_unit == "mL" or (
            db_name == "aumc" and source.table == "drugitems"
            and source.value_var in {"fluidin", "solutionadministered"}
        )
        if not native_aumc_volume and volume_unit_col and volume_unit_col in frame.columns:
            frame = frame.copy()
            frame[concept_name] = normalize_volume_to_ml(
                frame[concept_name], frame[volume_unit_col]
            )

        origin_times = None
        origin_col = None
        numeric_time_unit = "hours"
        output_time_unit = "relative_hours"
        if db_name == "aumc":
            if data_source is None:
                raise ValueError("AUMC volume allocation requires admissions.admittedat")
            origin_col = "admittedat"
            origin_result = data_source.load_table(
                "admissions",
                columns=[id_col, origin_col],
                verbose=False,
            )
            origin_times = (
                origin_result.data
                if hasattr(origin_result, "data")
                else origin_result
            )
            numeric_time_unit = "minutes"
            output_time_unit = "absolute_minutes"
        elif not pd.api.types.is_numeric_dtype(frame[index_col]):
            if data_source is None:
                raise ValueError(
                    "datetime volume allocation requires icustays.intime"
                )
            origin_col = "intime"
            origin_result = data_source.load_table(
                "icustays",
                columns=[id_col, origin_col],
                verbose=False,
            )
            origin_times = (
                origin_result.data
                if hasattr(origin_result, "data")
                else origin_result
            )

        result = distribute_volume_hourly(
            frame,
            val_col=concept_name,
            end_col=end_col,
            index_col=index_col,
            id_col=id_col,
            origin_times=origin_times,
            origin_col=origin_col,
            numeric_time_unit=numeric_time_unit,
            output_time_unit=output_time_unit,
        )
        if index_col != "charttime" and index_col in result.columns:
            result = result.rename(columns={index_col: "charttime"})
        return result

    if expr.strip() == "mimv_rate":
        from ..utils.callback_utils import mimv_rate
        duration_col = None
        start_col = source.index_var
        if not start_col and "starttime" in frame.columns:
            start_col = "starttime"

        end_col = None
        if "endtime" in frame.columns:
            end_col = "endtime"
        elif source.dur_var and source.dur_var in frame.columns:
            end_col = source.dur_var

        # 首先检查是否已经有计算好的 duration 列
        possible_dur_cols = [concept_name + '_dur', 'duration', '__duration__', 'dur_var']
        for col in possible_dur_cols:
            if col in frame.columns:
                duration_col = col
                break

        if duration_col is None and end_col and end_col in frame.columns:
            duration_col = end_col
        
        if not duration_col or duration_col not in frame.columns:
            raise ValueError("mimv_rate requires a source duration column")
        # 🔧 FIX: amount_col 应优先使用 'amount' 列（inputevents 表的默认列）
        # R ricu mimv_rate 使用 amount 列来计算 rate = amount / duration
        # concept_name (如 'dex') 在回调执行时还不存在
        amount_col = None
        if source.params:
            alt_amount = source.params.get("amount_var")
            if alt_amount and alt_amount in frame.columns:
                amount_col = alt_amount
        if not amount_col:
            # 优先使用 'amount' 列（inputevents 表的标准列名）
            if 'amount' in frame.columns:
                amount_col = 'amount'
            elif concept_name in frame.columns:
                amount_col = concept_name
        if not amount_col or amount_col not in frame.columns:
            raise ValueError("mimv_rate requires a source amount column")
        unit_col = unit_column or source.unit_var
        if not unit_col:
            if "rateuom" in frame.columns:
                unit_col = "rateuom"
            elif "valueuom" in frame.columns:
                unit_col = "valueuom"
        auom_col = None
        if source.params:
            auom_col = source.params.get("auom_var")
        if not auom_col or auom_col not in frame.columns:
            if "amountuom" in frame.columns:
                auom_col = "amountuom"
            else:
                auom_col = unit_col
        
        # 🔧 FIX: mimv_rate 应使用表的默认 rate 列，而不是 concept_name
        # R ricu 中 mimv_rate 使用 val_var='rate' (来自 inputevents 表配置)
        # mimv_rate 计算 rate = amount / duration，结果写入 rate 列
        rate_col = 'rate' if 'rate' in frame.columns else concept_name
        
        bolus_min_hours = source.params.get("bolus_min_hours") if source.params else None
        return mimv_rate(
            frame,
            val_col=rate_col,
            unit_col=unit_col,
            dur_var=duration_col,
            amount_var=amount_col,
            auom_var=auom_col,
            bolus_min_hours=None if bolus_min_hours is None else float(bolus_min_hours),
            status_var=str(source.params.get("status_var", "statusdescription")),
        )

    match = re.fullmatch(r"dex_to_10\((.+)\)", expr, flags=re.DOTALL)
    if match:
        from ..utils.callback_utils import dex_to_10

        args = _split_arguments(match.group(1))
        if len(args) < 2:
            return frame

        ids = _parse_r_value(args[0])
        factors = _parse_r_value(args[1])
        if not isinstance(ids, list):
            ids = [ids]
        if not isinstance(factors, list):
            factors = [factors]

        callback_fn = dex_to_10(ids, factors)
        sub_var = source.sub_var
        if not sub_var or sub_var not in frame.columns:
            return frame
        return callback_fn(
            frame,
            sub_var=sub_var,
            val_col=concept_name,
        )

    if expr.strip() == "eicu_dex_med":
        from ..utils.callback_utils import eicu_dex_med as eicu_dex_med_cb

        val_var = source.value_var or concept_name
        
        # 优先使用已计算好的duration列 (dur_is_end逻辑产生的 {concept_name}_dur)
        # 这个列包含真正的duration = stopoffset - startoffset
        dur_var = None
        duration_col = concept_name + '_dur'
        if duration_col in frame.columns:
            dur_var = duration_col
        elif "duration" in frame.columns:
            dur_var = "duration"
        else:
            # 回退到原始配置
            if source.params:
                dur_var = source.params.get("dur_var") or source.params.get("stop_var")
            if (not dur_var or dur_var not in frame.columns) and "drugstopoffset" in frame.columns:
                dur_var = "drugstopoffset"
        
        if not dur_var or dur_var not in frame.columns:
            return frame

        return eicu_dex_med_cb(
            frame,
            val_var=val_var,
            dur_var=dur_var,
            concept_name=concept_name,
        )

    if expr.strip() == "eicu_dex_inf":
        from ..utils.callback_utils import eicu_dex_inf as eicu_dex_inf_cb

        val_var = source.value_var or concept_name
        index_var = source.index_var

        return eicu_dex_inf_cb(
            frame,
            val_var=val_var,
            index_var=index_var,
            interval=interval,
        )

    # sum_at_same_time: components charted at one time add up to the concept,
    # e.g. HiRID neutrophils = segmented + band forms of the same differential
    # (2026-11-04 audit round 3, F-18).
    if expr.strip() == "sum_at_same_time":
        if concept_name not in frame.columns:
            raise KeyError("sum_at_same_time requires the concept value column")
        index_column = source.index_var or next(
            (c for c in ("datetime", "charttime", "measuredat", "time") if c in frame.columns), None
        )
        id_column = _patient_id_column(frame, data_source) if data_source is not None else None
        id_column = id_column or next(
            (c for c in ("patientid", "stay_id", "icustay_id", "admissionid", "patientunitstayid", "CaseID") if c in frame.columns),
            None,
        )
        if index_column is None or id_column is None:
            raise KeyError("sum_at_same_time requires an id and a time column")
        work = frame.copy()
        work[concept_name] = parse_source_numeric(work[concept_name], frame=work)
        work = work.dropna(subset=[concept_name])
        if work.empty:
            return work
        # A component re-entered at the same time (HiRID charts most of these
        # two to seven times with one value) is one measurement, not a summand.
        # EasyICU rule (audit F-18), no ricu counterpart. The kept entry is
        # chosen by a total order (latest entry time, then value), never by
        # the order the batch or thread layout delivered the rows in.
        if source.sub_var and source.sub_var in work.columns:
            order = [id_column, index_column, source.sub_var]
            order += [c for c in ("entertime",) if c in work.columns]
            work = work.sort_values([*order, concept_name], kind="mergesort")
            work = work.drop_duplicates([id_column, index_column, source.sub_var], keep="last")
        from ..utils.exact_sum import exact_groupby_sum

        summed = exact_groupby_sum(work, [id_column, index_column], concept_name, sort=True)
        first = work.drop(columns=[concept_name]).drop_duplicates([id_column, index_column])
        return first.merge(summed, on=[id_column, index_column], how="inner")

    # blood_cell_ratio callback - convert absolute cell counts to percentage
    # R ricu logic: 100 * value / wbc
    # Used for lymphocytes, neutrophils, etc.
    if expr.strip() == "blood_cell_ratio":
        DEBUG_CALLBACK = False  # Toggle for debugging (set to True for trace)
        assessment_column = f"{concept_name}_assessment_reason"

        def unavailable(reason: str) -> pd.DataFrame:
            result = frame.copy()
            result[concept_name] = pd.Series(np.nan, index=result.index, dtype=float)
            result[assessment_column] = reason
            return result

        if DEBUG_CALLBACK:
            print(f"  [CALLBACK DEBUG] {concept_name} blood_cell_ratio 开始")
            print(f"    frame.shape = {frame.shape}, columns = {list(frame.columns)}")
            if concept_name in frame.columns:
                print(f"    输入值: {frame[concept_name].values}")
        
        if resolver is None:
            if DEBUG_CALLBACK:
                print("    [SKIP] resolver is None")
            return unavailable("missing_wbc_resolver")
        
        # Determine ID column based on database
        # AUMC uses 'admissionid', MIMIC uses 'stay_id', eICU uses 'patientunitstayid'
        # HiRID uses 'patientid', SICdb uses 'CaseID'
        id_col = None
        for possible_id in ['admissionid', 'stay_id', 'patientunitstayid', 'subject_id', 'icustay_id', 'patientid', 'CaseID']:
            if possible_id in frame.columns:
                id_col = possible_id
                break
        
        if id_col is None:
            if DEBUG_CALLBACK:
                print("    [SKIP] id_col is None")
            return unavailable("missing_patient_identifier")
        
        if DEBUG_CALLBACK:
            print(f"    id_col = {id_col}")
        
        frame_patient_ids = frame[id_col].unique().tolist()
        if len(frame_patient_ids) == 0:
            if DEBUG_CALLBACK:
                print("    [SKIP] no patients")
            if concept_name in frame.columns:
                frame[concept_name] = parse_source_numeric(frame[concept_name], frame=frame)
            return frame
        
        if DEBUG_CALLBACK:
            print(f"    patients = {frame_patient_ids}")
        
        try:
            # Load WBC concept for the same patients
            # IMPORTANT: Use merge=False to get Dict[str, ICUTable] instead of merged DataFrame
            # IMPORTANT: Must pass data_source for resolver.load_concepts to work
            # Cache WBC across blood_cell_ratio concepts for performance
            if data_source is None:
                if DEBUG_CALLBACK:
                    print("    [SKIP] data_source is None")
                return unavailable("missing_data_source")
            
            if DEBUG_CALLBACK:
                print("    加载 WBC (使用缓存)...")
            
            # Use full patient_ids for cache efficiency when available
            _wbc_pids = patient_ids if patient_ids else frame_patient_ids
            wbc_result = resolver.load_concepts(
                ['wbc'],
                data_source,
                patient_ids=_wbc_pids,
                r_compatible=False,
                merge=False,
            )
            
            if 'wbc' not in wbc_result or wbc_result['wbc'].data.empty:
                if DEBUG_CALLBACK:
                    print("    [SKIP] WBC 为空或不存在")
                return unavailable("missing_wbc_measurement")
            
            wbc_df = wbc_result['wbc'].data.copy()
            if DEBUG_CALLBACK:
                print(f"    WBC loaded: {len(wbc_df)} rows, columns = {list(wbc_df.columns)}")
                print(f"    WBC样本:\n{wbc_df.head(10)}")
            
            # Find index column for merging (time column)
            index_col = source.index_var
            if not index_col:
                # HiRID observations are indexed by datetime and SICdb by
                # Offset; without them every HiRID ratio was unavailable
                # (2026-11-04 audit round 3, M NEW-3).
                for possible_idx in ['measuredat', 'charttime', 'starttime', 'labresultoffset', 'datetime', 'Offset']:
                    if possible_idx in frame.columns:
                        index_col = possible_idx
                        break
            
            if DEBUG_CALLBACK:
                print(f"    index_col = {index_col}")
            
            # Prepare WBC for merge - rename value column
            wbc_val_col = wbc_result['wbc'].value_column or 'wbc'
            if DEBUG_CALLBACK:
                print(f"    wbc_val_col = {wbc_val_col}")
            if wbc_val_col != 'wbc' and wbc_val_col in wbc_df.columns:
                wbc_df = wbc_df.rename(columns={wbc_val_col: 'wbc'})
            
            # 🔧 FIX 2026-03-09: Handle time column name mismatch between raw source
            # data and WBC loaded via load_concepts (DuckDB aggregation).
            # e.g. AUMC raw source has 'measuredat' (minutes) but WBC has
            # 'measuredat_minutes' (hourly-binned minutes) from DuckDB aggregation.
            # Rename WBC's time column to match frame's time column for merge_asof.
            wbc_index_col = wbc_result['wbc'].index_column
            if (index_col and wbc_index_col and
                    index_col != wbc_index_col and
                    index_col not in wbc_df.columns and
                    wbc_index_col in wbc_df.columns):
                if DEBUG_CALLBACK:
                    print(f"    [TIME COL FIX] Renaming WBC time col: "
                          f"{wbc_index_col} -> {index_col}")
                wbc_df = wbc_df.rename(columns={wbc_index_col: index_col})
            
            # Ensure ID column exists in WBC data
            if id_col not in wbc_df.columns:
                if DEBUG_CALLBACK:
                    print(f"    [SKIP] id_col {id_col} not in wbc_df")
                return unavailable("wbc_patient_identifier_missing")
            
            # Ensure numeric types
            frame[concept_name] = parse_source_numeric(frame[concept_name], frame=frame)
            wbc_df['wbc'] = pd.to_numeric(wbc_df['wbc'], errors='coerce')
            
            # Ensure matching dtypes for merge columns (fix int32 vs int64 issue)
            if id_col in frame.columns and id_col in wbc_df.columns:
                wbc_df[id_col] = wbc_df[id_col].astype(frame[id_col].dtype)
            
            if not index_col or index_col not in frame or index_col not in wbc_df:
                return unavailable("missing_wbc_time_alignment")
            # Raw source times are normalized by the same admission/unit owner
            # used by the concept loader. Magnitudes cannot establish units.
            raw = frame.copy()
            raw["_wbc_row_position"] = np.arange(len(raw))
            aligned = resolver._align_time_to_admission(
                raw.copy(), data_source, [id_col], index_col,
            )
            aligned_times = aligned[["_wbc_row_position", index_col]].rename(
                columns={index_col: "_wbc_aligned_hour"}
            )
            raw = raw.merge(aligned_times, on="_wbc_row_position", how="left", validate="one_to_one")
            from ..utils.callback_utils import blood_cell_ratio_at_hour
            result = blood_cell_ratio_at_hour(
                raw, wbc_df, id_columns=[id_col], value_column=concept_name,
                time_column="_wbc_aligned_hour", wbc_time_column=index_col,
                unit_column=unit_column, reason_column=assessment_column,
            )
            return result.drop(columns=["_wbc_row_position", "_wbc_aligned_hour"])

        except TYPED_VALUE_FAILURES:
            raise  # a typed failure keeps its type (D10D)
        except Exception as e:
            # A failed computation is not an unavailable WBC: surface it.
            raise RuntimeError(
                f"wbc_ratio_calculation_failed: {concept_name} ({type(e).__name__}: {e})"
            ) from e

    raise NotImplementedError(
        f"Callback '{callback}' is not yet supported."
    )


# --- Public cross-package alias (thin wrapper, no logic change) ---
# Private name kept for backward compatibility; cross-package callers must
# use the public name below.
apply_callback = _apply_callback


__all__ = [
    "_apply_callback",
    "_normalize_eicu_tidal_volume_frame",
    "apply_callback",
]
