"""Target-trial builder companion resolution and extraction."""

import numpy as np
import pandas as pd
from pandas.api import types as pty

from easyicu.concept import export_metadata as _em, merge_time_index as _mti
from easyicu.concept_output_sources import CONCEPT_OUTPUT_LOAD_SOURCES as _LOAD_SRC
from easyicu.outcome_availability import fixed_horizon_mortality_endpoint as _fh_ep
from easyicu.research_agent.concept_availability import normalize_database_name
from easyicu.research_agent.planning import treatment_capture as _tc
from easyicu.resources import registered_definition
from easyicu.utils import death_time_semantics as dts

FIRST_STAY_METADATA = b"easyicu.pi_engine.first_stay_coordinate"
TRIAL_RECORD_ERRORS = (AttributeError, KeyError, OSError, TypeError, ValueError)
_ONSET, _DEATH, _DT = "_onset_time", dts.DEATH_STATUS, dts.DEATH_TIME_COMPANION
_BIN_AGGS = frozenset({None, "none", "max", "min", "first", "last", "any"})


def onset_source(key, db=None):
    if not isinstance(key, str) or not key.endswith(_ONSET):
        return None
    base = key.removesuffix(_ONSET)
    defn = registered_definition(base) if base else None
    if defn is None or not _em.concept_declares_event_status(base, defn):
        return None
    reg = _tc.packaged_treatment_capture_registry().registry
    if db is None:
        return base if any(e.concept == base for e in reg.entries) else None
    norm = normalize_database_name(str(db)).removesuffix("_demo")
    return base if reg.entry(norm, base) is not None else None


def prepare_companion(col, db, err=ValueError):
    if col.key == _DT:
        sem = dts.native_export_death_time_semantics(db)
        if col.window is not None or dts.death_time_read_to_the_hour(sem) is not True:
            raise err("Hourly death_time needs stay-level hourly DB.")
        return _DEATH, _DT
    if base := onset_source(col.key, db):
        if col.window is None or col.aggregation not in {"first", "min"}:
            raise err("Onset companions need window and first/min.")
        return _LOAD_SRC.get(base, base), base
    return None, None


def extract_companion(mode, item, frame, key, db, id_col, err, hrs=None, mask=None):
    s = frame[_DEATH if mode == _DT else key]
    if not s.dropna().isin([False, True]).all():
        raise err("Companion requires a binary event-status stream.", column=key)
    if mode != _DT:
        pos = (s.eq(1).fillna(False) & mask.fillna(False)).astype(bool)
        on = hrs.loc[pos].astype("float64").groupby(frame.loc[pos, id_col]).min()
        out = pd.DataFrame({id_col: on.index, key: on.to_numpy("float64")})
        meta = dict(source_concept=mode, units="hours", timing="first_positive")
    else:
        ok = id_col in frame and frame[id_col].notna().all() and frame[id_col].is_unique
        tc = getattr(item, "index_column", None)
        rel = getattr(item, "time_basis", None) in (None, _mti.RELATIVE_HOURS)
        ok_t = tc in frame and getattr(item, "dur_var", None) is None and rel
        raw = frame[_DT] if _DT in frame else (frame[tc] if ok_t else None)
        if not ok or raw is None:
            raise err("Producer omitted verified hourly death_time.", column=key)
        t = raw.dt.total_seconds() / 3600.0 if pty.is_timedelta64_dtype(raw) else raw
        if not frame.empty and (not pty.is_numeric_dtype(t) or pty.is_bool_dtype(t)):
            raise err("Expected numeric ICU-relative hours.", column=key)
        t = pd.Series(dtype="float64") if frame.empty else t.astype("float64")
        alive = ~s.eq(1).fillna(False).astype(bool)
        if (t.notna() & ~np.isfinite(t.fillna(0.0))).any() or (alive & t.notna()).any():
            raise err("Invalid or non-death death_time values.", column=key)
        sem = dts.native_export_death_time_semantics(db)
        out = pd.DataFrame({id_col: frame[id_col].to_numpy(), _DT: t.to_numpy()})
        meta = dict(source_concept=_DEATH, units="hours", profile=sem)
    out.attrs = {"pi_definition": meta}
    return out


def target_trial_registered_keys(protocol):
    extra = {_DT}
    if ep := _fh_ep(protocol.outcome.endpoint):
        extra.update((ep.event_concept, ep.followup_concept))
    for c in protocol.treatment.concepts:
        if onset_source(f"{c}{_ONSET}") == c:
            extra.add(f"{c}{_ONSET}")
    return extra


def scalar_unit(val):
    if isinstance(val, list):
        val = next((x for x in val if isinstance(x, str) and x.strip()), None)
    return val.strip() or None if isinstance(val, str) else None
