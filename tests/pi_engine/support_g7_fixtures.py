from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from easyicu.pi_engine import tools_data
from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.scores import icu_mortality
from easyicu.table import ICUTable
from tests.support.pi_plan_locks import with_plan_authority


_HOURS = 24

_EXPOSURE = "synthetic_marker"

@pytest.fixture
def source(tmp_path, monkeypatch):
    rng = np.random.default_rng(196)
    ids = pd.RangeIndex(112, name="stay_id")
    los = pd.Series(rng.uniform(2, 5, len(ids)), index=ids)
    death = pd.Series(ids % 2 == 0, index=ids, dtype="boolean")
    death_time = (los * 24 - 6).where(death)
    los.iloc[:13] = 1  # ICU exit exactly at the landmark.
    death.iloc[:13] = False
    death_time.iloc[:13] = np.nan
    death.iloc[13:26] = True
    death_time.iloc[13:26] = _HOURS  # Death at entry, with a longer owner LOS.
    death.iloc[26:29] = pd.NA
    death_time.iloc[26:29] = np.nan

    ctx = with_plan_authority(ToolContext("session", "run", tmp_path, {"database": "miiv", "path": str(tmp_path)},
                      EngineConfig(engine="pi"), tmp_path / "guard.jsonl"))
    monkeypatch.setattr(tools_data, "verified_public_demo_raw", lambda _: SimpleNamespace(database="miiv"))
    monkeypatch.setattr(tools_data, "_select_stays", lambda *_: (ids.to_list(), {"source_icu_stays": {"n": len(ids)}}))
    definition = tools_data.registered_definition
    monkeypatch.setattr(tools_data, "registered_definition", lambda key: (
        SimpleNamespace(sub_concepts=(), depends_on=()) if key == _EXPOSURE else definition(key)
    ))

    def extract(key, **kwargs):
        selected = kwargs["patient_ids"]["stay_id"]
        if key == _EXPOSURE:
            frame = pd.DataFrame({"stay_id": selected, "charttime": 0.5, key: rng.normal(size=len(selected))})
            return {key: ICUTable(frame, id_columns=["stay_id"], index_column="charttime")}
        columns = {"los_icu": los, "followup_days_28d": (death_time / 24).where(death, 28).where(death.notna())}
        return {key: columns[key].loc[selected].rename(key).reset_index()}

    def icu_deaths(*_, patient_ids):
        frame = pd.DataFrame({"icu_death": death, "icu_death_time_hours": death_time})
        frame = frame.loc[patient_ids["stay_id"]].reset_index()
        frame.attrs["event_time_kind"] = "recorded"
        return frame

    monkeypatch.setattr(tools_data.api, "load_concepts", extract)
    monkeypatch.setattr(icu_mortality, "load_icu_death", icu_deaths)
    return ctx, los, death, death_time

@pytest.fixture
def frame():
    rng = np.random.default_rng(61)
    size = 373
    arm = np.arange(size) % 2
    score = rng.normal(0.15 * arm)
    adjustment = rng.normal(size=size)
    follow = rng.uniform(1, 35, size=size)
    flag = rng.binomial(1, 1 / (1 + np.exp(-0.3 * score - 0.3 * arm)))
    return pd.DataFrame({
        "arm": arm, "score": score, "adjustment": adjustment, "flag": flag,
        "follow": follow, "observed": np.where(flag, 40.0, follow),
        "response": score + adjustment + arm + rng.normal(size=size),
        "person_key": np.arange(size) // 2,
        "marker_early": rng.normal(5 * arm, 0.4),
        "marker_late": rng.normal(-5 * arm, 0.4),
    })
