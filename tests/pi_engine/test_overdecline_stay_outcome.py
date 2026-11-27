from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from easyicu.pi_engine import tools_data
from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.registry import dispatch
from easyicu.table import ICUTable

_STAYS = list(range(101, 141))
_ID = "patientunitstayid"
_BOOLS = [i % 4 == 0 for i in range(40)]


def _setup(tmp_path, monkeypatch, loader):
    ws = tmp_path / "ws"
    (ws / "tables").mkdir(parents=True)
    src = {"database": "eicu", "path": str(tmp_path), "binding": "demo"}
    ctx = ToolContext("s", "r", ws, src, EngineConfig(engine="pi"), ws / "g.jsonl")
    monkeypatch.setattr(
        tools_data,
        "verified_public_demo_raw",
        lambda _: SimpleNamespace(database="eicu"),
    )
    monkeypatch.setattr(tools_data, "_select_stays", lambda *_: (_STAYS, {}))
    monkeypatch.setattr(tools_data.api, "get_id_col_for_database", lambda _: _ID)
    icu = pd.DataFrame(
        {
            _ID: _STAYS,
            "icu_death": [i % 5 == 0 for i in range(40)],
            "icu_death_time_hours": [48.0 if i % 5 == 0 else np.nan for i in range(40)],
        }
    )
    monkeypatch.setattr(
        tools_data.icu_mortality, "load_icu_death", lambda *a, **kw: icu
    )
    monkeypatch.setattr(tools_data.api, "load_concepts", loader)
    return ctx


@pytest.mark.parametrize(
    ("case", "landmark_hours", "expected_non_missing"),
    [
        ("numpy_bool_admission", None, 40),
        ("numpy_bool_landmark", 24, 40),
        ("nullable_boolean_na", None, 30),
        ("partial_stays_bool", None, 25),
        ("empty_bool", None, 0),
    ],
)
def test_stay_outcome_companion_time_allowed(
    tmp_path, monkeypatch, case, landmark_hours, expected_non_missing
):
    na_bool = pd.array(
        [pd.NA if i < 10 else _BOOLS[i] for i in range(40)], dtype="boolean"
    )
    empty = pd.DataFrame(
        {
            _ID: pd.Series([], dtype="int64"),
            "t": pd.Series([], dtype="float64"),
            "death": pd.Series([], dtype="bool"),
        }
    )
    frames = {
        "numpy_bool_admission": pd.DataFrame(
            {_ID: _STAYS, "t": 3600.0, "death": _BOOLS}
        ),
        "numpy_bool_landmark": pd.DataFrame(
            {_ID: _STAYS, "t": 3600.0, "death": _BOOLS}
        ),
        "nullable_boolean_na": pd.DataFrame(
            {_ID: _STAYS, "t": 3600.0, "death": na_bool}
        ),
        "partial_stays_bool": pd.DataFrame(
            {_ID: _STAYS[:25], "t": 3600.0, "death": _BOOLS[:25]}
        ),
        "empty_bool": empty,
    }

    def _load(keys, **kw):
        k = keys if isinstance(keys, str) else keys[0]
        if k == "death":
            return {"death": ICUTable(frames[case], [_ID], "t", "death")}
        return {
            k: ICUTable(
                pd.DataFrame({_ID: _STAYS, k: 3.0 if k == "los_icu" else 60.0}),
                [_ID],
                None,
                k,
            )
        }

    ctx = _setup(tmp_path, monkeypatch, _load)
    args = {"name": f"ok_{case}", "concepts": [{"key": "age"}], "outcomes": ["death"]}
    if landmark_hours is not None:
        args["landmark_hours"] = landmark_hours
    res = dispatch("pe_data_build_table", args, ctx)
    assert res["status"] == "ok", res
    built = pd.read_parquet(ctx.workspace / res["data"]["path"])
    assert int(built["death"].notna().sum()) == expected_non_missing


def _refusal_spec(case):
    return {
        "dur_var_set": ("death", True, _STAYS, _BOOLS, "dur"),
        "dur_var_empty_str": ("death", True, _STAYS, _BOOLS, ""),
        "categorical_bool": ("death", True, _STAYS, pd.Categorical(_BOOLS), None),
        "categorical_bool_ordered": (
            "death",
            True,
            _STAYS,
            pd.Categorical(_BOOLS, ordered=True),
            None,
        ),
        "sparse_bool": (
            "death",
            True,
            _STAYS,
            pd.Series(_BOOLS, dtype="Sparse[bool]"),
            None,
        ),
        "single_nan_id": ("death", True, _STAYS[:39] + [np.nan], _BOOLS, None),
        "nullable_na_id": (
            "death",
            True,
            pd.array(_STAYS[:39] + [pd.NA], dtype="Int64"),
            _BOOLS,
            None,
        ),
        "duplicate_ids": ("death", True, _STAYS + _STAYS[:2], [False] * 42, None),
        "int_dtype": ("death", True, _STAYS, [int(v) for v in _BOOLS], None),
        "float_dtype": ("death", True, _STAYS, [float(v) for v in _BOOLS], None),
        "str_dtype": ("death", True, _STAYS, [str(v) for v in _BOOLS], None),
        "object_dtype": (
            "death",
            True,
            _STAYS,
            pd.Series([True, False, None] * 13 + [True], dtype="object"),
            None,
        ),
        "numeric_stay_outcome": ("los_icu", True, _STAYS, [3.5] * 40, None),
        "non_outcome_bool_sep3": ("sep3", False, _STAYS, _BOOLS, None),
        "non_outcome_numeric_crea": ("crea", False, _STAYS, [1.1] * 40, None),
    }[case]


@pytest.mark.parametrize(
    "case",
    [
        "dur_var_set",
        "dur_var_empty_str",
        "categorical_bool",
        "categorical_bool_ordered",
        "sparse_bool",
        "single_nan_id",
        "nullable_na_id",
        "duplicate_ids",
        "int_dtype",
        "float_dtype",
        "str_dtype",
        "object_dtype",
        "numeric_stay_outcome",
        "non_outcome_bool_sep3",
        "non_outcome_numeric_crea",
    ],
)
def test_stay_outcome_companion_time_refused(tmp_path, monkeypatch, case):
    concept_key, is_outcome, ids, vals, dur_var = _refusal_spec(case)

    def _load(keys, **kw):
        k = keys if isinstance(keys, str) else keys[0]
        if k != concept_key:
            return {k: ICUTable(pd.DataFrame({_ID: _STAYS, k: 60.0}), [_ID], None, k)}
        df = pd.DataFrame({_ID: ids, "t": 12.0, k: vals})
        if dur_var:
            df[dur_var] = 4.0
        tbl = ICUTable(df, [_ID], "t", k)
        if dur_var is not None:
            tbl.dur_var = dur_var
        return {k: tbl}

    ctx = _setup(tmp_path, monkeypatch, _load)
    args = {
        "name": f"ref_{case}",
        "concepts": [] if is_outcome else [{"key": concept_key}],
        "outcomes": [concept_key] if is_outcome else [],
    }
    res = dispatch("pe_data_build_table", args, ctx)
    assert res["status"] == "error" and res["error_code"] == "pe_column_unavailable", (
        res
    )
    assert (
        res["data"]["reason"] == "A timed concept requires a window and aggregation."
    ), res
