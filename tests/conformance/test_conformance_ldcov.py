import sys
from importlib.util import module_from_spec
from unittest.mock import patch

import duckdb
import pandas as pd
import pytest

from tools import conformance

from tools.conformance import concepts_labs_vitals as base
from tools.conformance import concepts_ldcov as extra
from tools.conformance import core


def test_reference_columns_and_windows():
    expected = """
        bun chemistry bun lab
        hgb complete_blood_count hemoglobin lab
        hct complete_blood_count hematocrit lab
        inr_pt coagulation inr lab
        pt coagulation pt lab
        ptt coagulation ptt lab
        cl chemistry chloride lab
        bicar chemistry bicarbonate lab
        ca chemistry calcium lab
        alb chemistry albumin lab
        anion_gap chemistry aniongap lab
        ck enzyme ck_cpk lab
        ckmb enzyme ck_mb lab
        alt enzyme alt lab
        ast enzyme ast lab
        alp enzyme alp lab
        ph bg ph bg_art
        po2 bg po2 bg_art
        pco2 bg pco2 bg_art
        pafi bg pao2fio2ratio bg_art
        fio2_lab bg fio2 -
        fio2_chart bg fio2_chartevents -
        lymph blood_differential lymphocytes -
        neut blood_differential neutrophils -
        crp inflammation crp -
        dbp vitalsign dbp vitalsign
        peep ventilator_setting peep -
        tidal_vol ventilator_setting tidal_volume_observed -
        fio2_set ventilator_setting fio2 -
    """
    specs = {spec.name: spec for spec in extra.CONCEPTS}
    names = [spec.name for spec in core.discover()]
    assert len(names) == len(set(names))
    assert set(spec.key for spec in specs.values()) == {
        line.split()[0] for line in expected.strip().splitlines()
    }
    for line in expected.strip().splitlines():
        key, table, column, stock_table = line.split()
        link = core.ID if table in ("vitalsign", "ventilator_setting") else "subject_id"
        for agg in ("min", "max"):
            for stock in (False, True):
                name = f"{key}_{agg}" + ("_stock" if stock else "")
                if name in {"lymph_min", "neut_max"}:
                    assert name not in specs
                    continue
                spec = specs[name]
                assert spec.closed_end == stock
                assert names.count(name) == 1
                assert (spec.key, spec.aggregation) == (key, agg)
                assert spec.window == ((-6, 24) if stock else (0, 24))
                with patch.object(
                    base, "_query", return_value={"value": None}
                ) as query:
                    spec.reference(None, spec)
                sql = query.call_args.args[1]
                if stock and stock_table != "-":
                    assert f"mimiciv_derived.first_day_{stock_table} " in sql
                    assert f"r.{column}_{agg} AS value" in sql
                else:
                    assert f"mimiciv_derived.{table} " in sql
                    assert f"{agg}(e.{column}) AS value" in sql
                    assert f"ON e.{link} = s.{link}" in sql
                    assert ("e.specimen = 'ART.'" in sql) == (stock_table == "bg_art")
                    assert f"INTERVAL '{-6 if stock else 0}' hours" in sql
                    assert ("e.charttime <= s.intime" in sql) == stock


def test_measurement_replay_on_synthetic_rows():
    specs = {spec.name: spec for spec in extra.CONCEPTS}
    with duckdb.connect() as db:
        db.execute("CREATE SCHEMA mimiciv_derived")
        db.execute("""
            CREATE TABLE stays AS
            SELECT 'stay-a' AS stay_id, 'subject-a' AS subject_id, TIMESTAMP '2020-01-01' AS intime;
            CREATE TABLE mimiciv_derived.bg AS
            SELECT 'subject-a' AS subject_id, intime + offset_hours * INTERVAL '1' HOUR AS charttime,
                   fio2, specimen, ph
            FROM stays CROSS JOIN (VALUES
                (-7, 9, 'ART.', 2), (-6, 2, 'ART.', 4), (0, 3, 'ART.', 7),
                (0, 4, 'VEN.', 1), (24, 8, 'ART.', 8)
            ) trend(offset_hours, fio2, specimen, ph);
        """)
        with patch.object(
            base, "_query", side_effect=lambda _, sql: db.execute(sql).df()
        ):
            for name, expected in (
                ("fio2_lab_min", 3),
                ("fio2_lab_min_stock", 2),
                ("fio2_lab_max", 4),
                ("fio2_lab_max_stock", 8),
                ("ph_min", 7),
            ):
                spec = specs[name]
                assert spec.reference(None, spec).item() == expected


def test_import_preserves_base_lab_and_vital_configuration(monkeypatch):
    labs, vitals = {"crea": base.LABS["crea"]}, {"hr": base.VITALS["hr"]}
    monkeypatch.setattr(base, "LABS", labs.copy())
    monkeypatch.setattr(base, "VITALS", vitals.copy())
    module = module_from_spec(extra.__spec__)
    extra.__spec__.loader.exec_module(module)
    assert base.LABS == labs
    assert base.VITALS == vitals


@pytest.fixture
def temporary_concepts_module(tmp_path, monkeypatch):
    module = tmp_path / "concepts_ldcov_probe.py"
    monkeypatch.setattr(core, "__file__", str(tmp_path / "core.py"))
    monkeypatch.setattr(conformance, "__path__", [str(tmp_path)])
    yield module
    module.unlink(missing_ok=True)
    sys.modules.pop(f"{conformance.__name__}.{module.stem}", None)


def test_discover_propagates_attribute_error_from_import(temporary_concepts_module):
    temporary_concepts_module.write_text('raise AttributeError("inside import")\n')
    with pytest.raises(AttributeError, match="inside import"):
        core.discover()


def test_discover_skips_module_without_concepts(temporary_concepts_module):
    temporary_concepts_module.write_text("SENTINEL = None\n")
    assert core.discover() == []


def test_empty_window_frame_with_untyped_time_column():
    frame = pd.DataFrame(columns=[core.ID, "charttime", "ggt"])
    result = core.reduce_window(frame, "ggt", (0, 24), "min")
    assert result.empty and (result.index.name, result.name) == (core.ID, "ggt")


@pytest.mark.parametrize("missing", [core.ID, "charttime", "ggt"])
def test_empty_window_frame_with_missing_column(missing):
    frame = pd.DataFrame(columns=[core.ID, "charttime", "ggt"]).drop(columns=missing)
    with pytest.raises(KeyError, match=missing):
        core.reduce_window(frame, "ggt", (0, 24), "min")
