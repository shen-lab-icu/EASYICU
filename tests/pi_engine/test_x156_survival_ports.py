"""Synthetic legacy parity: relative tolerance 1e-6, absolute 1e-10."""

import json
import os
import shutil
import subprocess
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.guard import guard_output
from easyicu.pi_engine.methods_ext import m_h_survival_inputs as h
from easyicu.pi_engine.methods_ext import m_k_survival_workflow as k
from easyicu.pi_engine.methods_ext._survival_table_binding import build_table_key
from easyicu.pi_engine.receipts import dispatch_recorded, read_analysis, record_analysis
from easyicu.pi_engine.tools_data import (
    ABSENCE_SEMANTICS_METADATA,
    LANDMARK_HOURS_METADATA,
)

REFERENCES = Path(__file__).parent / "fixtures/x156"
TABLE = "tables/synthetic.parquet"
BUILD = {"name": "synthetic", "concepts": [{"key": "age"}]}
TABLE_KEY = build_table_key(BUILD)
EVENT = "event_code"
WHEN = "event_elapsed"
FOLLOWUP = "followup_hours"
EXPOSURE = "study arm"
ADJUST = "baseline-score"
SUBGROUP = "baseline group"


def reconciliation_fixture():
    frame = pd.DataFrame({EVENT: np.repeat([0, 1, 2], [60, 23, 20]), WHEN: 8.5})
    frame.loc[:39, WHEN] = np.nan
    return frame


def survival_fixture(competing):
    rng = np.random.default_rng(156)
    n = 1200
    arm = np.tile([0, 1, 0, 1], n // 4)
    subgroup = np.tile([0, 0, 1, 1], n // 4)
    codes = rng.integers(0, 3 if competing else 2, n)
    followup = rng.uniform(0.25, 48, n) * np.exp(-arm * (0.15 + 0.20 * subgroup))
    followup[5], codes[5] = 36, 1  # A target event at the horizon stays an event.
    frame = pd.DataFrame(
        {
            EVENT: codes,
            WHEN: np.where(codes > 0, followup, np.nan),
            FOLLOWUP: followup,
            EXPOSURE: arm,
            ADJUST: rng.normal(size=n),
            SUBGROUP: subgroup,
        }
    )
    frame.loc[20:41, ADJUST] = np.nan
    return frame


def h_model():
    return {
        "event_column": EVENT,
        "time_column": WHEN,
        "event_levels": [0, 1, 2],
        "censored_level": 0,
    }


def k_model(competing=False):
    return {
        **h_model(),
        "event_levels": [0, 1, 2] if competing else [0, 1],
        "event_of_interest": 1,
        "competing_level": 2 if competing else None,
        "duration": FOLLOWUP,
        "exposure": EXPOSURE,
        "covariates": [ADJUST],
        "exposure_levels": [0, 1],
        "subgroup": {"column": SUBGROUP, "levels": [0, 1]},
        "time_unit": "hours",
        "time_origin": "ICU admission",
        "horizon": 36,
        "evaluation_times": [6, 12, 18, 24] if competing else [],
    }


@pytest.fixture
def ctx(tmp_path):
    (tmp_path / "tables").mkdir()
    return ToolContext(
        "synthetic",
        "survival",
        tmp_path,
        {},
        EngineConfig(engine="pi"),
        tmp_path / "guard.jsonl",
    )


def register_table(ctx, path, **options):
    args = BUILD | {"name": Path(path).stem} | options
    record_analysis(
        ctx,
        "pe_data_build_table",
        args,
        {"status": "ok", "guard": "passed", "files": [path]},
    )
    return build_table_key(read_analysis(ctx)["tables"][path])


def write_table(ctx, frame, *, path=TABLE, metadata=None):
    arrow = pa.Table.from_pandas(frame, preserve_index=False)
    if metadata is not None:
        arrow = arrow.replace_schema_metadata(metadata)
    pq.write_table(arrow, ctx.workspace / path)
    if path == TABLE:
        assert register_table(ctx, path) == TABLE_KEY


def guarded_run(module, ctx, model, *, path=TABLE_KEY):
    raw = json.loads(
        json.dumps(
            module.run(ctx, {"table_path": path, "model": model}), allow_nan=False
        )
    )
    result, rule = guard_output(raw, ctx)
    assert rule == "passed"
    assert result["status"] == raw["status"]
    return result


def approx_payload(actual, expected):
    for key, value in expected.items():
        if isinstance(value, dict):
            approx_payload(actual[key], value)
        elif type(value) is float:
            assert actual[key] == pytest.approx(value, rel=1e-6, abs=1e-10)
        else:
            assert actual[key] == value


def reference(name):
    return json.loads((REFERENCES / f"{name}_reference.json").read_text())


def test_reconciliation_legacy_audit(ctx):
    write_table(ctx, reconciliation_fixture())
    data = guarded_run(h, ctx, h_model())["data"]["time_to_event_reconciliation"]
    approx_payload(data, reference("h")["receipt"])
    assert data["table_path"] == TABLE_KEY
    assert set(data["declared_event_levels"].values()) == {0, 1, 2}


def test_reconciliation_legacy_invalid_audit(ctx):
    frame = reconciliation_fixture()
    frame.loc[60:72, WHEN] = np.nan
    write_table(ctx, frame)
    result = guarded_run(h, ctx, h_model())
    assert result["error_code"] == "event_time_unreconciled"
    approx_payload(
        result["data"]["time_to_event_reconciliation"], reference("h")["failed_audit"]
    )


def r_survival_available():
    if not shutil.which("Rscript"):
        return False
    try:
        probe = subprocess.run(
            [
                "Rscript",
                "--vanilla",
                "-e",
                'quit(status=!requireNamespace("survival", quietly=TRUE))',
            ],
            timeout=10,
            capture_output=True,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return probe.returncode == 0


@pytest.mark.parametrize("competing", [False, True], ids=["ordinary", "competing"])
def test_workflow_legacy_parity(ctx, competing):
    if competing and not r_survival_available():
        pytest.skip("Fine-Gray parity uses local R survival.")
    write_table(ctx, survival_fixture(competing))
    result = guarded_run(k, ctx, k_model(competing))
    assert result["status"] == "ok"
    data = result["data"]
    approx_payload(data, reference("k")["competing" if competing else "ordinary"])
    assert data["survival_receipt"]["claim_ceiling"] == "analysis_only"
    assert (
        data["time_to_event_reconciliation"]["table_path"]
        == data["survival_receipt"]["table_path"]
    )
    assert data["time_to_event_reconciliation"]["status"] == "reconciled"
    assert data["group_comparison"]["levels"] == {"group_1": 0, "group_2": 1}
    assert data["subgroups"]["column"] == SUBGROUP


def test_cif_includes_tied_events_at_the_reporting_time(ctx):
    if not r_survival_available():
        pytest.skip("Run the tied competing-risk fixture with local R survival.")
    frame = survival_fixture(True)
    complete = frame[ADJUST].notna()
    first = frame[EXPOSURE].eq(0)
    for cause, size in ((1, 12), (2, 1), (0, 1)):
        tied = frame.index[complete & first & frame[EVENT].eq(cause)][:size]
        frame.loc[tied, [WHEN, FOLLOWUP]] = 12
    write_table(ctx, frame)
    result = guarded_run(k, ctx, k_model(True))
    assert result["status"] == "ok"
    points = result["data"]["group_comparison"]["cif"]["group_1"].values()
    reported = {point["time"]: point["estimate"] for point in points}

    cohort = frame.loc[complete & first]
    duration, event = cohort[FOLLOWUP], cohort[EVENT]
    estimate, survival = 0.0, 1.0
    for time in sorted(duration[event.ne(0) & duration.le(12)].unique()):
        risk = duration.ge(time).sum()
        at_time = event[duration.eq(time)]
        estimate += survival * at_time.eq(1).sum() / risk
        survival *= 1 - at_time.ne(0).sum() / risk
    assert reported[12] == pytest.approx(estimate, rel=1e-6, abs=1e-10)


def test_workflow_without_r_keeps_independent_results(ctx, monkeypatch):
    monkeypatch.setenv("PATH", str(ctx.workspace / "tables"))
    assert shutil.which("Rscript") is None
    write_table(ctx, survival_fixture(True))
    result = guarded_run(k, ctx, k_model(True))
    assert result["status"] == "ok"
    data = result["data"]
    assert data["group_comparison"]["fine_gray"] == {"status": "unavailable"}
    expected = reference("k")["competing"]
    del expected["group_comparison"]["fine_gray"]
    approx_payload(data, expected)


@pytest.mark.parametrize(
    "invalid", [None, {}, [], {"table_path": TABLE, "model": None}]
)
@pytest.mark.parametrize("module", [h, k])
def test_invalid_params_are_typed(ctx, module, invalid):
    result, decision = guard_output(module.run(ctx, invalid), ctx)
    assert decision == "passed"
    assert result["error_code"] == "pe_invalid_arguments"


@pytest.mark.parametrize(
    "update",
    [
        {"event_column": "  "},
        {"time_column": EVENT},
        {"event_levels": [0, 1, 1.0]},
        {"event_levels": [0, 1, True]},
        {"event_levels": [0, ""]},
        {"event_levels": [0, np.inf]},
        {"event_levels": [1, 2]},
    ],
)
def test_bad_reconciliation_declarations(ctx, update):
    write_table(ctx, reconciliation_fixture())
    assert (
        guarded_run(h, ctx, {**h_model(), **update})["error_code"]
        == "pe_invalid_arguments"
    )


@pytest.mark.parametrize(
    "update",
    [
        {"horizon": True},
        {"duration": EVENT},
        {"event_levels": [0, 1, 3]},
        {"exposure_levels": [0.0, 0]},
        {"subgroup": {"column": SUBGROUP, "levels": [0, " "]}},
        {"evaluation_times": [12, 6]},
        {"evaluation_times": [6, 6]},
        {"evaluation_times": [7]},
        {"evaluation_times": [42]},
        {"evaluation_times": []},
        {"exposure_levels": None},
    ],
)
def test_bad_workflow_declarations(ctx, update):
    write_table(ctx, survival_fixture(True))
    assert (
        guarded_run(k, ctx, {**k_model(True), **update})["error_code"]
        == "pe_invalid_arguments"
    )


@pytest.mark.parametrize(
    "bad_times", [True, pd.Timestamp("2000-01-01"), np.inf, "unplaced"]
)
def test_h_refuses_unplaceable_event_time(ctx, bad_times):
    frame = reconciliation_fixture().assign(**{WHEN: bad_times})
    write_table(ctx, frame)
    assert guarded_run(h, ctx, h_model())["error_code"] == "event_time_unreconciled"


def test_h_accepts_integral_float_codes_and_numeric_text_times(ctx):
    frame = reconciliation_fixture()
    frame[EVENT] = frame[EVENT].astype(float)
    frame[WHEN] = frame[WHEN].astype("string")
    write_table(ctx, frame)
    assert guarded_run(h, ctx, h_model())["status"] == "ok"


def test_small_complementary_counts_and_empty_inputs(ctx):
    frame = reconciliation_fixture()
    frame.loc[60, WHEN] = np.nan
    write_table(ctx, frame)
    audit = guarded_run(h, ctx, h_model())["data"]["time_to_event_reconciliation"]
    assert audit["status"] == "unreconciled"
    assert {value for key, value in audit.items() if key.endswith("_n")} == {None}

    write_table(ctx, survival_fixture(False).iloc[:0])
    empty = guarded_run(h, ctx, {**h_model(), "event_levels": [0, 1]})
    assert empty["data"]["time_to_event_reconciliation"]["row_n"] is None
    assert guarded_run(k, ctx, k_model())["error_code"] == "small_cell"


def test_workflow_audits_before_horizon_and_complete_cases(ctx):
    frame = survival_fixture(False)
    frame.loc[25, [EVENT, FOLLOWUP, WHEN]] = [1, 48, np.nan]
    write_table(ctx, frame)
    result = guarded_run(k, ctx, k_model())
    assert result["error_code"] == "event_time_unreconciled"
    assert set(result["data"]) == {"time_to_event_reconciliation"}

    frame.loc[25, EVENT] = 9
    write_table(ctx, frame)
    assert guarded_run(k, ctx, k_model())["error_code"] == "event_time_unreconciled"


@pytest.mark.parametrize(
    ("competing", "cause"), [(False, 1), (True, 2)], ids=["target", "competing"]
)
def test_conflicting_event_clock_is_unreconciled(ctx, competing, cause):
    frame = survival_fixture(competing)
    frame.loc[frame[EVENT].eq(cause), WHEN] = 48
    write_table(ctx, frame)
    result = guarded_run(k, ctx, k_model(competing))
    assert result["error_code"] == "event_time_unreconciled"
    assert set(result["data"]) == {"time_to_event_reconciliation"}
    audit = result["data"]["time_to_event_reconciliation"]
    assert audit["status"] == "unreconciled"
    assert {value for key, value in audit.items() if key.endswith("_n")} == {None}


def test_sparse_subgroups_and_group_comparisons_withheld(ctx):
    frame = survival_fixture(False)
    frame[SUBGROUP] = 0
    frame.loc[:6, SUBGROUP] = 1
    k_args = k_model()
    write_table(ctx, frame)
    result = guarded_run(k, ctx, k_args)["data"]
    assert result["subgroups"]["status"] == "withheld"
    assert "hazard_ratios" not in result["subgroups"]
    assert "effect" in result

    # Keep both overall groups supported, but withhold the sparse group-by-event comparison.
    sparse = frame[EXPOSURE].eq(1) & frame[EVENT].eq(1)
    frame.loc[sparse & frame.index.to_series().gt(30), EVENT] = 0
    write_table(ctx, frame)
    assert (
        guarded_run(k, ctx, k_args)["data"]["group_comparison"]["status"] == "withheld"
    )


def test_risk_set_and_structural_absence(ctx):
    frame = survival_fixture(False)
    metadata = {LANDMARK_HOURS_METADATA: b"12"}
    write_table(ctx, frame, metadata=metadata)
    assert (
        guarded_run(k, ctx, {**k_model(), "risk_set": "admission"})["status"] == "error"
    )
    landmark = {**k_model(), "risk_set": "landmark", "landmark_hours": 12}
    receipt = guarded_run(k, ctx, landmark)["data"]["survival_receipt"]
    assert receipt["landmark_hours"] == 12

    metadata[ABSENCE_SEMANTICS_METADATA] = json.dumps(
        {ADJUST: "positive_only_event"}
    ).encode()
    write_table(ctx, frame, metadata=metadata)
    assert guarded_run(k, ctx, landmark)["status"] == "error"
    metadata[ABSENCE_SEMANTICS_METADATA] = b"{"
    write_table(ctx, frame, metadata=metadata)
    assert guarded_run(k, ctx, landmark)["status"] == "error"


def test_tables_are_run_local_and_links_rejected(ctx):
    write_table(ctx, reconciliation_fixture(), path="outside.parquet")
    outside = ctx.workspace / "outside.parquet"
    (ctx.workspace / "tables/symbolic.parquet").symlink_to(outside)
    os.link(outside, ctx.workspace / "tables/hard.parquet")
    if hasattr(os, "mkfifo"):
        os.mkfifo(ctx.workspace / "tables/pipe.parquet")
    (ctx.workspace / "tables/corrupt.parquet").write_bytes(b"PAR1")
    for path in (
        str(outside),
        "tables/../outside.parquet",
        "tables/symbolic.parquet",
        "tables/hard.parquet",
        "tables/pipe.parquet",
        "tables/corrupt.parquet",
        "tables/missing.parquet",
    ):
        result = guarded_run(h, ctx, h_model(), path=path)
        assert result["status"] == "error"
        assert result["data"] == {}
        if path.startswith("tables/") and len(Path(path).parts) == 2:
            bound = guarded_run(h, ctx, h_model(), path=register_table(ctx, path))
            assert bound["status"] == "error"
            assert bound["data"] == {}


@pytest.mark.parametrize(
    "path",
    [
        "tables/patient_id_123.parquet",
        "tables/run.patient_id_123/synthetic.parquet",
        "tables/run/patient_id_123.parquet",
        pytest.param("tables/patient_id123.parquet", id="attached-suffix"),
        pytest.param("tables/patientid123.parquet", id="fused-lowercase"),
        pytest.param("tables/patientId123.parquet", id="attached-camel-case"),
        pytest.param("tables/7patient_id123.parquet", id="numeric-prefix"),
        pytest.param("tables/batch42patient_id123.parquet", id="batch-digits"),
        pytest.param("tables/patient42id123.parquet", id="infix-digits"),
        pytest.param("tables/7patient_id123/synthetic.parquet", id="numeric-directory"),
        pytest.param("tables/patient_id１２３.parquet", id="fullwidth-digits"),
        pytest.param("tables/patient_id١٢٣.parquet", id="arabic-indic-digits"),
        pytest.param("tables/pаtient_id123.parquet", id="cyrillic-letter"),
        pytest.param("tables/ｐａｔｉｅｎｔ＿ｉｄ123.parquet", id="fullwidth-name"),
        pytest.param(
            "tables/run.patient_id123/synthetic.parquet", id="attached-directory"
        ),
        pytest.param("tables/PATIENTID123.parquet", id="fused-uppercase"),
        pytest.param("tables/batch.subject-ID42.parquet", id="dotted-prefix"),
        pytest.param("tables/stay23.parquet", id="stay-with-digits"),
        pytest.param("tables/hadmid42.parquet", id="hadm-without-separators"),
        pytest.param("tables/icu-stay.44.parquet", id="icu-stay-mixed-separators"),
        pytest.param("tables/PersonId9.parquet", id="camel-case"),
        pytest.param("tables/batch-subject.parquet", id="bare-token"),
        pytest.param(
            "tables/admission-key777.parquet", id="existing-identifier-family"
        ),
    ],
)
def test_identifier_table_names_never_reach_native_receipts(ctx, path, monkeypatch):
    (ctx.workspace / path).parent.mkdir(exist_ok=True)
    write_table(ctx, reconciliation_fixture(), path=path)
    (ctx.workspace / "receipts").mkdir()
    open_directory = Mock(wraps=h.SecureDirectory)
    monkeypatch.setattr(h, "SecureDirectory", open_directory)
    result = dispatch_recorded(
        "pe_methods_ext",
        {
            "method": "event_time_reconciliation",
            "params": {"table_path": path, "model": h_model()},
        },
        ctx,
    )
    assert (result["status"], result["error_code"], result["guard"]) == (
        "error",
        "pe_invalid_arguments",
        "passed",
    )
    assert result["data"] == {}
    assert result["summary"] == "Select a run table under tables."
    assert path not in json.dumps(result)
    assert read_analysis(ctx)["analyses"] == []
    open_directory.assert_not_called()


@pytest.mark.parametrize(
    "path",
    [
        "tables/study-arm.v1/synthetic-12.parquet",
        "tables/outpatient-study/staying-power.v12.parquet",
    ],
)
def test_benign_names_require_a_build_key(ctx, path):
    (ctx.workspace / path).parent.mkdir()
    write_table(ctx, reconciliation_fixture(), path=path)
    assert (
        guarded_run(h, ctx, h_model(), path=path)["error_code"]
        == "pe_invalid_arguments"
    )
    flat = f"tables/{Path(path).stem.replace('.', '-')}.parquet"
    write_table(ctx, reconciliation_fixture(), path=flat)
    key = register_table(ctx, flat)
    result = guarded_run(h, ctx, h_model(), path=key)
    assert result["data"]["time_to_event_reconciliation"]["table_path"] == key
    assert flat not in json.dumps(result)


def test_current_build_key_is_required_before_opening(ctx, monkeypatch):
    write_table(ctx, reconciliation_fixture())
    key = register_table(ctx, TABLE, landmark_hours=6)
    assert key != TABLE_KEY
    opened = Mock(wraps=h.SecureDirectory)
    monkeypatch.setattr(h, "SecureDirectory", opened)
    for reference in (TABLE_KEY, TABLE, "", "synthetic.parquet"):
        result = guarded_run(h, ctx, h_model(), path=reference)
        assert result["error_code"] == "pe_invalid_arguments"
        assert result["data"] == {}
    opened.assert_not_called()
    assert guarded_run(h, ctx, h_model(), path=key)["status"] == "ok"


@pytest.mark.parametrize("journal", ["{", "null", '{"tables": []}', '{"tables": {}}'])
def test_malformed_or_empty_journal_refused(ctx, journal, monkeypatch):
    write_table(ctx, reconciliation_fixture())
    (ctx.workspace / "receipts/analysis_calls.json").write_text(journal)
    opened = Mock(wraps=h.SecureDirectory)
    monkeypatch.setattr(h, "SecureDirectory", opened)
    result = guarded_run(h, ctx, h_model())
    assert result["error_code"] == "pe_invalid_arguments"
    assert result["data"] == {}
    opened.assert_not_called()


@pytest.mark.parametrize("kind", ["partial", "wrong-path", "duplicate-digest"])
def test_inconsistent_builder_entries_are_refused(ctx, kind, monkeypatch):
    write_table(ctx, reconciliation_fixture())
    build = {"name": BUILD["name"]} if kind == "partial" else BUILD
    tables = {"tables/alternate.parquet" if kind == "wrong-path" else TABLE: build}
    if kind == "duplicate-digest":
        tables["tables/alternate.parquet"] = build
    (ctx.workspace / "receipts/analysis_calls.json").write_text(
        json.dumps({"tables": tables})
    )
    opened = Mock(wraps=h.SecureDirectory)
    monkeypatch.setattr(h, "SecureDirectory", opened)
    assert (
        guarded_run(h, ctx, h_model(), path=build_table_key(build))["error_code"]
        == "pe_invalid_arguments"
    )
    opened.assert_not_called()


@pytest.mark.parametrize(
    "unsafe", ["subject_id", "2000-01-01", "token=syntheticSecret123"]
)
def test_untrusted_header_cannot_cross_guard(ctx, unsafe):
    frame = reconciliation_fixture().rename(columns={WHEN: unsafe})
    write_table(ctx, frame)
    result = guarded_run(h, ctx, {**h_model(), "time_column": unsafe})
    assert result["error_code"] == "pe_invalid_arguments"
    assert result["data"] == {}
