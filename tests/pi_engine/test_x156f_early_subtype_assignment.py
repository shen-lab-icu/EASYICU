"""Synthetic legacy parity and PI disclosure checks for early subtype assignment."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from easyicu.pi_engine import tools_data
from easyicu.pi_engine.contracts import EngineConfig
from easyicu.pi_engine.guard import guard_output
from easyicu.pi_engine.methods_ext.m_f_early_subtype_assignment import METHODS, run
from easyicu.pi_engine.receipts import dispatch_recorded
from easyicu.pi_engine.workspace import EngineWorkspace

FEATURES = ["crea", "lact"]
REFERENCE = Path(__file__).with_name("fixtures") / "x156" / "f_reference.json"


def synthetic_case(classes, *, size=300, separated=False):
    rng = np.random.default_rng(63)
    names = [1, 2] if classes == 2 else ["Rapid recovery", "slow-recovery", "other"]
    y = np.tile(np.repeat(names, size), 2)
    centers = np.array([[-0.8, -0.2], [0.1, 0.8], [0.9, -0.4]])[:classes]
    pos = np.tile(np.repeat(np.arange(classes), size), 2)
    x = rng.normal(size=(len(y), 2)) + centers[pos] * (20 if separated else 1)
    x[2::21, 0] = np.nan
    x[4::34, 1] = np.nan
    split = np.repeat(["development", "validation"], classes * size)
    return pd.DataFrame(x, columns=FEATURES), y, split, names


@pytest.fixture
def setup(tmp_path, monkeypatch):
    raw = tmp_path / "synthetic_raw"
    raw.mkdir()
    workspace = EngineWorkspace(tmp_path, "study", "assignment")
    source = {"database": "eicu", "path": str(raw)}
    ctx = workspace.create_run(
        "session", "synthetic", source, EngineConfig(engine="pi")
    )
    demo = SimpleNamespace(database="eicu")
    monkeypatch.setattr(tools_data, "verified_public_demo_raw", lambda _: demo)

    def stage(classes=2, *, size=300, separated=False):
        features, y, partition, names = synthetic_case(
            classes, size=size, separated=separated
        )
        ids = np.arange(1, len(y) + 1)
        pd.DataFrame(
            {"patientunitstayid": ids, "uniquepid": [f"subject-{i:05}" for i in ids]}
        ).to_parquet(raw / "patient.parquet", index=False)
        monkeypatch.setattr(tools_data, "_select_stays", lambda *_: (list(ids), {}))

        def load(column, database, source, id_col, stays, **kwargs):
            return features[[column.key]].assign(**{id_col: stays}), None

        monkeypatch.setattr(tools_data, "_load_column", load)
        columns = [
            {
                "key": key,
                "window": {"start_hours": 0, "end_hours": 6, "clip": {"end": "none"}},
                "aggregation": "mean",
            }
            for key in FEATURES
        ]
        build = dict(name="early", concepts=columns, include_patient_key=True)
        built = dispatch_recorded("pe_data_build_table", build, ctx)
        assert (built["status"], built["guard"]) == ("ok", "passed")
        frozen = pd.DataFrame(dict(patient_key=ids, subtype=y, partition=partition))
        args = dict(
            table_path=built["data"]["path"],
            frozen_path="tables/frozen.parquet",
            features=FEATURES,
            subtypes=names,
            feature_window_end=6,
            phenotype_window_start=12,
            calibration_bins=2,
            random_state=29,
        )
        return ctx, args, frozen

    return stage


def _write(ctx, args, frozen):
    frozen.iloc[::-1].to_parquet(ctx.workspace / args["frozen_path"], index=False)


def _guarded(ctx, args):
    result = run(ctx, args)
    assert guard_output(result, ctx) == (result, "passed")
    return result


def _rounded(n):
    return (n + 5) // 10 * 10 if n else None


@pytest.mark.parametrize(("classes", "public"), [(2, False), (3, False), (2, True)])
def test_legacy_parity_and_aggregate_guard(setup, classes, public):
    ctx, args, frozen = setup(classes)
    frozen["patient_key"] = frozen.patient_key.astype(float)
    _write(ctx, args, frozen)
    if public:
        envelope = dict(method=METHODS[0]["key"], params=args)
        result = dispatch_recorded("pe_methods_ext", envelope, ctx)
        assert result["guard"] == "passed"
    else:
        result = _guarded(ctx, METHODS[0]["params_model"].model_validate(args))
    assert result["status"] == "ok", result.get("error_code")
    data = result["data"]
    assert data["claim_ceiling"] == "analysis_only" and "predictions" not in data
    reference = json.loads(REFERENCE.read_text())[str(classes)]
    # Deterministic binary and multiclass fits: rel 1e-6 and abs 1e-12.
    expected = reference["metrics"]
    for field in ("n_development", "n_validation"):
        expected[field] = _rounded(expected[field])
    assert data["metrics"] == pytest.approx(expected, rel=1e-6, abs=1e-12)
    products = {str(row["subtype"]): row for row in data["classes"].values()}
    assert products.keys() == {str(label) for label in args["subtypes"]}
    assert data["confusion"] == [
        dict(observed=observed, predicted=predicted, n=_rounded(n))
        for observed, predicted, n in reference["confusion"]
    ]
    for label, output in products.items():
        calibration = reference["calibration"][label]
        assert output["calibration"].keys() == calibration.keys()
        for key, row in calibration.items():
            row["n"] = _rounded(row["n"])
            assert output["calibration"][key] == pytest.approx(row, rel=1e-6, abs=1e-12)
        terms = output["coefficients"].values()
        slopes = {row["feature"]: row["standardized_coefficient"] for row in terms}
        expected = reference["coefficients"][label] | {
            "intercept": reference["intercepts"][label]
        }
        assert slopes | {"intercept": output["intercept"]} == pytest.approx(
            expected, rel=1e-6, abs=1e-12
        )


@pytest.mark.parametrize(
    "patch",
    [
        None,
        {},
        {"features": None},
        {"features": [" "]},
        {"features": ["crea", " crea "]},
        {"features": ["patient_key"]},
        {"forbidden_feature_names": ["crea"]},
        {"frozen_path": "tables/../frozen.parquet"},
        {"calibration_bins": True},
        {"feature_window_end": 12},
        {"phenotype_window_start": None},
        {"subtypes": [" ", "stable"]},
        {"subtypes": ["reused", "reused"]},
        {"subtypes": ["2025-01-10", "stable"]},
        {"subtypes": [12345678, 2]},
        {"subtypes": ["sk-syntheticSecretCode1234567", "stable"]},
    ],
)
def test_invalid_declaration_is_typed(setup, patch):
    ctx, args, _ = setup(size=0)
    params = args | patch if patch else patch
    assert _guarded(ctx, params)["error_code"] == "pe_invalid_arguments"


@pytest.mark.parametrize(
    "case", ["late", "wrong_clock", "stale", "missing_receipt", "corrupt_receipt"]
)
def test_window_is_bound_to_the_actual_build(setup, case):
    ctx, args, frozen = setup()
    _write(ctx, args, frozen)
    path = ctx.workspace / args["table_path"]
    receipt = ctx.workspace / "receipts/analysis_calls.json"
    if case == "late":
        args["feature_window_end"] = 5
    elif case == "wrong_clock":
        args["time_basis"] = "hours_from_hospital_admission"
    elif case == "stale":
        replaced = path.with_suffix(".bak")
        replaced.write_bytes(path.read_bytes())
        replaced.replace(path)
    elif case == "missing_receipt":
        receipt.unlink()
    else:
        receipt.write_text("{")
    code = (
        "method_subtype_inputs" if case == "corrupt_receipt" else "method_early_window"
    )
    assert _guarded(ctx, args).get("error_code") == code


CASES = "duplicate partial unknown none blank bool datetime partition".split()


@pytest.mark.parametrize("case", CASES)
def test_invalid_alignment_is_rejected(setup, case):
    ctx, args, frozen = setup()
    if case == "duplicate":
        frozen.loc[len(frozen) - 1, "patient_key"] = frozen.patient_key.iloc[0]
    elif case == "partial":
        frozen = frozen.iloc[1:]
    elif case in ("unknown", "none"):
        frozen.loc[0, "subtype"] = 999 if case == "unknown" else None
    elif case == "blank":
        frozen["patient_key"] = frozen.patient_key.astype(str)
        frozen.loc[0, "patient_key"] = " "
    elif case == "bool":
        frozen["patient_key"] = False
    elif case == "datetime":
        frozen["patient_key"] = pd.to_datetime(frozen.patient_key, unit="s")
    else:
        frozen.loc[0, "partition"] = "test"
    _write(ctx, args, frozen)
    assert _guarded(ctx, args)["error_code"] == "method_subtype_inputs"


@pytest.mark.parametrize("case", ["missing", "corrupt", "symlink", "fifo", "hardlink"])
def test_rejects_unsafe_frozen_files(setup, case):
    ctx, args, frozen = setup()
    path = ctx.workspace / args["frozen_path"]
    if case == "corrupt":
        path.write_bytes(b"PAR1")
    elif case == "fifo":
        os.mkfifo(path)
    elif case in {"hardlink", "symlink"}:
        external = ctx.private_dir / "outside.parquet"
        frozen.to_parquet(external, index=False)
        os.link(external, path) if case == "hardlink" else path.symlink_to(external)
    assert _guarded(ctx, args)["error_code"] == "method_subtype_inputs"


@pytest.mark.parametrize("size", [0, 9])
def test_disclosure_refuses_empty_and_small_classes(setup, size):
    ctx, args, frozen = setup(size=size)
    _write(ctx, args, frozen)
    result = _guarded(ctx, args)
    assert result["error_code"] == "method_small_cell"
    assert result["data"] == {} and result["files"] == []


def test_complementary_small_cells_withhold_linked_products(setup):
    ctx, args, frozen = setup(separated=True)
    frozen.loc[len(frozen) - 1, "subtype"] = 1
    _write(ctx, args, frozen)
    result = _guarded(ctx, args)
    assert result["status"] == "ok", result.get("error_code")
    data = result["data"]
    assert data["confusion"] == []
    assert not {"macro_f1", "balanced_accuracy"} & data["metrics"].keys()
    assert all(row["calibration"] == {} for row in data["classes"].values())
