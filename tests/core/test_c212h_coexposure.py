from types import SimpleNamespace

import pandas as pd
import pytest

from easyicu.concept import availability_signal as a, nephrotoxin_coexposure as v
from easyicu.table import ICUTable as T
from tests.support.hirid_source import hirid_load, hirid_source_root


@pytest.fixture
def setup():
    ctx = SimpleNamespace(concept_name="derived_fixture", data_source=None)
    data = pd.DataFrame({"id": [1], "other": [1], "time": [0], "value": [True]})
    left = T(data, ["id"], "time", "value")

    def run(right):
        return v.vpt_coexposure_callback({v.VANCOMYCIN: left, v.PIPTAZO: right}, ctx)

    return ctx, left, run


@pytest.mark.parametrize("schema", [False, True])
def test_absence_and_identity_mismatch(setup, schema):
    ctx, left, run = setup
    with pytest.raises(v.CoexposureDerivationError, match="concept_identity_mismatch"):
        run(T(left.data, ["other"], "time", "value"))
    missing = T(pd.DataFrame(columns=["id", v.PIPTAZO]), ["id"]) if schema else None
    receipt = a.table_availability(run(missing), ctx.concept_name)
    assert isinstance(receipt, a.ConceptAvailabilityRecord)
    expected = ("source_unavailable", "not_evaluable", "required_component_missing")
    assert (receipt.reason, receipt.evaluation_status, receipt.reason_code) == expected


@pytest.mark.parametrize("schema", [False, True])
def test_empty_identity_mismatch(setup, schema):
    cols = ["other", *(["time"] if schema else []), v.PIPTAZO]
    with pytest.raises(v.CoexposureDerivationError, match="concept_identity_mismatch"):
        setup[2](T(pd.DataFrame(columns=cols), ["other"]))


@pytest.mark.parametrize("reason", ["source_unavailable", "unmapped"])
def test_blocked_receipt_propagated(setup, reason):
    ctx, _, run = setup
    data = pd.DataFrame(columns=["id", "time", v.PIPTAZO])
    right = T(data, ["id"], "time", v.PIPTAZO)
    fields = {"reason": reason, "missing_tables": ("fixture_table",)}
    fields["sources_defined"] = ("fixture_source",)
    fields["reason_code"] = "required_source_table_missing"
    fields["evaluation_status"] = "not_evaluable"
    record = a.ConceptAvailabilityRecord(v.PIPTAZO, "fixture", **fields)
    a.set_table_availability(right, record)
    receipt = a.table_availability(run(right), ctx.concept_name)
    assert receipt is not None
    assert all(getattr(receipt, k) == getattr(record, k) for k in fields)


def test_loaded_empty_hirid(tmp_path):
    keys = "patientid givenat pharmaid givendose doseunit route infusionid recordstatus".split()
    row = dict(zip(keys, [1, 1.0, 189, 1.0, "mg", "iv", 1, 0], strict=True))
    name = "vancomycin_piperacillin_tazobactam"
    out = hirid_load(hirid_source_root(tmp_path, "pharma", [row]), [name])[name]
    receipt = a.table_availability(out, name)
    assert out.empty and (receipt is None or receipt.evaluation_status == "evaluated")


def test_both_empty_with_unmarked_time_columns(setup):
    ctx = setup[0]
    names = v.VANCOMYCIN, v.PIPTAZO
    parts = {n: T(pd.DataFrame(columns=["id", "hour", n]), ["id"]) for n in names}
    out = v.vpt_coexposure_callback(parts, ctx)
    receipt = a.table_availability(out, ctx.concept_name)
    evaluated = receipt is None or receipt.evaluation_status == "evaluated"
    assert out.data.empty and evaluated
    assert list(out.data.columns) == ["id", "hour", ctx.concept_name]
    assert out.index_column == "hour" and out.data["hour"].dtype == "float64"
