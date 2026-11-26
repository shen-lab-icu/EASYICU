from types import SimpleNamespace

import pandas as pd
import pytest

from easyicu.concept import availability_signal as availability
from easyicu.concept import nephrotoxin_coexposure as vpt
from easyicu.table import ICUTable
from tests.support.hirid_source import hirid_load, hirid_source_root


def test_loaded_empty_hirid(tmp_path):
    rows = [
        dict(
            patientid=1,
            givenat=1.0,
            pharmaid=189,
            givendose=1.0,
            doseunit="mg",
            route="iv",
            infusionid=1,
            recordstatus=0,
        )
    ]
    root = hirid_source_root(tmp_path, "pharma", rows)
    name = "vancomycin_piperacillin_tazobactam"
    out = hirid_load(root, [name])[name]
    receipt = availability.table_availability(out, name)
    assert out.empty and (receipt is None or receipt.evaluation_status == "evaluated")


@pytest.mark.parametrize("schema", [False, True])
def test_empty_identity_mismatch(schema):
    ctx = SimpleNamespace(concept_name="derived_fixture", data_source=None)
    left = ICUTable(
        pd.DataFrame({"id": [1], "time": [0], "value": [True]}), ["id"], "time", "value"
    )
    right = ICUTable(
        pd.DataFrame(columns=["other", *(["time"] if schema else []), vpt.PIPTAZO]),
        ["other"],
    )
    with pytest.raises(
        vpt.CoexposureDerivationError, match="concept_identity_mismatch"
    ):
        vpt.vpt_coexposure_callback({vpt.VANCOMYCIN: left, vpt.PIPTAZO: right}, ctx)


@pytest.mark.parametrize("reason", ["source_unavailable", "unmapped"])
def test_blocked_receipt_propagated(reason):
    ctx = SimpleNamespace(concept_name="derived_fixture", data_source=None)
    left = ICUTable(
        pd.DataFrame({"id": [1], "time": [0], "value": [True]}), ["id"], "time", "value"
    )
    right = ICUTable(
        pd.DataFrame(columns=["id", "time", vpt.PIPTAZO]), ["id"], "time", vpt.PIPTAZO
    )
    record = availability.ConceptAvailabilityRecord(
        concept=vpt.PIPTAZO,
        database="fixture",
        reason=reason,
        sources_defined=("fixture_source",),
        missing_tables=("fixture_table",),
        evaluation_status="not_evaluable",
        reason_code="required_source_table_missing",
    )
    availability.set_table_availability(right, record)
    out = vpt.vpt_coexposure_callback({vpt.VANCOMYCIN: left, vpt.PIPTAZO: right}, ctx)
    receipt = availability.table_availability(out, ctx.concept_name)
    assert receipt is not None and (
        receipt.reason,
        receipt.missing_tables,
        receipt.sources_defined,
        receipt.reason_code,
    ) == (
        record.reason,
        record.missing_tables,
        record.sources_defined,
        record.reason_code,
    )
