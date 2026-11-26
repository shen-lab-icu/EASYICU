from types import SimpleNamespace

import pandas as pd
import pytest

from easyicu.concept import availability_signal as availability
from easyicu.concept import nephrotoxin_coexposure as vpt
from easyicu.table import ICUTable


@pytest.mark.parametrize("schema_less", [False, True])
def test_absence_and_identity_mismatch(schema_less):
    ctx = SimpleNamespace(concept_name="derived_fixture", data_source=None)
    frame = pd.DataFrame({"id": [1], "other": [1], "time": [0], "value": [True]})
    left = ICUTable(frame, ["id"], "time", "value")
    right = ICUTable(frame, ["other"], "time", "value")
    with pytest.raises(
        vpt.CoexposureDerivationError, match="concept_identity_mismatch"
    ):
        vpt.vpt_coexposure_callback({vpt.VANCOMYCIN: left, vpt.PIPTAZO: right}, ctx)
    missing = (
        ICUTable(pd.DataFrame(columns=["id", vpt.PIPTAZO]), ["id"])
        if schema_less
        else None
    )
    result = vpt.vpt_coexposure_callback(
        {vpt.VANCOMYCIN: left, vpt.PIPTAZO: missing}, ctx
    )
    receipt = availability.table_availability(result, ctx.concept_name)
    assert isinstance(receipt, availability.ConceptAvailabilityRecord)
    assert (receipt.reason, receipt.evaluation_status, receipt.reason_code) == (
        "source_unavailable",
        "not_evaluable",
        "required_component_missing",
    )
