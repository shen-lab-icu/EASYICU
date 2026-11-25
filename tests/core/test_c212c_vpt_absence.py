from types import SimpleNamespace

import pandas as pd
import pytest

from easyicu.concept.availability_signal import ConceptAvailabilityRecord, table_availability
from easyicu.concept.nephrotoxin_coexposure import (
    PIPTAZO, VANCOMYCIN, CoexposureDerivationError, vpt_coexposure_callback,
)
from easyicu.table import ICUTable


@pytest.mark.parametrize("missing", [None, "schema_less"])
def test_missing_dependency_is_typed_and_real_mismatch_still_fails(missing):
    ctx = SimpleNamespace(concept_name="derived_fixture", data_source=None)
    def table(name, identity, index):
        frame = pd.DataFrame({identity: [1], index: [0.0], name: [True]})
        return ICUTable(frame, id_columns=[identity], index_column=index, value_column=name)
    left = table(VANCOMYCIN, "id_a", "time_a")
    right = table(PIPTAZO, "id_b", "time_b")
    with pytest.raises(CoexposureDerivationError, match="concept_identity_mismatch"):
        vpt_coexposure_callback({VANCOMYCIN: left, PIPTAZO: right}, ctx)
    empty = ICUTable(pd.DataFrame(columns=["id_a", PIPTAZO]), id_columns=["id_a"], value_column=PIPTAZO)
    result = vpt_coexposure_callback({VANCOMYCIN: left, PIPTAZO: empty if missing else None}, ctx)
    receipt = table_availability(result, ctx.concept_name)
    assert isinstance(receipt, ConceptAvailabilityRecord)
    assert (receipt.reason, receipt.evaluation_status, receipt.reason_code) == (
        "source_unavailable", "not_evaluable", "required_component_missing")
