from types import SimpleNamespace

import pandas as pd

from easyicu.concept import availability_signal as availability
from easyicu.concept import nephrotoxin_coexposure as vpt
from easyicu.table import ICUTable


def test_both_empty_with_unmarked_time_columns():
    ctx = SimpleNamespace(concept_name="derived_fixture", data_source=None)
    parts = {
        name: ICUTable(pd.DataFrame(columns=["id", "hour", name]), ["id"])
        for name in (vpt.VANCOMYCIN, vpt.PIPTAZO)
    }
    out = vpt.vpt_coexposure_callback(parts, ctx)
    receipt = availability.table_availability(out, ctx.concept_name)
    assert out.data.empty and (
        receipt is None or receipt.evaluation_status == "evaluated"
    )
    assert list(out.data.columns) == ["id", "hour", ctx.concept_name]
    assert out.index_column == "hour" and out.data["hour"].dtype == "float64"
