from types import SimpleNamespace

import pandas as pd
import pytest

from easyicu.concept.callbacks import ConceptCallbackContext, execute_concept_callback
from easyicu.table import ICUTable
from easyicu.utils.callback_utils import eicu_duration_callback


@pytest.mark.parametrize(
    ("offsets", "settings", "rate_minutes", "kept_minutes"),
    [
        ([0, 61], [1, 0], [60, 61], [60]),
        ([0, 32, 37, 65], [1, 0, 1, 0], [60, 65], [60]),
    ],
    ids=["end-exclusive", "five-minute-gap"],
)
def test_eicu_vaso60_uses_exact_source_minutes(
    offsets, settings, rate_minutes, kept_minutes
):
    ids = ["patientunitstayid"]
    source = pd.DataFrame({ids[0]: 1, "charttime": offsets, "epi_dur": settings})
    durations = eicu_duration_callback(pd.Timedelta(hours=5))(source, val_col="epi_dur")
    durations["charttime"] /= 60
    rates = pd.DataFrame(
        {ids[0]: 1, "charttime": pd.Series(rate_minutes) / 60, "epi_rate": 0.1}
    )
    ctx = ConceptCallbackContext(
        concept_name="epi60",
        target=None,
        interval=pd.Timedelta(minutes=1),
        resolver=None,
        data_source=SimpleNamespace(config=SimpleNamespace(name="eicu")),
        patient_ids=None,
        kwargs={},
    )
    out = execute_concept_callback(
        "vaso60",
        {
            "epi_dur": ICUTable(durations, ids, "charttime", "epi_dur"),
            "epi_rate": ICUTable(rates, ids, "charttime", "epi_rate"),
        },
        ctx,
    )
    assert (out.data["charttime"] * 60).tolist() == pytest.approx(kept_minutes)
