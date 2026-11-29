import pandas as pd
import pytest

import easyicu.concept as concept_module
from easyicu.api import load_concepts
from easyicu.concept.availability_signal import table_availability
from tests.support.mimic_creatinine import write_mimic_creatinine_stay


@pytest.mark.parametrize("all_invalid", [False, True])
def test_mimic_creatinine_alias_validates_stay_and_clock(
    tmp_path, monkeypatch, all_invalid
):
    name = "kdigo_creatinine_input"
    write_mimic_creatinine_stay(tmp_path)
    execute = concept_module.execute_concept_callback

    def inject_keys(callback, inputs, context):
        result = execute(callback, inputs, context)
        if callback == name:
            result.data = pd.DataFrame(
                {
                    "icustay_id": pd.array([10, 999, 10, 10, None], dtype="Int64"),
                    "charttime": pd.array(
                        [
                            None if all_invalid else -0.25,
                            0,
                            float("inf"),
                            float("-inf"),
                            None,
                        ],
                        dtype="Float64",
                    ),
                    name: [1.1, 1.2, 1.3, 1.4, 1.5],
                }
            )
        return result

    monkeypatch.setattr(concept_module, "execute_concept_callback", inject_keys)
    result = load_concepts(
        name,
        database="mimic",
        data_path=tmp_path,
        interval=None,
        aggregate=False,
        merge=False,
        r_compatible=False,
        parallel_workers=1,
        concept_workers=1,
    )[name]

    assert result.data[name].tolist() == ([] if all_invalid else [1.1])
    assert result.data.charttime.tolist() == ([] if all_invalid else [-0.25])
    receipt = table_availability(result, name)
    assert receipt.n_rows == (0 if all_invalid else 1)
    assert receipt.n_rejected_rows == (5 if all_invalid else 4)
    assert receipt.reason == ("data_missing" if all_invalid else "mapped_present")
