import duckdb
import pandas as pd
import pytest

from easyicu import load_concepts
from easyicu.concept.errors import ConceptExtractionUnavailable
from easyicu.table import ICUTable

from . import test_definition_variants_s3001 as definition_fixtures
from .test_definition_variants_s3001 import VARIANTS
from .test_mimic_code_sepsis_variant import suspicion, write
from .test_mimic_code_sofa_variant import PIN, bundle

source = definition_fixtures.source


@pytest.mark.parametrize("concept", ["sofa", "sofa_cardio", "kdigo_aki", "sep3"])
def test_mimic_pin_cohort(source, concept):
    data = source
    if concept.startswith("sofa"):
        data = source / "sofa_fixture"
        data.mkdir()
        with duckdb.connect() as db:
            bundle(db, data, 0)
        pinned = data / PIN
        for table in ("icustays", "icustay_times"):
            path = pinned / f"{table}.parquet"
            rows = pd.read_parquet(path).assign(stay_id=1)
            if table == "icustays":
                rows = rows.assign(subject_id=2, hadm_id=3)
            write(pinned, table, collide(rows))
    else:
        for table in ("icustays", "admissions"):
            write(data, table, collide(pd.read_parquet(data / f"{table}.parquet")))
        if concept == "sep3":
            suspicion(data, [4], [(1, False)])
            orders = pd.read_parquet(data / "prescriptions.parquet")
            write(data, "prescriptions", orders.assign(stoptime=orders.starttime))
            labs = pd.read_parquet(data / "labevents.parquet")
            write(data, "labevents", labs.assign(itemid=50885, valuenum=15.0))

    def load(**selector):
        result = load_concepts(
            concept,
            database="miiv",
            data_path=data,
            definition_versions={concept: VARIANTS.get(concept, PIN)},
            r_compatible=False,
            align_to_admission=True,
            **selector,
        )
        return result.data if isinstance(result, ICUTable) else result

    expected = load(patient_ids={"stay_id": [1]})
    assert set(expected.stay_id) == {1}
    pd.testing.assert_frame_equal(load(patient_ids=[1]), expected)
    for key in ("subject_id", "hadm_id"):
        identifier = 2 if key == "subject_id" else 3
        for selector in ({"patient_ids": {key: [identifier]}}, {key: [identifier]}):
            pd.testing.assert_frame_equal(load(**selector), expected)
        assert load(patient_ids={key: [99]}).empty
    with pytest.raises(ConceptExtractionUnavailable, match="patient_id_mapping"):
        load(patient_ids={"other_id": []})


def collide(rows):
    return pd.concat(
        [
            rows,
            rows.assign(stay_id=2, subject_id=4, hadm_id=5),
            rows.assign(stay_id=3, subject_id=6, hadm_id=7),
        ],
        ignore_index=True,
    )
