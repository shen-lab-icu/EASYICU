import pandas as pd
import pytest

from easyicu.api import load_concept_cached, load_concepts
from easyicu.api.concepts import _get_global_loader, resolve_definition_versions
from easyicu.concept.callbacks import (
    ConceptCallbackContext,
    _callback_mimic_sep3,
    execute_concept_callback,
)
from easyicu.table import ICUTable

from . import test_definition_variants_s3001 as definition_fixtures
from .test_definition_variants_s3001 import VARIANTS, load

source = definition_fixtures.source

ORIGIN = pd.Timestamp("2100-01-01")
HOUR = pd.Timedelta(hours=1)


def table(key, hours, values=None):
    return ICUTable(
        pd.DataFrame(
            {
                "stay_id": 1,
                "charttime": pd.Series(hours, dtype=float),
                key: values if values is not None else True,
            }
        ),
        id_columns=["stay_id"],
        index_column="charttime",
        value_column=key,
    )


def write(source, key, frame):
    frame.to_parquet(source / f"{key}.parquet", index=False)


def suspicion(source, antibiotic_hours, cultures):
    write(
        source,
        "prescriptions",
        pd.DataFrame(
            {
                "subject_id": 2,
                "hadm_id": 3,
                "drug": "Cefazolin",
                "drug_type": "MAIN",
                "route": "IV",
                "starttime": [ORIGIN + t * HOUR for t in antibiotic_hours],
            }
        ),
    )
    clocks = [ORIGIN + h * HOUR for h, _ in cultures]
    write(
        source,
        "microbiologyevents",
        pd.DataFrame(
            {
                "subject_id": 2,
                "hadm_id": 88,
                "micro_specimen_id": list(range(len(cultures))),
                "chartdate": [t.normalize() for t in clocks],
                "charttime": pd.to_datetime(
                    [
                        pd.NaT if date_only else t
                        for t, (_, date_only) in zip(clocks, cultures)
                    ]
                ),
                "spec_type_desc": "Blood",
            }
        ),
    )
    options = {}
    options["_definition_version_pins"] = resolve_definition_versions(
        {"sep3": VARIANTS["sep3"]}, options
    )
    ds = _get_global_loader(database="miiv", data_path=source).datasource
    ctx = ConceptCallbackContext("susp_inf", "ts_tbl", None, None, ds, [1], options)
    events = {
        "abx": table("abx", antibiotic_hours),
        "samp": table("samp", [h for h, _ in cultures]),
    }
    return execute_concept_callback("susp_inf", events, ctx), ctx


@pytest.mark.parametrize(
    ("cultures", "expected"),
    [
        ([(4, False)], []),
        ([(-68, False)], [-68]),
        ([(-68.01, False)], []),
        ([(28, False)], [4]),
        ([(28.01, False)], []),
    ],
)
def test_timestamp_pairing_boundaries(source, cultures, expected):
    result, _ = suspicion(source, [4], cultures)
    assert result.data.charttime.tolist() == expected


@pytest.mark.parametrize(
    ("cultures", "expected"),
    [
        ([(2, False), (-6, False), (7, False)], [-6]),
        ([(-71, True), (-48, False), (7, False)], [-72]),
        ([(44, True)], [4]),
    ],
)
def test_ranked_pairing_and_date_precision(source, cultures, expected):
    result, _ = suspicion(source, [4], cultures)
    assert result.data.charttime.tolist() == expected


@pytest.mark.parametrize("cached", [False, True])
def test_pinned_scope_validated_before_empty_cohort(source, cached):
    loader = load_concept_cached if cached else load_concepts
    database = {"source" if cached else "database": "miiv"}
    with pytest.raises(ValueError, match="onset_scope"):
        loader(
            "sep3",
            data_path=source,
            patient_ids=[],
            onset_scope="icu",
            definition_versions={"sep3": VARIANTS["sep3"]},
            **database,
        )


def test_reference_sepsis_composes_native_suspicion_and_sofa(source):
    pair, ctx = suspicion(source, [4], [(-7, False), (5, False)])
    result = _callback_mimic_sep3(
        {"susp_inf": pair, "sofa": table("sofa", [0, 2], [1, 2])},
        ctx,
    ).data
    assert result[["charttime", "suspected_infection_time"]].values.tolist() == [
        [2, -7]
    ]


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("pinned", [False, True])
def test_sepsis_loads_without_optional_procedure_table(source, cached, pinned):
    (source / "procedureevents.parquet").unlink(missing_ok=True)
    assert load("sep3", source, pinned, cached).empty
