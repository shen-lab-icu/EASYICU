import pandas as pd
import pytest

from easyicu.concept import ConceptResolver, load_dictionary
from tests.support.eicu_source import _eicu_source


RATES = [
    ("dobu_rate", "Dobutamine", 50),
    ("epi_rate", "Epinephrine", 5),
    ("norepi_rate", "Norepinephrine", 5),
    ("phn_rate", "Phenylephrine", 15),
    ("propofol_rate", "Propofol", 200),
]

RATE_CASES = RATES + [
    (f"{key}_max", label, cap) for key, label, cap in RATES if key != "propofol_rate"
]


def rate_fixture(path, database, key, label, cap):
    literal = f"{label} ( MG/KG/MIN )"
    source = _eicu_source(
        path,
        database,
        infusiondrug=pd.DataFrame(
            {
                "infusionoffset": [0, 30, 60, 120, 180, 240, 300],
                "drugrate": [cap / 4000, cap / 2000, 0, cap / 100, 0, cap / 4, 0],
                "drugname": [literal] * 5 + [f"{label} (mcg/kg/min)"] * 2,
                "patientweight": 80,
            }
        ),
    )
    keys = [key] if key == "propofol_rate" else [key, f"{key}_max"]
    result = load_rates(source, keys)
    return result if isinstance(result, dict) else {key: result}


def load_rates(source, keys):
    return ConceptResolver(load_dictionary()).load_concepts(
        keys,
        source,
        merge=False,
        r_compatible=True,
        interval="1h",
        concept_workers=1,
        verbose=False,
    )


def positive_hours(table, key):
    frame = table if isinstance(table, pd.DataFrame) else table.data
    values = frame.loc[frame[key].gt(0), ["charttime", key]]
    return dict(zip(values["charttime"], values[key], strict=True))


@pytest.mark.parametrize("database", ["eicu", "eicu_demo"])
@pytest.mark.parametrize("key,label,cap", RATE_CASES)
def test_literal_mg_per_kg_changes_active_dose_before_bounds(
    tmp_path, database, key, label, cap
):
    result = rate_fixture(tmp_path, database, key.removesuffix("_max"), label, cap)
    first_hour = cap / 2 if key.endswith("_max") else 3 * cap / 8
    assert positive_hours(result[key], key) == pytest.approx(
        {0: first_hour, 4: cap / 4}
    )


def test_default_definition_ids_for_rates_and_inheritors():
    from easyicu.concept.definition_identity import resolve_definition_id

    keys = [key for key, _, _ in RATE_CASES]
    keys.extend(
        "dobu60 epi60 norepi60 norepi_equiv vaso_ind sofa_cardio sofa sep3 "
        "sofa2_cardio sofa2 sep3_sofa2 circ_failure circ_event".split()
    )
    labels = dict(
        sep3="2016-v2",
        sep3_sofa2="2025-sensitivity-v2",
        sofa2="2025-v2",
        sofa2_cardio="2025-v2",
    )
    assert [resolve_definition_id(key) for key in keys] == [
        f"{key}@{labels.get(key, 'v2')}" for key in keys
    ]


def test_corrected_dobutamine_reaches_dobu60(tmp_path):
    source = _eicu_source(
        tmp_path,
        "eicu",
        infusiondrug=pd.DataFrame(
            {
                "infusionoffset": [0, 120],
                "drugrate": [0.005, 0],
                "drugname": "Dobutamine (mg/kg/min)",
                "patientweight": 80,
            }
        ),
    )
    result = load_rates(source, ["dobu60"])
    assert positive_hours(result, "dobu60") == pytest.approx({0: 5.0, 1: 5.0})


def excluded_fixture(tmp_path, database):
    labels = ["Dopamine (mg/kg/min)", "Milrinone (mcg/kg/hr)", "Milrinone (mg/kg/min)"]
    source = _eicu_source(
        tmp_path,
        database,
        infusiondrug=pd.DataFrame(
            {
                "infusionoffset": [0, 60, 0, 60, 120, 180],
                "drugrate": [0.02, 0, 30, 0, 0.0005, 0],
                "drugname": [label for label in labels for _ in range(2)],
                "patientweight": 80,
            }
        ),
    )
    keys = ["dopa_rate", "dopa_rate_max"]
    if database == "eicu":
        keys += ["milrinone_rate", "milrinone_rate_max"]
    return load_rates(source, keys)


@pytest.mark.parametrize("database", ["eicu", "eicu_demo"])
def test_excluded_dopamine_and_milrinone_keep_their_hourly_values(tmp_path, database):
    result = excluded_fixture(tmp_path, database)
    assert len(result) == (4 if database == "eicu" else 2)
    for name, table in result.items():
        expected = 0.02 if name.startswith("dopa") else 0.5
        assert positive_hours(table, name) == pytest.approx({0: expected})


def test_corrected_norepinephrine_reaches_circulatory_score(tmp_path):
    from easyicu.scores.circ_failure import circ_failure_event

    result = rate_fixture(tmp_path, "eicu", "norepi_rate", "Norepinephrine", 5)
    dose = positive_hours(result["norepi_rate"], "norepi_rate")[0]
    assert circ_failure_event(3, 55, norepi_rate=dose) > circ_failure_event(
        3, 55, norepi_rate=dose / 1000
    )


@pytest.mark.parametrize("support", ["vaso_ind", ["vaso_ind", "mech_vent"]])
def test_corrected_support_intervals_change_free_days(tmp_path, support):
    from easyicu.concept.free_days import derive_free_days

    result = rate_fixture(tmp_path, "eicu", "norepi_rate", "Norepinephrine", 5)
    candidate = [
        (h, h + 1)
        for h in positive_hours(result["norepi_rate"], "norepi_rate")
        if h == 2
    ]
    ventilation = [(24, 48)] if isinstance(support, list) else []
    horizon = 2 if ventilation else 1
    kwargs = dict(
        horizon_days=horizon,
        support_concept=support,
        death_score=0,
        death_time_column="synthetic_end",
    )
    followup = pd.DataFrame({"followup_hours": [24 * horizon], "synthetic_end": [None]})
    baseline_free, _ = derive_free_days(
        followup.assign(support_intervals=[[(2, 3), *ventilation]]), **kwargs
    )
    candidate_free, _ = derive_free_days(
        followup.assign(support_intervals=[[*candidate, *ventilation]]), **kwargs
    )
    assert baseline_free.tolist() == [0]
    assert candidate_free.tolist() == [1]
