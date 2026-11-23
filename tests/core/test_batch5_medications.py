"""Structural regression tests for batch-5 medication concepts (2026-05-13).

Added: bicarbonate, dextrose50, ffp, platelets.

Coverage after the 2026-05-27 audit:
  - bicarbonate: 6/6 (HiRID/SIC added)
  - dextrose50:  5/6 (HiRID added; no AUMC; distinct from the dex rec_cncpt)
  - ffp:         6/6 (HiRID/AUMC added; SICdb Octaplas 2026-11-03)
  - platelets:   5/6 (HiRID added; no eICU)

Design decisions enforced by tests:
  - ``dextrose50`` is separate from existing ``dex`` (rec_cncpt for D10);
    this concept targets the D50 hypoglycemia-rescue push specifically.
  - ``bicarbonate`` AUMC whitelist excludes the capsule form (9104) and
    K-bicarbonate 12769 (not Na).
  - ``platelets`` has NO eICU (consistent with packed_rbc).
"""
from __future__ import annotations

import json
import pathlib

import pytest

DICT = pathlib.Path(__file__).resolve().parents[2] / "src" / "easyicu" / "data" / "concept-dict.json"

# Boolean medication sources mark an administration TRUE; MIMIC-III
# prescriptions are placed at noon of their start day, and a HiRID zero
# givendose (pump start/stop marker) is not an administration (2026-11-04
# audit round 3, F-17/F-23).
BOOLEAN_DRUG_CALLBACKS = {
    "transform_fun(set_val(TRUE))",
    "mimic_prescription_noon",
    "transform_fun(comp_na(`>`, 0))",
    # HiRID doses above numerical noise (2026-11-04 audit round 4, R4-088).
    "transform_fun(comp_na(`>`, 0.000001))",
}
MAIN_DBS = {"miiv", "mimic", "eicu", "aumc", "hirid", "sic"}


BATCH5 = [
    ("bicarbonate", {"miiv", "mimic", "eicu", "aumc", "hirid", "sic"}, 6),
    ("dextrose50",  {"miiv", "mimic", "eicu", "hirid", "sic"},         5),
    ("ffp",         {"miiv", "mimic", "eicu", "aumc", "hirid", "sic"}, 6),
    # 2026-07-17: platelets gained eICU via intakeOutput (about 3,670 stays). It had been
    # marked eICU-absent because the *medication* table has no blood products -- true,
    # but that made the column a constant FALSE rather than an honest gap.
    ("platelets",   {"miiv", "mimic", "eicu", "aumc", "hirid", "sic"}, 6),
]


@pytest.fixture(scope="module")
def cdict():
    with DICT.open() as f:
        return json.load(f)


@pytest.mark.parametrize("name,_dbs,_cov", BATCH5, ids=[m[0] for m in BATCH5])
def test_is_lgl_cncpt(cdict, name, _dbs, _cov):
    entry = cdict[name]
    assert entry["class_name"] == "lgl_cncpt"
    assert entry["category"] == "medications"
    assert entry["aggregate"] == "max"


@pytest.mark.parametrize("name,required_dbs,_cov", BATCH5, ids=[m[0] for m in BATCH5])
def test_db_coverage(cdict, name, required_dbs, _cov):
    sources = set(cdict[name]["sources"].keys())
    main = sources & MAIN_DBS
    assert main == required_dbs, (
        f"{name} coverage drift: got {sorted(main)}, expected {sorted(required_dbs)}"
    )


@pytest.mark.parametrize("name,_dbs,_cov", BATCH5, ids=[m[0] for m in BATCH5])
def test_sources_use_explicit_boolean_evidence(cdict, name, _dbs, _cov):
    for db, sources in cdict[name]["sources"].items():
        if isinstance(sources, dict):
            sources = [sources]
        for src in sources:
            # RB-05/07: numeric exposure is interpreted by its table owner.
            evidence = {
                "inputevents": "mimic_positive_dose", "inputevents_mv": "mimic_positive_dose",
                "inputevents_cv": "mimic_positive_dose", "drugitems": "aumc_positive_dose",
                "medication": "sicdb_exposure", "intakeoutput": "eicu_positive_value",
            }
            table = src.get("table")
            if table in evidence and (table != "medication" or db == "sic"):
                assert src.get("callback") == evidence[table]
                continue
            # R5-EICU-023/037: IV routes and positive infusion rates are explicit owners.
            if db in {"eicu", "eicu_demo"} and src.get("callback") in {"eicu_iv_exposure", "eicu_positive_infusion", "eicu_positive_value"}:
                expected_table = "infusiondrug" if src["callback"] == "eicu_positive_infusion" else "medication"
                assert src["table"] == expected_table
                if src["callback"] == "eicu_positive_value":
                    assert src["val_var"] == "dosage"
                continue
            if db == "sic" and name in ('bicarbonate', 'dextrose50'):
                # R5-SIC-026: observed Amount, preserving zero and missing.
                assert src.get("callback") == "sicdb_exposure"
                assert src.get("val_var") == "Amount"
                continue
            assert src.get("callback") in BOOLEAN_DRUG_CALLBACKS


@pytest.mark.parametrize("name,_dbs,_cov", BATCH5, ids=[m[0] for m in BATCH5])
def test_registered_as_point_event(name, _dbs, _cov):
    from easyicu.utils.compat import POINT_EVENT_CONCEPTS, WINDOW_CONCEPTS
    assert name in POINT_EVENT_CONCEPTS
    assert name not in WINDOW_CONCEPTS


@pytest.mark.parametrize("name,_dbs,expected_cov", BATCH5, ids=[m[0] for m in BATCH5])
def test_registered_in_webapp_catalog(name, _dbs, expected_cov):
    from easyicu.concept.catalog import (
        CONCEPT_DB_COVERAGE,
        CONCEPT_DICTIONARY,
    )
    assert name in CONCEPT_DICTIONARY
    assert CONCEPT_DB_COVERAGE[name] == expected_cov


# ── design contracts ──
def test_bicarbonate_aumc_excludes_capsule_and_k(cdict):
    """AUMC drugitems has oral capsule (9104) and K-bicarbonate 5% (12769).
    Neither is IV sodium bicarbonate — both must stay out."""
    aumc = cdict["bicarbonate"]["sources"]["aumc"]
    ids = set(aumc[0]["ids"] if isinstance(aumc, list) else aumc["ids"])
    assert 9104 not in ids, "oral capsule must stay excluded"
    assert 12769 not in ids, "K-bicarbonate must stay excluded"
    # Core Na-bicarbonate IV forms present
    assert {7295, 8998, 19932, 8936} <= ids


def test_dextrose50_distinct_from_dex_rec(cdict):
    """Ensure dextrose50 (D50 rescue push) coexists with the existing
    ``dex`` concept (D10 drip tracked as a numeric rate) — the two must
    stay separate, since they serve different clinical questions."""
    assert "dextrose50" in cdict
    assert "dex" in cdict
    # dex is a D10-rate concept (unt_cncpt/num_cncpt), NOT the same shape
    # as the boolean lgl_cncpt dextrose50.
    assert cdict["dex"].get("class_name") != "lgl_cncpt"
    assert cdict["dextrose50"]["class_name"] == "lgl_cncpt"
    # Their DB source shapes must not collide either.
    assert "unit" in cdict["dex"]  # dex carries a unit declaration
    dex_unit = cdict["dex"]["unit"]
    if isinstance(dex_unit, list):
        assert "ml/hr" in dex_unit  # D10 is a rate concept
    else:
        assert dex_unit == "ml/hr"


def test_ffp_aumc_and_sic_plasma_items(cdict):
    """AUMC FFP was added by the 2026-05-27 audit; SICdb's plasma product is
    Octaplas (d_references Fluid 2047), added by the 2026-11-03 audit 2."""
    assert cdict["ffp"]["sources"]["aumc"][0]["ids"] == [7367]
    assert cdict["ffp"]["sources"]["sic"][0]["ids"] == [2047]


def test_platelets_eicu_uses_intakeoutput_not_medication(cdict):
    """2026-07-17. Still consistent with packed_rbc -- the medication table really
    does not carry platelet transfusions. But "not in the medication table" was
    implemented as "not in eICU at all", so platelets was a constant FALSE across
    ~200k stays while the data sat in intakeOutput: celllabel 'Platelets' (8,571
    rows / about 3,670 stays) and 'Volume-Transfuse platelet pheresis' (1,276 / 399).
    Explicit celllabel ids, not a regex (the intakeoutput rgx_itm minutes bug).
    """
    eicu = cdict["platelets"]["sources"]["eicu"]
    assert all(src["table"] == "intakeoutput" for src in eicu)
    assert all("regex" not in src for src in eicu), "intakeoutput must use explicit ids"
    assert "Platelets" in {i for src in eicu for i in src["ids"]}


def test_batch5_hirid_sources_use_boolean_callback(cdict):
    for c in ["bicarbonate", "dextrose50", "ffp", "platelets"]:
        hirid = cdict[c]["sources"]["hirid"][0]
        assert hirid["callback"] in BOOLEAN_DRUG_CALLBACKS
