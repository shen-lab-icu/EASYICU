import pandas as pd
import pytest
from pyarrow import ArrowInvalid

from easyicu.api import load_concepts
from easyicu.config import load_src_cfg
from easyicu.datasource import ICUDataSource
from easyicu.storage_layout import SCAN_FALLBACK_LOG_ENV, read_unavailable_log

START = pd.Timestamp("2000-01-01")
HOUR = pd.Timedelta(hours=1)
IDS = {"stay_id": 11, "subject_id": 22, "hadm_id": 33}


@pytest.fixture
def miiv(tmp_path):
    pd.DataFrame([dict(IDS, intime=START, outtime=START + 12 * HOUR)]).to_parquet(
        tmp_path / "icustays.parquet"
    )
    pd.DataFrame([IDS]).assign(
        charttime=START + 3 * HOUR,
        storetime=START + 3 * HOUR,
        itemid=223849,
        value="CMV",
        valuenum=0.0,
    ).to_parquet(tmp_path / "chartevents.parquet")
    return tmp_path


def procedure(path, windows):
    pd.DataFrame(
        [
            dict(
                IDS,
                starttime=START + start * HOUR,
                endtime=START + stop * HOUR,
                itemid=225792,
                value=float(stop - start),
                valueuom="hour",
                statusdescription="FinishedRunning",
            )
            for start, stop in windows
        ]
    ).to_parquet(path / "procedureevents.parquet")


def load(path, concept, *, merge=False, **kwargs):
    return load_concepts(
        concept,
        database="miiv",
        data_path=path,
        patient_ids={"stay_id": [IDS["stay_id"]]},
        merge=merge,
        **kwargs,
    )


def test_vent_ind_aligns_only_surviving_procedure_windows(miiv):
    procedure(miiv, [(72, 79), (2, 4), (-72, -65), (6, 9)])

    result = load(miiv, "vent_ind", align_to_admission=False)

    assert result["starttime"].tolist() == [2.0, 3.0, 6.0, 7.0, 8.0]
    assert result["vent_ind"].all()


@pytest.mark.parametrize("concept", ["sofa", "sep3"])
@pytest.mark.parametrize("merge", [False, True])
def test_sparse_scores_load_and_record_missing_inputevents(
    miiv, monkeypatch, concept, merge
):
    procedure(miiv, [(2, 6)])
    receipt = miiv / "storage.jsonl"
    monkeypatch.setenv(SCAN_FALLBACK_LOG_ENV, str(receipt))

    result = load(miiv, concept, merge=merge)

    assert concept in result
    assert load(miiv, "vaso_ind").empty
    assert any(
        record["table"] == "inputevents"
        and record["availability"] == "source_unavailable"
        for record in read_unavailable_log(receipt)
    )


def test_missing_inputevents_projects_declared_typed_fields(miiv):
    source = ICUDataSource(load_src_cfg("miiv"), base_path=miiv)
    assert "itemid" not in source.load_table("inputevents").data
    frame = source.load_table(
        "inputevents", columns=["statusdescription", "cancelreason", "undeclared"]
    ).data

    assert frame.empty and frame.columns.is_unique
    assert str(frame["statusdescription"].dtype) == "string"
    assert str(frame["cancelreason"].dtype) == "Int64"
    assert "undeclared" not in frame


@pytest.mark.parametrize("has_status", [False, True])
def test_installed_inputevents_keeps_its_own_schema(miiv, has_status):
    procedure(miiv, [(2, 6)])
    infusions = pd.DataFrame([IDS]).assign(
        starttime=START,
        endtime=START + HOUR,
        storetime=START,
        cancelreason=0,
        itemid=225158,
        rate=0.0,
        rateuom="mL/hour",
        statusdescription="FinishedRunning",
        amount=0.0,
        amountuom="mL",
        linkorderid=1,
    )
    if not has_status:
        infusions = infusions.drop(columns="statusdescription")
    infusions.iloc[:0].to_parquet(miiv / "inputevents.parquet")
    source = ICUDataSource(load_src_cfg("miiv"), base_path=miiv)
    if has_status:
        assert "sofa" in load(miiv, "sofa")
    else:
        with pytest.raises(ArrowInvalid, match="statusdescription"):
            source.load_table("inputevents", columns=["statusdescription"])
