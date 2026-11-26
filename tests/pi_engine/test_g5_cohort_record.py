from types import SimpleNamespace

import pandas as pd
import pytest

from easyicu.pi_engine import tools_data, tools_results
from easyicu.pi_engine.contracts import EngineConfig, ResultsDocument, ToolContext
from easyicu.pi_engine.receipts import dispatch_recorded
from easyicu.table import ICUTable


def _criterion(key="synthetic_flag", action="include", policy="complete_case", end=0):
    return {"action": action, "key": key, "window": {"start_hours": -2, "end_hours": end}, "missing_policy": policy}


@pytest.fixture
def synthetic(tmp_path, monkeypatch, request):
    ctx = ToolContext(
        session_id="synthetic-session", run_id="synthetic-run", workspace=tmp_path,
        source={"database": "miiv", "path": str(tmp_path / "synthetic"), "format": "raw"},
        config=EngineConfig(engine="pi"), guard_log=tmp_path / "guard.jsonl",
    )
    groups = [(subject, visit, stay) for subject in range(40) for visit in ("initial", "repeat") for stay in (0, 1)]
    stays = pd.DataFrame({
        "stay_id": range(1, len(groups) + 1),
        "subject_id": [f"synthetic-{subject}" for subject, _, _ in groups],
        "hadm_id": [f"synthetic-{subject}-{visit}" for subject, visit, _ in groups],
        "intime": [pd.Timestamp("2020-01-01") + pd.Timedelta(days=4 * (visit == "repeat") + stay)
                   for _, visit, stay in groups],
    }).iloc[::-1]
    values = {
        "age": [20.0 + subject + stay for subject, _, stay in groups],
        "los_icu": [1.0 + float((subject * 7 + stay) % 17) for subject, _, stay in groups],
        "synthetic_flag": [pd.NA if subject % 4 == 0 else subject % 4 != 1 for subject, _, _ in groups],
        "synthetic_other": [subject % 3 != 0 for subject, _, _ in groups],
        "synthetic_landmark_flag": [subject % 2 == 0 for subject, _, _ in groups],
    }
    values = pd.DataFrame(values, index=range(1, len(groups) + 1))
    # Dialysis history is incomplete only among stays rejected by the criterion.
    dialysis = values["synthetic_other"].astype("boolean").where(values["synthetic_flag"].eq(True))
    if (hours := getattr(request, "param", None)) is not None:
        dialysis = pd.Series(False, index=values.index, dtype="boolean").where(values["los_icu"].mul(24).ge(hours))
    values = values.assign(esrd_dialysis=dialysis, ph_dialysis=dialysis, renal_excl=dialysis)

    class Filter:
        def __init__(self, **_):
            pass

        def filter(self, **_):
            return stays["stay_id"].tolist()

        def last_selection_steps(self):
            return []

        def _load_demographics(self):
            return stays

    def first(**_):
        derived = tools_data.derive_first_icu_stay(
            stays, stay_column="stay_id", patient_column="subject_id",
            order_column="intime", identity_table_name="icustays",
        )
        return derived, derived.receipt

    def load(key, **kwargs):
        selected = kwargs["patient_ids"]["stay_id"]
        frame = pd.DataFrame({"stay_id": selected, key: values.loc[selected, key].to_numpy()})
        if key in {"synthetic_flag", "synthetic_other", "synthetic_landmark_flag"}:
            frame[key] = frame[key].astype("boolean")
            end = 2.0 if key == "synthetic_landmark_flag" else 0.0
            frame = pd.concat([
                frame.loc[frame[key].eq(True).fillna(False)].assign(charttime=end - 0.75, **{key: False}),
                frame.assign(charttime=end - 1.0),
                frame.assign(charttime=end, **{key: True}),
            ], ignore_index=True)
            return {key: ICUTable(frame, id_columns=["stay_id"], index_column="charttime")}
        return {key: ICUTable(frame, id_columns=["stay_id"])}

    monkeypatch.setattr(tools_data, "verified_public_demo_raw", lambda _: SimpleNamespace(database="miiv"))
    monkeypatch.setattr(tools_data, "PatientFilter", Filter)
    monkeypatch.setattr(tools_data, "derive_raw_source_first_icu_stay", first)
    real_registered = tools_data.registered_definition
    monkeypatch.setattr(
        tools_data, "registered_definition",
        lambda key: SimpleNamespace(family=None, sub_concepts=[], depends_on=[])
        if key.startswith("synthetic_") else real_registered(key),
    )
    monkeypatch.setattr(tools_data.api, "load_concepts", load)
    return ctx


def _build(ctx, *, name="eligibility", landmark_hours=None, **population):
    return dispatch_recorded(
        "pe_data_build_table",
        {"name": name, "population": population, "concepts": [{"key": "age"}],
         "outcomes": ["los_icu"], "landmark_hours": landmark_hours},
        ctx,
    )


def _save(ctx, **updates):
    return dispatch_recorded(
        "pe_results_record", {"question": "Synthetic study", "database": "miiv"} | updates, ctx,
    )


def _document(ctx):
    return ResultsDocument.model_validate_json((ctx.workspace / "results/result_tables.json").read_bytes())


@pytest.mark.parametrize(
    ("population", "expected"),
    [({"index_stay": "all"}, 160), ({"index_stay": "first"}, 40),
     ({"index_stay": "first_per_hospitalization"}, 80), ({"icu_stays": "first"}, 40)],
)
def test_index_stay_variants(synthetic, population, expected):
    result = _build(synthetic, **population)
    assert result["status"] == "ok", result.get("error_code")
    assert result["data"]["n_rows"] == expected
    if expected != 160:
        table = pd.read_parquet(synthetic.workspace / result["data"]["path"], columns=["age"])
        observed = table["age"]
        # A later stay has a higher age in this fixture, so counts alone cannot establish correct ordering.
        assert observed.min() == 20.0
        assert observed.max() == 59.0


@pytest.mark.parametrize(
    ("policy", "expected", "excluded"),
    [("complete_case", 40, 120), ("treat_as_not_met", 80, 80), ("exclude", 40, 120)],
)
def test_missing_policy_on_exclusion(synthetic, policy, expected, excluded):
    result = _build(synthetic, criteria=[_criterion(action="exclude", policy=policy)])
    assert result["status"] == "ok", result.get("error_code")
    step = result["data"]["cohort_flow"]["criterion_1"]
    assert (step["n"], step["excluded"]) == (expected, excluded)
    assert set(step) == {"n", "excluded"}
    population = next(item for item in result["data"]["definitions"] if item["key"] == "population")
    assert population["population_rules"]["criteria"]["criterion_1"]["missing_policy"] == policy


def test_post_index_window_is_refused_before_extraction(synthetic, monkeypatch):
    def unexpected(*_args, **_kwargs):
        pytest.fail("An invalid criterion reached source selection.")

    monkeypatch.setattr(tools_data, "_select_stays", unexpected)
    result = _build(synthetic, criteria=[_criterion(end=1)])
    assert result["error_code"] == "pe_criterion_window"
    assert not list(synthetic.workspace.glob("tables/*.parquet"))


@pytest.fixture
def no_icu_deaths(monkeypatch):
    def deaths(_database, _source, *, patient_ids):
        return pd.DataFrame({
            "stay_id": patient_ids["stay_id"],
            "icu_death": False,
            tools_data._ICU_DEATH_TIME: float("nan"),
        })

    monkeypatch.setattr(tools_data.icu_mortality, "load_icu_death", deaths)


def test_window_uses_the_landmark_as_its_index(synthetic, no_icu_deaths):
    key = "synthetic_landmark_flag"
    rejected = _build(synthetic, landmark_hours=2, criteria=[_criterion(key, end=3)])
    assert rejected["error_code"] == "pe_criterion_window"
    valid = _build(synthetic, landmark_hours=2, criteria=[_criterion(key, end=2)])
    assert valid["status"] == "ok", valid.get("error_code")
    assert valid["data"]["n_rows"] == 80


def test_results_preserve_provided_flow(synthetic):
    assert _build(synthetic)["status"] == "ok"
    payload = {"cohort_flow": [{"step": "manual", "n": 120, "excluded": 20, "reason": "manual review"}]}
    result = _save(synthetic, **payload)
    assert result["status"] == "ok", result.get("error_code")
    assert [step.model_dump() for step in _document(synthetic).cohort_flow] == payload["cohort_flow"]
    assert dispatch_recorded("pe_results_record", {}, synthetic)["status"] == "ok"
    assert [step.model_dump() for step in _document(synthetic).cohort_flow] == payload["cohort_flow"]


def test_criteria_precede_dialysis_screen(synthetic):
    build = _build(
        synthetic,
        index_stay="first_per_hospitalization",
        criteria=[_criterion()],
        exclude_chronic_dialysis=True,
    )
    assert build["status"] == "ok"
    data = build["data"]
    assert list(data["cohort_flow"]) == [
        "source_icu_stays",
        "first_icu_stay",
        "criterion_1",
        "chronic_dialysis",
    ]
    population = next(row for row in data["definitions"] if row["key"] == "population")
    assert population["population_rules"]["chronic_dialysis"]["status"] == "applied"
    assert data["cohort_flow"]["chronic_dialysis"]["excluded"] > 0


@pytest.mark.parametrize("synthetic", [48], indirect=True)
def test_landmark_precedes_dialysis_without_criteria(synthetic, no_icu_deaths):
    build = _build(synthetic, landmark_hours=48, exclude_chronic_dialysis=True)
    assert build["status"] == "ok"
    population = next(d for d in build["data"]["definitions"] if d["key"] == "population")
    assert population["population_rules"]["chronic_dialysis"]["status"] == "applied"


def test_build_method_and_methods_disclose_the_index_and_each_criterion(synthetic):
    rejected = _build(synthetic, criteria=[_criterion(end=1)])
    assert rejected["error_code"] == "pe_criterion_window"
    criteria = [_criterion(), _criterion("synthetic_other", "exclude", "treat_as_not_met")]
    build = _build(synthetic, index_stay="first_per_hospitalization", criteria=criteria)
    assert build["status"] == "ok", build.get("error_code")
    assert build["data"]["n_rows"] == 10
    assert list(build["data"]["cohort_flow"]) == [
        "source_icu_stays", "first_icu_stay", "criterion_1", "criterion_2",
    ]
    analysis = dispatch_recorded(
        "pe_methods_linear",
        {"table_path": build["data"]["path"], "model": {"outcome": "los_icu", "covariates": ["age"]}},
        synthetic,
    )
    assert analysis["status"] == "ok", analysis.get("error_code")
    saved = _save(synthetic, cohort_flow=[], estimates=analysis["data"]["estimates"])
    assert saved["status"] == "ok", saved.get("error_code")
    flow = _document(synthetic).cohort_flow
    assert [step.step for step in flow] == list(build["data"]["cohort_flow"])
    assert flow[0].reason == "index_stay=first_per_hospitalization"
    assert flow[-2].reason == "include synthetic_flag (missing_policy=complete_case)"
    assert flow[-1].reason == "exclude synthetic_other (missing_policy=treat_as_not_met)"

    manuscript = dispatch_recorded(
        "pe_results_write_manuscript",
        {"sections": {key: "Synthetic study." for key in
                      ("title", "abstract", "introduction", "methods", "results", "discussion", "limitations")}},
        synthetic,
    )
    assert manuscript["status"] == "ok", manuscript.get("error_code")
    text = (synthetic.workspace / "manuscript/manuscript.md").read_text()
    methods = text.split("## Methods", 1)[1].split("## Results", 1)[0]
    population_line = next(line for line in methods.splitlines() if line.startswith("- **population**"))
    assert population_line.startswith(f"- **population** **{build['data']['path']}** ")
    assert all(term in population_line for term in (
        "first_per_hospitalization", "synthetic_flag", "complete_case", "synthetic_other", "treat_as_not_met",
    ))


def test_suppressed_builder_cells_stay_suppressed_in_results(synthetic):
    build = _build(synthetic, criteria=[_criterion(), _criterion(action="exclude")])
    assert build["status"] == "ok", build.get("error_code")
    assert _save(synthetic)["status"] == "ok"
    flow = _document(synthetic).cohort_flow
    assert flow[-1].n is None
    assert flow[-1].reason == "exclude synthetic_flag (missing_policy=complete_case)"


def test_legacy_population_round_trips_with_its_existing_index_spelling():
    population = tools_data.Population(icu_stays="first")
    assert population.index_stay == "first"
    assert population.model_dump(exclude_unset=True) == {"icu_stays": "first"}
    explicit = tools_data.Population(index_stay="first")
    assert explicit.icu_stays == "first"
    assert explicit.model_dump(exclude_unset=True) == {"index_stay": "first"}


def test_mimic_demo_orders_stays_within_hospitalization():
    demographics = pd.DataFrame({
        "icustay_id": range(3),
        "hadm_id": ["shared", "shared", "other"],
        "intime": pd.to_datetime(["2020-01-02", "2020-01-01", "2020-01-03"]),
    })
    cohort = SimpleNamespace(_load_demographics=lambda: demographics)
    derived, flag = tools_data._first_per_hospitalization(cohort, "mimic_demo")
    assert derived.frame.sort_values(tools_data.COORDINATE_STAY_COLUMN)[flag].tolist() == [False, True, True]


def test_results_accept_a_suppressed_agent_count(synthetic):
    result = _save(synthetic, cohort_flow=[{"step": "agent", "n": None}])
    assert result["status"] == "ok"
    assert _document(synthetic).cohort_flow[0].n is None


@pytest.mark.parametrize("frozen", [False, True])
def test_results_flow_prefers_the_bound_table(synthetic, monkeypatch, frozen):
    from easyicu.pi_engine import discovery_safeguards

    older = _build(synthetic, name="older", criteria=[_criterion()])
    recent = _build(synthetic, name="recent")
    unanalysed = _build(synthetic, name="unanalysed", index_stay="first")
    assert all(build["status"] == "ok" for build in (older, recent, unanalysed))
    old_path, recent_path = (build["data"]["path"] for build in (older, recent))
    calls = [
        {"arguments": {"table_path": old_path}},
        {"arguments": {"table_path": recent_path}},
        {"arguments": None},
    ]
    monkeypatch.setattr(tools_results, "read_analysis", lambda ctx: {"analyses": calls})
    protocol = SimpleNamespace(method=SimpleNamespace(arguments={"table_path": old_path}))
    monkeypatch.setattr(discovery_safeguards, "latest_protocol", lambda ctx: protocol if frozen else None)
    assert _save(synthetic)["status"] == "ok"
    expected = older if frozen else recent
    assert [step.step for step in _document(synthetic).cohort_flow] == list(expected["data"]["cohort_flow"])
