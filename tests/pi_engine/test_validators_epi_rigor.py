"""Clinical-epidemiology contracts through the public, guarded validator tools."""

import json

import pytest

from easyicu.pi_engine.config import EngineConfig
from easyicu.pi_engine.registry import dispatch
from easyicu.pi_engine.workspace import EngineWorkspace

MISSING = "complete_case_high_missingness"
TIMING = "post_treatment_adjustment"
CAUSAL = "causal_identification_disclosure_missing"
RATE_COLUMNS = ["variable", "missing_pct", "n"]


@pytest.fixture
def run(tmp_path):
    ctx = EngineWorkspace(tmp_path, "p", "s").create_run(
        "s", "r", {}, EngineConfig(engine="pi")
    )
    results = ctx.workspace / "results/result_tables.json"

    def validate(tool, *, args=None, manuscript=None, corrupt=None, **document):
        base = dict(
            question="Synthetic comparison",
            database="demo",
            cohort_flow=[],
            definitions=[dict(key="baseline_score", role="covariate")],
            estimates=[_term("baseline_score", "model_demo")],
        )
        results.write_text(
            json.dumps(base | document) if corrupt is None else corrupt,
            encoding="utf-8",
        )
        if manuscript is not None:
            (ctx.workspace / "manuscript/manuscript.md").write_text(
                manuscript, encoding="utf-8"
            )
        result = dispatch(f"pe_validators_{tool}", args or {}, ctx)
        assert (result["status"], result["guard"]) == ("ok", "passed")
        return result["data"]["findings"]

    return validate


def _term(label, model, **options):
    term = dict(id=f"{model}_logistic_1", model_id=model, label=label)
    return term | dict(method="logistic", measure="OR") | options


def _table(columns, rows, *, model="model_demo"):
    if model is not None:
        columns, rows = [*columns, "Model ID"], [[*row, model] for row in rows]
    return [
        dict(id="missingness", title="Missingness audit", columns=columns, rows=rows)
    ]


def _only(findings, code):
    return [f for f in findings if f["code"] == code]


def test_complete_case_threshold_rounding_and_scope(run):
    tables = _table(
        ["Covariate", "Missing Percent", "n"],
        [["Baseline-score", "25.6%", 80], ["descriptive_only", 85, 80]],
    )
    findings = _only(run("validity", tables=tables), MISSING)
    assert len(findings) == 1
    assert findings[0]["severity"] == "warning"
    assert "baseline_score" in findings[0]["message"]
    assert "26%" in findings[0]["message"]
    assert "25.6" not in findings[0]["message"]
    tables[0]["rows"][0][1] = 20
    assert not _only(run("validity", tables=tables), MISSING)
    tables[0]["rows"][0][1] = 20.1
    assert _only(run("validity", tables=tables), MISSING)


@pytest.mark.parametrize(
    "method,supported",
    [
        ("logistic with multiple imputation", True),
        ("observed_data_diagonal_gmm_profile", True),
        ("crude proportion", True),
        ("ordinary logistic", False),
    ],
)
def test_complete_case_requires_reported_complete_case_fit(run, method, supported):
    tables = _table(["variable", "missing-pct", "n"], [["baseline_score", 30, 80]])
    estimates = [
        _term("baseline_score", "model_demo", method=method, supported=supported)
    ]
    assert not _only(run("validity", estimates=estimates, tables=tables), MISSING)


def test_categorical_table_one_deduplicates_and_weights_group_counts(run):
    columns = ["variable", "group", "n", "category", "missing_n"]
    small = ["baseline_score", "group_1", 0, "level_1", 20]
    large = ["baseline_score", "group_2", 180, "level_1", 0]
    repeated = small[:3] + ["level_2", 20]
    assert not _only(
        run("validity", tables=_table(columns, [small, large, repeated])), MISSING
    )
    large[-1] = 60
    findings = _only(
        run("validity", tables=_table(columns, [small, large, repeated])), MISSING
    )
    assert len(findings) == 1
    assert "31%" in findings[0]["message"]


@pytest.mark.parametrize(
    "columns, rows",
    [
        (RATE_COLUMNS, [["baseline_score", True, 80]]),
        (RATE_COLUMNS, [["baseline_score", "", 80]]),
        (RATE_COLUMNS, [["baseline_score", 101, 80]]),
        (RATE_COLUMNS, [["baseline_score", 80]]),
        (RATE_COLUMNS, [[40, "baseline_score", 80]]),
        ([*RATE_COLUMNS, "missing pct"], [["baseline_score", 40, 80, 50]]),
        (RATE_COLUMNS, [["baseline_score", 30, 80], ["baseline_score", 40, 80]]),
        (RATE_COLUMNS, [["baseline_score", 50, 6]]),
        (RATE_COLUMNS, [["baseline_score", 50, 10]]),
        (RATE_COLUMNS, [["baseline_score", 50, True]]),
        (["variable", "missing_pct"], [["baseline_score", 50]]),
        (["variable", "missing_pct", "total n"], [["baseline_score", 95, 100]]),
        (["variable", "n", "missing_n"], [["baseline_score", 10, None]]),
        (["variable", "n", "missing_n"], [["baseline_score", 0, 0]]),
        (["variable", "n", "missing_n"], [["baseline_score", 0, 4]]),
        (["variable", "n", "missing_n"], [["baseline_score", 20.0, 20]]),
    ],
)
def test_missingness_keeps_unusable_aggregates_unknown(run, columns, rows):
    assert not _only(run("validity", tables=_table(columns, rows)), MISSING)


def test_built_in_regression_term_and_label_privacy(run):
    estimates = [
        dict(id="linear_1", label="subject_id", method="linear", measure="coefficient"),
    ]
    tables = _table(RATE_COLUMNS, [["subject_id", 45, 80]], model="linear_1")
    findings = _only(
        run("validity", estimates=estimates, tables=tables, definitions=[]), MISSING
    )
    assert len(findings) == 1
    assert "subject_id" not in findings[0]["message"]
    assert "model covariate" in findings[0]["message"]


def _window(start, end, origin="enrollment"):
    return dict(origin=origin, start_hours=start, end_hours=end)


def _adjustment(run, exposure, term, **options):
    definitions = [
        dict(key="intervention", variant="intervention_variant", role="exposure"),
        dict(key="baseline_score", role="covariate"),
        dict(key="response", role="outcome"),
    ]
    return run(
        "adjustment",
        definitions=definitions,
        args=dict(
            time_zero="Enrollment",
            covariates=[dict(key="baseline_score", role="baseline", window=term)],
            windows=dict(intervention_variant=exposure, response=_window(20, 50)),
            **options,
        ),
    )


@pytest.mark.parametrize("term", [_window(1, 5), _window(-4, -2), _window(-8, -6)])
def test_post_treatment_warns_after_time_zero_or_earlier_exposure(run, term):
    findings = _only(_adjustment(run, _window(-10, -5), term), TIMING)
    assert len(findings) == 1
    assert findings[0]["severity"] == "warning"
    assert "baseline_score" in findings[0]["message"]


@pytest.mark.parametrize(
    "term",
    [_window(-10, -10), _window(-11, 1), _window(2, 1), _window(3, 5, "other"), None],
)
def test_post_treatment_requires_a_valid_comparable_start(run, term):
    assert not _only(_adjustment(run, _window(-10, -5), term), TIMING)


def test_timing_does_not_infer_adjustment_from_benign_prose(run):
    assert not _only(
        run(
            "adjustment",
            manuscript="Post-treatment trends were summarized separately.",
            args=dict(time_zero="Enrollment", covariates=[]),
        ),
        TIMING,
    )


def _causal(run, method, manuscript, *, supported=True):
    return _only(
        run(
            "causal_language",
            args={"study_design": "other"},
            estimates=[
                dict(
                    id="fit",
                    label="Signal",
                    method=method,
                    measure="RD",
                    supported=supported,
                )
            ],
            manuscript=manuscript,
        ),
        CAUSAL,
    )


@pytest.mark.parametrize(
    "method",
    ["stabilized_iptw_sandwich", "PSM", "g-computation", "tte_ccw_initiate_vs_defer@1"],
)
def test_causal_families_warn_when_methods_omit_disclosure(run, method):
    findings = _causal(run, method, "## Methods\n\nWe estimated a treatment contrast.")
    assert len(findings) == 1
    assert findings[0]["severity"] == "warning"


@pytest.mark.parametrize(
    "text",
    [
        "We analyzed culture positivity and assay consistency.",
        "We did not discuss conditional exchangeability.",
        "We report the estimate.\n\n~~~text\nWe assumed exchangeability.\n~~~",
        "We report the estimate.\n\n## References\n\nWe assumed conditional exchangeability.",
        "We report the estimate.\n\n<!-- We assumed conditional exchangeability. -->",
        "Prior studies reported common support.\n\n## Methods\n\nWe applied IPTW.",
        "Other studies asserted that identification requires positivity.",
        "An earlier trial found that identification requires positivity.",
        "A published article concluded that identification requires common support.",
        "Identification requires positivity, according to an earlier trial.",
        "Identification requires positivity, according to Smith et al.",
        "Our analysis does not assume positivity or exchangeability.",
        "We explicitly never assumed positivity and exchangeability.",
    ],
)
def test_benign_or_non_prose_terms_do_not_count_as_disclosure(run, text):
    assert _causal(run, "IPTW", f"## Methods\n\n{text}")


def test_disclosure_and_descriptive_methods_avoid_causal_warning(run):
    assert not _causal(
        run, "PSM", "## Methods\n\nWe assumed conditional exchangeability."
    )
    assert not _causal(
        run, "logistic", "## Methods\n\nIPTW was considered for a future study."
    )
    assert not _causal(
        run, "IPTW", "## Methods\n\nWe summarized the data.", supported=False
    )
    assert not _causal(run, "IPTW", "")


@pytest.mark.parametrize(
    "tool,args",
    [
        ("validity", {}),
        ("adjustment", {"time_zero": "enrollment"}),
        ("causal_language", {"study_design": "other"}),
    ],
)
@pytest.mark.parametrize(
    "corrupt", ["", "{", "null", '{"estimates":[],"estimates":[]}']
)
def test_corrupt_results_stay_typed(run, tool, args, corrupt):
    assert _only(run(tool, args=args, corrupt=corrupt), "results_unreadable")


def test_missingness_matches_the_fitted_term_and_its_model(run):
    estimates = [
        _term("signal", "model_demo"),
        _term("baseline_score", "imputed", method="logistic with multiple imputation"),
    ]
    tables = _table(RATE_COLUMNS, [["baseline_score", 35, 80]])
    tables += _table(RATE_COLUMNS, [["signal", 35, 80]], model="imputed")
    tables += _table(RATE_COLUMNS, [["signal", 35, 80]], model=None)
    assert not _only(run("validity", estimates=estimates, tables=tables), MISSING)
    tables += _table(RATE_COLUMNS, [["signal", 35, 80]])
    assert _only(run("validity", estimates=estimates, tables=tables), MISSING)


def test_missingness_requires_all_groups_or_explicit_overall(run):
    columns = ["variable", "group", "n", "missing_n"]
    rows = [["baseline_score", "group_1", 70, 30], ["signal", "group_2", 80, 20]]
    assert not _only(run("validity", tables=_table(columns, rows)), MISSING)
    rows.append(["baseline_score", "overall", 140, 60])
    assert _only(run("validity", tables=_table(columns, rows)), MISSING)


@pytest.mark.parametrize("missing,warns", [(20, False), (30, True)])
def test_rounded_group_counts_must_prove_threshold_crossing(run, missing, warns):
    rows = [["baseline_score", group, 70, missing] for group in ("group_1", "group_2")]
    tables = _table(["variable", "group", "n", "missing_n"], rows)
    assert bool(_only(run("validity", tables=tables), MISSING)) is warns


def test_prediction_without_an_exposure_has_no_post_treatment_warning(run):
    covariate = dict(key="baseline_score", role="baseline", window=_window(1, 5))
    findings = run(
        "adjustment",
        args=dict(time_zero="Enrollment", prediction="static", covariates=[covariate]),
    )
    assert not _only(findings, TIMING)
    assert _only(findings, "post_prediction_time_feature")


@pytest.mark.parametrize(
    "text",
    [
        "Identification requires positivity, consistency, and exchangeability.",
        "Our analysis relies on positivity and exchangeability.",
        "We explicitly assumed positivity and exchangeability.",
        "For our analysis, we also assumed common support.",
        "```markdown\n## References\n```\n\nWe assumed conditional exchangeability.",
    ],
)
def test_explicit_assumption_disclosures_are_recognized(run, text):
    assert not _causal(run, "IPTW", text)


@pytest.mark.parametrize(
    "text,warns",
    [
        pytest.param(
            "An earlier trial used IPTW. The study assumed positivity and exchangeability. "
            "We estimated our treatment contrast with IPTW.",
            True,
            id="referenced-trial",
        ),
        ("The SPRINT trial ran. They agreed.\n\nThe study assumed positivity.", True),
        ("Another study used IPTW. That trial assumed positivity.", True),
        ("A previous study used IPTW. The authors assumed positivity.", True),
        ("An earlier trial used IPTW. Identification requires positivity.", True),
        ("An earlier trial used IPTW. Our analysis also assumes positivity.", False),
        ("An earlier trial used IPTW. This study thus assumes positivity.", False),
        ("An earlier trial used IPTW. The present study assumes positivity.", False),
        pytest.param(
            "A prior randomized trial used IPTW. The study assumed positivity.",
            True,
            id="prior-randomized-trial",
        ),
        pytest.param(
            "A prior in-hospital trial used IPTW. The study assumed positivity.",
            True,
            id="prior-in-hospital-trial",
        ),
        (
            "A prior in-hospital trial used IPTW. The present study assumed positivity.",
            False,
        ),
        (
            "A previous double-blind pragmatic trial used IPTW. The study assumed positivity.",
            True,
        ),
        ("We used other methods in this study. The study assumed positivity.", False),
        pytest.param(
            "We therefore assumed positivity and exchangeability.",
            False,
            id="therefore",
        ),
        ("We further assumed positivity.", False),
        ("We additionally assumed positivity.", False),
        ("We therefore never assumed positivity.", True),
        pytest.param(
            "We therefore assumed neither positivity nor exchangeability.",
            True,
            id="neither-nor",
        ),
        ("We assumed that neither positivity nor exchangeability held.", True),
        pytest.param(
            "We therefore assumed that, under this model, neither positivity nor exchangeability held.",
            True,
            id="introduced-neither-nor",
        ),
        (
            "We therefore assumed that, under this model, positivity and exchangeability held.",
            False,
        ),
        ("We assumed positivity and discussed neither bias nor variance.", False),
    ],
)
def test_assumptions_belong_to_the_current_study(run, text, warns):
    assert bool(_causal(run, "IPTW", f"## Methods\n\n{text}")) is warns


@pytest.mark.parametrize(
    "n,total,pct,warns",
    [
        (100, 100, 95, False),
        (100, 200, 35, False),
        (100, 100, 35, True),
        (40, 40, 25, False),
        (105, 105, 90, True),
    ],
)
def test_percentage_total_protects_both_cells(run, n, total, pct, warns):
    tables = _table([*RATE_COLUMNS, "total n"], [["baseline_score", pct, n, total]])
    assert bool(_only(run("validity", tables=tables), MISSING)) is warns


@pytest.mark.parametrize(
    "columns,cells,fit_n,warns",
    [
        (RATE_COLUMNS[1:], [35, 80], 150, False),
        (RATE_COLUMNS[1:], [35, 80], 80, True),
        (["missing pct", "total n"], [35, 100], 80, False),
        (["missing pct", "total n"], [35, 100], 70, True),
        (["missing n", "total n"], [30, 100], 90, False),
        (["missing n", "total n"], [30, 100], 80, True),
    ],
)
def test_missingness_bounds_must_allow_the_fitted_sample(run, columns, cells, fit_n, warns):
    tables = _table(["variable", *columns], [["baseline_score", *cells]])
    estimates = [_term("baseline_score", "model_demo", n=fit_n, estimate=1.2)]
    findings = run("validity", estimates=estimates, tables=tables)
    assert bool(_only(findings, MISSING)) is warns


def test_post_treatment_qualifies_time_varying_assignment(run):
    exposure, adjustment = _window(-10, -5), _window(-4, -2)
    fixed = _only(_adjustment(run, exposure, adjustment), TIMING)
    [varying] = _only(
        _adjustment(run, exposure, adjustment, exposure_assignment="time_varying"), TIMING
    )
    assert fixed and varying != fixed[0]
    assert "relative to successive treatment decisions is unknown" in varying["fix_hint"]
