"""Clinical-epidemiology contracts through the public, guarded validator tools."""

import json

import pytest

from easyicu.pi_engine.config import EngineConfig
from easyicu.pi_engine.registry import dispatch
from easyicu.pi_engine.workspace import EngineWorkspace

MISSING = "complete_case_high_missingness"
TIMING = "post_treatment_adjustment"
CAUSAL = "causal_identification_disclosure_missing"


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
            estimates=[dict(id="fit", label="Signal", method="logistic", measure="OR")],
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


def _table(columns, rows):
    return [
        dict(id="missingness", title="Missingness audit", columns=columns, rows=rows)
    ]


def _only(findings, code):
    return [f for f in findings if f["code"] == code]


def test_complete_case_threshold_rounding_and_scope(run):
    tables = _table(
        ["Covariate", "Missing Percent"],
        [["Baseline-score", "25.6%"], ["descriptive_only", 85]],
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
    tables = _table(["variable", "missing-pct"], [["baseline_score", 30]])
    estimates = [
        dict(
            id="fit",
            label="Complete-case results",
            method=method,
            measure="OR",
            supported=supported,
        )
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
        (["variable", "missing_pct"], [["baseline_score", True]]),
        (["variable", "missing_pct"], [["baseline_score", ""]]),
        (["variable", "missing_pct"], [["baseline_score", 101]]),
        (["variable", "missing_pct"], [["baseline_score"]]),
        (["variable", "missing_pct"], [[40, "baseline_score"]]),
        (["variable", "missing_pct", "missing pct"], [["baseline_score", 40, 50]]),
        (["variable", "missing_pct"], [["baseline_score", 30], ["baseline_score", 20]]),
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
    tables = _table(["variable", "missing_pct"], [["subject_id", 45]])
    findings = _only(
        run("validity", estimates=estimates, tables=tables, definitions=[]), MISSING
    )
    assert len(findings) == 1
    assert "subject_id" not in findings[0]["message"]
    assert "model covariate" in findings[0]["message"]


def _window(start, end, origin="enrollment"):
    return dict(origin=origin, start_hours=start, end_hours=end)


def _adjustment(run, exposure, term):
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
        ),
    )


@pytest.mark.parametrize("term", [_window(1, 5), _window(-4, -2)])
def test_post_treatment_warns_after_time_zero_or_earlier_exposure(run, term):
    findings = _only(_adjustment(run, _window(-10, -5), term), TIMING)
    assert len(findings) == 1
    assert findings[0]["severity"] == "warning"
    assert "baseline_score" in findings[0]["message"]


@pytest.mark.parametrize(
    "term",
    [_window(-5, -5), _window(-6, 1), _window(2, 1), _window(3, 5, "other"), None],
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
        "We report the estimate.\n\n## References\n\nConditional exchangeability.",
        "We report the estimate.\n\n<!-- We assumed conditional exchangeability. -->",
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
