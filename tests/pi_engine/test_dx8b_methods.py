"""Exercise the DX8b options through production dispatch using synthetic stays."""

import json

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy.special import expit
from scipy.stats import norm

from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.registry import dispatch


@pytest.fixture
def cohort(tmp_path):
    rng = np.random.default_rng(172)
    units = np.repeat(np.arange(240), 5)
    score = rng.uniform(-2, 2, len(units))
    arm = np.repeat(rng.integers(0, 2, 240), 5).astype(bool)
    shift = rng.normal(size=240)[units]
    data = pd.DataFrame(
        {
            "score": score,
            "trial-arm": arm,
            "adjustment": rng.normal(size=len(units)),
            "bent": score**2 + shift + rng.normal(size=len(units)) / 3,
            "response": 0.5 * arm + 2 * shift + rng.normal(size=len(units)) / 3,
            "flag": rng.random(len(units))
            < expit(-1.6 + 1.2 * arm + score**2 / 2 + shift),
            "subject_key": units.astype(float),
        }
    )
    (tmp_path / "tables").mkdir()
    ctx = ToolContext(
        "synthetic",
        "synthetic",
        tmp_path,
        {},
        EngineConfig(engine="pi"),
        tmp_path / "guard.jsonl",
    )
    return data, ctx


def _run(cohort, method, model):
    data, ctx = cohort
    table = "tables/synthetic.parquet"
    data.to_parquet(ctx.workspace / table, index=False)
    return dispatch(f"pe_methods_{method}", {"table_path": table, "model": model}, ctx)


def _read_estimates(payload, ctx):
    assert payload["status"] == "ok" and payload["guard"] == "passed", payload.get(
        "error_code"
    )
    assert len(payload["files"]) == 1
    assert (ctx.workspace / payload["files"][0]).read_bytes().startswith(b"\x89PNG")
    assert "subject_key" not in json.dumps(payload, allow_nan=False)
    return payload["data"]["estimates"]


@pytest.mark.parametrize(
    ("method", "outcome"), [("linear", "bent"), ("logistic", "flag")]
)
def test_spline_finds_u_shape_on_complete_cases(cohort, method, outcome):
    data, ctx = cohort
    data.loc[:19, "score"] = np.nan
    payload = _run(
        cohort, method, {"outcome": outcome, "covariates": ["score"], "rcs": " score "}
    )
    estimates = _read_estimates(payload, ctx)
    wald = payload["data"]["rcs_nonlinearity"]
    assert wald["df"] == 2 and wald["p_value"] < 0.001
    assert wald["knot_percentiles"] == "5%, 35%, 65%, 95%"
    assert set(wald) == {"df", "p_value", "statistic", "knot_percentiles"}
    null = 0 if method == "linear" else 1
    assert estimates[0]["ci_low"] > null and estimates[-1]["ci_low"] > null
    assert all(item["n"] == 1180 for item in estimates)
    assert all("vs p50" in item["label"] for item in estimates)


@pytest.mark.parametrize(
    ("method", "outcome"), [("linear", "response"), ("logistic", "flag")]
)
def test_patient_covariance_matches_reference(cohort, method, outcome):
    data, ctx = cohort
    data.loc[19:28, "adjustment"] = np.nan
    model = {"outcome": outcome, "covariates": ["trial-arm", "adjustment"]}
    plain = _run(cohort, method, model)
    clustered = _run(cohort, method, {**model, "patient_cluster": " subject_key "})
    ordinary = _read_estimates(plain, ctx)[0]
    robust = _read_estimates(clustered, ctx)[0]
    assert np.isclose(robust["estimate"], ordinary["estimate"])
    assert (
        robust["ci_high"] - robust["ci_low"] > ordinary["ci_high"] - ordinary["ci_low"]
    )
    clean = data.dropna()
    design = sm.add_constant(clean[model["covariates"]].astype(float))
    fit_args = {"cov_type": "cluster", "cov_kwds": {"groups": clean["subject_key"]}}
    if method == "linear":
        reference = sm.OLS(clean[outcome].astype(float), design).fit(**fit_args)
        interval = reference.conf_int().loc["trial-arm"]
    else:
        reference = sm.Logit(clean[outcome].astype(float), design).fit(
            disp=False, **fit_args
        )
        interval = np.exp(reference.conf_int().loc["trial-arm"])
    assert np.allclose([robust["ci_low"], robust["ci_high"]], interval)
    assert clustered["data"]["variance_estimator"] == "cluster_robust"
    assert clustered["data"]["n_clusters"] == 240


@pytest.mark.parametrize("clustered", [False, True])
def test_marginal_risk_and_delta_intervals_match_standardization(cohort, clustered):
    data, ctx = cohort
    covariates = ["trial-arm", "score"]
    model = {
        "outcome": "flag",
        "covariates": covariates,
        "marginal_exposure": "trial-arm",
    }
    if clustered:
        model["patient_cluster"] = "subject_key"
    payload = _run(cohort, "logistic", model)
    rows = _read_estimates(payload, ctx)
    estimates = {
        item["measure"]: item
        for item in rows
        if item["label"] == "trial-arm" or item["measure"] != "OR"
    }
    design = sm.add_constant(data[covariates].astype(float))
    options = (
        {"cov_type": "cluster", "cov_kwds": {"groups": data["subject_key"]}}
        if clustered
        else {}
    )
    fit = sm.Logit(data["flag"].astype(float), design).fit(disp=False, **options)
    matrices = [design.assign(**{"trial-arm": level}) for level in (0, 1)]
    p0, p1 = [expit(fit.predict(matrix, which="linear")) for matrix in matrices]
    r0, r1 = p0.mean(), p1.mean()
    g0, g1 = [
        matrix.T @ (p * (1 - p)) / len(data)
        for matrix, p in zip(matrices, (p0, p1), strict=True)
    ]
    for measure, effect, gradient in (
        ("RR", np.log(r1 / r0), g1 / r1 - g0 / r0),
        ("RD", r1 - r0, g1 - g0),
    ):
        margin = norm.ppf(0.975) * np.sqrt(gradient @ fit.cov_params() @ gradient)
        expected = [effect, effect - margin, effect + margin]
        if measure == "RR":
            expected = np.exp(expected)
        actual = [estimates[measure][key] for key in ("estimate", "ci_low", "ci_high")]
        assert np.allclose(actual, expected)
    assert 1 < estimates["RR"]["estimate"] < estimates["OR"]["estimate"]
    assert estimates["RD"]["estimate"] > 0
    risks = payload["data"]["marginal_risk"]
    assert np.allclose([risks["risk_unexposed"], risks["risk_exposed"]], [r0, r1])


def test_combined_options_use_one_clustered_design(cohort):
    _, ctx = cohort
    payload = _run(
        cohort,
        "logistic",
        {
            "outcome": "flag",
            "covariates": ["trial-arm", "score"],
            "rcs": "score",
            "marginal_exposure": "trial-arm",
            "patient_cluster": "subject_key",
        },
    )
    estimates = _read_estimates(payload, ctx)
    assert {item["measure"] for item in estimates} == {"OR", "RR", "RD"}
    assert payload["data"]["rcs_nonlinearity"]["p_value"] < 0.001
    assert all("cluster" in item["method"] for item in estimates)


def _refused(payload, ctx, code):
    assert payload["status"] == "error" and payload["guard"] == "passed"
    assert payload["error_code"] == code, payload["error_code"]
    assert not payload.get("files")
    assert not (ctx.workspace / "figures").exists()
    assert "subject_key" not in json.dumps(payload)


@pytest.mark.parametrize("case", ["cross", "clusters", "spline_tail", "empty"])
def test_small_cells_withhold_all_inference(cohort, case):
    data, ctx = cohort
    model = {"outcome": "flag", "covariates": ["trial-arm", "score"]}
    if case == "cross":
        model["marginal_exposure"] = "trial-arm"
        data["flag"] = ~data["trial-arm"]
        data.loc[data.index[data["trial-arm"]][:5], "flag"] = True
        data.loc[data.index[~data["trial-arm"]][:20], "flag"] = False
    elif case == "clusters":
        model["patient_cluster"] = "subject_key"
        data.loc[data["flag"], "subject_key"] %= 7
    elif case == "spline_tail":
        model.update(rcs="score", patient_cluster="subject_key")
        data.loc[data["score"].le(data["score"].quantile(0.1)), "subject_key"] %= 7
    else:
        model["rcs"] = "score"
        data.drop(data.index, inplace=True)
    _refused(_run(cohort, "logistic", model), ctx, "method_small_cell")


@pytest.mark.parametrize(
    "case",
    [
        "blank",
        "missing",
        "bool",
        "time",
        "infinite",
        "dtype",
        "knots",
        "nonbinary",
        "duplicate",
        "overlap",
        "order",
        "file",
        "corrupt",
    ],
)
def test_invalid_inputs_fail_before_artifacts(cohort, case):
    data, ctx = cohort
    model = {
        "outcome": "flag",
        "covariates": ["trial-arm", "score"],
        "patient_cluster": "subject_key",
    }
    code = "method_failed"
    if case in {"blank", "missing", "bool", "time", "infinite"}:
        data["subject_key"] = {
            "blank": " ",
            "missing": np.nan,
            "bool": False,
            "time": pd.Timestamp("2001-01-01"),
            "infinite": np.inf,
        }[case]
    elif case == "dtype":
        data["score"] = pd.Timestamp("2001-01-01")
    elif case == "knots":
        model["rcs"] = "trial-arm"
    elif case == "nonbinary":
        model["marginal_exposure"] = "score"
    elif case == "duplicate":
        model["covariates"].append(" score ")
    elif case == "overlap":
        model["patient_cluster"] = "score"
    elif case == "order":
        model.update(risk_set="landmark", landmark_hours=4)
        code = "method_risk_set_mismatch"
    if case in {"file", "corrupt"}:
        rel = "tables/broken.parquet"
        if case == "corrupt":
            (ctx.workspace / rel).write_bytes(b"incomplete")
        payload = dispatch(
            "pe_methods_logistic", {"table_path": rel, "model": model}, ctx
        )
    else:
        payload = _run(cohort, "logistic", model)
    _refused(payload, ctx, code)


@pytest.mark.parametrize(
    "fields",
    [
        {"rcs": " "},
        {"rcs": "absent"},
        {"marginal_exposure": "absent"},
        {"rcs": "score", "marginal_exposure": "score"},
        {"patient_cluster": False},
        {"rcs_knots": 3},
        {"covariates": None},
        {"outcome": None},
    ],
)
def test_invalid_options_rejected_before_read(cohort, fields):
    _, ctx = cohort
    model = {"outcome": "flag", "covariates": ["score"], **fields}
    payload = dispatch(
        "pe_methods_logistic",
        {"table_path": "tables/absent.parquet", "model": model},
        ctx,
    )
    _refused(payload, ctx, "pe_invalid_arguments")
