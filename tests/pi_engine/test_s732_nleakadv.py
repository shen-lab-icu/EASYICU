"""S2982 advisory-closure tests for pi_engine.leakage_scan (EXIT row #55)."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from easyicu.pi_engine import leakage_advisory, leakage_scan, tools_results
from easyicu.pi_engine.contracts import EngineConfig, ResultsDocument, ToolContext
from easyicu.pi_engine.leakage_scan import LeakageFinding, scan_analysis_code
from easyicu.pi_engine.registry import dispatch
from easyicu.research_agent.reporting.pdf_render import PDFRenderResult

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = _REPO_ROOT / "src" / "easyicu"
_ADVISORY_PHRASE = "advisory screen; does not guarantee absence of leakage"


def _find_prod_scanner_callers(root: Path) -> list[tuple[str, int, str]]:
    """Return every production reference to leakage_scan outside itself."""
    hits: list[tuple[str, int, str]] = []
    targets = {"leakage_scan", "scan_analysis_code", "LeakageFinding"}
    for path in sorted(root.rglob("*.py")):
        if path.name == "leakage_scan.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        rel = path.relative_to(_REPO_ROOT).as_posix()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if "leakage_scan" in alias.name:
                        hits.append((rel, node.lineno, f"import {alias.name}"))
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                names = [a.name for a in node.names]
                if "leakage_scan" in mod or any(n in targets for n in names):
                    hits.append(
                        (rel, node.lineno, f"from {mod} import {','.join(names)}")
                    )
            elif isinstance(node, ast.Name) and node.id in targets:
                hits.append((rel, node.lineno, f"name:{node.id}"))
            elif isinstance(node, ast.Attribute) and node.attr in targets:
                hits.append((rel, node.lineno, f"attr:.{node.attr}"))
    return hits


def test_scanner_never_blocks_and_has_no_blocking_callers() -> None:
    """S2982 #1 / X24: scanner is purely advisory with exact allow-listed caller only."""
    callers = _find_prod_scanner_callers(_SRC_ROOT)
    assert callers and {rel for rel, _, _ in callers} == {
        "src/easyicu/pi_engine/leakage_advisory.py"
    }, f"Unexpected production leakage_scan callers: {callers}"
    adv_refs = [
        p.relative_to(_REPO_ROOT).as_posix()
        for p in sorted(_SRC_ROOT.rglob("*.py"))
        if p.name != "leakage_advisory.py"
        and "leakage_advisory" in p.read_text("utf-8")
    ]
    assert adv_refs == ["src/easyicu/pi_engine/tools_results.py"]

    res = scan_analysis_code("scaler.fit(X)\ntrain_test_split(X, y)")
    assert isinstance(res, tuple) and all(isinstance(f, LeakageFinding) for f in res)
    assert not any(hasattr(f, "blocking") or hasattr(f, "status") for f in res)
    assert scan_analysis_code("def broken(:\n  pass") == ()
    assert scan_analysis_code(None) == ()  # type: ignore[arg-type]

    doc = (leakage_scan.__doc__ or "").casefold()
    assert _ADVISORY_PHRASE in doc
    assert "never blocks" in doc


@pytest.mark.parametrize(
    ("name", "code", "kwargs"),
    [
        (
            "inplace_split_rebind",
            "X, T, y, U = train_test_split(X, y)\nmodel.fit(X, y)",
            {},
        ),
        (
            "unrelated_fit_before_split",
            "model.fit(independent, labels)\ntrain_test_split(X, y)",
            {},
        ),
        (
            "unrelated_calibration_fit_before_split",
            "estimator.fit(calibration_features, calibration_labels)\ntrain_test_split(X, y)",
            {},
        ),
        (
            "cv_pipeline_custom_transformer_class",
            "class Scaler:\n"
            " def fit(self, X, y=None):\n"
            "  self.internal.fit(X)\n"
            "pipe = sklearn.pipeline.Pipeline([('scale', Scaler()), ('model', model)])\n"
            "cross_val_score(pipe, X, y)",
            {},
        ),
        (
            "cv_custom_transformer_func_body",
            "class T:\n"
            "    def fit(self, X, y=None):\n"
            "        self.s.fit(X)\n"
            "        return self\n"
            "cross_val_score(T(), X, y)",
            {},
        ),
        (
            "separate_function_fit_and_split",
            "def fit_stage():\n    model.fit(X, y)\ndef split_stage():\n    train_test_split(X, y)",
            {},
        ),
        (
            "smf_logit_before_cross_val_score",
            'df["bmi_z"] = (df["bmi"] - df["bmi"].mean()) / df["bmi"].std()\n'
            'fit = smf.logit("synth_target ~ age + bmi_z", data=df).fit()\n'
            "pipe = make_pipeline(StandardScaler(), LogisticRegression())\n"
            'scores = cross_val_score(pipe, df[["age", "bmi_z"]], df["synth_target"], cv=5)\n'
            'pipe.fit(df[["age", "bmi_z"]], df["synth_target"])\n',
            {"outcome_columns": ("synth_target",)},
        ),
        (
            "rebind_kfold_class_name",
            "from sklearn.model_selection import KFold\n"
            "KFold = Tokenizer\n"
            "cv = KFold(5)\n"
            "scaler.fit(X)\n"
            "cv.split(X)",
            {},
        ),
    ],
)
def test_fp_controls_yield_zero_advisories(
    name: str, code: str, kwargs: dict[str, object]
) -> None:
    """S2982 #2: FP controls (6/91 replay probes, smf.logit before CV, KFold rebind) yield ()."""
    assert scan_analysis_code(code, **kwargs) == (), name  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("name", "code", "kwargs"),
    [
        (
            "post_split_baseline_then_cv",
            "X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=0)\n"
            "baseline = LogisticRegression()\n"
            "baseline.fit(X_tr, y_tr)\n"
            "cv_scores = cross_val_score(RandomForestClassifier(), X_tr, y_tr, cv=5)\n",
            {"outcome_columns": ("synth_target",)},
        ),
        (
            "bool_row_mask_outcome",
            'mask = df["synth_target"] >= 0\n'
            "X = df[mask]\n"
            'y = X["synth_target"]\n'
            'X_clean = X.drop(columns=["synth_target"])\n'
            "model.fit(X_clean, y)\n",
            {"outcome_columns": ("synth_target",)},
        ),
        (
            "bool_row_mask_id",
            'mask = df["stay_id"] > 0\n'
            "X = df[mask]\n"
            'X_feat = X[["age", "hr"]]\n'
            "model.fit(X_feat, y)\n",
            {"outcome_columns": ("synth_target",)},
        ),
        (
            "reindex_outcome_index",
            'y = df["synth_target"]\nX = df[["age", "hr"]].reindex(y.index)\nmodel.fit(X, y)\n',
            {"outcome_columns": ("synth_target",)},
        ),
        (
            "groupby_id_index",
            'X = df[["age", "hr"]].groupby(df["stay_id"]).mean()\nmodel.fit(X, y)\n',
            {"outcome_columns": ("synth_target",)},
        ),
        (
            "standard_pipeline_script",
            'merged = cohort.merge(labs, on="stay_id")\n'
            'X = merged.drop(columns=["stay_id", "synth_target"])\n'
            'y = merged["synth_target"]\n'
            "X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2)\n"
            "scaler = StandardScaler()\n"
            "X_tr_s = scaler.fit_transform(X_tr)\n"
            "X_te_s = scaler.transform(X_te)\n"
            "clf = LogisticRegression()\n"
            "clf.fit(X_tr_s, y_tr)\n",
            {"outcome_columns": ("synth_target",)},
        ),
        (
            "gridsearch_then_cv",
            "X_tr, X_te, y_tr, y_te = train_test_split(X, y)\n"
            "gs = GridSearchCV(pipe, grid, cv=5)\n"
            "gs.fit(X_tr, y_tr)\n"
            "scores = cross_val_score(gs.best_estimator_, X_tr, y_tr, cv=5)\n",
            {"outcome_columns": ("synth_target",)},
        ),
        (
            "kfold_post_split_fold_fit",
            "kf = KFold(n_splits=5)\n"
            "for tr, te in kf.split(X, y):\n"
            "    X_tr = scaler.fit_transform(X[tr])\n"
            "    model.fit(X_tr, y[tr])\n",
            {"outcome_columns": ("synth_target",)},
        ),
    ],
)
def test_base_clean_controls_yield_zero_advisories(
    name: str, code: str, kwargs: dict[str, object]
) -> None:
    """S2982 #2: base-clean analysis scripts remain completely free of advisories."""
    assert scan_analysis_code(code, **kwargs) == (), name  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("name", "code", "kwargs", "expected_code"),
    [
        (
            "fit_before_split_full_frame",
            'X_s = scaler.fit_transform(df[["age", "hr"]])\n'
            "X_tr, X_te, y_tr, y_te = train_test_split(X_s, y)\n"
            "model.fit(X_tr, y_tr)",
            {},
            "pre_split_fit",
        ),
        (
            "outcome_in_predictors",
            'model.fit(df[["synth_target", "age"]], y)',
            {"outcome_columns": ("synth_target",)},
            "outcome_predictor_leakage",
        ),
        (
            "cv_after_full_data_scaling",
            "X_s = StandardScaler().fit_transform(X)\ncross_val_score(model, X_s, y)",
            {},
            "pre_split_fit",
        ),
        (
            "cv_after_separate_fit_transform",
            "scaler.fit(X)\nZ = scaler.transform(X)\ncross_val_score(model, Z, y)",
            {},
            "pre_split_fit",
        ),
        (
            "same_function_fit_before_split",
            "def train_eval(X, y):\n    scaler.fit(X)\n    return train_test_split(X, y)",
            {},
            "pre_split_fit",
        ),
        (
            "identifier_in_predictors",
            'model.fit(df[["subject_id", "age"]], y)',
            {},
            "identifier_feature_leakage",
        ),
    ],
)
def test_canonical_true_positive_leaks_still_reported(
    name: str, code: str, kwargs: dict[str, object], expected_code: str
) -> None:
    """S2982 #2: canonical true-positive leakage patterns remain reported."""
    findings = scan_analysis_code(code, **kwargs)  # type: ignore[arg-type]
    assert any(f.code == expected_code for f in findings), (name, findings)


def test_fn_limits_and_advisory_wording_in_docstring_and_docs() -> None:
    """S2982 #3a/#3b/#4: docstring and user docs disclose advisory status and FN limits."""
    doc_mod = (leakage_scan.__doc__ or "").casefold()
    docs_checks = (
        (_REPO_ROOT / "docs" / "pi_engine_checks.md")
        .read_text(encoding="utf-8")
        .casefold()
    )
    docs_arch = (
        (_REPO_ROOT / "docs" / "pi_copilot_integration_architecture.md")
        .read_text(encoding="utf-8")
        .casefold()
    )

    for label, text in (
        ("module_docstring", doc_mod),
        ("docs/pi_engine_checks.md", docs_checks),
        ("docs/pi_copilot_integration_architecture.md", docs_arch),
    ):
        assert _ADVISORY_PHRASE in text, label

    for label, text in (
        ("module_docstring", doc_mod),
        ("docs/pi_engine_checks.md", docs_checks),
    ):
        for token in (
            "h1",
            "h2",
            "h3",
            "alias",
            "partial",
            "lambda",
            "inter-procedural",
            "dynamic",
        ):
            assert token in text, (label, token)


def test_methods_disclosure_in_tools_results(tmp_path: Path) -> None:
    """S2982 #3c/#4: manuscript Methods disclosure states advisory status and FN limits."""
    ctx = ToolContext(
        session_id="sess-nleakadv",
        run_id="run-nleakadv",
        workspace=tmp_path,
        source={"database": "synth"},
        config=EngineConfig(),
        guard_log=tmp_path / "guard.log",
    )
    doc = ResultsDocument(
        question="Synthetic disclosure check",
        database="synth",
        cohort_flow=[],
        definitions=[],
        estimates=[],
    )
    methods_md = tools_results._recorded_methods(
        doc, ctx, {"analysis_status": "completed", "primary_endpoints": []}
    )
    low = methods_md.casefold()
    assert _ADVISORY_PHRASE in low
    for token in ("partial", "lambda", "inter-procedural", "dynamic"):
        assert token in low, token


def test_advisory_leakage_screen_never_blocks(tmp_path: Path, monkeypatch) -> None:
    """X24: leaky script adds advisory comment; manuscript, review, export stay ok."""

    def _render(*, tex_path: Path) -> PDFRenderResult:
        pdf = tex_path.with_suffix(".pdf")
        pdf.write_bytes(b"%PDF-1.4\n")
        return PDFRenderResult(pdf, None, None, "synthetic", True, [])

    monkeypatch.setattr(tools_results, "render_pdf_for_run", _render)
    ctx = ToolContext("s", "r", tmp_path, {}, EngineConfig(engine="pi"), tmp_path / "g")
    est = dict(id="p", label="E", measure="mean_difference", estimate=0.4, n=40)
    est.update(p_value=0.04, method="linear")
    defs = [{"role": "outcome", "key": "synth_target"}]
    rec = dict(question="X24", database="synthetic", definitions=defs, estimates=[est])
    assert dispatch("pe_results_record", rec, ctx)["status"] == "ok"
    p = "We checked the synthetic results against aggregate estimates. " * 3
    ab = "".join(f"**{k}:** {p}\n\n" for k in ("Background", "Methods", "Results"))
    ab += f"**Conclusions:** {p}\n\n"
    ks = "introduction methods results discussion limitations conclusion".split()
    secs = {"title": "Synthetic X24", "abstract": ab, **dict.fromkeys(ks, p)}
    man = {"sections": secs, "citation_keys": ["strobe_2007"]}
    cw = dispatch("pe_results_write_manuscript", man, ctx)
    ce = dispatch("pe_export_package", {}, ctx)
    assert (cw["status"], ce["status"]) == ("ok", "ok")
    rev_path = tmp_path / "receipts/advisory_review.json"
    cr = json.loads(rev_path.read_bytes())
    assert "leakage_screen" not in json.dumps(cr)
    sb = tmp_path / "code/sandbox-0123456789abcdef0123456789abcdef"
    sb.mkdir(parents=True)
    src = 'scaler.fit(X)\ntrain_test_split(X, y)\nmodel.fit(df[["stay_id", "synth_target"]], y)\n'
    (sb / "analysis.py").write_text(src, encoding="utf-8")
    lw = dispatch("pe_results_write_manuscript", man, ctx)
    le = dispatch("pe_export_package", {}, ctx)
    assert (lw["status"], le["status"]) == (cw["status"], ce["status"]) == ("ok", "ok")
    assert lw["data"]["analysis_status"] == cw["data"]["analysis_status"]
    rep = json.loads(rev_path.read_bytes())
    meth = next(c for c in rep["critiques"] if c["reviewer"] == "methodologist")
    leak = next(c for c in meth["comments"] if c["topic"] == "leakage_screen")
    assert rep["advisory_only"] is True and leak["severity"] == "info"
    assert leak["evidence_refs"] == ["code/"] and _ADVISORY_PHRASE in leak["message"]
    expected = "pre_split_fit outcome_predictor_leakage identifier_feature_leakage"
    assert all(code in leak["message"] for code in expected.split())
    rev = dispatch("pe_validators_manuscript_completeness", {"strategy": "review"}, ctx)
    assert (rev["status"], rev["guard"]) == ("ok", "passed")
    assert (
        "leakage_screen"
        in rev["data"]["advisory_review"]["critiques"]["methodologist"]["comments"]
    )


def test_advisory_leakage_screen_clean_empty_broken_and_unsafe(tmp_path: Path) -> None:
    """X24: clean, None, empty, broken, corrupt, symlink, hardlink inputs yield None."""
    msg = leakage_advisory.leakage_advisory_message
    ctx = ToolContext("s", "r", tmp_path, {}, EngineConfig(engine="pi"), tmp_path / "g")
    assert msg(None) is None and msg(ctx, None, "bad") is None
    code = tmp_path / "code"
    (code / ".state").mkdir(parents=True)
    leaky = "scaler.fit(X)\ntrain_test_split(X, y)\n"
    (code / "analysis.py").write_text("x = 1\n", encoding="utf-8")
    (code / "empty.py").write_text("", encoding="utf-8")
    (code / "broken.py").write_text("def broken(:\n", encoding="utf-8")
    (code / "pe_tool_replay.py").write_text(leaky, encoding="utf-8")
    (code / ".state/skip.py").write_text(leaky, encoding="utf-8")
    (code / "bad_utf8.py").write_bytes(b"\xff\xfe\x00")
    ext = tmp_path / "ext.py"
    ext.write_text(leaky, encoding="utf-8")
    (code / "sym.py").symlink_to(ext)
    (code / "hard.py").hardlink_to(ext)
    assert msg(ctx, None, None) is None
