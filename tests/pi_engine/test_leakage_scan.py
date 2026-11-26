"""Synthetic tests for advisory AST leakage scanner (row #55)."""

from __future__ import annotations

from easyicu.pi_engine.leakage_scan import LeakageFinding, scan_analysis_code


def test_pre_split_fit_before_train_test_split_and_cv() -> None:
    code = "\n".join(
        [
            "X_scaled = scaler.fit_transform(X)",
            "X_tr, X_te, y_tr, y_te = train_test_split(X_scaled, y)",
            "model.fit(X_tr, y_tr)",
        ]
    )
    findings = scan_analysis_code(code)
    assert findings == (LeakageFinding("pre_split_fit", 1, "scaler"),)

    cv_code = "\n".join(
        [
            "X_imp = SimpleImputer().fit_transform(X)",
            "kf = KFold(n_splits=5)",
            "for tr, te in kf.split(X_imp, y):",
            "    model.fit(X_imp[tr], y[tr])",
        ]
    )
    assert scan_analysis_code(cv_code) == (
        LeakageFinding("pre_split_fit", 1, "SimpleImputer"),
    )


def test_fit_on_unsplit_matrix_after_split_flagged() -> None:
    code = "\n".join(
        [
            "X_tr, X_te, y_tr, y_te = train_test_split(X, y)",
            "scaler.fit_transform(X)",
        ]
    )
    assert scan_analysis_code(code) == (LeakageFinding("pre_split_fit", 2, "scaler"),)


def test_clean_post_split_and_non_split_code_has_no_pre_split_findings() -> None:
    clean_split = "\n".join(
        [
            "X_tr, X_te, y_tr, y_te = train_test_split(X, y)",
            "X_tr = scaler.fit_transform(X_tr)",
            "model.fit(X_tr, y_tr)",
        ]
    )
    assert scan_analysis_code(clean_split) == ()

    clean_no_split = "\n".join(
        [
            'tokens = raw_label.split(",")',
            "model.fit(X, y)",
        ]
    )
    assert scan_analysis_code(clean_no_split) == ()


def test_identifier_feature_leakage_detected_and_non_feature_uses_ignored() -> None:
    code = "\n".join(
        [
            'features = ["feat_a", "stay_id"]',
            'X = df[["feat_b", "subject", "stay"]]',
            'X_loc = df.loc[:, ["feat_a", "hadm_id"]]',
            'cols = ["feat_c", "entity_id"]',
            "model.fit(df[cols], y)",
            'smf.logit("y_bin ~ feat_a + record_id", data=df)',
        ]
    )
    findings = scan_analysis_code(code)
    got = {(f.code, f.line, f.symbol) for f in findings}
    assert got == {
        ("identifier_feature_leakage", 1, None),
        ("identifier_feature_leakage", 2, None),
        ("identifier_feature_leakage", 3, None),
        ("identifier_feature_leakage", 5, None),
        ("identifier_feature_leakage", 6, None),
    }

    clean = "\n".join(
        [
            'merged = df.merge(other, on="stay_id")',
            'grouped = merged.groupby("subject").mean()',
            'X = merged.drop(columns=["stay_id", "subject"])',
            'features = ["valid", "fluid", "feat_a"]',
        ]
    )
    assert scan_analysis_code(clean) == ()


def test_outcome_and_post_outcome_predictor_leakage_from_spec() -> None:
    spec = {
        "outcome": "synth_event",
        "post_outcome_columns": ["post_score"],
        "definitions": [{"role": "outcome", "key": "alt_target"}],
    }
    code = "\n".join(
        [
            'y = df["synth_event"]',
            'X = df[["feat_a", "synth_event", "post_score"]]',
            'smf.ols("alt_target ~ feat_a + alt_target", data=df)',
        ]
    )
    findings = scan_analysis_code(code, spec=spec)
    got = {(f.code, f.line, f.symbol) for f in findings}
    assert got == {
        ("outcome_predictor_leakage", 2, None),
        ("outcome_predictor_leakage", 3, None),
    }

    clean_formula = 'smf.ols("synth_event ~ feat_a + feat_b", data=df)'
    assert scan_analysis_code(clean_formula, spec=spec) == ()


def test_advisory_safety_syntax_error_and_short_identifier_only() -> None:
    assert scan_analysis_code("def broken(:\n  pass") == ()
    assert scan_analysis_code("") == ()

    long_outcome = "outcome with spaces and secret_payload_value"
    code = f'features = ["{long_outcome}"]'
    findings = scan_analysis_code(code, outcome_columns=[long_outcome])
    assert findings == (LeakageFinding("outcome_predictor_leakage", 1, None),)

    ident_code = 'X = df[["secret_outcome"]]\nsmf.ols("y ~ secret_outcome", data=df)'
    assert scan_analysis_code(ident_code, outcome_columns=["secret_outcome"]) == (
        LeakageFinding("outcome_predictor_leakage", 1, None),
        LeakageFinding("outcome_predictor_leakage", 2, None),
    )


def test_never_raises_on_deep_recursion_and_malformed_metadata() -> None:
    assert scan_analysis_code("1+" * 2000 + "1") == ()
    assert scan_analysis_code("(" * 2000 + "1" + ")" * 2000) == ()
    assert scan_analysis_code("x = 1\x00") == ()
    assert scan_analysis_code("model.fit(X, y)", spec={"outcome": True}) == ()
    assert scan_analysis_code("model.fit(X, y)", spec={"definitions": True}) == ()
    assert scan_analysis_code("model.fit(X, y)", outcome_columns=True) == ()  # type: ignore[arg-type]


def test_split_import_aliases_and_nested_cv_fit_flagged() -> None:
    alias_split = (
        "from sklearn.model_selection import train_test_split as tts\n"
        "X_s = scaler.fit_transform(X)\nX_tr, X_te, y_tr, y_te = tts(X_s, y)"
    )
    assert scan_analysis_code(alias_split) == (LeakageFinding("pre_split_fit", 2, "scaler"),)
    alias_cv = (
        "from sklearn.model_selection import cross_val_score as cvs\n"
        "X_s = scaler.fit_transform(X)\ncvs(model, X_s, y)"
    )
    assert scan_analysis_code(alias_cv) == (LeakageFinding("pre_split_fit", 2, "scaler"),)
    inline_cv = "cross_val_score(model, scaler.fit_transform(X), y)"
    assert scan_analysis_code(inline_cv) == (LeakageFinding("pre_split_fit", 1, "scaler"),)


def test_fit_kwargs_aliases_chains_and_drop_subtraction() -> None:
    assert scan_analysis_code('model.fit(X=df[["subject_id"]], y=y)') == (
        LeakageFinding("identifier_feature_leakage", 1, None),
    )
    assert scan_analysis_code('sub = df[["subject_id"]]\nmodel.fit(sub, y)') == (
        LeakageFinding("identifier_feature_leakage", 2, None),
    )
    assert scan_analysis_code('model.fit(df[["subject_id", "feat"]].fillna(0), y)') == (
        LeakageFinding("identifier_feature_leakage", 1, None),
    )
    keep_id = 'model.fit(df[["subject_id", "signal"]].drop(columns=["signal"]), y)'
    assert scan_analysis_code(keep_id) == (LeakageFinding("identifier_feature_leakage", 1, None),)
    drop_id = 'model.fit(df[["subject_id", "signal"]].drop(columns=["subject_id"]), y)'
    assert scan_analysis_code(drop_id) == ()
    drop_then = 'model.fit(df.drop(columns=["subject_id"])[["synth_event", "feat"]], y)'
    assert scan_analysis_code(drop_then, outcome_columns=["synth_event"]) == (
        LeakageFinding("outcome_predictor_leakage", 1, None),
    )
