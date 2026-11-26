"""Synthetic tests for advisory AST leakage scanner (row #55)."""

from __future__ import annotations

from easyicu.pi_engine.leakage_scan import LeakageFinding, scan_analysis_code


def test_pre_split_fit_before_train_test_split_and_cv() -> None:
    code = (
        "X_scaled = scaler.fit_transform(X)\n"
        "X_tr, X_te, y_tr, y_te = train_test_split(X_scaled, y)\n"
        "model.fit(X_tr, y_tr)"
    )
    assert scan_analysis_code(code) == (LeakageFinding("pre_split_fit", 1, "scaler"),)

    cv_code = (
        "X_imp = SimpleImputer().fit_transform(X)\n"
        "kf = KFold(n_splits=5)\n"
        "for tr, te in kf.split(X_imp, y):\n"
        "    model.fit(X_imp[tr], y[tr])"
    )
    assert scan_analysis_code(cv_code) == (
        LeakageFinding("pre_split_fit", 1, "SimpleImputer"),
    )


def test_fit_on_unsplit_matrix_after_split_flagged() -> None:
    code = "X_tr, X_te, y_tr, y_te = train_test_split(X, y)\nscaler.fit_transform(X)"
    assert scan_analysis_code(code) == (LeakageFinding("pre_split_fit", 2, "scaler"),)


def test_clean_post_split_and_non_split_code_has_no_pre_split_findings() -> None:
    clean_split = (
        "X_tr, X_te, y_tr, y_te = train_test_split(X, y)\n"
        "X_tr = scaler.fit_transform(X_tr)\n"
        "model.fit(X_tr, y_tr)"
    )
    assert scan_analysis_code(clean_split) == ()
    assert scan_analysis_code('tokens = raw_label.split(",")\nmodel.fit(X, y)') == ()


def test_identifier_feature_leakage_detected_and_non_feature_uses_ignored() -> None:
    code = (
        'features = ["feat_a", "stay_id"]\n'
        'X = df[["feat_b", "subject", "stay"]]\n'
        'X_loc = df.loc[:, ["feat_a", "hadm_id"]]\n'
        'cols = ["feat_c", "entity_id"]\n'
        "model.fit(df[cols], y)\n"
        'smf.logit("y_bin ~ feat_a + record_id", data=df)'
    )
    got = {(f.code, f.line, f.symbol) for f in scan_analysis_code(code)}
    assert got == {
        ("identifier_feature_leakage", 2, None),
        ("identifier_feature_leakage", 3, None),
        ("identifier_feature_leakage", 5, None),
        ("identifier_feature_leakage", 6, None),
    }

    clean = (
        'merged = df.merge(other, on="stay_id")\n'
        'grouped = merged.groupby("subject").mean()\n'
        'X = merged.drop(columns=["stay_id", "subject"])\n'
        'features = ["valid", "fluid", "feat_a"]'
    )
    assert scan_analysis_code(clean) == ()


def test_outcome_and_post_outcome_predictor_leakage_from_spec() -> None:
    spec = {
        "outcome": "synth_event",
        "post_outcome_columns": ["post_score"],
        "definitions": [{"role": "outcome", "key": "alt_target"}],
    }
    code = (
        'y = df["synth_event"]\n'
        'X = df[["feat_a", "synth_event", "post_score"]]\n'
        'smf.ols("alt_target ~ feat_a + alt_target", data=df)'
    )
    got = {(f.code, f.line, f.symbol) for f in scan_analysis_code(code, spec=spec)}
    assert got == {
        ("outcome_predictor_leakage", 2, None),
        ("outcome_predictor_leakage", 3, None),
    }
    assert scan_analysis_code('smf.ols("synth_event ~ feat_a + feat_b", data=df)', spec=spec) == ()


def test_advisory_safety_syntax_error_and_short_identifier_only() -> None:
    assert scan_analysis_code("def broken(:\n  pass") == ()
    assert scan_analysis_code("") == ()
    long_outcome = "outcome with spaces and secret_payload_value"
    assert scan_analysis_code(f'X = df[["{long_outcome}"]]', outcome_columns=[long_outcome]) == (
        LeakageFinding("outcome_predictor_leakage", 1, None),
    )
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


def test_unused_feature_list_and_incidental_tilde_ignored() -> None:
    assert scan_analysis_code('features = ["subject_id"]') == ()
    assert scan_analysis_code('note = "summary ~ subject_id"') == ()
    used = 'features = ["subject_id"]\nmodel.fit(df[features], y)'
    assert scan_analysis_code(used) == (LeakageFinding("identifier_feature_leakage", 2, None),)


def test_cv_predictors_from_feature_list():
    code = 'features = ["subject_id"]\ncross_val_score(model, df[features], y)'
    for call in ("cross_val_score", "cross_validate"):
        assert scan_analysis_code(code.replace("cross_val_score", call)) == (
            LeakageFinding("identifier_feature_leakage", 2),
        )


def test_positional_formula_apis_ignore_unrelated_data_keyword():
    assert scan_analysis_code('smf.quantreg("y ~ subject_id", frame)') == (
        LeakageFinding("identifier_feature_leakage", 1),
    )
    assert scan_analysis_code('log_note("y ~ subject_id", data=meta)') == ()


def test_explicit_outcome_mapping_and_failing_iterator():
    code = 'model.fit(df[["synthetic_outcome"]], y)\nmodel.fit(df[["post_score"]], y)'
    assert scan_analysis_code(
        code, outcome_columns={"synthetic_outcome": {}}, post_outcome_columns={"post_score": {}}
    ) == tuple(LeakageFinding("outcome_predictor_leakage", line) for line in (1, 2))

    def broken_iter():
        raise RuntimeError
        yield

    assert scan_analysis_code("model.fit(X, y)", outcome_columns=broken_iter()) == ()


def test_drop_uses_exact_column_labels_and_column_axis():
    fit = 'model.fit(df[["subject_id", "SUBJECT_ID"]].drop(columns=["SUBJECT_ID"]), y)'
    assert scan_analysis_code(fit) == (LeakageFinding("identifier_feature_leakage", 1),)
    for axis in ("1", '"columns"'):
        assert scan_analysis_code(f'model.fit(df[["subject_id", "signal"]].drop(["subject_id"], axis={axis}), y)') == ()


def test_predicate_filters_do_not_select_the_predicate_column():
    code = 'df = df[df["synth_event"].notna()]\nX = df.drop(columns=["stay_id"])'
    assert scan_analysis_code(code, outcome_columns=["synth_event"]) == ()
    code = 'model.fit(X[df["stay_id"].isin(train_ids)], y[df["stay_id"].isin(train_ids)])'
    assert scan_analysis_code(code) == ()


def test_fold_comprehension_and_unrelated_split_method():
    code = "kf = KFold(n_splits=5)\n[model.fit(X[tr], y[tr]).score(X[te], y[te]) for tr, te in kf.split(X, y)]"
    assert scan_analysis_code(code) == ()
    assert scan_analysis_code("customSplit = Tokenizer()\nscaler.fit(X)\ncustomSplit.split(tokens)") == ()
    code = "a, b = train_test_split(A)\ntransformed = scaler.fit_transform(X)\ncross_val_score(model, transformed, y)"
    assert scan_analysis_code(code) == (LeakageFinding("pre_split_fit", 2, "scaler"),)
