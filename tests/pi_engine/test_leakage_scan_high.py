from easyicu.pi_engine.leakage_scan import LeakageFinding, scan_analysis_code


def test_derived_outcome_column():
    code = (
        'df["synth_proxy"] = df["synth_target"] * weight\n'
        'X = df[["synth_proxy"]]\n'
        "model.fit(X, y)"
    )
    spec = {"outcomes": [" SYNTH_TARGET ", "other_target"]}
    assert scan_analysis_code(code, spec=spec) == (
        LeakageFinding("outcome_predictor_leakage", 3),
    )
    first, _, _ = code.splitlines()
    for control in (
        'df = df.rename(columns={"risk-score": "risk score"})\nmodel.fit(df[["risk score"]], y)',
        f'{first}\ndf["synth_proxy"] = df["signal"]\nmodel.fit(df[["synth_proxy"]], y)',
        f'{first}\nmodel.fit(other[["synth_proxy"]], y)',
    ):
        assert scan_analysis_code(control, spec=spec) == ()


def test_split_callable_assignment():
    alias = (
        "from sklearn.model_selection import train_test_split\n"
        "splitter = train_test_split\n"
    )
    code = alias + "scaler.fit(X)\nsplitter(X, y)"
    assert scan_analysis_code(code) == (LeakageFinding("pre_split_fit", 3, "scaler"),)
    for tail in (
        "splitter = mock_split\nscaler.fit(X)\nsplitter(X, y)",
        "X_tr, X_te = splitter(X)\nscaler.fit(X_tr)",
    ):
        assert scan_analysis_code(alias + tail) == ()


def test_separate_fit_transform_before_cv_with_unrelated_split():
    code = (
        "train_test_split(other, labels)\n"
        "scaler.fit(X)\n"
        "Z = scaler.transform(X)\n"
        "cross_val_score(model, Z, y)"
    )
    assert scan_analysis_code(code) == (LeakageFinding("pre_split_fit", 2, "scaler"),)
    for control in (
        code.replace("scaler.transform(X)", "other_scaler.transform(X)"),
        code.replace("scaler.transform(X)", "scaler.transform(other)"),
        "cross_val_score(make_pipeline(scaler, model), X, y)",
    ):
        assert scan_analysis_code(control) == ()
