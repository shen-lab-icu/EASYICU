import pytest

from easyicu.pi_engine.leakage_scan import LeakageFinding, scan_analysis_code


def test_outcome_frame_rebinding_and_literals():
    proxy = 'df["synth_proxy"]=df["synth_target"]*weight'
    for prep, column in (
        (proxy + "\ndf=clean_df", "synth_proxy"),
        ('df["meta"]="synth_target"+"_note"', "meta"),
        ('df["meta"]=["synth_target"]', "meta"),
        ('label="synth_target"\ndf["meta"]=[label]', "meta"),
    ):
        code = f'{prep}\nmodel.fit(df[["{column}"]],y)'
        assert scan_analysis_code(code, outcome_columns=["synth_target"]) == ()
    code = 'source=df["synth_target"]\ndf["meta"]=source\nmodel.fit(df[["meta"]],y)'
    assert scan_analysis_code(code, outcome_columns=["synth_target"]) == (
        LeakageFinding("outcome_predictor_leakage", 3),
    )


def test_callable_alias_scope():
    for code in (
        "def f(): splitter=train_test_split\ndef g(splitter):\n scaler.fit(X)\n splitter(X,y)",
        "splitter=train_test_split\ndef splitter(X,y): return X,y\nscaler.fit(X)\nsplitter(X,y)",
        "splitter=train_test_split\ndef g(splitter):\n scaler.fit(X)\n splitter(X,y)",
    ):
        assert scan_analysis_code(code) == ()
    code = "def f(): train_test_split=helper\ndef g():\n scaler.fit(X)\n train_test_split(X,y)"
    assert scan_analysis_code(code) == (LeakageFinding("pre_split_fit", 3, "scaler"),)
    for ctor in ("KFold", "StratifiedKFold"):
        code = f"Splitter={ctor}\nscaler.fit(X)\nlist(Splitter(5).split(X))"
        assert scan_analysis_code(code) == (
            LeakageFinding("pre_split_fit", 2, "scaler"),
        )
    for binding in (
        "a=train_test_split\nb=a",
        "b: Callable=train_test_split",
        "b=train_test_split\nf=lambda b: b",
    ):
        code = f"scaler.fit(X)\n{binding}\nb(X,y)"
        assert scan_analysis_code(code) == (
            LeakageFinding("pre_split_fit", 1, "scaler"),
        )


def test_cv_attribute_and_rebound_names():
    prep = "scaler.fit(X)\nZ=scaler.transform(X)\n"
    for update, matrix in (
        ("", "other_obj.Z"),
        ("W=other_obj.Z\n", "W"),
        ("Z,Z_te=train_test_split(X_new)\n", "Z"),
    ):
        assert (
            scan_analysis_code(f"{prep}{update}cross_val_score(model,{matrix},y)") == ()
        )


@pytest.mark.parametrize(
    "prep,matrix,fit_lines",
    [
        ("Z=scaler.fit_transform(X)\nZ_df=pd.DataFrame(Z)", "Z_df", [1]),
        ("X1=imputer.fit_transform(X)\nX2=scaler.fit_transform(X1)", "X2", [1, 2]),
        ("scaler=StandardScaler().fit(X)\nZ=scaler.transform(X)", "Z", [1]),
        ("scaler.fit(X)\nZ=scaler.transform(X)\nZ_df=pd.DataFrame(Z)", "Z_df", [1]),
        ("df[cols]=scaler.fit_transform(df[cols])", "df[cols]", [1]),
        ("df[cols]=scaler.fit_transform(df[cols])", "df[clean_cols]", []),
        ("df[cols]=scaler.fit_transform(df[cols])\ndf[cols]=clean", "df[cols]", []),
        ("Z=scaler.fit_transform(X)[:, :2]", "Z", [1]),
        ("Z_Split=scaler.fit_transform(X)", "Z_Split", [1]),
        ("X2=X\nscaler.fit(X)\nZ=scaler.transform(X2)", "Z", [2]),
        ("s2=scaler\nscaler.fit(X)\nZ=s2.transform(X)", "Z", [2]),
    ],
)
def test_cv_preprocessing_provenance(prep, matrix, fit_lines):
    for cv in ("cross_val_score", "cross_validate"):
        code = f"{prep}\n{cv}(model,{matrix},y)"
        got = scan_analysis_code(code)
        assert [finding.line for finding in got] == fit_lines
        assert all(finding.code == "pre_split_fit" for finding in got)
