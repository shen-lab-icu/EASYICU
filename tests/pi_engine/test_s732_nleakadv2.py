"""Regression tests for rvnleakadv #4 (bare-name callee in _deps) and #5 (scope-keyed deps)."""

from __future__ import annotations

import pytest

from easyicu.pi_engine.leakage_scan import scan_analysis_code

# ---------------------------------------------------------------------------
# #4: bare-name callee in _deps() must not link unrelated fit/split calls,
# while attribute call receivers (e.g. X.copy()) remain data dependencies.
# ---------------------------------------------------------------------------

BARE_CALLEE_FP_CONTROLS = [
    pytest.param(
        "def prep(a):\n"
        "    return a\n"
        "model.fit(prep(calib_X), calib_y)\n"
        "train_test_split(prep(X), y)\n",
        id="reviewer_helper_prep_unrelated",
    ),
    pytest.param(
        "model.fit(list(calib_X), calib_y)\ntrain_test_split(list(X), y)\n",
        id="reviewer_builtin_list_unrelated",
    ),
    pytest.param(
        "model.fit(tuple(list(calib_X)), calib_y)\n"
        "train_test_split(tuple(list(X)), y)\n",
        id="nested_bare_builtins_unrelated",
    ),
]


@pytest.mark.parametrize("code", BARE_CALLEE_FP_CONTROLS)
def test_bare_name_callee_does_not_link_unrelated_fit_and_split(code: str) -> None:
    assert scan_analysis_code(code) == ()


BARE_CALLEE_AND_ATTR_TPS = [
    pytest.param(
        "def prep(a):\n"
        "    return a\n"
        "model.fit(prep(X), y)\n"
        "train_test_split(prep(X), y)\n",
        "model",
        id="helper_shared_arg_still_fires",
    ),
    pytest.param(
        "model.fit(list(X), y)\ntrain_test_split(list(X), y)\n",
        "model",
        id="builtin_shared_arg_still_fires",
    ),
    pytest.param(
        "def prep(a):\n"
        "    return a\n"
        "z = prep(X)\n"
        "scaler.fit(z)\n"
        "train_test_split(X, y)\n",
        "scaler",
        id="assigned_helper_arg_dep_still_fires",
    ),
    pytest.param(
        "scaler.fit(X.copy())\ntrain_test_split(X, y)\n",
        "scaler",
        id="attr_call_receiver_copy_still_fires",
    ),
    pytest.param(
        "scaler.fit(df.copy().dropna())\ntrain_test_split(df, y)\n",
        "scaler",
        id="chained_attr_call_receiver_still_fires",
    ),
]


@pytest.mark.parametrize(("code", "expected_symbol"), BARE_CALLEE_AND_ATTR_TPS)
def test_shared_arg_and_attr_receiver_tps_still_fire(
    code: str, expected_symbol: str
) -> None:
    findings = scan_analysis_code(code)
    assert any(
        f.code == "pre_split_fit" and f.symbol == expected_symbol for f in findings
    ), f"Expected pre_split_fit({expected_symbol!r}), got {findings!r}"


# ---------------------------------------------------------------------------
# #5: deps map must be keyed by scope alongside sp/sd/u so assignments in one
# function/method/module cannot leak into another scope's parameter/variable.
# ---------------------------------------------------------------------------

SCOPE_DEPS_FP_CONTROLS = [
    pytest.param(
        "def foo(df):\n"
        "    z = df\n"
        "    return z\n"
        "def bar(z, df):\n"
        "    model.fit(z, y1)\n"
        "    train_test_split(df, y2)\n",
        id="reviewer_foo_bar_cross_scope_collision",
    ),
    pytest.param(
        "z = df\ndef bar(z, df):\n    model.fit(z, y1)\n    train_test_split(df, y2)\n",
        id="module_to_func_param_collision",
    ),
    pytest.param(
        "def outer(z, df):\n"
        "    def inner(df):\n"
        "        z = df\n"
        "        return z\n"
        "    model.fit(z, y1)\n"
        "    train_test_split(df, y2)\n",
        id="nested_inner_to_outer_collision",
    ),
    pytest.param(
        "class Pipe:\n"
        "    def m1(self, df):\n"
        "        z = df\n"
        "        return z\n"
        "    def m2(self, z, df):\n"
        "        model.fit(z, y1)\n"
        "        train_test_split(df, y2)\n",
        id="sibling_class_methods_collision",
    ),
]


@pytest.mark.parametrize("code", SCOPE_DEPS_FP_CONTROLS)
def test_deps_isolated_across_scopes(code: str) -> None:
    assert scan_analysis_code(code) == ()


SAME_SCOPE_DEPS_TPS = [
    pytest.param(
        "def run(df, y):\n"
        "    z = df\n"
        "    model.fit(z, y)\n"
        "    train_test_split(df, y)\n",
        "model",
        id="same_func_scope_alias_still_fires",
    ),
    pytest.param(
        "def run(df, y):\n"
        "    a = df\n"
        "    b = a.copy()\n"
        "    scaler.fit(b)\n"
        "    train_test_split(df, y)\n",
        "scaler",
        id="same_func_scope_chained_copy_still_fires",
    ),
]


@pytest.mark.parametrize(("code", "expected_symbol"), SAME_SCOPE_DEPS_TPS)
def test_same_scope_deps_tps_still_fire(code: str, expected_symbol: str) -> None:
    findings = scan_analysis_code(code)
    assert any(
        f.code == "pre_split_fit" and f.symbol == expected_symbol for f in findings
    ), f"Expected pre_split_fit({expected_symbol!r}), got {findings!r}"
