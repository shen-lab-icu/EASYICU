import os
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from tools.conformance import core, run
from tools.conformance.core import ID, ConceptSpec, Context, metrics, r10


def keys(n):
    return pd.Index([f"synthetic-{i}" for i in range(n)], name=ID)


def spec(**overrides):
    defaults = dict(name="synthetic", key="value", window=(0, 24), aggregation="max",
                    reference=None, definition="", owner="synthetic.py")
    return ConceptSpec(**(defaults | overrides))


def compare(ref, easy, *, diagnostics=None, assessable=None, **kwargs):
    stays = keys(len(ref))
    return metrics(pd.Series(ref, index=stays), pd.Series(easy, index=stays), stays, spec(**kwargs),
                   diagnostics(stays) if diagnostics else None, assessable(stays) if assessable else None)


def test_observed_union_controls_gate_and_both_missing_is_secondary():
    row = compare([None] * 500 + [1] * 40, [None] * 500 + [1] * 30 + [2] * 10)
    assert row["rate"] == "75.0" and row["passes"] is False
    assert row["rate_with_missing"] == "98.1"
    assert row["both_missing"] == "500"
    assert row["n_observed"] == "40"


def test_rounding_does_not_promote_result_under_threshold():
    assert core.agreement(499, 10) == ("97.9", False)
    assert core.agreement(500, 10) == ("98.0", True)


@pytest.mark.parametrize(("ref", "easy"), [([1] * 20, [1] * 20), ([1] * 20, [2] * 20)])
def test_rates_suppress_both_small_complements(ref, easy):
    row = compare(ref, easy)
    assert row["rate"] == row["rate_with_missing"] == "NA"
    assert row["passes"] is None


def test_tolerance_uses_reference_magnitude_and_absolute_floor():
    row = compare([200, 200, 200, 0, 0] * 10, [201, 202, 214, 1e-6, 2e-6] * 10)
    assert row["rate"] == "40.0"
    assert row["counts"]["value_small"] == 20
    assert row["counts"]["value_large"] == 10


def test_categorical_confusion_includes_na_and_other():
    row = compare([0, 1, None, 7] * 10, [0, 2, 1, 2] * 10, categories=(0, 1, 2, 3), confusion=True)
    assert row["rate"] == "25.0"
    assert row["counts"]["value_large"] == 20
    assert row["confusion"][1] == ("<10", "<10", "10", "<10", "<10", "<10")
    assert row["confusion"][4][1] == row["confusion"][5][2] == "10"
    assert "NA=10, other=10" in row["ref_dist"]


def test_disjoint_buckets_and_residual_exclude_recomputed_explanations():
    def probe(stays):
        alternative = pd.Series([0, None, 2, 1, 3] * 10, index=stays)
        easy = pd.Series([0, None, None, 1, 3] * 10, index=stays)
        return {"probe": ("reference-choice", core.equal(alternative, easy, spec()))}
    row = compare([None, 0, 2, None, 3] * 10, [0, None, None, 1, 3] * 10, diagnostics=probe)
    assert row["counts"] == dict(missing_easy_only=10, missing_ref_only=10, na_vs_zero=20,
                                 value_small=0, value_large=0, probe=30, unexplained=10)
    assert row["zeros"] == dict(zero_ref_only=10, zero_easy_only=10)
    assert row["owners"] == {"probe": "reference-choice"}


def test_diagnostic_cannot_overwrite_bucket():
    with pytest.raises(core.ConformanceError, match="^ValueError$"):
        compare([1] * 10, [2] * 10,
                diagnostics=lambda stays: {"value_large": ("unclear", pd.Series(False, index=stays))})


@pytest.mark.parametrize(("n", "expected"), [(0, "<10"), (9, "<10"), (10, "10"), (19, "10"), (-19, "-10")])
def test_round_and_suppress(n, expected):
    assert r10(n) == expected


def test_small_populations_suppress_summary():
    assert compare([1] * 9, [1] * 9)["ref_dist"] == "n=<10, suppressed"


def time_frame(times):
    return pd.DataFrame({ID: [keys(1)[0]] * len(times), "offset": times, "output": range(len(times))})


def test_point_table_wrappers_and_builder_aki_mode(monkeypatch):
    from easyicu.pi_engine import tools_data
    from easyicu.table import IdTbl, TsTbl
    key = "aki_stage_reference"
    idx = keys(1)
    def builder(column, database, source, id_col, stays):
        assert column.missing_components == "available_criteria"
        return pd.DataFrame({id_col: stays, key: [1]}), {}
    def loader(names, stays, *, tables):
        assert tables
        if names == ["static"]:
            return {"static": IdTbl(pd.DataFrame({ID: stays, "static": [1]}), id_vars=[ID])}
        return {key: TsTbl(time_frame([-1, 0, 23, 24]).rename(columns={"output": key}), id_vars=[ID], index_var="offset")}
    monkeypatch.setattr(tools_data, "_load_column", builder)
    ctx = SimpleNamespace(source=Path("."), load=loader)
    results, errors = {"L1": [], "L2": []}, {}
    core.run_layers(ctx, spec(key=key), list(idx), results, errors)
    assert errors == {}
    assert results["L1"][0].loc[idx[0]] == 1
    assert results["L2"][0].loc[idx[0]] == 2
    results = {"L2": []}
    core.run_layers(ctx, spec(key="static", window=None), list(idx), results, errors)
    assert errors == {} and results["L2"][0].loc[idx[0]] == 1


def test_dialysis_screen_signature(monkeypatch):
    from easyicu.pi_engine import tools_data
    profile = object()
    monkeypatch.setattr(tools_data, "research_capability_profile", lambda db: profile)
    def screen(stays, flow, caps, source, id_col, enabled):
        assert flow == {}
        assert caps is profile and id_col == ID and enabled
        return stays[10:], {"status": "applied"}
    monkeypatch.setattr(tools_data, "_screen_dialysis", screen)
    assert core.dialysis_flow(SimpleNamespace(source=Path(".")), [keys(20)]) == (
        "dialysis screen excluded 10, unavailable <10."
    )


@pytest.mark.parametrize("kind", ["blocked", "not_evaluable", None])
def test_l2_interval_and_availability(monkeypatch, kind):
    from easyicu import api, resources
    calls = {}
    monkeypatch.setattr(resources, "registered_definition", lambda key: SimpleNamespace(
        sub_concepts=("input",) if key == "composite" else (), depends_on=()))
    def load(names, *, interval, availability_sink, **kwargs):
        calls[names[0]] = interval
        if kind is not None and names[0] == "composite":
            availability_sink["composite"] = SimpleNamespace(status=kind, evaluation_status=kind)
        return {names[0]: time_frame([1])}
    monkeypatch.setattr(api, "load_concepts", load)
    ctx = Context(None, Path("."), keys(1))
    ctx.load(["simple"], list(ctx.stays))
    if kind is None:
        ctx.load(["composite"], list(ctx.stays))
    else:
        with pytest.raises(core.NotEvaluable):
            ctx.load(["composite"], list(ctx.stays))
    assert calls == {"simple": None, "composite": "1h"}


def test_window_rejects_absolute_times_and_duration_and_accepts_starttime():
    for times in (pd.to_datetime(["2020-01-01"]), [True], [float("inf")]):
        with pytest.raises((TypeError, ValueError)):
            core.reduce_window(time_frame(times), "output", (0, 24), "max", "offset")
    from easyicu.table import WinTbl
    frame = time_frame([1]).rename(columns={"offset": "starttime"})
    win = WinTbl(frame.assign(duration=1), id_vars=[ID], index_var="starttime", dur_var="duration")
    with pytest.raises(TypeError):
        core.reduce_window(win, "output", (0, 24), "max")
    assert core.reduce_window(frame, "output", (0, 24), "max").iloc[0] == 0
    converted = time_frame(pd.to_timedelta([-1, 0, 23, 24], unit="h"))
    assert core.reduce_window(converted, "output", (0, 24), "max", "offset").iloc[0] == 2


def test_collect_runs_diagnostics_on_each_pair_and_writer_defaults_to_unclear(tmp_path, monkeypatch):
    idx = keys(30)
    ctx = Context(None, Path("."), idx)
    seen = []
    def layers(ctx, spec, stays, results, errors):
        results["L1"].append(pd.Series([1, 2, 3] * 10, index=idx))
        results["L2"].append(pd.Series([1, 3, 2] * 10, index=idx))
    def diagnostic(ctx, spec, ref, easy):
        seen.append(ctx.layer)
        return {}
    monkeypatch.setattr(core, "run_layers", layers)
    s = spec(reference=lambda ctx, spec: pd.Series([1, 2, 2] * 10, index=idx),
             diagnose=diagnostic, fixes={"*": "src/path.py:10"})
    rows = core.collect(ctx, [s], [idx])
    assert seen == ["L1", "L2", "L1–L2"]
    core.write(tmp_path, [], rows)
    report = (tmp_path / "CONFORMANCE.md").read_text()
    assert report.count("suspected owner `unclear`") == 24
    assert "Fix proposal at 3c135b3ee · src/path.py:10" in report
    assert "positive_only_ref" in report
    assert "assessable_negative_mismatch" in (tmp_path / "conformance.tsv").read_text()


def test_private_spill_checks_owner_and_symlinks(monkeypatch, tmp_path):
    monkeypatch.setattr(run, "LANE", tmp_path)
    caller = tmp_path / "agy_self"
    default = caller / "tmp"
    outside = tmp_path / "codex_ld_other"
    outside.mkdir()
    monkeypatch.setenv("TMPDIR", str(default))
    assert run.private_tmp(None) == default
    assert run.private_tmp(caller / "custom") == caller / "custom"
    (caller / "link").symlink_to(outside, target_is_directory=True)
    for path in (outside, caller / "link"):
        with pytest.raises(ValueError):
            run.private_tmp(path)


def test_quiet_suppresses_python_and_native_output(capfd):
    with run.quiet():
        print("hidden Python")
        os.write(1, b"hidden stdout")
        os.write(2, b"hidden stderr")
    print("visible")
    assert capfd.readouterr() == ("visible\n", "")


def test_failure_wrappers_strip_values_and_refuse_duplicate_or_extra_keys(monkeypatch):
    from easyicu.pi_engine import tools_data
    def fail(*args):
        raise ValueError("synthetic message")
    def masked(call, *args):
        with pytest.raises(core.ConformanceError, match="^ValueError$") as error:
            call(*args)
        assert error.value.__suppress_context__
    monkeypatch.setattr(tools_data, "_select_stays", fail)
    masked(core.gate, Context(None, Path("."), keys(0)))
    with pytest.raises(core.ConformanceError, match="^AttributeError$"):
        core.collect(None, [None], [])
    masked(core.diagnose, None, spec(diagnose=fail), None, None)
    idx = keys(2)
    bad = (pd.Series([0, 1], index=[idx[0], idx[0]]), pd.Series(0, index=keys(3)),
           pd.Series(float("inf"), index=idx))
    for payload in bad:
        masked(metrics, payload, pd.Series(0, index=idx), idx, spec())


def test_grid_deviation_is_excluded_from_gate_and_one_minute_rate_survives():
    row = compare([1, 1, 1] * 10, [1, 1.5, 3] * 10, grid_hour=1, absolute=1 / 60, relative=0)
    assert row["rate"] == "66.6" and row["rate_1min"] == "33.3"
    assert row["counts"]["grid"] == row["counts"]["unexplained"] == 10
    assert row["owners"]["grid"] == "design: hourly grid"


def test_positive_and_assessable_negative_columns():
    row = compare([0, None, 1, 0, None] * 10, [None, 0, None, 0, 1] * 10,
                  assessable=lambda idx: pd.Series([True, False, True, False, False] * 10, index=idx))
    assert row["assessment"] == ("10", "10", "20")


def test_partial_batch_reports_masked_builder_reason_and_affected_count(monkeypatch):
    from easyicu.pi_engine import tools_data
    idx = keys(40)
    calls = 0
    def builder(column, database, source, id_col, stays):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise tools_data._ColumnError("masked synthetic message", availability_reason="source_unavailable")
        return pd.DataFrame({id_col: stays, "value": 1}), {}
    monkeypatch.setattr(tools_data, "_load_column", builder)
    s = spec(window=None, reference=lambda c, s: pd.Series(1, index=idx),
             kernel=lambda c, s, batch: pd.Series(1, index=batch))
    rows = core.collect(Context(None, Path("."), idx), [s], [idx[:20], idx[20:]])
    assert rows[0][2]["counts"] == {"L1:l1_unavailable:source_unavailable": 20}
    assert rows[0][2]["batches"] == "1/2 failed per most affected side"
    assert rows[1][2]["counts"]["unexplained"] == 0


def test_batch_concat_drops_non_scalar_series_attrs():
    idx = keys(40)
    def kernel(ctx, spec, batch):
        series = pd.Series(1, index=batch)
        series.attrs["metadata"] = pd.DataFrame({"flag": [True, False]})
        return series
    s = spec(window=None, l1=False, reference=lambda c, s: pd.Series(1, index=idx), kernel=kernel)
    rows = core.collect(Context(None, Path("."), idx), [s], [idx[:20], idx[20:]])
    assert rows[1][2]["counts"]["unexplained"] == 0


def test_rrt_mode_delta_is_computed_directly_between_l1_outputs():
    from dataclasses import replace
    from tools.conformance import concepts_renal
    idx = keys(20)
    ctx = Context(None, Path("."), idx, layer="L1")
    s = spec(name="kdigo_rrt", key="aki_stage_rrt_reference", window=(0, 48))
    ref = pd.Series([None] * 10 + [3] * 10, index=idx, dtype=float)
    available = ref.fillna(0)
    ctx.scratch["stage_reference", s.key, s.window] = pd.DataFrame({"value": ref, "seen": ref.gt(0)})
    labels = concepts_renal.stage_diagnose(ctx, s, ref, available)
    owner, mask = labels["rrt_zero_vs_na_positive_only"]
    assert owner == "reference-choice" and int(mask.sum()) == 10
    legacy = replace(s, name="kdigo_rrt_coalesced", missing_components="coalesced")
    concepts_renal.stage_diagnose(ctx, legacy, ref, ref)
    assert ctx.scratch["report_notes"] == ["L1 mode delta · kdigo_rrt (0, 48) h · affected count 10"]


def test_small_errors_only_pass_when_worst_suppressed_count_meets_threshold():
    assert core.agreement(449, 0) == ("NA", None)
    assert core.agreement(450, 0) == ("≥98", True)
    assert core.agreement(450, 9) == ("≥98", True)
    row = compare([1] * 500, [1] * 490 + [2] * 10)
    assert row["rate"] == "98.0" and row["rate_with_missing"] == "NA"


def test_grid_reconciliations_are_excluded_from_causal_discrepancies():
    def probe(stays):
        return {"alternative": ("reference-choice", pd.Series([False, True, False] * 10, index=stays))}
    row = compare([1, 1, 1] * 10, [1, 1.5, 3] * 10, diagnostics=probe,
                  grid_hour=1, absolute=1 / 60, relative=0)
    assert row["counts"]["grid"] == 10
    assert row["counts"]["alternative"] == 0


@pytest.mark.parametrize("concept,key", [("ck_max_stock", "ck"), ("neut_abs_max_stock", "neut_abs")])
def test_stock_windows_include_hour_24(monkeypatch, concept, key):
    from types import SimpleNamespace

    from easyicu.pi_engine import tools_data
    from tools.conformance import core

    spec = next(spec for spec in core.discover() if spec.name == concept)
    frame = pd.DataFrame({
        core.ID: [1, 1, 1, 1],
        "charttime": pd.Series([-7.0, -6.0, 24.0, 24.01], dtype="float32"),
        key: [90.0, 10.0, 20.0, 99.0],
    })
    item = SimpleNamespace(data=frame, index_column="charttime", value_column=key)

    def load(*args, **kwargs):
        return {key: item}

    monkeypatch.setattr(tools_data.api, "load_concepts", load)
    ctx = SimpleNamespace(source=None, load=load)
    batch = pd.Index([1], name=core.ID)
    results, errors = {side: [] for side in (("L1", "L2") if spec.l1 else ("L2",))}, {}

    core.run_layers(ctx, spec, batch, results, errors)

    assert errors == {}
    assert all(series[0].loc[1] == 20.0 for series in results.values())
