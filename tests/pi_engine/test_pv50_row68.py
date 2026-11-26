import json
from easyicu.pi_engine.config import EngineConfig
from easyicu.pi_engine.registry import dispatch
from easyicu.pi_engine.workspace import EngineWorkspace


def _t(tid, cols, rows):
    return {"id": tid, "title": tid, "columns": cols.split(), "rows": rows}


def _run(tmp, tables):
    ctx = EngineWorkspace(tmp, "p", "s").create_run(
        "s", "r", {}, EngineConfig(engine="pi")
    )
    (ctx.workspace / "code/t.py").write_text('x = data[["m_h0_6"]].dropna()\n')
    e = {
        "id": "trajectory_c1",
        "label": "c",
        "measure": "mean",
        "estimate": 1.2,
        "n": 40,
    }
    e["method"] = "observed_data_diagonal_gmm_profile"
    d = {"question": "q", "database": "demo", "cohort_flow": [{"step": "a", "n": 80}]}
    d |= {"definitions": [], "estimates": [e], "tables": tables}
    (ctx.workspace / "results/result_tables.json").write_text(json.dumps(d))
    coh = {"cohort_name": "c", "database": "demo", "n_stays": 80}
    c = {"research_question": "q", "cohort": coh, "variables": []}
    return dispatch(
        "pe_validators_trajectory", {"script_path": "code/t.py", "context": c}, ctx
    )


def test_row68_stability_outcome_and_negative(tmp_path):
    m = _run(tmp_path / "m", [])
    assert [f["code"] for f in m["data"]["findings"]] == ["cluster_stability_missing"]
    sc = "resample_id seed adjusted_rand_index n_overlap sample_n"
    oc = "cluster n outcome_n event_n outcome_rate"
    b1, b2 = ["r1", 1, 1.5, 40, 40], ["r1", 1, 0.8, 40, 40]
    bt = [_t("cluster_stability", sc, [b1, b2])]
    bt.append(_t("outcome_by_cluster", oc, [["c1", 40, 40, 10, 0.9]]))
    got = {f["code"] for f in _run(tmp_path / "b", bt)["data"]["findings"]}
    assert "cluster_stability_resamples_invalid" in got
    assert "cluster_stability_provenance_invalid" in got
    assert "cluster_stability_replay_mismatch" in got
    assert "outcome_by_cluster_replay_mismatch" in got
    g1, g2 = ["r1", 1, 0.82, 40, 40], ["r2", 2, 0.79, 40, 40]
    o1, o2 = ["c1", 40, 40, 10, 0.22], ["c2", 40, 40, 20, 0.48]
    sz = _t("cluster_sizes", "cluster n", [["c1", 40], ["c2", 40]])
    ok = [_t("trajectory_stability", sc, [g1, g2]), sz]
    ok.append(_t("outcome_by_cluster", oc, [o1, o2]))
    res = _run(tmp_path / "ok", ok)
    assert (res["status"], res["guard"]) == ("ok", "passed")
    assert res["data"]["findings"] == []

    cc = "cluster n outcome_n summary_statistic value"
    rows = [[c, 40, 40, "median", 2.5] for c, _ in sz["rows"]]
    ok[-1] = _t("cluster_outcomes", cc, rows)
    assert not _run(tmp_path / "c", ok)["data"]["findings"]
