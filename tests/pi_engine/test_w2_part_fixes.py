"""Synthetic tests for w2part backlog fixes (m1, n2, n3)."""

from easyicu.pi_engine.contracts import EngineConfig, ResultsDocument, ToolContext
from easyicu.pi_engine.registry import dispatch


def _run_f(tmp_path, tool, patch=None, est=None):
    cfg = EngineConfig(engine="pi")
    ctx = ToolContext("s", "s", tmp_path, {"database": "miiv"}, cfg, tmp_path / "g.log")
    base = dict(id="p", label="signal", measure="OR", method="logistic", estimate=1.2)
    defs = [{"role": "exposure", "key": "e"}, {"role": "outcome", "key": "o"}]
    doc = dict(question="Compare.", database="miiv", definitions=defs, cohort_flow=[])
    doc |= dict(estimates=[base | (est or {})]) | (patch or {})
    p = tmp_path / "results/result_tables.json"
    p.parent.mkdir(exist_ok=True)
    p.write_text(ResultsDocument.model_validate(doc).model_dump_json(), "utf-8")
    res = dispatch(f"pe_validators_{tool}", {}, ctx)
    assert (res["status"], res["guard"]) == ("ok", "passed")
    return res["data"]["findings"]


def _codes(tmp_path, tool, patch=None, est=None):
    return {x["code"] for x in _run_f(tmp_path, tool, patch, est)}


def _tab(tid, cols, rows):
    return [dict(id=tid, title=tid, columns=list(cols), rows=rows)]


def test_m1_constant_overall_cohort(tmp_path):
    dcp, c = "degenerate_cluster_partition", ("cohort", "phenotype", "n")
    r_deg = [["Overall", "Phenotype A", 995], ["Overall", "Phenotype B", 5]]
    bad = [
        r_deg,
        r_deg + [["Overall", "Total", 1000]],
        [["Overall", "Phenotype A", 1000]],
    ]
    for rows in bad:
        assert dcp in _codes(tmp_path, "plausibility", {"tables": _tab("p", c, rows)})
    r_ok = [["Overall", "A", 600], ["Overall", "B", 400], ["Overall", "Total", 1000]]
    tr = _tab("lactate_trajectory", ("group", "n", "mean"), [["Overall", 1000, 2.3]])
    assert not _codes(tmp_path, "plausibility", {"tables": _tab("p", c, r_ok) + tr})


def test_m1_single_level_partition(tmp_path):
    dcp, c = "degenerate_cluster_partition", ("cohort", "phenotype", "n")
    r1 = [["Cohort A", "Phenotype 1", 600], ["Cohort B", "Phenotype 1", 400]]
    t2 = _tab("c", ("cluster", "n"), [["Cluster 1", 600], ["Cluster 1", 400]])
    assert dcp in _codes(tmp_path, "plausibility", {"tables": _tab("p", c, r1)})
    assert dcp in _codes(tmp_path, "plausibility", {"tables": t2})
    r_st = [["D", "C1", 600], ["D", "C2", 400], ["V", "C1", 300], ["V", "C2", 200]]
    t_st = _tab("c_st", ("cohort", "cluster", "n"), r_st)
    assert not _codes(tmp_path, "plausibility", {"tables": t_st})


def test_n2_all_non_fatal_multi_outcome_unbound_cox(tmp_path):
    code = "competing_risks_disclosure_missing"
    ph = _tab("ph_test", ("term", "p"), [["signal", 0.2]])
    cox = dict(measure="HR", method="cox_ph")
    nf = [{"role": "exposure", "key": "e"}]
    nf += [{"role": "outcome", "key": k} for k in ("icu_los", "aki")]
    fs = _run_f(tmp_path, "cox_ph", dict(definitions=nf, tables=ph), cox)
    assert code in {x["code"] for x in fs} and "Fine-Gray" in fs[0]["fix_hint"]
    disc = dict(definitions=nf, tables=ph, limitations=["Death is a competing risk."])
    assert not _codes(tmp_path, "cox_ph", disc, cox)
    for extra in ("mortality_28d", "primary_endpoint"):
        defs = nf[:2] + [{"role": "outcome", "key": extra}]
        assert not _codes(tmp_path, "cox_ph", dict(definitions=defs, tables=ph), cox)


def test_n3_percent_space_before_sign(tmp_path):
    c, dcp = ("cluster", "pct"), "degenerate_cluster_partition"
    ok = _tab("c_pct", c, [["Cluster 1", "60.0 %"], ["Cluster 2", "40.0 %"]])
    deg = _tab("c_pct", c, [["Cluster 1", "99.5 %"], ["Cluster 2", "0.5 %"]])
    assert not _codes(tmp_path, "plausibility", {"tables": ok})
    assert dcp in _codes(tmp_path, "plausibility", {"tables": deg})
    t_sc = _tab("rates", ("group", "rate_pct"), [["mortality", "18.0 %"]])
    e_sc = dict(label="mortality", measure="%", estimate=0.18)
    assert "scale_coherence_mismatch" in _codes(
        tmp_path, "plausibility", {"tables": t_sc}, e_sc
    )
