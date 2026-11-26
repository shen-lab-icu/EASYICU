"""Synthetic tests for clinical/statistical plausibility and scale coherence."""

from easyicu.pi_engine.contracts import EngineConfig, ResultsDocument, ToolContext
from easyicu.pi_engine.registry import dispatch


def _run_f(tmp_path, tool, patch=None, est=None, ms=None):
    cfg = EngineConfig(engine="pi")
    ctx = ToolContext("s", "s", tmp_path, {"database": "miiv"}, cfg, tmp_path / "g.log")
    base = dict(id="p", label="signal", measure="OR", method="logistic", estimate=1.2)
    defs = [{"role": "exposure", "key": "e"}, {"role": "outcome", "key": "o"}]
    doc = dict(question="Compare.", database="miiv", definitions=defs, cohort_flow=[])
    doc |= dict(estimates=[base | (est or {})]) | (patch or {})
    p = tmp_path / "results/result_tables.json"
    p.parent.mkdir(exist_ok=True)
    p.write_text(ResultsDocument.model_validate(doc).model_dump_json(), "utf-8")
    if ms is not None:
        mp = tmp_path / "manuscript/manuscript.md"
        mp.parent.mkdir(exist_ok=True)
        mp.write_text(ms, "utf-8")
    res = dispatch(f"pe_validators_{tool}", {}, ctx)
    assert (res["status"], res["guard"]) == ("ok", "passed")
    return res["data"]["findings"]


def _run(tmp_path, tool, patch=None, est=None, ms=None):
    return {x["code"] for x in _run_f(tmp_path, tool, patch, est, ms)}


def _mk(i, label, measure, method, v, ep=None):
    d = dict(id=i, label=label, measure=measure, method=method, estimate=v)
    return d | ({"endpoint_id": ep} if ep else {})


def test_plausibility_domain_and_clusters(tmp_path):
    def est(m, v, lo=None, hi=None):
        return dict(measure=m, estimate=v, ci_low=lo, ci_high=hi)

    def tab(tid, rows, cols=("group", "n")):
        return [dict(id=tid, title=tid, columns=list(cols), rows=rows)]

    dcp = "degenerate_cluster_partition"
    bad = [
        ("invalid_auroc", est("AUROC", 1.2), []),
        ("invalid_auroc", est("auc", 0.42), []),
        ("invalid_auroc", est("auroc", None), []),
        ("invalid_brier_score", est("brier", 0.65), []),
        ("invalid_calibration_slope", est("calibration_slope", 2.4), []),
        (dcp, None, tab("analysis_groups", [["cluster_1", 995], ["cluster_2", 5]])),
        (dcp, None, tab("cluster_sizes", [["cluster_1", 100]])),
        (dcp, None, tab("cluster_sizes", [["cluster_1", 50], ["cluster_2", None]])),
    ]
    for code, e, t in bad:
        fs = _run_f(tmp_path, "plausibility", {"tables": t}, e)
        assert code in {x["code"] for x in fs}
        assert code != dcp or "disclose" in fs[0]["fix_hint"].lower()
    r1 = [["cluster_1", 990], ["cluster_2", 10], ["Total", 1000]]
    r2 = [["Cluster 1", "60.0%", 600], ["Cluster 2", "40.0%", 400]]
    r3 = [["Phenotype A", 985], ["Phenotype B", 15], ["Total", 1000]]
    ok = tab("analysis_groups", r1) + tab("cohort_groups", [["a", 5], ["b", 995]])
    ok += tab("cluster_t1", [["age", "cluster_1", 50]], ("variable", "group", "n"))
    ok += tab("cluster_pct_n", r2, ("cluster", "pct", "n"))
    ok += tab("pheno_sizes", r3, ("phenotype", "n"))
    ok += tab("lactate_trajectory", [["Overall", 1000, 2.3]], ("group", "n", "mean"))
    a_ok, b_ok = est("auroc", 0.58, 0.48, 0.68), est("brier", 0.18, 0.14, 0.22)
    assert not _run(tmp_path, "plausibility", {"tables": ok}, a_ok)
    assert not _run(tmp_path, "plausibility", {"tables": ok}, b_ok)


def test_scale_coherence_100x_mismatch(tmp_path):
    def tab(cols, rows):
        return [dict(id="r", title="R", columns=cols, rows=rows)]

    t = tab(["m", "percent"], [["mortality", 18.0]])
    sib = tab(["m", "mortality_prevalence", "mortality_pct"], [["a", 0.18, 0.18]])
    bad = tab(["m", "mortality_prevalence"], [["a", 18.0]])
    ic = "e population_attributable_fraction sepsis_excess_risk mortality_attributable_risk at_risk"
    ign = tab(ic.split(), [["statin", -0.05, -0.1, -0.02, 200]])
    diff_st = tab(["group", "missing_pct", "percent"], [["Sepsis", 0.2, 20.0]])
    sub = tab(["g", "mortality_pct"], [["a", 0.2], ["b", 20.0]])
    e = dict(label="mortality", measure="%", estimate=0.18)
    sc = "scale_coherence_mismatch"
    assert sc in _run(tmp_path, "plausibility", {"tables": t}, e)
    assert sc in _run(tmp_path, "plausibility", {"tables": sib})
    assert "invalid_proportion" in _run(tmp_path, "plausibility", {"tables": bad})
    ep = _mk("e1", "mortality", "proportion", "m", 0.185)
    eb = _mk("e2", "mortality", "%", "m", 0.185)
    assert sc in _run(tmp_path, "plausibility", {"estimates": [ep, eb]})
    ok_e = {"estimates": [ep, eb | {"estimate": 18.5}]}
    assert not _run(tmp_path, "plausibility", ok_e)
    paf = _mk("e1", "s", "population_attributable_fraction", "m", -0.05)
    rr = _mk("e2", "s", "RR", "m", 1.4)
    assert not _run(tmp_path, "plausibility", {"tables": ign, "estimates": [paf, rr]})
    assert not _run(tmp_path, "plausibility", {"tables": diff_st})
    assert not _run(tmp_path, "plausibility", {"tables": t}, e | {"measure": "risk"})
    assert not _run(tmp_path, "plausibility", {"tables": t}, e | {"estimate": 18.0})
    assert not _run(tmp_path, "plausibility", {"tables": sub}, e | {"estimate": 20.0})


def test_competing_risks_disclosure(tmp_path):
    ph = [dict(id="ph_test", title="PH", columns=["term", "p"], rows=[["signal", 0.2]])]

    def chk(out, est, exp="e", ms=None, **kw):
        defs = [{"role": "exposure", "key": exp}, {"role": "outcome", "key": out}]
        return _run(tmp_path, "cox_ph", dict(definitions=defs, **kw), est, ms)

    cox = dict(measure="HR", method="cox_ph")
    km = dict(measure="survival_probability", method="kaplan_meier", estimate=0.7)
    code = "competing_risks_disclosure_missing"
    d_aki = [{"role": "exposure", "key": "e"}, {"role": "outcome", "key": "aki"}]
    fs = _run_f(tmp_path, "cox_ph", dict(definitions=d_aki, tables=ph), cox)
    assert code in {x["code"] for x in fs}
    assert "aki" in fs[0]["message"] and "Fine-Gray" in fs[0]["fix_hint"]
    assert code in chk("aki", cox | {"endpoint_id": "ep_1"}, tables=ph)
    assert code in chk("los_icu", km, ms="Competing interests: none.")
    mo = [{"role": "exposure", "key": "e"}]
    mo += [{"role": "outcome", "key": k} for k in ("mortality_28d", "icu_los")]
    ols = _mk("o", "signal", "mean_difference", "ols", 1.1, "icu_los")
    c0 = _mk("p", "signal", "HR", "cox_ph", 1.2)
    fg = _mk("f", "signal", "sHR", "fine_gray", 1.1, "mortality_28d")
    p0 = dict(definitions=mo, estimates=[c0, ols], tables=ph)
    assert not _run(tmp_path, "cox_ph", p0)
    ph_l = [ph[0] | {"rows": [["icu_los", 0.2]]}]
    p_l = dict(definitions=mo, estimates=[c0 | {"label": "icu_los"}], tables=ph_l)
    fm = _run_f(tmp_path, "cox_ph", p_l)
    assert code in {x["code"] for x in fm} and "icu_los" in fm[0]["fix_hint"]
    p_fg = dict(definitions=mo, estimates=[c0 | {"endpoint_id": "icu_los"}, fg])
    assert not _run(tmp_path, "cox_ph", p_fg | {"tables": ph})
    assert not chk("aki", cox, tables=ph, limitations=["Death is a competing risk."])
    assert not chk("los_icu", km, ms="Death is a competing risk.")
    assert not chk("aki", dict(measure="HR", method="fine_gray"))
    assert not chk("aki", dict(measure="HR", method="subdistribution_cox"), tables=ph)
    assert not chk("mortality_28d", cox, exp="aki", question="AKI", tables=ph)
    assert not chk("aki_or_death", cox, tables=ph)
