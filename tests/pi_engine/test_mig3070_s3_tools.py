from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from easyicu.pi_engine import config, contracts, ideas_signals, registry, workspace


def _ctx(tmp_path: Path, lit_packet: Path | None = None) -> contracts.ToolContext:
    ws = workspace.EngineWorkspace(tmp_path, "s3-proj", "s3-study")
    ctx = ws.create_run(
        "s3-sess", "s3-run", {"database": "miiv"}, config.EngineConfig(engine="pi")
    )
    return dataclasses.replace(ctx, literature_packet=lit_packet) if lit_packet else ctx


def test_competing_risks_all_branches_unmocked(tmp_path: Path) -> None:
    """S3052-157: unmocked CIF, Gray test, bootstrap diff, and Fine-Gray covariates."""
    ctx = _ctx(tmp_path)
    rng = np.random.default_rng(2026)
    arms = []
    for arm_val, pat, reps in ((0, [1, 2, 0], 120), (1, [1, 1, 2, 0], 90)):
        t = np.concatenate(
            [
                rng.uniform(0.2, 0.9, 90),
                rng.uniform(1.1, 1.9, 90),
                rng.uniform(2.1, 2.9, 90),
                rng.uniform(3.5, 10.0, 90),
            ]
        )
        arms.append(
            pd.DataFrame(
                {
                    "duration_days": t,
                    "event_code": np.tile(pat, reps),
                    "arm": arm_val,
                    "age_z": rng.normal(0.0, 1.0, len(t)),
                    "severity_z": rng.normal(0.0, 1.0, len(t)),
                }
            )
        )
    frame = pd.concat(arms, ignore_index=True)
    tdir = ctx.workspace / "tables"
    tdir.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(tdir / "cr.parquet", index=False)

    bad_model = {
        "duration": "duration_days",
        "event": "event_code",
        "group_by": "arm",
        "group_levels": [0, 1],
        "event_of_interest": 1,
        "evaluation_times": [1.0],
    }
    res = registry.dispatch(
        "pe_methods_competing_risks",
        {
            "table_path": "tables/cr.parquet",
            "model": {
                **bad_model,
                "evaluation_times": [1.0, 3.0],
                "difference_time": 3.0,
                "bootstrap_replicates": 25,
                "covariates": ["age_z", "severity_z"],
                "seed": 7,
            },
        },
        ctx,
    )
    assert res["status"] == "ok", res
    data = res["data"]
    assert set(data["cif"]) == {"group_1", "group_2"}
    for curve in data["cif"].values():
        assert set(curve) == {"time_1", "time_2"}
        assert all(0.0 <= float(pt["estimate"]) <= 1.0 for pt in curve.values())
    assert 0.0 <= float(data["gray"]["p_value"]) <= 1.0
    diff = data["difference"]
    assert float(diff["time"]) == 3.0
    assert float(diff["ci_low"]) <= float(diff["estimate"]) <= float(diff["ci_high"])
    assert set(data["fine_gray"]) == {"term_1", "term_2"}

    frame.assign(event_code=9).to_parquet(tdir / "cr_bad.parquet", index=False)
    err = registry.dispatch(
        "pe_methods_competing_risks",
        {"table_path": "tables/cr_bad.parquet", "model": bad_model},
        ctx,
    )
    assert err["status"] == "error"


def test_literature_search_normalizes_bibliographic_metadata(tmp_path: Path) -> None:
    """LEG-162: pe_literature_search builds CitationRecord items and normalizes authors."""
    packet = tmp_path / "lit"
    packet.mkdir()
    bib = (
        "@article{smith2024lactate, title={Early Lactate Clearance in Sepsis ICU Cohorts}, "
        "author={Smith, Alice and Lee, Bob}, journal={Critical Care Medicine}, "
        "year={2024}, doi={10.1000/ccm.2024.01}}\n"
    )
    (packet / "references.bib").write_text(bib, encoding="utf-8")
    abs_row = json.dumps(
        {"key": "smith2024lactate", "abstract": "ICU sepsis lactate clearance."}
    )
    (packet / "abstracts.jsonl").write_text(abs_row + "\n", encoding="utf-8")
    ctx = _ctx(tmp_path, lit_packet=packet)
    res = registry.dispatch(
        "pe_literature_search", {"query": "lactate clearance sepsis", "limit": 5}, ctx
    )
    assert res["status"] == "ok", res
    rec = res["data"]["citations"]["smith2024lactate"]
    assert rec["year"] == 2024 and rec["venue"] == "Critical Care Medicine"
    assert rec["doi"] == "10.1000/ccm.2024.01" and rec["authors"] == [
        "Smith, Alice",
        "Lee, Bob",
    ]

    curated = registry.dispatch(
        "pe_literature_search", {"query": "sepsis sofa", "limit": 5}, ctx
    )
    assert curated["status"] == "ok" and curated["data"]["citations"]
    assert all(
        isinstance(r.get("authors"), list) and r.get("title")
        for r in curated["data"]["citations"].values()
    )


def test_ideas_novelty_uses_pubmed_phrase_facets(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """LEG-166: pe_ideas_novelty builds PubMed queries via idea_mining_pubmed facets."""
    ctx = _ctx(tmp_path)
    seen_urls: list[str] = []

    def _stub_fetch(url: str, timeout: float = 15.0) -> bytes:
        seen_urls.append(url)
        if "esearch.fcgi" in url:
            return json.dumps(
                {"esearchresult": {"idlist": ["112233"], "count": "1"}}
            ).encode()
        if "esummary.fcgi" in url:
            item = {
                "title": "Early norepinephrine timing in septic shock ICU",
                "pubdate": "2024 Jan",
                "fulljournalname": "Intensive Care Medicine",
            }
            return json.dumps({"result": {"uids": ["112233"], "112233": item}}).encode()
        if "efetch.fcgi" in url:
            return (
                b"<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>112233</PMID>"
                b"<Article><Abstract><AbstractText>Early norepinephrine initiation in septic shock."
                b"</AbstractText></Abstract></Article></MedlineCitation></PubmedArticle></PubmedArticleSet>"
            )
        return json.dumps(
            {"studies": []} if "clinicaltrials.gov" in url else {"collection": []}
        ).encode()

    monkeypatch.setattr(ideas_signals, "_HTTP_FETCHER", _stub_fetch)
    prior = [
        {
            "source": "pubmed",
            "id": "112233",
            "quote": "Early norepinephrine initiation in septic shock.",
        }
    ]
    monkeypatch.setattr(
        ideas_signals,
        "_call_product_model_json",
        lambda _s, _u: {
            "novelty_grade": "partial_overlap",
            "rationale": "Prior septic shock work.",
            "closest_prior_work": prior,
        },
    )
    res = registry.dispatch(
        "pe_ideas_novelty",
        {
            "idea": "Early norepinephrine timing vs vasopressin in septic shock ICU stays",
            "population": "adult ICU septic shock",
            "exposure": "early norepinephrine",
            "outcome": "28-day mortality",
            "max_results_per_query": 2,
        },
        ctx,
    )
    assert res["status"] == "ok", res
    pubmed_urls = [u for u in seen_urls if "esearch.fcgi" in u]
    assert pubmed_urls and "norepinephrine" in " ".join(pubmed_urls).lower()
    assert "septic" in " ".join(pubmed_urls).lower()
