import json
from dataclasses import replace

import pytest

from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.tools_results import TOOLS

PACKET = (
    ("shock_z", "Early Lactate Clearance and Norepinephrine in Septic Shock",
     "A general introduction. The study examined lactate, vasopressor use and mortality in sepsis."),
    ("aki_a", "Renal Replacement Therapy Timing in Acute Kidney Injury",
     "Continuous renal-replacement therapy and dialysis initiation in KDIGO AKI."),
    ("vent", "Mechanical Ventilation Driving Pressure and ICU Mortality",
     "Lung protective mechanical ventilation settings and survival outcomes."),
    ("zeta_tie", "Benchmark cohort", ""),
    ("alpha_tie", "Benchmark cohort", ""),
    ("resp_zh", "潮气量研究", ""),
    ("pna_zh", "重症肺炎临床队列", "背景。重症肺炎治疗。"),
    ("vaso_pl", "Sepsis Management with Vasopressors",
     "Intro sentence. We evaluated vasopressors in septic ICU cohorts."),
)


@pytest.fixture
def search(tmp_path):
    packet = tmp_path / "packet"
    packet.mkdir()
    (packet / "references.bib").write_text(
        "\n".join(
            f"@article{{{key}, title={{{title}}}, year={{2024}}, author={{Test, Author}}, journal={{Test Journal}}}}"
            for key, title, _ in PACKET
        ),
        encoding="utf-8",
    )
    (packet / "abstracts.jsonl").write_text(
        "\n".join(json.dumps({"key": key, "abstract": abstract}) for key, _, abstract in PACKET),
        encoding="utf-8",
    )
    context = ToolContext(
        workspace=tmp_path, session_id="synthetic", run_id="synthetic",
        source={"database": "synthetic"}, guard_log=tmp_path / "guard.jsonl",
        config=EngineConfig(engine="pi", round_to=10, min_cell=10), literature_packet=packet,
    )
    tool = next(tool for tool in TOOLS if tool.name == "pe_literature_search")

    def run(query, limit=8, *, packet_override=packet):
        params = tool.params.model_validate({"query": query, "limit": limit})
        result = tool.run(params, replace(context, literature_packet=packet_override))
        assert result.status == "ok"
        return result.data["citations"]

    return run


def test_ranked_or_prefers_stronger_evidence_and_selects_matching_snippet(search):
    matches = search("sepsis lactate norepinephrine hemodynamic mortality dialysis")
    assert next(iter(matches)) == "shock_z"
    assert "aki_a" in matches
    assert set(matches["shock_z"]) == {"title", "year", "authors", "venue", "abstract"}
    assert matches["shock_z"]["abstract"].startswith("The study examined lactate")


@pytest.mark.parametrize(("query", "top"), [
    ("脓毒症 乳酸 死亡率", "shock_z"),
    ("急性肾损伤肾脏替代治疗", "aki_a"),
    ("机械通气 预后", "vent"),
])
def test_cjk_queries_match_english_records(search, query, top):
    assert next(iter(search(query, limit=1))) == top


def test_english_query_can_match_cjk_record(search):
    assert "resp_zh" in search("tidal volume", limit=20)


def test_punctuation_and_no_hit_are_successful(search):
    assert next(iter(search("KDIGO: (AKI): renal-replacement, dialysis!"))) == "aki_a"
    assert search("zzzzqxjv nonexistentbiomarker") == {}


def test_exact_matches_keep_legacy_order_and_partial_matches_tie_by_key(search):
    assert list(search("BENCHMARK", limit=2)) == ["zeta_tie", "alpha_tie"]
    assert list(search("benchmark unlisted", limit=2)) == ["alpha_tie", "zeta_tie"]
    assert "strobe_2007" in search("STROBE")


def test_legacy_exact_records_keep_order(search):
    assert list(search("guideline"))[:2] == ["kdigo_aki_2012", "strobe_2007"]
    assert list(search("vasopressor"))[:2] == ["shock_z", "vaso_pl"]
    assert next(iter(search("outcome"))) == "vent"
    assert list(search("研究")) == ["resp_zh"]
    assert list(search("肺炎")) == ["pna_zh"]
    assert list(search("the"))[:2] == ["shock_z", "aki_a"]
    assert list(search("")) == [key for key, _, _ in PACKET]


def test_plural_snippet_and_cjk_match(search, tmp_path):
    assert search("sepsis vasopressor")["vaso_pl"]["abstract"].startswith("We evaluated vasopressors")
    assert "vaso_pl" in search("升压药")
    (tmp_path / "references.bib").touch()
    for packet in (None, tmp_path):
        assert list(search("guideline", packet_override=packet))[:2] == ["kdigo_aki_2012", "strobe_2007"]
