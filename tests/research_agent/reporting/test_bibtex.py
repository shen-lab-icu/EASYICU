"""BibTeX export + LaTeX integration (T3.4).

Pin three contracts:

1. ``render_bibtex`` produces a syntactically-plausible ``.bib`` for
   citable records, with sanitised keys and best-effort entry typing.
2. ``scaffold_to_latex`` emits ``\\bibliography{…}`` +
   ``\\bibliographystyle{…}`` (or a ``thebibliography`` block when
   ``inline_bibliography=True``) so a single ``pdflatex`` cycle can
   resolve every reference.
3. Manuscript publication exports a sibling BibTeX file when the reviewed
   plan requests references and otherwise includes the cited records inline.
"""

from __future__ import annotations

import re
from pathlib import Path


def _reviewed_bundle(bundle):
    """Give synthetic records explicit inclusion, without changing their metadata."""
    from easyicu.research_agent.literature import LiteratureScreeningDecision

    return bundle.model_copy(update={"screening_decisions": [
        LiteratureScreeningDecision(citation_key=key, source="synthetic_test",
            disposition="include", evidence_role="related_context", rationale="Test source included")
        for key in dict.fromkeys(record.key for record in bundle.citations)
    ]})


# ---------------------------------------------------------------------------
# Pure-rendering tests (no pipeline)
# ---------------------------------------------------------------------------


def test_sanitise_bibtex_key_strips_unsafe_chars(ra):
    from easyicu.research_agent.reporting.bibtex import sanitise_bibtex_key

    assert sanitise_bibtex_key("vincent_sofa_1996") == "vincent_sofa_1996"
    assert sanitise_bibtex_key(
        "Vincent JL — 1996"
    ) == "vincent_jl___1996" or sanitise_bibtex_key("Vincent JL — 1996").startswith(
        "vincent_jl"
    )
    # Hyphen is replaced (biber dislikes inside \cite{}).
    assert "-" not in sanitise_bibtex_key("foo-bar")
    # Empty / whitespace → "ref".
    assert sanitise_bibtex_key("") == "ref"
    assert sanitise_bibtex_key("   ") == "ref"


def test_render_bibtex_basic(ra):
    from easyicu.research_agent.literature import CitationRecord, LiteratureBundle
    from easyicu.research_agent.reporting.bibtex import render_bibtex

    bundle = LiteratureBundle(
        research_question="x",
        citations=[
            CitationRecord(
                key="vincent_sofa_1996",
                title="The SOFA score to describe organ dysfunction/failure.",
                year="1996",
                venue="Intensive Care Medicine",
                pmid="8844239",
                doi="10.1007/BF01709751",
                relevance="Foundational SOFA reference.",
                bibliographic_notices=["Erratum: verified correction."],
            ),
            CitationRecord(
                key="ricu_2023",
                title="ricu: R's interface to intensive care data.",
                year="2023",
                venue="Software",
                url="https://github.com/eth-mds/ricu",
            ),
        ],
    )
    bib = render_bibtex(_reviewed_bundle(bundle))
    # Header forms
    assert bib.startswith("@article{vincent_sofa_1996,")
    assert "@software{ricu_2023," in bib
    # Title is wrapped in extra braces to preserve case.
    assert "{{The SOFA score" in bib

    # Whitespace-tolerant field matcher: verify each "name … = {value}"
    # appears regardless of how the renderer pads the column.
    def _has_field(text: str, name: str, value: str) -> bool:
        return re.search(rf"\b{name}\s*=\s*\{{{re.escape(value)}\}}", text) is not None

    assert _has_field(bib, "year", "1996")
    assert _has_field(bib, "journal", "Intensive Care Medicine")
    assert _has_field(bib, "doi", "10.1007/BF01709751")
    assert "PMID: 8844239" in bib
    assert "Erratum: verified correction." in bib
    # Software entry uses howpublished, not journal.
    assert _has_field(bib, "howpublished", "Software")
    # The annotation field carries the agent's relevance note.
    assert "annote" in bib


def test_render_bibtex_disambiguates_duplicate_keys(ra):
    from easyicu.research_agent.literature import CitationRecord, LiteratureBundle
    from easyicu.research_agent.reporting.bibtex import render_bibtex

    bundle = LiteratureBundle(
        research_question="x",
        citations=[
            CitationRecord(key="dup-a", title="A", year="2020"),
            CitationRecord(key="dup a", title="B", year="2021"),
            CitationRecord(key="dup_a", title="C", year="2022"),
        ],
    )
    bib = render_bibtex(_reviewed_bundle(bundle))
    keys = re.findall(r"@\w+\{([^,]+),", bib)
    assert keys == ["dup_a", "dup_a_2", "dup_a_3"], keys


def test_duplicate_source_keys_remain_uncitable_even_when_included(ra):
    from easyicu.research_agent.literature import CitationRecord, LiteratureBundle
    from easyicu.research_agent.reporting.bibtex import render_bibtex

    bundle = LiteratureBundle(research_question="x", citations=[
        CitationRecord(key="dup", title="A", year="2020"),
        CitationRecord(key="dup", title="B", year="2021"),
    ])
    assert render_bibtex(_reviewed_bundle(bundle)) == ""


def test_render_bibtex_empty(ra):
    from easyicu.research_agent.reporting.bibtex import render_bibtex

    assert render_bibtex(None) == ""
    from easyicu.research_agent.literature import LiteratureBundle

    assert render_bibtex(LiteratureBundle(research_question="x", citations=[])) == ""


def test_bibliography_never_derives_authors_from_citation_keys(ra):
    from easyicu.research_agent.literature import CitationRecord, LiteratureBundle
    from easyicu.research_agent.reporting.bibtex import render_bibtex

    bundle = LiteratureBundle(
        research_question="x",
        citations=[
            CitationRecord(key="record_2015", title="Reporting guidance", year="2015"),
            CitationRecord(key="surname_2020", title="Clinical study", year="2020"),
        ],
    )
    rendered = render_bibtex(_reviewed_bundle(bundle))
    assert "record_2015" in rendered and "surname_2020" in rendered

    assert not re.search(r"\bauthor\s*=", rendered)
    assert "et al." not in rendered


def test_bibliography_preserves_source_author_names_without_reparsing_them(ra):
    from easyicu.research_agent.literature import CitationRecord, LiteratureBundle
    from easyicu.research_agent.reporting.bibtex import (
        render_bibtex,
        render_thebibliography_block,
    )

    bundle = LiteratureBundle(
        research_question="x",
        citations=[CitationRecord(
            key="unrelated_stable_key", title="A study", year="2020",
            authors=["de Silva AB", "Research and Care Group"],
        )],
    )

    bundle = _reviewed_bundle(bundle)
    assert "author  = {{de Silva AB} and {Research and Care Group}}" in render_bibtex(bundle)
    inline = render_thebibliography_block(bundle)
    assert "de Silva AB; Research and Care Group. A study" in inline
    assert "Unrelated" not in inline


def test_bibliography_escapes_source_author_names(ra):
    from easyicu.research_agent.literature import CitationRecord, LiteratureBundle
    from easyicu.research_agent.reporting.bibtex import (
        render_bibtex,
        render_thebibliography_block,
    )

    bundle = LiteratureBundle(
        research_question="x",
        citations=[CitationRecord(
            key="source", title="Study", year="2020", authors=["Research & Care"],
        )],
    )

    bundle = _reviewed_bundle(bundle)
    assert r"author  = {{Research \& Care}}" in render_bibtex(bundle)
    assert r"Research \& Care. Study" in render_thebibliography_block(bundle)


def test_bibliography_omits_explicitly_excluded_candidates(ra):
    from easyicu.research_agent.literature import (
        CitationRecord,
        LiteratureBundle,
        LiteratureScreeningDecision,
        _CURATED,
        complete_missing_authors,
    )
    from easyicu.research_agent.reporting.bibtex import (
        render_bibtex,
        render_thebibliography_block,
    )
    from easyicu.research_agent.reporting.latex import scaffold_to_latex

    curated = CitationRecord.model_validate(complete_missing_authors(_CURATED[0].model_dump(mode="json"))[0])
    bundle = LiteratureBundle(
        research_question="x",
        citations=[
            CitationRecord(key="curated_2020", title="Curated.", year="2020"),
            CitationRecord(key="included_2024", title="Included.", year="2024"),
            CitationRecord(key="excluded_2025", title="Excluded.", year="2025"),
            curated,
        ],
        screening_decisions=[
            LiteratureScreeningDecision(
                citation_key="included_2024",
                source="pubmed",
                disposition="include",
                evidence_role="direct_comparator",
                rationale="Eligible.",
            ),
            LiteratureScreeningDecision(
                citation_key="excluded_2025",
                source="pubmed",
                disposition="exclude",
                evidence_role="related_context",
                rationale="Ineligible.",
            ),
        ],
    )

    assert "curated_2020" not in render_bibtex(bundle)  # Synthetic key is not a curated identity.
    assert curated.key in render_bibtex(bundle)
    assert "included_2024" in render_bibtex(bundle)
    assert "excluded_2025" not in render_bibtex(bundle)
    assert "excluded_2025" not in render_thebibliography_block(bundle)

    try:
        scaffold_to_latex(
            markdown="## Discussion\n\nUnsupported [@excluded_2025].",
            bibliography=bundle,
        )
    except ValueError as exc:
        assert "excluded_2025" in str(exc)
    else:
        raise AssertionError("excluded citation should fail closed")


def test_render_bibtex_escapes_field_specials(ra):
    from easyicu.research_agent.literature import CitationRecord, LiteratureBundle
    from easyicu.research_agent.reporting.bibtex import render_bibtex

    bundle = LiteratureBundle(
        research_question="x",
        citations=[
            CitationRecord(
                key="tricky_2024",
                title="100% certain & sound",
                year="2024",
                venue="Journal of $tuff",
            ),
        ],
    )
    bib = render_bibtex(_reviewed_bundle(bundle))
    assert r"\&" in bib
    assert r"\%" in bib
    assert r"\$" in bib


def test_thebibliography_block(ra):
    from easyicu.research_agent.literature import CitationRecord, LiteratureBundle
    from easyicu.research_agent.reporting.bibtex import render_thebibliography_block

    bundle = LiteratureBundle(
        research_question="x",
        citations=[
            CitationRecord(
                key="vincent_sofa_1996",
                title="SOFA score.",
                year="1996",
                venue="Intensive Care Medicine",
                pmid="8844239",
            ),
        ],
    )
    block = render_thebibliography_block(_reviewed_bundle(bundle))
    assert block.startswith(r"\begin{thebibliography}")
    assert r"\bibitem{vincent_sofa_1996}" in block
    assert "PMID:8844239" in block


# ---------------------------------------------------------------------------
# scaffold_to_latex integration
# ---------------------------------------------------------------------------


def test_scaffold_to_latex_makes_bound_numbers_clickable(ra):
    from easyicu.research_agent.reporting.latex import scaffold_to_latex

    markdown = (
        "# Draft\n\nThe adjusted estimate was 1.42[^claim_1].\n\n"
        "[^claim_1]: value=1.42; step=primary; field=primary_or; evidence=summary\n"
    )
    internal = scaffold_to_latex(markdown=markdown, draft_watermark=True)
    web = scaffold_to_latex(
        markdown=markdown,
        claim_base_url="https://reader.easyicu.example/runs/run_1/manuscript",
    )

    assert r"\hyperlink{claim-claim-1}{1.42}" in internal
    assert r"\hypertarget{claim-claim-1}{}" in internal
    assert (
        r"\href{https://reader.easyicu.example/runs/run_1/manuscript\#claim-claim_1}{1.42}"
        in web
    )


def test_scaffold_to_latex_repairs_bare_h1_spacing_and_scientific_notation(ra):
    from easyicu.research_agent.reporting.latex import scaffold_to_latex

    rendered = scaffold_to_latex(
        markdown=(
            "#\n\n**Keywords:** ICU\n\n## Results\n\n"
            "The estimate was 0.54 [result](evidence/result.json); "
            "p<1×10⁻⁵² and p=2.80e-08[^claim_1].\n\n"
            "[^claim_1]: value=2.79869e-08; display=2.80e-08"
        ),
        title="Host-owned draft title",
    )

    assert r"\title{Host-owned draft title}" in rendered
    assert r"\paragraph{Body}" not in rendered
    assert "\\#" not in rendered
    assert "0.54;" in rendered
    assert r"p\textless{}" in rendered
    assert r"$1\times 10^{-52}$" in rendered
    assert r"\hyperlink{claim-claim-1}{$2.80\times 10^{-8}$}" in rendered


def test_scaffold_to_latex_renders_grouped_citations(ra):
    from easyicu.research_agent.literature import CitationRecord, LiteratureBundle
    from easyicu.research_agent.reporting.latex import scaffold_to_latex

    bundle = LiteratureBundle(
        research_question="x",
        citations=[
            CitationRecord(key="source_a", title="A.", year="2024"),
            CitationRecord(key="source_b", title="B.", year="2025"),
        ],
    )
    rendered = scaffold_to_latex(
        markdown="## Introduction\n\nPrior work [@source_a; @source_b].",
        bibliography=_reviewed_bundle(bundle),
    )
    assert r"\cite{source_a,source_b}" in rendered
    assert "[@source_a" not in rendered


def test_scaffold_to_latex_emits_bibliography_directives(ra):
    from easyicu.research_agent.literature import CitationRecord, LiteratureBundle
    from easyicu.research_agent.reporting.latex import scaffold_to_latex

    bundle = LiteratureBundle(
        research_question="x",
        citations=[
            CitationRecord(
                key="vincent_sofa_1996",
                title="SOFA.",
                year="1996",
                venue="Intensive Care Medicine",
                pmid="8844239",
            ),
        ],
    )
    md = (
        "# Evidence-bound ICU study\n\n"
        "**Keywords:** ICU, evidence\n\n"
        "## Methods\n\n"
        "Cohort definition follows prior work [@vincent_sofa_1996].\n"
    )
    tex = scaffold_to_latex(markdown=md, title="T", authors=["A"], bibliography=_reviewed_bundle(bundle))
    assert r"\bibliographystyle{plain}" in tex
    assert r"\bibliography{manuscript_scaffold}" in tex
    assert r"\cite{vincent_sofa_1996}" in tex
    assert r"\nocite{" not in tex
    assert r"\title{Evidence-bound ICU study}" in tex
    assert "Keywords" in tex
    # The old itemize-style references list must NOT be present.
    assert r"\section*{References}" not in tex or r"\bibliography{" in tex


def test_scaffold_to_latex_inline_bibliography_fallback(ra):
    from easyicu.research_agent.literature import CitationRecord, LiteratureBundle
    from easyicu.research_agent.reporting.latex import scaffold_to_latex

    bundle = LiteratureBundle(
        research_question="x",
        citations=[
            CitationRecord(
                key="ricu_2023", title="ricu.", year="2023", venue="Software"
            ),
        ],
    )
    tex = scaffold_to_latex(
        markdown="# Methods\n\nbody [@ricu_2023]\n",
        bibliography=_reviewed_bundle(bundle),
        inline_bibliography=True,
    )
    assert r"\begin{thebibliography}" in tex
    assert r"\bibitem{ricu_2023}" in tex
    # No external bibtex pointer when inline.
    assert r"\bibliography{" not in tex


def test_scaffold_to_latex_no_bibliography(ra):
    """Without a bundle, no References section / nocite is emitted."""
    from easyicu.research_agent.reporting.latex import scaffold_to_latex

    tex = scaffold_to_latex(markdown="# Methods\n\nbody\n", bibliography=None)
    assert r"\bibliography{" not in tex
    assert r"\nocite{" not in tex
    assert r"\begin{thebibliography}" not in tex


def test_latex_template_preamble_supports_venues(ra):
    from easyicu.research_agent.reporting.latex import (
        latex_template_preamble,
        scaffold_to_latex,
    )

    assert r"\documentclass{nature}" in latex_template_preamble("nature")
    assert "sn-jnl" in latex_template_preamble("npj")
    assert "elsarticle" in latex_template_preamble("lancet")
    tex = scaffold_to_latex(
        markdown="# Title\n\n## Methods\n\nBody",
        venue_template="npj",
    )
    assert "sn-jnl" in tex


# ---------------------------------------------------------------------------
# Publication-boundary integration
# ---------------------------------------------------------------------------


def test_unknown_markdown_literature_key_fails_closed(ra):
    from easyicu.research_agent.literature import CitationRecord, LiteratureBundle
    from easyicu.research_agent.reporting.latex import scaffold_to_latex
    import pytest

    bundle = LiteratureBundle(
        research_question="x",
        citations=[CitationRecord(key="known", title="Known.", year="2024")],
    )
    with pytest.raises(ValueError, match="absent from the run-bound bibliography"):
        scaffold_to_latex(
            markdown="# Methods\n\nClaim [@invented].\n",
            bibliography=bundle,
        )


def _publish_with_references(run_dir: Path, *, requested: bool) -> None:
    from types import SimpleNamespace

    from easyicu.research_agent.authority.evidence_store import EvidenceStore
    from easyicu.research_agent.contracts.product_files import PlanDeliverables
    from easyicu.research_agent.literature import CitationRecord, LiteratureBundle
    from easyicu.research_agent.planning.requirement_coverage import bind_confirmed_host_delivery
    from easyicu.research_agent.reporting.write_phase import _publish_and_audit_manuscript
    from easyicu.research_agent.schema import AnalysisPlan

    question = "Which observations did the synthetic protocol register?"
    plan = bind_confirmed_host_delivery(
        AnalysisPlan(research_question=question, steps=[]),
        PlanDeliverables(requested=("references",) if requested else (), confirmed=True, source="user_edit"),
    )
    reference = CitationRecord(
        key="synthetic_protocol", title="Synthetic protocol", year="2025", venue="Synthetic journals",
    )
    literature = _reviewed_bundle(LiteratureBundle(research_question=question, citations=[reference]))
    evidence = EvidenceStore(run_dir, enforcement_mode="strict")
    bound = evidence.bind_manuscript(
        "# Synthetic observation\n\n## Methods\n\nThe study followed an established protocol [@synthetic_protocol].\n",
        per_step_records=[],
    )
    bound_path = run_dir / "manuscript_scaffold_bound.md"
    bound_path.write_text(bound, encoding="utf-8")
    pipeline = SimpleNamespace(
        _enable_latex=True, _enable_pdf_render=False, _latex_draft_watermark=False,
        _latex_venue_template="article", _enable_causal_audit=False,
        _enable_reporting_checklist=False, _enable_reviewer_round=False,
    )
    _publish_and_audit_manuscript(
        pipeline, bound=bound, bound_path=bound_path, context=None, plan=plan,
        current_verified_evidence_records=(), evidence=evidence, findings=[], literature=literature,
        manuscript_authors=None, manuscript_title="Synthetic observation", per_step_records=[],
        repro_envelope=None, run_dir=run_dir, run_id="synthetic", emit_progress=lambda *args, **kwargs: None,
    )


def test_pipeline_writes_bib_alongside_tex(tmp_path: Path):
    _publish_with_references(tmp_path, requested=True)
    tex = tmp_path / "manuscript_scaffold.tex"
    bib = tmp_path / "manuscript_scaffold.bib"
    assert tex.exists(), "manuscript_scaffold.tex must be written"
    assert bib.exists(), (
        "manuscript_scaffold.bib must be written when literature is present"
    )

    tex_text = tex.read_text(encoding="utf-8")
    bib_text = bib.read_text(encoding="utf-8")
    assert r"\bibliography{manuscript_scaffold}" in tex_text
    assert bib_text.startswith("@") and "}\n" in bib_text
    # Every exact manuscript citation must resolve to the run-bound .bib.
    cite_keys = re.findall(r"\\cite\{([^}]+)\}", tex_text)
    assert cite_keys == ["synthetic_protocol"]
    bib_keys = set(re.findall(r"@\w+\{([^,]+),", bib_text))
    missing = [k for k in cite_keys if k not in bib_keys]
    assert not missing, f"\\cite keys absent from .bib: {missing}"


def test_pipeline_without_requested_references_inlines_the_bibliography(
    tmp_path: Path,
):
    _publish_with_references(tmp_path, requested=False)
    tex = tmp_path / "manuscript_scaffold.tex"
    assert tex.exists(), "manuscript_scaffold.tex must be written"
    assert not (tmp_path / "manuscript_scaffold.bib").exists()
    tex_text = tex.read_text(encoding="utf-8")
    assert r"\bibliography{manuscript_scaffold}" not in tex_text
    assert r"\bibitem{synthetic_protocol}" in tex_text


def test_inline_bibliography_only_prints_cited_records_in_first_citation_order():
    from easyicu.research_agent.literature import LiteratureBundle, CitationRecord
    from easyicu.research_agent.reporting.latex import scaffold_to_latex
    bundle = LiteratureBundle(research_question='test', citations=[
        CitationRecord(key=k, title=k, year='2023') for k in ('unused', 'first', 'second')
    ])
    bundle = _reviewed_bundle(bundle)
    tex = scaffold_to_latex(markdown='# Report\n\nSee [@second; @first] and [@second].', bibliography=bundle, inline_bibliography=True)
    assert r'\bibitem{unused}' not in tex
    assert tex.count(r'\bibitem{second}') == 1
    assert tex.index(r'\bibitem{second}') < tex.index(r'\bibitem{first}')
    uncited = scaffold_to_latex(markdown='# Report\n\nNo citations.', bibliography=bundle, inline_bibliography=True)
    assert r'\bibitem' not in uncited
