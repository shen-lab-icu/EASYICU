"""Synthetic publication review checks using the native analysis journal."""

import json
import shutil
import subprocess
from dataclasses import replace
from types import SimpleNamespace

import pandas as pd
import pytest

from easyicu.pi_engine import tools_data, tools_results, validators
from easyicu.pi_engine.contracts import Definition, Estimate, FlowStep, ToolResult
from easyicu.pi_engine.definition_variants import record_pinned_definitions
from easyicu.pi_engine.guard import guard_output
from easyicu.pi_engine.receipts import dispatch_recorded, read_analysis
from easyicu.pi_engine.registry import dispatch
from easyicu.pi_engine.sci_block_bindings import bound_findings
from easyicu.pi_engine.sci_block_inputs import aggregate_findings, text_findings
from easyicu.pi_engine.sci_publication import (
    RENDER_SEAL,
    review_export,
    review_manuscript,
)
from easyicu.research_agent.literature import CitationRecord, LiteratureBundle
from easyicu.research_agent.reporting.bibtex import (
    render_bibtex,
    render_thebibliography_block,
)
from easyicu.table import ICUTable

from test_c195_definitions import _build, synthetic  # noqa: F401

_MARKDOWN = "## Results\nThe adjusted association was imprecise.\n"
_MD, _PDF, _BIB = tools_results._MANUSCRIPT


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory):
    tex = shutil.which("pdflatex")
    if tex is None:
        pytest.skip("local PDF renderer is unavailable")
    work = tmp_path_factory.mktemp("synthetic-render")
    source = work / "source.tex"
    source.write_text(
        r"\documentclass{article}\begin{document}Synthetic aggregate results.\end{document}",
        encoding="utf-8",
    )
    subprocess.run(
        [tex, "-no-shell-escape", "-interaction=batchmode", source.name],
        cwd=work,
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return {
        _MD: _MARKDOWN.encode(),
        _PDF: source.with_suffix(".pdf").read_bytes(),
        _BIB: b"% Empty\n",
    }


@pytest.fixture
def native(synthetic, monkeypatch):  # noqa: F811
    ctx = replace(
        synthetic,
        config=synthetic.config.model_copy(
            update={"disabled_tool_groups": ("safeguards",)}
        ),
    )

    monkeypatch.setattr(
        tools_data,
        "_profile",
        lambda _: SimpleNamespace(
            schema_database="miiv",
            concept=lambda key: SimpleNamespace(defined=True, mapped=True),
        ),
    )

    def load(key, **kwargs):
        from easyicu.concept.availability_signal import ConceptAvailabilityRecord

        stays = kwargs["patient_ids"]["stay_id"]
        kwargs["availability_sink"][key] = ConceptAvailabilityRecord(
            key, "miiv", "mapped_present"
        )
        values = [
            1 + i % 3 if key == "lact" else int(i % 5 < 2) for i in range(len(stays))
        ]
        time = 1.0 if key == "lact" else 3.0
        frame = pd.DataFrame({"stay_id": stays, "fixture_time": time, key: values})
        return {
            key: ICUTable(
                frame,
                id_columns=["stay_id"],
                index_column="fixture_time",
                value_column=key,
                time_basis=tools_data.RELATIVE_HOURS,
            )
        }

    monkeypatch.setattr(tools_data.api, "load_concepts", load)

    def run(*, overlap=False):
        outcome = {
            "key": "synthetic_signal",
            "window": {"start_hours": 0 if overlap else 2, "end_hours": 4},
            "aggregation": "max",
        }
        build = _build(ctx, key="lact", recorded=True, extra=(outcome,))
        assert build["status"] == "ok", build.get("error_code")
        result = dispatch_recorded(
            "pe_methods_logistic",
            {
                "table_path": "tables/synthetic_table.parquet",
                "model": {"outcome": "synthetic_signal", "covariates": ["lact"]},
            },
            ctx,
        )
        assert result["status"] == "ok", result.get("error_code")
        args = {
            "question": "Compare synthetic exposure groups.",
            "database": "miiv",
            "estimates": result["data"]["estimates"],
            "definitions": [
                {
                    "role": "exposure",
                    "key": "lact",
                    "note": "Executed lact@v1.",
                }
            ],
        }
        assert dispatch("pe_results_record", args, ctx)["status"] == "ok"
        return validators._read_results(ctx)

    return ctx, run


def _checked(result, ctx, rule):
    assert isinstance(result, ToolResult)
    payload, decision = guard_output(result.model_dump(), ctx)
    assert decision == "passed"
    assert payload["status"] == "error"
    assert payload["error_code"] == (
        "scientific_review_unavailable"
        if rule == "evidence_unavailable"
        else "scientific_review_blocked"
    )
    assert payload["data"]["rule"] == rule
    assert payload["data"]["action"]
    assert payload["files"] == []


def _manuscript_shim(ctx, document, artifacts):
    if error := review_manuscript(ctx, document, artifacts[_MD].decode()):
        return error
    seal = review_manuscript(ctx, document, artifacts[_MD].decode(), artifacts)
    if isinstance(seal, ToolResult):
        return seal
    for path, body in {**artifacts, RENDER_SEAL: seal}.items():
        tools_results._write_artifact(ctx.workspace, path, body)
    return None


def _export_shim(ctx, document, params=None):
    params = params or tools_results.ExportPackageParams()
    aggregate = tools_results._json_bytes(
        tools_results._delivery_results(document, params, ctx)
    )
    entries = [
        tools_results._file_entry(path, (ctx.workspace / path).read_bytes())
        for path in (_MD, _PDF, _BIB)
    ]
    seal = review_export(ctx, document, params, aggregate, entries)
    if isinstance(seal, ToolResult):
        return seal
    tools_results._write_artifact(
        ctx.workspace, tools_results._EXPORT_RECEIPT, tools_results._json_bytes(seal)
    )
    return None


@pytest.mark.parametrize(
    "rule",
    [
        "cohort_flow_mismatch",
        "definition_mismatch",
        "aggregate_disclosure",
        "outcome_before_exposure",
        "unit_scale_mismatch",
    ],
)
def test_severe_refuses_both_stages(native, artifacts, rule):
    ctx, run = native
    doc = run(overlap=rule == "outcome_before_exposure")
    if rule == "cohort_flow_mismatch":
        doc.estimates[0].n += 30
    elif rule == "definition_mismatch":
        doc.definitions[0].note = "Executed lact@v2."
    elif rule == "aggregate_disclosure":
        doc.limitations = ["subject_id: 74123"]
    elif rule == "unit_scale_mismatch":
        doc.estimates[0].measure = "HR"

    _checked(_manuscript_shim(ctx, doc, artifacts), ctx, rule)
    assert not (ctx.workspace / _MD).exists()

    for path, body in artifacts.items():
        tools_results._write_artifact(ctx.workspace, path, body)
    _checked(_export_shim(ctx, doc), ctx, rule)
    assert not (ctx.workspace / tools_results._EXPORT_RECEIPT).exists()


@pytest.mark.parametrize("warning", ["causal", "timing", "missingness"])
def test_advisory_and_rounded_flow_publish(native, artifacts, warning):
    ctx, run = native
    doc = run()
    doc.cohort_flow = [
        FlowStep(step="Screened", n=100),
        FlowStep(step="Eligible", n=80, excluded=30),
        FlowStep(step="Retained", n=80, excluded=0),
        FlowStep(step="Unknown", n=None),
    ]
    markdown = {
        "causal": "The discussion considers whether exposure caused later symptoms.",
        "timing": "The time basis for a secondary descriptive analysis was uncertain.",
        "missingness": "Multiple-testing and missing-data sensitivity checks remain open.",
    }[warning]
    md = (
        "## Results\n"
        + markdown
        + "\n\n| Post-treatment score | Overall group |\n| --- | --- |\n| Day one | 2.1 |\n"
    )
    assert _manuscript_shim(ctx, doc, {**artifacts, _MD: md.encode()}) is None
    assert _export_shim(ctx, doc) is None


@pytest.mark.parametrize(
    "bad", ["blank", "none", "corrupt", "duplicate", "partial", "wrong_order"]
)
def test_required_inputs_fail_closed(native, artifacts, bad):
    ctx, run = native
    doc = run()
    journal = ctx.workspace / "receipts/analysis_calls.json"
    if bad == "corrupt":
        journal.write_text('{"analyses":')
    elif bad == "duplicate":
        journal.write_text('{"analyses":[],"analyses":[]}')
    elif bad == "partial":
        journal.write_text('{"builder_definitions":[]}')
    elif bad == "none":
        doc = None
    if bad == "wrong_order":
        for path, body in artifacts.items():
            tools_results._write_artifact(ctx.workspace, path, body)
        _checked(_export_shim(ctx, doc), ctx, "evidence_unavailable")
    else:
        markdown = "" if bad == "blank" else _MARKDOWN
        _checked(review_manuscript(ctx, doc, markdown), ctx, "evidence_unavailable")
        assert not (ctx.workspace / _MD).exists()


def test_review_rejects_stale_render_and_unsafe_payload(native, artifacts):
    ctx, run = native
    doc = run()
    assert _manuscript_shim(ctx, doc, artifacts) is None
    doc.limitations.append("Synthetic scope has changed.")
    _checked(_export_shim(ctx, doc), ctx, "evidence_unavailable")
    assert not (ctx.workspace / tools_results._EXPORT_RECEIPT).exists()
    assert _manuscript_shim(ctx, doc, artifacts) is None

    params = tools_results.ExportPackageParams(
        outcomes={
            "event": {
                "denominator": 30,
                "numerator": 15,
                "units": "fraction",
                "statistics": {"prevalence": 50},
            },
        }
    )
    _checked(_export_shim(ctx, doc, params), ctx, "unit_scale_mismatch")
    assert _export_shim(ctx, doc) is None


@pytest.mark.parametrize("kind", ["symlink", "hardlink", "fifo"])
def test_unsafe_export_artifact_is_unavailable(native, artifacts, kind):
    import os

    ctx, run = native
    doc = run()
    assert _manuscript_shim(ctx, doc, artifacts) is None
    path = ctx.workspace / _MD
    moved = path.with_name("moved.md")
    path.rename(moved)
    if kind == "symlink":
        path.symlink_to(moved)
    elif kind == "hardlink":
        os.link(moved, path)
    else:
        os.mkfifo(path)
    params = tools_results.ExportPackageParams()
    _checked(review_export(ctx, doc, params, b"{}", []), ctx, "evidence_unavailable")


def test_registered_synthetic_build_digest(native, record_property):
    from easyicu.pi_engine.receipts import read_analysis
    from easyicu.pi_engine.tools_replication import definition_digests
    from easyicu.research_agent.canonical_json import canonical_sha256, sha256_file
    from easyicu.research_agent.concept_dict_audit import (
        compute_concept_dict_fingerprint,
    )

    ctx, run = native
    run()
    [build] = read_analysis(ctx)["builder_definitions"]
    record_property(
        "dictionary", canonical_sha256(compute_concept_dict_fingerprint().to_dict())
    )
    record_property("definitions", canonical_sha256(definition_digests(build)))
    record_property("synthetic_build", sha256_file(ctx.workspace / build["path"]))


def _pdf(tmp_path, body: str) -> bytes:
    src = tmp_path / "doc.tex"
    src.write_text(
        r"\documentclass{article}\begin{document}" + body + r"\end{document}"
    )
    subprocess.run(
        ["pdflatex", "-no-shell-escape", "-interaction=batchmode", src.name],
        cwd=tmp_path,
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return src.with_suffix(".pdf").read_bytes()


def _cl(val, origin="producer"):
    return {"value": val, "origin": origin, "applied": True, "disclosure": ""}


def _d(role, key, **kw):
    return [Definition(role=role, key=key, **kw)]


@pytest.mark.parametrize("venue", ["ICM", "Synthetic Preprint"])
def test_bibtex_and_pdf_citations_exempt_only_citation_fields(
    native, artifacts, tmp_path, venue
):
    ctx, run = native
    doc = run()
    c1 = CitationRecord(
        key="singer2016",
        title="Sepsis-3 consensus definitions and recommendations for clinical research",
        authors=["Singer M"],
        venue="JAMA",
        year="2016",
        pmid="26903338",
        url="https://pubmed.ncbi.nlm.nih.gov/26903338/",
        doi="10.1007/s00134-020-062345",
    )
    c2 = CitationRecord(
        key="vincent1996",
        title="SOFA",
        authors=["Vincent JL", "Synthetic Research Group"],
        venue=venue,
        year="1996",
        pmid="8844239",
    )
    bundle = LiteratureBundle(
        research_question="ICU study",
        citations=[c1, c2],
        screening_decisions=[
            {
                "citation_key": k,
                "source": "pubmed",
                "disposition": "include",
                "evidence_role": "definition",
                "rationale": "seed",
            }
            for k in ("singer2016", "vincent1996")
        ],
    )
    bib = render_bibtex(bundle)
    assert list(text_findings(bib, ctx, kind="bibtex")) == []
    pdf = _pdf(tmp_path, "Synthetic results.\n" + render_thebibliography_block(bundle))
    cand = {**artifacts, _BIB: bib.encode(), _PDF: pdf}
    assert isinstance(review_manuscript(ctx, doc, _MARKDOWN, cand), bytes)
    bad = (
        ("markdown", "Body cites PMID: 26903338 directly."),
        ("pdf", "Body cites PMID: 26903338 directly."),
        ("pdf", "[1] Body cites PMID: 26903338 directly."),
        ("bibtex", bib.replace("SOFA", "Patient 26903338")),
        ("bibtex", bib.replace("SOFA", "SOFA\nnote = {PMID: 26903338},")),
        ("bibtex", bib.replace("pubmed.ncbi.nlm.nih.gov", "example.com")),
        ("bibtex", bib.replace("PMID: 26903338", "PMID: 26903338; subject_id: 74123")),
        ("bibtex", bib.replace("PMID: 8844239", "Unrelated note prose PMID: 8844239")),
        ("bibtex", bib.replace("PMID: 8844239", "Supplemental prose; PMID: 8844239")),
        ("bibtex", bib.replace("PMID: 8844239", "PMID: 8844239; Prose; PMID: 741234")),
    )
    for kind, text in bad:
        assert list(text_findings(text, ctx, kind=kind)) == ["aggregate_disclosure"]

    for references, staged in (
        (
            r"\section*{References}\hspace*{2em}Supplementary prose PMID: 741234.",
            b"",
        ),
        (
            r"\section*{References}\hspace*{2em}Supplementary prose PMID: 8844239.",
            bib.encode(),
        ),
        (
            r"\begin{thebibliography}{99}\bibitem{unrelated} Supplementary prose PMID: 8844239.\end{thebibliography}",
            bib.encode(),
        ),
        (
            render_thebibliography_block(bundle).replace(
                "Vincent JL", "Supplemental prose"
            ),
            bib.encode(),
        ),
    ):
        candidate = {**artifacts, _BIB: staged, _PDF: _pdf(tmp_path, references)}
        _checked(
            review_manuscript(ctx, doc, _MARKDOWN, candidate),
            ctx,
            "aggregate_disclosure",
        )


@pytest.mark.parametrize("venue", ["Synthetic Journal", "Synthetic Preprint"])
def test_rendered_reference_typography(native, artifacts, tmp_path, venue):
    ctx, run = native
    doc = run()
    author = "O'Neill J---Synthetic Study Group"
    title = "Office reports from multiple synthetic studies of aggregate evidence"
    if venue == "Synthetic Preprint":
        author, title = "O'Neill J", title.replace("Office", "Oﬃce") + "---``Audit''"
    record = CitationRecord(
        key="synthetic",
        title=title,
        authors=[author],
        venue=venue,
        year="2016",
        pmid="26903338",
    )
    bundle = LiteratureBundle(
        research_question="Synthetic study",
        citations=[record],
        screening_decisions=[
            dict(
                citation_key="synthetic",
                source="pubmed",
                disposition="include",
                evidence_role="definition",
                rationale="seed",
            )
        ],
    )
    tex = render_thebibliography_block(bundle).replace("Oﬃce", "Office")
    bib = render_bibtex(bundle).encode()
    staged = {**artifacts, _PDF: _pdf(tmp_path, tex), _BIB: bib}
    assert isinstance(review_manuscript(ctx, doc, _MARKDOWN, staged), bytes)
    for old, new in (("Office", "Panel"), ("26903338", "810314")):
        staged[_PDF] = _pdf(tmp_path, tex.replace(old, new))
        _checked(
            review_manuscript(ctx, doc, _MARKDOWN, staged), ctx, "aggregate_disclosure"
        )


def test_rendered_reference_with_line_end_hyphenation(native, artifacts, tmp_path):
    ctx, run = native
    doc = run()
    title = (
        "Methods and interpretation of quantitative research using "
        "interdisciplinary collaboration and research"
    )
    tex = (
        r"\lefthyphenmin=63\hyphenpenalty=-10000\begin{thebibliography}{99}"
        r"\bibitem{synthetic} "
        + title.replace("interdisciplinary", r"interdisci\-plinary")
        + r". Synthetic Journal. 2016. PMID:26903338.\end{thebibliography}"
    )
    bib = (
        f"@article{{synthetic,\n  title = {{{{{title}}}}},\n"
        "  journal = {Synthetic Journal},\n  year = {2016},\n  note = {PMID:26903338},\n}\n"
    ).encode()
    staged = {**artifacts, _PDF: _pdf(tmp_path, tex), _BIB: bib}
    assert "interdisci-\n    plinary" in validators._pdf_text(staged[_PDF])
    assert isinstance(review_manuscript(ctx, doc, _MARKDOWN, staged), bytes)
    staged[_BIB] = bib.replace(b"interdisciplinary", b"interdisci-plinary")
    assert isinstance(review_manuscript(ctx, doc, _MARKDOWN, staged), bytes)
    staged[_BIB] = bib.replace(b"interdisciplinary", b"interdisciplinarity")
    result = review_manuscript(ctx, doc, _MARKDOWN, staged)
    _checked(result, ctx, "aggregate_disclosure")


@pytest.mark.parametrize(("tex_dash", "pdf_dash"), [("---", "—"), ("--", "–")])
def test_reference_requires_the_visible_dash_at_a_pdf_wrap(
    native, artifacts, tmp_path, tex_dash, pdf_dash
):
    ctx, run = native
    doc = run()
    tex = (
        r"\begin{thebibliography}{99}\bibitem{synthetic} Methods"
        + tex_dash
        + r"\linebreak Group. 2016. PMID:26903338.\end{thebibliography}"
    )
    bib = b"@article{synthetic,\n  title = {{MethodsGroup}},\n  year = {2016},\n  note = {PMID:26903338},\n}\n"
    staged = {**artifacts, _PDF: _pdf(tmp_path, tex), _BIB: bib}
    assert f"Methods{pdf_dash}\n    Group" in validators._pdf_text(staged[_PDF])
    result = review_manuscript(ctx, doc, _MARKDOWN, staged)
    _checked(result, ctx, "aggregate_disclosure")
    staged[_BIB] = bib.replace(b"MethodsGroup", f"Methods{pdf_dash}Group".encode())
    assert isinstance(review_manuscript(ctx, doc, _MARKDOWN, staged), bytes)


def test_bindings_fail_closed_on_missing_partial_and_malformed_receipts(native):
    ctx, run = native
    doc = run()
    jp, j = ctx.workspace / "receipts/analysis_calls.json", read_analysis(ctx)
    jp.write_text('{"analyses": [{"tool": "pe_methods_logistic"}]}')
    _checked(review_manuscript(ctx, doc, _MARKDOWN), ctx, "evidence_unavailable")
    jp.unlink()
    _checked(review_manuscript(ctx, doc, _MARKDOWN), ctx, "evidence_unavailable")

    unm = doc.model_copy(deep=True)
    unm.estimates[0].id = "est_unmatched"
    unm.definitions = []
    assert list(bound_findings(unm, ctx, j)) == ["evidence_unavailable"]
    c0 = {**j["analyses"][0], "builder_definition_count": 0}
    doc_abs = doc.model_copy(deep=True)
    doc_abs.definitions[0].absence_coded_negative = True
    journal = {"analyses": [c0], "builder_definitions": []}
    assert set(bound_findings(doc_abs, ctx, journal)) == {"evidence_unavailable"}

    empty = doc.model_copy(update={"estimates": [], "definitions": []})
    for bad in (
        None,
        {"analyses": ["not_a_dict"]},
        {"analyses": [], "builder_definitions": ["not_a_dict"]},
    ):
        assert list(bound_findings(empty, ctx, bad)) == ["evidence_unavailable"]


@pytest.mark.parametrize(
    "missing",
    [
        "model",
        "covariates",
        "generation",
        "digest",
        "definition",
        "count",
        "tool",
        "basis",
        "invalid_basis",
        "invalid_bounds",
        "population",
        "invalid_digest",
    ],
)
def test_matching_incomplete_receipts_are_unavailable(native, missing):
    ctx, run = native
    doc, journal = run(overlap=True), read_analysis(ctx)
    _checked(review_manuscript(ctx, doc, _MARKDOWN), ctx, "outcome_before_exposure")
    [call], [build] = journal["analyses"], journal["builder_definitions"]
    if missing == "model":
        call["effective_arguments"].pop("model")
    elif missing == "covariates":
        call["effective_arguments"]["model"].pop("covariates")
    elif missing == "generation":
        build["population_context"].pop("generation")
    elif missing == "digest":
        build["concept_dict_fingerprint"].pop("concept_dict_sha")
    elif missing == "invalid_digest":
        build["concept_dict_fingerprint"]["concept_dict_sha"] = "not-a-digest"
    elif missing == "population":
        build["population_context"] = {
            "generation": build["population_context"]["generation"]
        }
    elif missing in {"basis", "invalid_basis", "invalid_bounds"}:
        window = next(d["window"] for d in build["definitions"] if d["key"] == "lact")
        if missing == "basis":
            window.pop("basis")
        elif missing == "invalid_basis":
            window["basis"] = "unrecognized"
        else:
            window["end_hours"] = window["start_hours"] - 1
    elif missing == "count":
        call["estimates"][0].pop("n")
    elif missing == "tool":
        call["tool"] = "pe_methods_unrecorded"
    else:
        index = next(
            i for i, d in enumerate(build["definitions"]) if d["key"] == "lact"
        )
        build["definitions"][index] = {"key": "lact"}
        doc.definitions[0].note = None
        doc.definitions[0].absence_coded_negative = True
    path = ctx.workspace / "receipts/analysis_calls.json"
    path.write_text(json.dumps(journal))
    _checked(review_manuscript(ctx, doc, _MARKDOWN), ctx, "evidence_unavailable")


@pytest.mark.parametrize("conflict", ["stay-level", "duplicate", "basis", "bounds"])
def test_modeled_windows_require_consistent_evidence(native, conflict):
    ctx, run = native
    doc, journal = run(overlap=True), read_analysis(ctx)
    _checked(review_manuscript(ctx, doc, _MARKDOWN), ctx, "outcome_before_exposure")
    [build] = journal["builder_definitions"]
    rows = build["definitions"]
    lact = next(row for row in rows if row["key"] == "lact")
    if conflict == "stay-level":
        lact["window"] = "stay-level"
    elif conflict == "basis":
        lact["window"]["basis"] = "hours_from_hospital_admission"
    else:
        other = dict(lact, window=dict(lact["window"], start_hours=-2, end_hours=-1))
        if conflict == "duplicate":
            rows.append(other)
        else:
            lact.update(other)
    (ctx.workspace / "receipts/analysis_calls.json").write_text(json.dumps(journal))
    _checked(review_manuscript(ctx, doc, _MARKDOWN), ctx, "evidence_unavailable")


def test_modeled_windows_conflict_with_recorded_builder_arguments(native):
    ctx, run = native
    doc, journal = run(overlap=True), read_analysis(ctx)
    _checked(review_manuscript(ctx, doc, _MARKDOWN), ctx, "outcome_before_exposure")
    [call], [build] = journal["analyses"], journal["builder_definitions"]
    definition = next(d for d in build["definitions"] if d["key"] == "lact")
    copied = next(c for c in call["table"]["concepts"] if c["key"] == "lact")
    for column in (definition, copied):
        column["window"].update(start_hours=-2, end_hours=-1)
    (ctx.workspace / "receipts/analysis_calls.json").write_text(json.dumps(journal))
    _checked(review_manuscript(ctx, doc, _MARKDOWN), ctx, "evidence_unavailable")


@pytest.mark.parametrize(
    "extra",
    [
        "@comment{supplement,\n  note = {PMID: 810314},\n}\n",
        '@preamble{"PMID: 810314"}\n',
        "note = {PMID: 810314},\n",
    ],
)
def test_bibtex_identifiers_outside_citation_fields_refuse(native, artifacts, extra):
    ctx, run = native
    doc = run()
    bundle = LiteratureBundle(
        research_question="Synthetic study",
        citations=[
            CitationRecord(
                key="synthetic", title="Synthetic", year="2016", pmid="26903338"
            )
        ],
        screening_decisions=[
            dict(
                citation_key="synthetic",
                source="pubmed",
                disposition="include",
                evidence_role="definition",
                rationale="seed",
            )
        ],
    )
    staged = {**artifacts, _BIB: render_bibtex(bundle).encode()}
    assert b"PMID:" in staged[_BIB]
    assert isinstance(review_manuscript(ctx, doc, _MARKDOWN, staged), bytes)
    staged[_BIB] += extra.encode()
    _checked(
        review_manuscript(ctx, doc, _MARKDOWN, staged), ctx, "aggregate_disclosure"
    )


def test_absence_and_pin_require_the_modeled_concept(native):
    ctx, run = native
    doc = run()
    journal = read_analysis(ctx)
    [build] = journal["builder_definitions"]
    lact = next(d for d in build["definitions"] if d["key"] == "lact")
    claim = doc.definitions[0]
    claim.absence_coded_negative = True
    path = ctx.workspace / "receipts/analysis_calls.json"
    path.write_text(json.dumps(journal))
    _checked(review_manuscript(ctx, doc, _MARKDOWN), ctx, "definition_mismatch")

    lact["absence_semantics"] = "missing_is_unknown"
    other = dict(
        lact,
        key="other_lactate",
        source_concept="other_lactate",
        absence_semantics="explicit_negative",
        definition_id="other_lactate@v1",
        rule_elements={"code_list": _cl({"definition_id": "other_lactate@v1"})},
    )
    build["definitions"].append(other)
    path.write_text(json.dumps(journal))
    _checked(review_manuscript(ctx, doc, _MARKDOWN), ctx, "definition_mismatch")
    claim.variant, claim.note = "other_lactate", "Executed other_lactate@v1."
    _checked(review_manuscript(ctx, doc, _MARKDOWN), ctx, "definition_mismatch")


def test_aggregate_small_cells_undeclared_profile_and_flow_monotonicity(native):
    ctx, run = native
    base, fs = run(), FlowStep
    e = Estimate(
        id="e1",
        label="M",
        measure="OR",
        method="logistic",
        estimate=1.2,
        n=80,
        events=3,
        supported=True,
    )
    cases = (
        (
            {"cohort_flow": [fs(step="A", n=100), fs(step="B", n=97, excluded=3)]},
            "aggregate_disclosure",
        ),
        ({"estimates": [e]}, "aggregate_disclosure"),
        ({"database": "undeclared_private_db"}, "aggregate_disclosure"),
        (
            {"cohort_flow": [fs(step="A", n=100), fs(step="B", n=500, excluded=None)]},
            "cohort_flow_mismatch",
        ),
        (
            {
                "cohort_flow": [
                    fs(step="A", n=100),
                    fs(step="G", n=None),
                    fs(step="B", n=500),
                ]
            },
            "cohort_flow_mismatch",
        ),
    )
    for upd, rule in cases:
        assert rule in list(aggregate_findings(base.model_copy(update=upd), ctx))
    ok = [
        fs(step="A", n=100),
        fs(step="B", n=80, excluded=None),
        fs(step="C", n=80, excluded=0),
    ]
    assert (
        list(aggregate_findings(base.model_copy(update={"cohort_flow": ok}), ctx)) == []
    )


def test_dx2d_definition_versions_and_pinned_definitions(native):
    ctx, run = native
    doc, j = run(), read_analysis(ctx)
    call, build = j["analyses"][0], j["builder_definitions"][0]
    lact = next(r for r in build["definitions"] if r["key"] == "lact")
    pin = {"kdigo_aki": "reference_and_source_native_v2"}
    call["table"]["concepts"].append(
        {"key": "other_concept", "definition_versions": pin}
    )
    lact["definition_id"] = "kdigo_aki@1"
    lact["rule_elements"]["code_list"] = _cl(
        "concept_dict_unregistered", "engine_default"
    )
    doc.definitions = _d("exposure", "lact", note="Executed kdigo_aki@1.")
    assert list(bound_findings(doc, ctx, j)) == []

    lcol = next(c for c in call["table"]["concepts"] if c["key"] == "lact")
    lcol["definition_versions"] = pin
    assert list(bound_findings(doc, ctx, j)) == ["evidence_unavailable"]
    lcol.pop("definition_versions")

    sep3 = {
        **lact,
        "key": "sep3",
        "source_concept": "sep3",
        "definition_id": "sep3@v1",
        "rule_elements": {"code_list": _cl({"definition_id": "sep3@v1"})},
    }
    record_pinned_definitions(sep3, {"sep3": "zero_baseline"})
    build["definitions"].append(sep3)
    doc.definitions = _d("population", "sep3", note="sep3@zero_baseline")
    assert list(bound_findings(doc, ctx, j)) == []
    doc.definitions = _d("population", "sep3", note="sep3@v1")
    assert list(bound_findings(doc, ctx, j)) == ["definition_mismatch"]


def test_variant_lookup_timing_shorthand_and_population_pins(native):
    ctx, run = native
    doc, j = run(), read_analysis(ctx)
    build = j["builder_definitions"][0]
    lact = next(r for r in build["definitions"] if r["key"] == "lact")
    lact["absence_semantics"] = "missing_is_unknown"

    doc.definitions = _d(
        "exposure", "lact", variant="high_lactate_v1", absence_coded_negative=True
    )
    assert list(bound_findings(doc, ctx, j)) == ["definition_mismatch"]

    doc.definitions = _d("exposure", "lact", note="Measured lact@24h and lact@1.2h")
    assert list(bound_findings(doc, ctx, j)) == []

    build["definitions"].append(
        {
            **lact,
            "key": "sepsis3",
            "definition_id": "sepsis3@2016",
            "rule_elements": {"code_list": _cl("2016")},
        }
    )
    doc.definitions = _d("population", "sepsis3", note="sepsis3@2016")
    assert list(bound_findings(doc, ctx, j)) == []
    doc.definitions = _d("population", "sepsis3", note="sepsis3@2012")
    assert list(bound_findings(doc, ctx, j)) == ["definition_mismatch"]


@pytest.mark.parametrize("tool", ["pe_methods_psm", "pe_methods_iptw"])
def test_psm_iptw_and_open_ended_window_overlap(native, tool):
    ctx, run = native
    doc, j = run(), read_analysis(ctx)
    call, build = j["analyses"][0], j["builder_definitions"][0]
    lact = next(r for r in build["definitions"] if r["key"] == "lact")
    out = next(r for r in build["definitions"] if r["key"] == "synthetic_signal")
    call["tool"] = tool
    build["definitions"].append({**lact, "key": "adjustment", "window": "stay-level"})
    call["effective_arguments"]["model"] = {
        "treatment": "lact",
        "outcome": "synthetic_signal",
        "covariates": ["adjustment"],
        "effect": "odds_ratio",
    }
    b = "hours_from_icu_admission"
    lact["window"] = {"basis": b, "start_hours": 0, "end_hours": 48}
    out["window"] = {"basis": b, "start_hours": 24, "end_hours": 72}
    assert list(bound_findings(doc, ctx, j)) == ["outcome_before_exposure"]
    lact["window"]["end_hours"] = None
    assert list(bound_findings(doc, ctx, j)) == ["outcome_before_exposure"]
    lact["window"]["end_hours"] = True
    assert list(bound_findings(doc, ctx, j)) == ["evidence_unavailable"]
