import pytest

from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.registry import dispatch
from easyicu.pi_engine.tools_results import _packet_citations, _parse_bibtex
from test_m1c_results import COMPLETE_MANUSCRIPT


@pytest.mark.parametrize(
    "bib, expected",
    [
        ('@article{k, title={Alpha} # " beta" # 42}', "Alpha beta42"),
        (
            '@string{abbr="Alpha" # { beta}} @preamble{abbr # 42} @article{k, title=ABBR}',
            "Alpha beta",
        ),
    ],
)
def test_joined_values(bib, expected):
    valid, entries = _parse_bibtex(bib)
    assert valid and entries[0][2]["title"] == expected
    assert _parse_bibtex(entries[0][1])[0]


@pytest.mark.parametrize(
    "bib",
    [
        "@article{k, title=unknown}",
        "@string{x={ok} #}",
        "@string{x=unknown}",
        "@preamble{{ok} #}",
        "@preamble{unknown}",
        "@string{x=y} @string{y={later}}",
    ],
)
def test_malformed_values_fail(bib):
    assert not _parse_bibtex(bib)[0]


@pytest.mark.parametrize("kind", ["article{k, title=", "string{x=", "preamble{"])
def test_joining_and_brace_balance(kind):
    assert _parse_bibtex("@article{k, title={a} # {b}}")[0]
    assert not _parse_bibtex("@" + kind + '"{broken"}')[0]


def test_invalid_packet_does_not_return_partial_entries(tmp_path):
    (tmp_path / "references.bib").write_text(
        "@article{k, title={Synthetic}} @string{x=unknown}"
    )
    ctx = ToolContext(
        "synthetic",
        "miiv",
        tmp_path,
        {},
        EngineConfig(engine="pi"),
        tmp_path / "guard.jsonl",
        literature_packet=tmp_path,
    )
    assert not _packet_citations(ctx)


def test_invalid_directive_keeps_typed_export_reason(tmp_path):
    ctx = ToolContext(
        "synthetic",
        "miiv",
        tmp_path,
        {},
        EngineConfig(engine="pi"),
        tmp_path / "guard.jsonl",
    )
    assert (
        dispatch(
            "pe_results_record",
            {
                "question": "Synthetic",
                "database": "miiv",
                "estimates": [
                    {
                        "id": "primary",
                        "label": "Synthetic",
                        "measure": "OR",
                        "estimate": 1.2,
                        "ci_low": 0.9,
                        "ci_high": 1.6,
                        "p_value": 0.2,
                        "n": 40,
                        "events": 12,
                        "method": "logistic",
                    }
                ],
            },
            ctx,
        )["status"]
        == "ok"
    )
    ms = tmp_path / "manuscript"
    ms.mkdir()
    (ms / "manuscript.md").write_text("## Results\n\nSynthetic.\n" + "\n\n" + COMPLETE_MANUSCRIPT)
    (ms / "manuscript.pdf").write_bytes(b"%PDF-1.4\n%%EOF\n")
    (ms / "references.bib").write_text("@string{x=unknown} @article{k, title={ok}}")
    result = dispatch("pe_export_package", {}, ctx)
    assert result["data"]["reason"] == "empty_bibliography"
