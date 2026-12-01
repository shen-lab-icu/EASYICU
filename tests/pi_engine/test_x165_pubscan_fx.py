"""X165 fix round: reviewer probes for the sandbox publication scan (synthetic fixtures only)."""

import json
import re
from pathlib import Path

import pymupdf
import pytest

from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.registry import dispatch
from easyicu.pi_engine.sandbox import SandboxPublishBlockedError, _artifacts, _prepare_stage, _publish

SVG = '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink">{}</svg>'
XMP = (
    "<?xpacket begin='' id='W5M0MpCehiHzreSzNTczkc9d'?><x:xmpmeta xmlns:x='adobe:ns:meta/'>{}<rdf:RDF xmlns:rdf="
    "'http://www.w3.org/1999/02/22-rdf-syntax-ns#'/></x:xmpmeta><?xpacket end='w'?>"
)
FO = '<foreignObject width="9" height="9"><div xmlns="http://www.w3.org/1999/xhtml" class="a"/></foreignObject>'


def _pdf(text: str, attach: bool = False, hidden: str = "", js: str = "", label: str = "", cat=(), xmp="") -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    for key, value in cat:
        doc.xref_set_key(doc.pdf_catalog(), key, value.replace("PAGE", f"{page.xref} 0 R"))
    if xmp:
        doc.set_xml_metadata(xmp)
    if js:
        doc.xref_set_key(doc.pdf_catalog(), "OpenAction", f"<</S/JavaScript/JS({js})>>")
    if label:
        doc.set_page_labels([{"startpage": 0, "prefix": label, "style": "D", "firstpagenum": 1}])
    page.insert_text((72, 72), text)
    if hidden:
        page.insert_text((72, 144), hidden, oc=doc.add_ocg("layer", on=False))
    if attach:
        doc.embfile_add("fixture.txt", b"synthetic n=3")
    raw = doc.tobytes()
    doc.close()
    return raw


def _imshow(kind: str = "imshow", fmt: str = "svg") -> bytes:
    import io

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    if kind == "imshow":
        fig.colorbar(ax.imshow([[1, 2], [3, 4]]))
    elif kind in ("fill_between", "violin"):  # FillBetweenPolyCollection_<n> group ids
        ax.fill_between([0, 1, 2], [0.1, 0.2, 0.3], [0.3, 0.4, 0.5])
        if kind == "violin":
            ax.violinplot([[1, 2, 3, 4], [2, 3, 4, 5]])
    elif kind == "hatch":  # h<10hex> pattern ids, referenced from style="fill: url(#h...)"
        ax.bar(["a", "b"], [20, 30], hatch="//", fill=False)
    elif kind == "cmap12":  # the 11th collection id is Ca_0_<10hex>
        for j in range(12):
            ax.scatter([1, 2, 3], [j, j, j], c=[1, 2, 3])
    elif kind == "scatter":
        ax.scatter([1, 2, 3], [2, 1, 3], c=[1, 2, 3], label="arm")
        ax.legend()
    else:
        ax.bar(["a", "b"], [20, 30])
    ax.set_title("Summary")
    buffer = io.BytesIO()
    fig.savefig(buffer, format=fmt)
    plt.close(fig)
    return buffer.getvalue()


def _scan(tmp_path: Path, area: str, name: str, body: bytes) -> str | None:
    stage = tmp_path / "stage"
    path = stage / area / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body)
    try:
        list(_publish(stage, tmp_path / "ws", "syn", [(area, Path(name))], min_cell=10))
    except SandboxPublishBlockedError as exc:
        assert exc.artifact == f"{area}/artifact-1" and name not in str(exc)
        return exc.rule
    return None


@pytest.mark.parametrize(
    ("area", "name", "body", "rule"),
    [
        ("code", "sub/chart.svg.txt", SVG.format("<text>n=3</text>").encode(), "small_cell"),
        ("code", "chart.pdf.txt", _pdf("n=3"), "small_cell"),
        ("code", "chart.svg.py", SVG.format('<g data-n="&#51;"/>').encode(), "small_cell"),
        ("code", "blob.bin", b"synthetic", "unsafe_artifact"),
        ("code", "notes.txt", b"count: 3\n", "small_cell"),
        ("code", "helper.py", b"# synthetic helper\n", "unsafe_artifact"),
        ("code", "leak.py", b"deaths_n = 3\n", "unsafe_artifact"),
        ("results", "anchor.md", b"# Summary\ndeaths_nonmissing_n: 0\n", "small_cell"),
        ("results", "nmiss.md", b"# Summary\nn_missing: 0, n=20\n", None),
        ("results", "recmiss.md", b"# Summary\n0 records missing, n=20\n", None),
        ("figures", "prop.svg", SVG.format("<text>events: 0.25</text>").encode(), None),
        ("figures", "attr.svg", SVG.format('<g n="3"/>').encode(), "small_cell"),
        ("figures", "ent.svg", b'<!DOCTYPE svg [<!ENTITY a "n=3">]>' + SVG.format("<text>A</text>").encode(), "unsafe_artifact"),
        ("figures", "pi.svg", b'<?xml version="1.0"?><?note n=3?>' + SVG.format("<text>A</text>").encode(), "unsafe_artifact"),
        ("figures", "datauri.svg", SVG.format('<a href="data:text/plain;base64,bj0z"><text>A</text></a>').encode(), "unsafe_artifact"),
        ("figures", "hidden.pdf", _pdf("Summary n=20", hidden="n=3"), "unsafe_artifact"),
        ("figures", "heat.svg", _imshow(), None),
        ("figures", "doctype.svg", b'<!DOCTYPE svg PUBLIC "deaths n=3" "x">' + SVG.format("<text>A</text>").encode(), "unsafe_artifact"),
        ("figures", "attlist.svg", b'<!DOCTYPE svg [<!ATTLIST g n CDATA "3">]>' + SVG.format("<g/>").encode(), "unsafe_artifact"),
        ("figures", "ns.svg", SVG.format('<g xmlns:q="urn:n=3"/>').encode(), "small_cell"),
        ("figures", "upper.svg", SVG.format('<a href="DATA:text/plain;base64,bj0z"><text>A</text></a>').encode(), "unsafe_artifact"),
        ("figures", "style.svg", SVG.format('<g style="background:url(data:text/plain;base64,bj0z)"/>').encode(), "unsafe_artifact"),
        ("figures", "badpng.svg", SVG.format('<image href="data:image/png;base64,bj0z"/>').encode(), "unsafe_artifact"),
        ("figures", "js.pdf", _pdf("Summary n=20", js="var n=3;"), "unsafe_artifact"),
        ("figures", "label.pdf", _pdf("Summary n=20", label="n=3 "), "small_cell"),
        ("figures", "mpl.pdf", _imshow("bar", "pdf"), None),
        ("results", "pdfnote.md", b"# Summary\nSaved as %PDF-1.7, n=20.\n", None),
        ("results", "z00.txt", b"count: 0.0\n", "small_cell"),
        ("results", "zlist.txt", b"counts: 0,12,40\n", "small_cell"),
        ("results", "notmiss.md", b"# Summary\ndeaths_not_missing: 0\n", "small_cell"),
        ("results", "chart.svg", SVG.format("<text>Summary</text>").encode(), None),
        ("results", "bad.svg", SVG.format("<text>n=3</text>").encode(), "small_cell"),
        ("results", "q.svg", SVG.format('<g data-n="&quot;3&quot;"/>').encode(), "small_cell"),
        ("results", "p.svg", SVG.format('<g aria-label="n%3D3"/>').encode(), "small_cell"),
        ("results", "h.svg", SVG.format('<a href="#n=3"><text>A</text></a>').encode(), "small_cell"),
        ("results", "x.svg", SVG.format('<a xlink:href="#n%3D3"><text>A</text></a>').encode(), "small_cell"),
        ("results", "z.svg", SVG.format('<g data-n="&#48;"/>').encode(), "small_cell"),
        ("figures", "z2.svg", SVG.format("<text>count: 0</text>").encode(), "small_cell"),
        ("figures", "zero.pdf", _pdf("count: 0"), "small_cell"),
        ("figures", "att.pdf", _pdf("n=20", attach=True), "unsafe_artifact"),
        ("figures", "ok.pdf", _pdf("Summary n=20"), None),
        ("results", "signed.txt", b"count: +0\n", "small_cell"),
        ("results", "bold.md", b"# Summary\n**count:** 0\n", "small_cell"),
        ("results", "code.md", b"# Summary\n`count`: `0`\n", "small_cell"),
        ("results", "json.md", b'{"n": "+0"}\n', "small_cell"),
        ("results", "benign.md", b"# Summary\nAt hour 0, mean was 0.0 (IQR 0-2), n=20.\n", None),
        ("results", "t1.json", b'{"admit_time_n_count":45658}', "timestamp_blocked"),
        ("results", "t2.json", b'{"ADMIT_TIME_COUNT_N":45658}', "timestamp_blocked"),
        ("results", "t3.txt", b"ADMIT_TIME_COUNT_N=45658\n", "timestamp_blocked"),
        ("results", "dur.json", b'{"time_hours_n":20}', None),
        ("results", "mix1.csv", b"time_hours_events_count,mean\n25,1.2\n", None),
        ("results", "mix2.csv", b"time_hours_records_n,mean\n25,1.2\n", None),
        ("figures", "mk.svg", SVG.format('<use xlink:href="#m012345678a"/><text>Summary</text>').encode(), None),
        ("figures", "miss.svg", SVG.format('<g data-missing="0" data-n="20"/>').encode(), None),
        ("figures", "nsq1.svg", SVG.format("<g xmlns:q=\"urn:a'b deaths n=3\"/>").encode(), "small_cell"),
        ("figures", "nsq2.svg", SVG.format("<g xmlns:q='urn:a\"b deaths n=3'/>").encode(), "small_cell"),
        ("figures", "nsq4.svg", SVG.format("<g xmlns:q='urn:x\"count: 3'/>").encode(), "small_cell"),
        ("figures", "nsq3.svg", SVG.format("<g xmlns=\"urn:it's n=3\"/>").encode(), "small_cell"),
        ("figures", "nsdot.svg", SVG.format('<g xmlns:a\u00b7b="urn:n=3"/>').encode(), "small_cell"),
        ("figures", "cref.svg", SVG.format('<g filter="url(#C1700000000_0_abcdefabcd)"/>').encode(), "identifier_key"),
        ("figures", "cid.svg", SVG.format('<path id="C30001234_0_abcdefabcd" d="M0 0"/>').encode(), "identifier_key"),
        ("figures", "chref.svg", SVG.format('<use xlink:href="#C0_30001234_abcdefabcd"/>').encode(), "identifier_key"),
        ("figures", "sdata.svg", SVG.format("<style>g{fill:url(data:text/plain;base64,bj0z)}</style>").encode(), "unsafe_artifact"),
        ("figures", "sesc.svg", SVG.format(FO + '<style>.a::before{content:"deaths n\\3d 3"}</style>').encode(), "unsafe_artifact"),
        ("figures", "sok.svg", SVG.format("<style>*{stroke-linejoin: round; stroke-linecap: butt}</style>").encode(), None),
        ("figures", "xmppi.pdf", _pdf("Summary n=20", xmp=XMP.format("<?foo deaths n=3?>")), "unsafe_artifact"),
        ("figures", "xmpdt.pdf", _pdf("Summary n=20", xmp='<!DOCTYPE x PUBLIC "deaths n=3" "y">' + XMP.format("")), "unsafe_artifact"),
        ("figures", "xmpok.pdf", _pdf("Summary n=20", xmp=XMP.format("")), None),
        ("figures", "xfa.pdf", _pdf("Summary n=20", cat=[("AcroForm", "<</Fields[]/XFA(deaths n=3)>>")]), "unsafe_artifact"),
        ("figures", "dests.pdf", _pdf("Summary n=20", cat=[("Names", "<</Dests<</Names[(deaths n=3)[PAGE/Fit]]>>>>")]), "small_cell"),
    ],
)
def test_publication_probe(tmp_path, area, name, body, rule):
    assert _scan(tmp_path, area, name, body) == rule


def test_xmp_packet_framing(tmp_path):
    begin, xml, end = re.split(r"(?<=\?>)(?=<x)|(?=<\?xpacket end)", XMP.format(""))
    for packet in (
        begin.replace("''", "'n=3'") * 3 + xml + end,
        begin.replace("''", "'n 0'") + xml + end,
        begin * 2 + xml + end,
        begin + xml + end * 2,
        end + xml + begin,
        begin + xml,
        xml + end,
    ):
        pdf = _pdf("n=20", xmp=packet)
        assert _scan(tmp_path, "figures", "packet.pdf", pdf) == "unsafe_artifact"
    pdf = _pdf("n=20", xmp=XMP.format("").replace("''", "'\ufeff'"))
    assert _scan(tmp_path, "figures", "bom.pdf", pdf) is None


@pytest.mark.parametrize("value", ["a&#9;b\nc&#9;d", "x " * 31 + "yes", "x " * 31 + "ok"])
def test_xmp_short_labels(tmp_path, value):
    xmp = XMP.format(f"<summary>{value}</summary>")
    pdf = _pdf("Aggregate n=20", xmp=xmp)
    assert _scan(tmp_path, "figures", "summary.pdf", pdf) == (
        None if len(value) == 64 else "unsafe_artifact"
    )


@pytest.mark.parametrize("prefix", ["h", "m", "p", "C0_0_", "image"])
def test_decimal_svg_tail_is_scanned(tmp_path, prefix):
    token = prefix + "0030001234"
    for attr in (f'id="{token}"', f'xlink:href="#{token}"', f'filter="url(#{token})"'):
        svg = SVG.format(f"<g {attr}/>").encode()
        assert _scan(tmp_path, "figures", "tail.svg", svg) == "identifier_key"


def test_embedded_png_needs_the_file_checks(tmp_path):
    import base64
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (2, 2)).save(buf, format="PNG")
    forged = b"n=3;n=3;" + buf.getvalue()[8:]  # signature bytes are free payload unless checked
    svg = SVG.format(f'<image href="data:image/png;base64,{base64.b64encode(forged).decode()}"/>')
    assert _scan(tmp_path, "figures", "sig.svg", svg.encode()) == "unsafe_artifact"


@pytest.mark.parametrize("kind", ["imshow", "scatter", "bar", "hatch", "fill_between", "violin", "cmap12", "bar.pdf"])
def test_matplotlib_random_ids_publish(tmp_path, kind):
    kind, _, fmt = kind.partition(".")
    for i in range(20):
        figure = _imshow(kind, fmt or "svg")
        decimal_id = not fmt and re.search(rb'id="(?:[mph]|image|C\w+_)\d{10}"', figure)
        actual = _scan(tmp_path / str(i), "figures", f"{kind}.{fmt or 'svg'}", figure)
        assert actual == ("identifier_key" if decimal_id else None)


def test_structural_refusal_keeps_opaque_token(tmp_path):
    stage = tmp_path / "stage"
    stage.mkdir()
    _prepare_stage(stage)
    (stage / "results" / "report.csv").symlink_to(stage / "results" / "missing.csv")
    with pytest.raises(SandboxPublishBlockedError) as blocked:
        _artifacts(stage)
    assert (blocked.value.artifact, blocked.value.rule) == ("results/artifact-1", "unsafe_artifact")


def _ctx(tmp_path: Path) -> ToolContext:
    (tmp_path / "tables").mkdir(exist_ok=True)
    return ToolContext("session", "run", tmp_path, {}, EngineConfig(engine="pi", min_cell=15), tmp_path / "guard.jsonl")


@pytest.mark.parametrize(
    ("target", "body", "secret"),
    [
        ("results/nested/mean_3.71.csv", "group,n\nalpha,3\n", "3.71"),
        ("results/report.subject_id.SYN12345.json", '{"subject_id":"SYN12345"}', "SYN12345"),
        ("code/sub/chart.svg.txt", "<svg><text>n=3</text></svg>", "chart"),
        ("results/x3.svg", "<svg xmlns=\"http://www.w3.org/2000/svg\" xmlns:q=\"urn:x'deaths n=3\"><text>A</text></svg>", "x3"),
    ],
)
def test_dispatch_refusal_never_echoes_filename(tmp_path, target, body, secret):
    code = (
        "from pathlib import Path\n"
        f"p = Path({target!r}); p.parent.mkdir(parents=True, exist_ok=True); p.write_text({body!r})\n"
        'print(\'{"aggregates":{"alpha":{"n":20}}}\')'
    )
    result = dispatch("pe_sandbox_run_python", {"code": code}, _ctx(tmp_path))
    assert result["status"] == "error" and result["error_code"] == "sandbox_artifact_blocked"
    assert secret not in json.dumps(result)
    assert re.fullmatch(r"(code|results)/artifact-\d+", result["data"].get("artifact", "results/artifact-1"))
    assert not list((tmp_path / "results").rglob("*.*")) and not list((tmp_path / "code").rglob("generated/*"))


def test_dispatch_publishes_results_figure(tmp_path):
    code = (
        "from pathlib import Path\n"
        "Path('results/chart.svg').write_text('<svg xmlns=\"http://www.w3.org/2000/svg\"><text>Summary</text></svg>')\n"
        'print(\'{"aggregates":{"alpha":{"n":20}}}\')'
    )
    result = dispatch("pe_sandbox_run_python", {"code": code}, _ctx(tmp_path))
    assert result["status"] == "ok" and any(p.endswith("/chart.svg") for p in result["files"])
