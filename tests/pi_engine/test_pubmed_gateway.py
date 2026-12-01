"""Recorded E-utilities exchanges and opt-in live coverage through PI dispatch."""

from contextlib import contextmanager
from io import StringIO
import json
import os
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import pytest
import requests
from pydantic import ValidationError

from easyicu.pi_engine import pubmed
from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.receipts import dispatch_recorded
from easyicu.research_agent import literature

QUESTION = "Sepsis"
PMID = "23456789"
ABSTRACT = "A prospective cohort evaluated sepsis in intensive care."
SUMMARY = {
    "title": "Sepsis in intensive care", "pubdate": "2021",
    "authors": [{"name": "Tester A"}], "source": "Synthetic Medicine",
}
REPLIES = {
    "esearch.fcgi": json.dumps({"esearchresult": {"idlist": [PMID]}}).encode(),
    "esummary.fcgi": json.dumps(
        {"result": {"uids": [PMID], PMID: SUMMARY}}
    ).encode(),
    "efetch.fcgi": (
        f"<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>{PMID}</PMID>"
        f"<Article><Abstract><AbstractText>{ABSTRACT}</AbstractText></Abstract>"
        "</Article></MedlineCitation></PubmedArticle></PubmedArticleSet>"
    ).encode(),
}


@pytest.fixture
def gateway_factory(tmp_path, monkeypatch):
    tools = Path(__file__).resolve().parents[2] / "tools/pi_engine"
    monkeypatch.syspath_prepend(str(tools))
    from gateway_pi import PiGateway

    (tmp_path / "work").mkdir()
    packet = tmp_path / "docs/literature"
    packet.mkdir(parents=True)
    (packet / "references.bib").write_text(
        "@article{local_sepsis,title={Sepsis and care},year={2020}}", encoding="utf-8"
    )

    @contextmanager
    def make(*, config=None, stub=False):
        if config is None:
            config = EngineConfig(engine="pi", literature_strategy="pubmed", pubmed_question=QUESTION)
        fd = os.open(tmp_path, os.O_DIRECTORY)
        try:
            with PiGateway(
                f"/proc/self/fd/{fd}/pubmed.sock", run=tmp_path, stage={}, config=config,
                allowed_tools={"pe_literature_search"}, model="synthetic", stub=stub,
                relay=None, api_key=None, proxy_env={}, node_bin=None, pi_modules=None,
                event_sink=StringIO(), guard_sink=StringIO(), events_cls=object,
                utc_now_fn=lambda: "synthetic", source_override={},
            ) as gateway:
                yield gateway
        finally:
            os.close(fd)
            (tmp_path / "pubmed.sock").unlink(missing_ok=True)

    return make


@pytest.fixture
def wire(monkeypatch):
    clock = [0.0]
    calls, backoffs, faults = [], [], []

    def advance(delay):
        clock[0] += delay

    def backoff(delay):
        backoffs.append(delay)
        advance(delay)

    def send(_adapter, request, **kwargs):
        url = urlsplit(request.url)
        assert "Authorization" not in request.headers
        endpoint = url.path.rsplit("/", 1)[-1]
        calls.append((clock[0], url, parse_qs(url.query), kwargs["timeout"]))
        fault = faults.pop(0) if faults else None
        if isinstance(fault, Exception):
            raise fault
        response = requests.Response()
        response.request, response.url = request, request.url
        response.status_code = fault if isinstance(fault, int) else 200
        if fault == 302:
            response.headers["Location"] = "https://other.example/other"
        response._content = fault if isinstance(fault, bytes) else REPLIES[endpoint]
        response._content_consumed = True
        return response

    monkeypatch.setattr(literature, "_pubmed_next_request_at", 0)
    monkeypatch.setattr(literature, "monotonic", lambda: clock[0])
    monkeypatch.setattr(literature, "sleep", advance)
    monkeypatch.setattr(pubmed, "sleep", backoff)
    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", send)
    return calls, backoffs, faults


def search(gateway, query=QUESTION):
    return gateway.dispatch_tool("pe_literature_search", {"query": query, "limit": 3})


def assert_pubmed_metadata(result):
    assert result["status"] == "ok"
    assert result["guard"] == "passed"
    assert result["data"]["source"] == "pubmed"
    citations = list(result["data"]["citations"].values())
    assert 0 < len(citations) <= 3
    assert all(type(c.get("pmid")) is int and c.get("title") for c in citations)
    assert any(c.get("abstract") for c in citations)
    return citations


def test_recorded_pubmed(gateway_factory, wire):
    calls, _, _ = wire
    with gateway_factory() as gateway:
        citations = assert_pubmed_metadata(search(gateway))
    assert citations[0]["abstract"] == ABSTRACT
    assert [url.path.rsplit("/", 1)[-1] for _, url, _, _ in calls] == list(REPLIES)
    assert all(
        url.scheme == "https" and url.netloc == "eutils.ncbi.nlm.nih.gov"
        for _, url, _, _ in calls
    )
    assert all(
        p["tool"] == ["easyicu"] and {"email", "api_key"}.isdisjoint(p)
        for _, _, p, _ in calls
    )
    assert all(timeout == 5 for _, _, _, timeout in calls)
    assert calls[0][2]["term"] == [QUESTION]
    assert all(b[0] - a[0] >= 1 / 3 for a, b in zip(calls, calls[1:]))


@pytest.mark.parametrize(
    ("field", "value", "withheld"),
    [
        ("title", "Time to antibiotics in septic shock", 0),
        ("title", "Norepinephrine in 500 patients...", 1),
        ("doi", "10.1186/s13054-2020-01-15", 1),
        ("doi", "10.1186/s13054-2020-0015", 0),
        ("abstract", "Patients were observed on January 1, 2018.", 1),
        ("abstract", "Patients were observed on 2018-01-01.", 1),
        ("authors", [{"name": "Tester A, January 1, 2018"}], 1),
        ("source", "January 1, 2018", 1),
        ("pubdate", "January 1, 2021", 0),
        ("all", "Norepinephrine in 500 patients...", 2),
    ],
)
def test_citation_screen_through_gateway(gateway_factory, wire, field, value, withheld):
    question = "Time to antibiotics in septic shock"
    other = "23456790"
    records = {PMID: dict(SUMMARY), other: dict(SUMMARY)}
    if field == "doi":
        records[other]["articleids"] = [{"idtype": "doi", "value": value}]
    elif field == "all":
        for record in records.values():
            record["title"] = value
    elif field != "abstract":
        records[other][field] = value
    xml = REPLIES["efetch.fcgi"].replace(b"</PubmedArticleSet>", b"")
    if field == "abstract":
        second = REPLIES["efetch.fcgi"].split(b"<PubmedArticleSet>")[1]
        xml += second.replace(PMID.encode(), other.encode()).replace(ABSTRACT.encode(), value.encode())
    else:
        xml += b"</PubmedArticleSet>"
    wire[2].extend([
        json.dumps({"esearchresult": {"idlist": [PMID, other]}}).encode(),
        json.dumps({"result": {"uids": [PMID, other], **records}}).encode(),
        xml,
    ])
    config = EngineConfig(engine="pi", literature_strategy="pubmed", pubmed_question=question)
    with gateway_factory(config=config) as gateway:
        result = gateway.dispatch_tool("pe_literature_search", {"query": question, "limit": 5})
    assert (result["status"], result["guard"], result.get("error_code")) == ("ok", "passed", None)
    data = result["data"]
    assert type(data["citations_withheld"]) is int and data["citations_withheld"] == withheld
    if field == "all":
        assert data["source"] == "offline_staged"
        assert data["citations"]
    else:
        assert data["source"] == "pubmed"
        assert set(data["citations"]) == ({f"pmid_{PMID}"} if withheld else {f"pmid_{PMID}", f"pmid_{other}"})
        assert data["citations"][f"pmid_{PMID}"]["abstract"] == ABSTRACT
        if not withheld:
            assert data["citations"][f"pmid_{other}"]["year"] == 2021


@pytest.mark.parametrize(
    "email",
    [
        "stay_id=12345678", "n=50 patient_id=999999", "user@example.org\r\nX-Injected: 1",
        "user123456@example.org", "user@example123456.org", " user@example.org",
        "user@example.org\n", "u sér@example.org", "user@localhost", "user@-example.org",
        "u..ser@example.org", "x." * 45 + "x@example.org", None,
    ],
)
def test_contact_refused_at_config_and_transport(wire, email):
    with pytest.raises(ValidationError, match="pubmed_email") as error:
        EngineConfig(pubmed_email=email)
    assert error.value.errors()[0]["input"] is None
    if isinstance(email, str):
        assert email not in str(error.value)
        assert email not in error.value.json()
    assert pubmed.search(QUESTION, 3, email) is None
    assert not wire[0]


def test_contact_accepts_boundary_length(wire):
    email = "x." * 43 + "xx@example.org"
    assert len(email) == 100
    config = EngineConfig(pubmed_email=email)
    assert pubmed.search(QUESTION, 3, config.pubmed_email)["citations"]
    assert all(params["email"] == [email] for _, _, params, _ in wire[0])


def test_gateway_default_stub_and_proxy(gateway_factory, wire, monkeypatch):
    send = requests.adapters.HTTPAdapter.send
    proxy = "http://proxy.example:8443"

    def check_proxy(adapter, request, **kwargs):
        assert kwargs["proxies"]["https"] == proxy
        return send(adapter, request, **kwargs)

    with gateway_factory() as gateway:
        lightweight = SimpleNamespace(
            allowed_tools=gateway.allowed_tools, config=gateway.config, run=gateway.run,
            source={}, call_log=[],
        )
        result = type(gateway).dispatch_tool(lightweight, "pe_literature_search", {"query": QUESTION})
        assert result["guard"] == "passed" and result["data"]["source"] == "offline_staged"
        assert not wire[0]
        gateway.proxy_env = {"HTTPS_PROXY": proxy}
        monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", check_proxy)
        assert_pubmed_metadata(search(gateway))


@pytest.mark.network
@pytest.mark.skipif(os.environ.get("EASYICU_TEST_PUBMED_LIVE") != "1", reason="offline test mode")
def test_live_pubmed(gateway_factory):
    with gateway_factory() as gateway:
        result = search(gateway)
    if result.get("data", {}).get("source") == "offline_staged":
        print("PMID count: 0")
        pytest.skip("PubMed E-utilities unavailable")
    print(f"PMID count: {len(assert_pubmed_metadata(result))}")


@pytest.mark.parametrize(
    "payload",
    [
        {"n": 3},
        {"n": 50},
        {"stay_id": 55667788},
        {"map": 75.5},
        {"ward": "synthetic ward"},
        {"date": "2026-01-03"},
        {"time": 1777777777},
        {"api_key": "placeholder"},
    ],
)
def test_query_guard_refuses_synthetic_table_output(gateway_factory, wire, payload):
    calls, _, _ = wire
    with gateway_factory() as gateway:
        receipt = search(gateway, f"{QUESTION} {json.dumps(payload)}")
    assert receipt["error_code"] == "pubmed_query_refused"
    assert receipt["data"] == {}
    assert not calls


@pytest.mark.parametrize("query", ["", "  ", "AKI, aki", "aki,", ",aki", "aki,sepsis,%"])
def test_refuses_bad_selectors_before_egress(gateway_factory, wire, query):
    with gateway_factory() as gateway:
        assert search(gateway, query)["error_code"] == "pubmed_query_refused"
        for args in ({}, {"query": None}, {"query": QUESTION, "source": "pubmed"}):
            result = gateway.dispatch_tool("pe_literature_search", args)
            assert result["error_code"] == "pe_invalid_arguments"
    assert not wire[0]


def test_registered_keys_and_configured_contact(gateway_factory, wire):
    config = EngineConfig(
        engine="pi", literature_strategy="pubmed", pubmed_email="dev@example.org"
    )
    with gateway_factory(config=config) as gateway:
        assert_pubmed_metadata(search(gateway, " AKI, SOFA "))
    queries = [params for _, _, params, _ in wire[0]]
    assert all(p["email"] == ["dev@example.org"] for p in queries)
    assert queries[0]["term"] == ['"Aki" AND "SOFA Score (Total)"']
    assert "pubmed_email" not in config.model_dump()


@pytest.mark.parametrize(
    "question",
    [
        "Does acute kidney injury follow infection-related shock?",
        "Sepsis, acute kidney injury",
    ],
)
def test_original_question_is_allowed(gateway_factory, wire, question):
    config = EngineConfig(
        engine="pi", literature_strategy="pubmed", pubmed_question=question
    )
    with gateway_factory(config=config) as gateway:
        assert_pubmed_metadata(search(gateway, question))
    assert wire[0][0][2]["term"] == [question]


@pytest.mark.parametrize("question", [
    "stay_id: abc", "sepsis 50", "sepsis\nward", "???",
    "Does acute kidney injury (AKI) increase ICU mortality?",
])
def test_unsafe_question_configuration_is_refused(gateway_factory, wire, question):
    config = EngineConfig(
        engine="pi", literature_strategy="pubmed", pubmed_question=question
    )
    with gateway_factory(config=config) as gateway:
        assert search(gateway, question)["error_code"] == "pubmed_query_refused"
    assert not wire[0]


@pytest.mark.parametrize(
    "url",
    [
        "http://eutils.ncbi.nlm.nih.gov/entrez/eutils",
        "https://pubmed.ncbi.nlm.nih.gov",
        "https://eutils.ncbi.nlm.nih.gov.other.example",
        "https://other.example",
        "https://eutils.ncbi.nlm.nih.gov@other.example",
    ],
)
def test_other_origins_refused(wire, url):
    assert pubmed.PubMedGatewayClient(base_url=url)._http_get("esearch.fcgi", {}) is None
    assert pubmed.PubMedGatewayClient()._http_get("https://other.example", {}) is None
    assert not wire[0]


@pytest.mark.parametrize(
    "fault",
    [
        requests.Timeout(),
        OSError("synthetic transport failure"),
        302,
        b"{",
        b"{}",
        b'{"esearchresult":{"idlist":null}}',
        b'{"esearchresult":{"idlist":["not-a-pmid"]}}',
    ],
)
def test_unavailable_uses_staged_corpus(gateway_factory, wire, fault):
    calls, _, faults = wire
    faults.append(fault)
    with gateway_factory() as gateway:
        result = search(gateway)
        work = gateway.run / "work"
        context = ToolContext("replay", "replay", work, {}, gateway.config,
                              work / "guard_log.jsonl", gateway.run / "docs/literature")
        assert result == dispatch_recorded("pe_literature_search", {"query": QUESTION}, context)
    assert result["status"] == "ok"
    assert result["guard"] == "passed"
    assert result["data"]["source"] == "offline_staged"
    assert "local_sepsis" in result["data"]["citations"]
    assert len(calls) == 1


@pytest.mark.parametrize("status", [429, 500, 503])
def test_retry_backoff_and_pacing_across_calls(gateway_factory, wire, status):
    calls, backoffs, faults = wire
    faults.append(status)
    with gateway_factory() as gateway:
        assert_pubmed_metadata(search(gateway))
        assert_pubmed_metadata(search(gateway))
    assert len(calls) == 7
    assert backoffs == [1]
    assert calls[1][0] - calls[0][0] == 1
    assert all(b[0] - a[0] >= 1 / 3 for a, b in zip(calls, calls[1:]))


def test_offline_modes_and_linked_packets(gateway_factory, wire, tmp_path):
    packet = tmp_path / "docs/literature/references.bib"
    with gateway_factory(config=EngineConfig(engine="pi")) as gateway:
        assert search(gateway)["data"]["source"] == "offline_staged"
    packet.unlink()
    synthetic = tmp_path / "synthetic.txt"
    synthetic.write_text("synthetic")
    for link in (
        lambda: packet.symlink_to(synthetic),
        lambda: os.mkfifo(packet),
        lambda: os.link(synthetic, packet),
    ):
        link()
        with gateway_factory(stub=True) as gateway:
            result = search(gateway)
        assert result["status"] == "ok"
        assert result["data"]["source"] == "offline_staged"
        packet.unlink()
    assert not wire[0]
