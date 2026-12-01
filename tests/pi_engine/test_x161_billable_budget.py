"""Offline provider budget and continuation contract tests."""

from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import shutil
import subprocess
from threading import Event

import pytest

from easyicu.pi_engine.contracts import EngineConfig

TOOLS = Path(__file__).resolve().parents[2] / "tools/pi_engine"
MODEL = "gpt-6-luna"
LIMIT_ENV = "EASYICU_PI_TOKEN_BUDGET"


@pytest.fixture
def engine(monkeypatch):
    monkeypatch.syspath_prepend(str(TOOLS))
    monkeypatch.delenv(LIMIT_ENV, raising=False)
    import gateway_pi
    return gateway_pi


def _usage(uncached=17_000, reads=32_500, writes=500, output=1_000):
    return {
        "input_tokens": uncached + reads + writes,
        "input_tokens_details": {
            "uncached_tokens": uncached, "cached_tokens": reads, "cache_write_tokens": writes,
        },
        "output_tokens": output,
    }


def _gateway(engine, tmp_path, monkeypatch, usage, *, stop_handler=None):
    from sandbox_pi import import_s2432

    sink = io.StringIO()
    gateway = engine.PiGateway(
        "", run=tmp_path, stage={}, config=EngineConfig(), allowed_tools=set(), model=MODEL,
        stub=False, relay=None, api_key=None, proxy_env=None, node_bin=None, pi_modules=None,
        event_sink=sink, guard_sink=sink, events_cls=import_s2432("meter").Events,
        utc_now_fn=lambda: "synthetic", on_budget_stop=stop_handler,
    )

    gateway.scope_checked = True  # These turns exercise billing after the scope check.

    def forward(handler, _payload, selected, _index):
        event = {"type": "response.completed", "response": {"model": MODEL, "usage": usage}}
        line = f"data: {json.dumps(event)}\n".encode()
        handler._stream_sse([b'data: {"type":"response.created"}\n', line, line], selected)

    monkeypatch.setattr(engine._PiGatewayHandler, "_forward_codex", forward)
    return gateway


def _post(gateway, *, instructions="synthetic context for a repeated request. " * 1_300,
          messages=(), path="/v1/responses", raw=None, output=2_500):
    payload = raw if raw is not None else json.dumps({
        "model": MODEL, "stream": True, "instructions": instructions,
        "input": list(messages), "max_output_tokens": output,
    }, ensure_ascii=False).encode()
    handler = object.__new__(gateway.RequestHandlerClass)
    handler.server, handler.path = gateway, path
    handler.headers = {"Content-Length": str(len(payload))}
    handler.rfile, handler.wfile = io.BytesIO(payload), io.BytesIO()
    replies = []
    handler._send = lambda status, _mime, body=None: replies.append((status, json.loads(body) if body else None))
    handler.do_POST()
    return replies[0]


def test_thirty_cached_heavy_turns_fit_default_cap(engine, tmp_path, monkeypatch):
    with _gateway(engine, tmp_path, monkeypatch, _usage()) as gateway:
        assert gateway.budget.limit == 1_000_000
        for _ in range(30):
            assert _post(gateway)[0] == 200
        assert gateway.failure is None
        assert gateway.budget.stop is None
        assert gateway.events.usage_events == gateway.model_requests == 30
        assert gateway.budget.receipt() == {
            "limit": 1_000_000, "used": 652_500, "billable_equivalent_tokens": 652_500,
            "usage": dict(uncached_input_tokens=510_000, cache_read_tokens=975_000,
                          cache_write_tokens=15_000, output_tokens=30_000),
            "cache_weights_percent": {"read": 10, "write": 100},
        }


def test_uncached_turns_stop_and_host_can_raise_the_limit(engine, tmp_path, monkeypatch):
    with _gateway(engine, tmp_path, monkeypatch, _usage(50_000, 0, 0)) as gateway:
        for _ in range(19):
            assert _post(gateway)[0] == 200
        status, reply = _post(gateway)
        assert status == 429
        stop = reply["stop"]
        assert reply["error"]["code"] == stop["reason_code"] == "provider_budget_exhausted"
        assert (stop["used"], stop["limit"]) == (969_000, 1_000_000)
        assert all("969,000" in stop["message"][lang] for lang in ("zh", "en"))
        action = stop["continuation"]
        assert action == {"action": "continue_with_higher_budget", "proposed_limit": 2_000_000}
        assert gateway.model_requests == 19
        assert not gateway.continue_with_higher_budget({**action, "proposed_limit": 2_000_000.0})
        assert not gateway.continue_with_higher_budget({**action, "proposed_limit": 3_000_000})
        assert _post(gateway, path="/budget/continue", raw=json.dumps(action).encode())[0] == 404
        assert gateway.continue_with_higher_budget(action)
        assert not gateway.continue_with_higher_budget(action)
        assert _post(gateway)[0] == 200
        assert gateway.budget.used == 1_020_000


@pytest.mark.parametrize("first", [0, 1], ids=["success-first", "failure-first"])
def test_overlapping_requests_settle_and_refresh_the_stop(engine, tmp_path, monkeypatch, first):
    monkeypatch.setenv(LIMIT_ENV, "9000")
    started = [Event(), Event()]
    finish = [Event(), Event()]
    bounds = [0, 0]
    with _gateway(engine, tmp_path, monkeypatch, _usage(0, 1_000, 0, 10)) as gateway:
        forward = engine._PiGatewayHandler._forward_codex

        def overlap(handler, payload, selected, index):
            if index < 2:
                bounds[index] = len(payload) + 4096 + 50
                started[index].set()
                assert finish[index].wait(10)
            if index == 1:
                event = {"type": "response.completed", "response": {"model": MODEL}}
                handler._stream_sse([f"data: {json.dumps(event)}\n".encode()], selected)
            else:
                forward(handler, payload, selected, index)

        monkeypatch.setattr(engine._PiGatewayHandler, "_forward_codex", overlap)
        with ThreadPoolExecutor(max_workers=2) as pool:
            try:
                requests = []
                for index in range(2):
                    requests.append(pool.submit(_post, gateway, instructions="short request", output=50))
                    assert started[index].wait(10)
                denied_output = 50 if first == 0 else 8_000
                status, reply = _post(gateway, instructions="short request", output=denied_output)
                assert status == 429
                assert reply["stop"]["used"] == gateway.budget.billable == 0
                assert gateway.budget.used == sum(bounds)
                for index in (first, 1 - first):
                    finish[index].set()
                    assert requests[index].result(timeout=10)[0] == 200
            finally:
                for event in finish:
                    event.set()

        assert gateway.failure == "provider_usage_missing"
        assert gateway.model_requests == 2
        assert gateway.events.usage_events == 1
        assert gateway.budget.used == bounds[1] + 110
        assert gateway.budget.billable == 110
        if first == 0:
            assert gateway.budget.stop is None
        else:
            stop = gateway.budget.stop
            assert stop["used"] == 110
            assert all("110" in stop["message"][lang] for lang in ("zh", "en"))
            assert gateway.continue_with_higher_budget(stop["continuation"])
        assert _post(gateway, instructions="short request", output=50)[0] == 200
        assert gateway.budget.stop is None
        assert gateway.events.usage_events == 2
        assert gateway.budget.used == bounds[1] + 220
        assert gateway.budget.billable == 220


def test_host_approval_retries_the_denied_call(engine, tmp_path, monkeypatch):
    monkeypatch.setenv(LIMIT_ENV, "100")
    stops = []

    def approve(stop):
        stops.append(stop)
        return stop["continuation"]

    with _gateway(engine, tmp_path, monkeypatch, _usage(75, 0, 0, 20), stop_handler=approve) as gateway:
        assert _post(gateway, instructions="single request", output=50)[0] == 200
        assert len(stops) == gateway.model_requests == 1
        assert gateway.budget.limit == stops[0]["continuation"]["proposed_limit"] > 200
        assert gateway.budget.used == 95


def test_cli_prints_typed_stop_before_cap_exit(engine, tmp_path, monkeypatch, capsys):
    import launch_pi
    import sys

    monkeypatch.setenv(LIMIT_ENV, "100")
    monkeypatch.setattr(sys, "argv", ["launch_pi.py", "synthetic", str(tmp_path)])
    observed = []

    def run(*_args, on_budget_stop, **_kwargs):
        with _gateway(engine, tmp_path, monkeypatch, _usage(), stop_handler=on_budget_stop) as gateway:
            status, reply = _post(gateway, instructions="short request")
            assert status == 429
            observed.append(reply["stop"])
        return 124

    monkeypatch.setattr(launch_pi, "run_engine_pi", run)
    with pytest.raises(SystemExit) as exit_info:
        launch_pi.main()
    assert exit_info.value.code == 124
    assert json.loads(capsys.readouterr().err) == {"stop": observed[0]}


def test_reservation_covers_uncached_bytes_framing_and_max_output(engine, tmp_path, monkeypatch):
    messages = [{"role": "user", "content": [{"type": "input_text", "text": "短"}]}] * 40
    request = dict(model=MODEL, stream=True, instructions="Résumé", input=messages, max_output_tokens=16)
    payload = json.dumps(request, ensure_ascii=False).encode()
    bound = len(payload) + 4096 + 64 * 80 + 16
    monkeypatch.setenv(LIMIT_ENV, str(bound - 1))
    with _gateway(engine, tmp_path, monkeypatch, _usage(0, 20, 0, 16)) as gateway:
        assert _post(gateway, raw=payload)[0] == 429
        assert gateway.model_requests == 0

    monkeypatch.setenv(LIMIT_ENV, str(bound))
    with _gateway(engine, tmp_path, monkeypatch, _usage(bound - 16, 0, 0, 16)) as gateway:
        assert _post(gateway, raw=payload)[0] == 200
        assert gateway.failure is None
        assert gateway.budget.used == bound


@pytest.mark.parametrize("raw", [
    None, {}, {"input_tokens": 100, "output_tokens": 10},
    {**_usage(), "input_tokens_details": None},
    {**_usage(), "output_tokens": True},
    {**_usage(), "input_tokens": 49_999},
    {**_usage(), "output_tokens_details": {"reasoning_tokens": 1_001}},
    _usage(0, 0, 0, 0),
])
def test_missing_partial_and_invalid_usage_never_refunds(engine, tmp_path, monkeypatch, raw):
    with _gateway(engine, tmp_path, monkeypatch, raw) as gateway:
        assert _post(gateway)[0] == 200
        assert gateway.failure in {"provider_usage_missing", "provider_usage_invalid"}
        assert gateway.events.usage_events == 0
        assert gateway.budget.billable == 0 < gateway.budget.used


def test_raw_usage_above_reservation_is_flagged_even_with_discount(engine, tmp_path, monkeypatch):
    with _gateway(engine, tmp_path, monkeypatch, _usage(0, 30_000, 0, 0)) as gateway:
        assert _post(gateway, instructions="short request", output=16)[0] == 200
        assert gateway.budget.billable == 3_000
        assert gateway.failure == "provider_usage_exceeded_reservation"


def test_unknown_family_has_conservative_discount(engine):
    budget = engine.ProviderBudget("openai-codex", "gpt-60")
    for _ in range(100):
        reserved = budget.reserve(b"synthetic", 16)
        assert budget.settle(reserved, engine.ProviderUsage(0, 1, 1, 0))
    assert budget.used == 199


@pytest.mark.parametrize("payload", [
    b"", b'null', b'{"model":', b'{"stream":true}',
    b'{"model":"gpt-6-luna","model":"gpt-6-luna","stream":true}',
    b'{"model":"gpt-6-luna","stream":true,"max_output_tokens":NaN}',
    b'{"model":"gpt-6-luna","stream":true,"max_output_tokens":true}',
])
def test_invalid_requests_do_not_reach_the_budget(engine, tmp_path, monkeypatch, payload):
    with _gateway(engine, tmp_path, monkeypatch, _usage()) as gateway:
        assert _post(gateway, raw=payload)[0] == 400
        assert gateway.budget.used == gateway.model_requests == 0
        assert gateway.budget.stop is None


def test_bridge_sse_reports_four_components(tmp_path):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is required for the offline bridge")
    package = tmp_path / "@earendil-works/pi-coding-agent"
    (package / "dist").mkdir(parents=True)
    (package / "package.json").write_text('{"type":"module"}')
    (package / "dist/index.js").write_text("""
export class ModelRuntime {
  static async create() { return new ModelRuntime(); }
  async getAvailable() { return [{id: "gpt-6-luna"}]; }
  async completeSimple(_model, _context, options) {
    if (options.maxTokens !== 16) throw new Error("output reservation was discarded");
    return {content: [], usage: {input: 31, cacheRead: 43, cacheWrite: 53, output: 13, totalTokens: 140}};
  }
}
""")
    reply = subprocess.run(
        [node, str(TOOLS / "codex_bridge.mjs"), "--respond", MODEL],
        env={"PI_ENGINE_NODE_MODULES": str(tmp_path), "TMPDIR": str(tmp_path)},
        input=b'{"max_output_tokens":16,"input":[]}', capture_output=True, check=True, timeout=10,
    )
    completed = json.loads(reply.stdout.split(b"data: ")[-1])
    assert completed["type"] == "response.completed"
    assert completed["response"]["usage"] == {
        **_usage(31, 43, 53, 13), "total_tokens": 140,
        "output_tokens_details": {"reasoning_tokens": 0},
    }
