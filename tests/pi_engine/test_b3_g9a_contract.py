import json
import runpy
from types import SimpleNamespace

import pytest
import test_g9_review as helpers
from easyicu.pi_engine.registry import dispatch

ctx, write = helpers.ctx, helpers.write


def read(ctx, report):
    write(ctx, 'manuscript/manuscript.md', '## Methods\nReplication with EasyICU.')
    write(ctx, "results/replay_deviation.json", report)
    return dispatch('pe_validators_replication_claims', {'from_records': True}, ctx)


@pytest.mark.parametrize("report,expected", [
    ({'estimates': {}, 'summary': {}, 'extra': 'ignored'}, "no_estimates"),
    (dict({'estimates': {}, 'summary': {}, 'extra': 'ignored'}, schema_version=1), "no_estimates"),
    ({'estimates': {'synthetic': {'recorded': 1.0, 'replayed': 1.0, 'abs_diff': 0.0, 'rel_diff': 0.0, 'tolerance': 0.1, 'passed': True, 'extra': 'ignored'}}, 'summary': {'ref_remaps': 1}}, "ok"),
])
def test_reader_accepts_legacy_and_additive_fields(ctx, report, expected):
    result = read(ctx, report)
    assert result["status"] == "ok"
    if expected == "no_estimates":
        assert result["data"]["replay_status"] == expected


@pytest.mark.parametrize("content,reason", [
    ('{', 'replay_artifact_unreadable'),
    ('{"estimates":{},"summary":{"x":NaN}}', 'replay_artifact_unreadable'),
    ('{"schema_version":2,"deltas":{},"meta":{}}', 'replay_schema_unsupported'),
    ('{"estimates": {}, "summary": {}, "extra": NaN}', 'replay_artifact_unreadable'),
    ('{"estimates":{},"summary":{},"extra":1e500}', 'replay_artifact_unreadable'),
])
def test_unreadable_or_future_version(ctx, content, reason):
    result = read(ctx, content)
    assert result.get("error_code") == "pe_tool_failed"
    assert result["data"].get("reason") == reason


@pytest.mark.parametrize('mode', ['error', 'exception', 'drift', 'success', 'nonstring', 'partial'])
def test_writer_continues_and_preserves_only_passed_refs(ctx, monkeypatch, mode):
    monkeypatch.syspath_prepend('tools/pi_engine')
    import gateway_pi
    before = {'id': 'old', 'estimate': 1.0, 'label': 'x', 'measure': 'x', 'supported': True}
    after = {**before, 'id': True if mode == 'nonstring' else 'new', 'estimate': 2.0 if mode == 'drift' else 1.0}
    calls = [{'tool': 'first', 'arguments': {}, 'estimates': [before]}, {'tool': 'second', 'arguments': {'estimate_ref': 'old'}, 'estimates': []}]
    if mode == 'partial':
        after = {**before, 'id': 'new'}
        calls[0]['estimates'].append({**before, 'id': 'sibling'})
    script = ctx.workspace / 'code' / 'replay.py'
    gateway_pi.PiGateway.write_replay(SimpleNamespace(call_log=calls, source={}), script)
    main = runpy.run_path(str(script))['main']
    seen = []
    def dispatch_call(tool, args, _ctx):
        seen.append(args)
        if tool == 'first' and mode == 'exception':
            raise RuntimeError()
        if tool == 'first' and mode == 'error':
            return {'status': 'error', 'error_code': 'synthetic_failure'}
        return {'status': 'ok', 'data': {'estimates': ([after, {**after, 'id': 'changed', 'estimate': after['estimate'] + 1}] if mode == 'partial' else [after]) if tool == 'first' else []}}
    main.__globals__['dispatch_recorded'] = dispatch_call
    (ctx.workspace / 'results').mkdir(exist_ok=True)
    (ctx.workspace / 'results/result_tables.json').write_text('{}', encoding='utf-8')
    if mode in {'error', 'exception', 'drift', 'partial'}:
        message = "replay estimate mismatch" if mode in {"drift", "partial"} else {"error": "synthetic_failure", "exception": "RuntimeError"}[mode]
        with pytest.raises(SystemExit, match=f"^first: {message}$"):
            main(ctx.workspace)
    else:
        main(ctx.workspace)
    report = json.loads((ctx.workspace / 'results/replay_deviation.json').read_text())
    assert report['schema_version'] == 1
    failed = mode in {'error', 'exception', 'drift', 'partial'}
    assert [row['passed'] for row in report['calls']] == [not failed, True]
    if failed:
        assert report['calls'][0]['error'] == {'error': 'synthetic_failure', 'exception': 'RuntimeError', 'drift': 'replay_estimate_mismatch', 'partial': 'replay_estimate_mismatch'}[mode]
    assert seen[1]['estimate_ref'] == ('new' if mode == 'success' else 'old')
    assert report['summary']['ref_remaps'] == (1 if mode == 'success' else 0)
