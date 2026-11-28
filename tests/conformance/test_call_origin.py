"""Exercise loader call origins without running the AST gate first."""

import re
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from importlib import import_module

import pytest

from tests.conformance.replay_fixtures import requests, synthetic_context
from tools import conformance
from tools.conformance import core
from tools.conformance import replay_selftest as replay
from tools.conformance.call_origin import CallOriginError, guard_calls


ROUTES = {
    "sys-modules": 'from sys import modules as loaded\nraw = loaded["easyicu.api.concepts"].load_concepts',
    "keyword-importlib": (
        "import importlib as loader\n"
        'raw = loader.import_module(name=".api.concepts", package="src.easyicu").load_concepts'
    ),
    "positional-importlib": (
        "import importlib as il\n"
        'raw = il.import_module(".api.concepts", "src.easyicu").load_concepts'
    ),
    "relative-dunder-import": (
        'raw = __import__("api.concepts", {"__package__": "src.easyicu"}, '
        'None, ("load_concepts",), 1).load_concepts'
    ),
    "absolute-dunder-import": (
        'raw = __import__("src.easyicu.api.concepts", fromlist=("load_concepts",)).load_concepts'
    ),
    "module-attribute": "from src.easyicu import api as bridge\nraw = bridge.load_concepts",
    "alternate-api": "from src.easyicu.api import load_concepts as raw",
    "alternate-charlson": "from src.easyicu.scores.comorbidity import load_comorbidity as raw",
    "lazy-export": "from src.easyicu import load_concepts as raw",
    "relative-api": "from .api import load_concepts as raw",
    "absolute-api": "from easyicu.api.concepts import load_concepts as raw",
    "review-relative": "from .api.concepts import load_concepts as raw",
    "review-module-alias": "from easyicu import api as bridge\nraw = bridge.load_concepts",
    "core-reflection": (
        "from .core import importlib as bridge\n"
        'raw = getattr(bridge, "import_module")("easyicu.api").load_concepts'
    ),
    "core-module": (
        "from tools.conformance import core as bridge\n"
        'raw = bridge.importlib.import_module("easyicu.api").load_concepts'
    ),
    "charlson-reexport": "from .concepts_charlson_ldchar import load_comorbidity as raw",
    "charlson-kernel": "from tools.conformance.concepts_charlson_ldchar import _comp_kernel as raw",
    "d2-comparator": "from .concepts_d2_ld5v import easy_reduce as raw",
    "d2-module": (
        "import tools.conformance.concepts_d2_ld5v as comparator\nraw = comparator.easy_reduce"
    ),
    "getattr-chain": (
        "from sys import modules as loaded\n"
        'raw = getattr(getattr(loaded["easyicu.api"], "concepts"), "load_" + "concepts")'
    ),
    "partial": (
        "from functools import partial\nfrom easyicu.api import load_concepts\n"
        'raw = partial(load_concepts, ["los_icu"], database="miiv")'
    ),
    "unwrapped": "from easyicu.api import load_concepts\nraw = load_concepts.__wrapped__",
    "base-loader": "from easyicu.base import BaseICULoader\nraw = BaseICULoader.load_concepts",
    "dictionary-loader": "from easyicu.concept.loader import load_concept_dict_cached as raw",
    "cache-loader": "from easyicu.api import load_concept_cached as raw",
}


@pytest.fixture
def ctx(tmp_path):
    with synthetic_context(tmp_path) as context:
        yield context


@pytest.mark.parametrize("route", ROUTES)
def test_prebound_loader_routes_fail_at_runtime(ctx, tmp_path, route):
    path = tmp_path / "concepts_probe.py"
    relative = route in {"relative-api", "review-relative"}
    package = "src.easyicu" if relative else "tools.conformance"
    namespace = {"__package__": package, "__name__": "tools.conformance.concepts_probe"}
    args = {"charlson-kernel": "ctx, spec, batch"}.get(route, "")
    origin = str(path)
    if route.startswith("d2-"):
        args, origin = "ctx, ctx.source", "concepts_d2_ld5v.py"
    binding = ROUTES[route]
    body = f"{binding}\ndef kernel(ctx, spec, batch):\n    return raw({args})\n"
    exec(compile(body, str(path), "exec"), namespace)
    spec = core.ConceptSpec(
        "probe", "los_icu", None, "max", None, "", "", kernel=namespace["kernel"]
    )
    suffix = r"\d+" if route.startswith("d2-") else str(len(body.splitlines()))
    with pytest.raises(CallOriginError, match=rf"from .*{re.escape(origin)}:{suffix}$"):
        core.easyicu_arm(ctx, spec, ctx.stays.tolist(), layer="L2")


def test_replay_rejects_and_reports_a_caught_call_to_the_receipt_recorder(
    ctx, monkeypatch
):
    from easyicu import api

    spec = next(
        s for s, layer in replay.arms() if s.name == "los_icu" and layer == "L2"
    )
    captured = []

    def kernel(ctx, spec, batch):
        try:
            api.load_concepts()
        except CallOriginError as exc:
            captured.append(str(exc))
        return ctx.load([spec.key], batch)[spec.key].set_index(core.ID)[spec.key]

    monkeypatch.setattr(replay, "arms", lambda: [(replace(spec, kernel=kernel), "L2")])
    _, status = next(replay.verify(ctx))
    assert len(captured) == 1 and status == f"FAIL {captured[0]}"
    assert re.search(
        r"product call load_concepts from .*test_call_origin\.py:\d+$", status
    )


def test_batch_execution_records_origin_and_restores_prebound_alias(ctx):
    from easyicu.api import load_concepts

    original_code = load_concepts.__code__

    def kernel(*_):
        return load_concepts()

    spec = core.ConceptSpec(
        "probe", "los_icu", None, "max", None, "", "", kernel=kernel
    )
    results, errors = {"L2": []}, {}
    core.run_layers(ctx, spec, ctx.stays.tolist(), results, errors)
    assert results == {"L2": []}
    [(origin, counts)] = errors["L2"].items()
    assert re.search(
        r"product call load_concepts from .*test_call_origin\.py:\d+$", origin
    )
    assert counts == (len(ctx.stays), 1)
    assert load_concepts.__code__ is original_code


def test_discovery_calls_fail_before_an_arm_is_registered(
    tmp_path, capsys, monkeypatch
):
    path = tmp_path / "concepts_origin_probe.py"
    path.write_text("from easyicu.api import load_concepts\nload_concepts()\n")
    monkeypatch.setattr(conformance, "__path__", [str(tmp_path)])
    monkeypatch.setattr(core, "__file__", str(tmp_path / "core.py"))
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    assert replay.main() == 1
    assert (
        f"inventory FAIL product call load_concepts from {path}:2"
        in capsys.readouterr().out
    )
    assert "tools.conformance.concepts_origin_probe" not in sys.modules


def replay_los(monkeypatch, ctx, **overrides):
    spec = next(s for s in core.discover() if s.name == "los_icu")
    monkeypatch.setattr(replay, "arms", lambda: [(replace(spec, **overrides), "L2")])
    return next(replay.verify(ctx))[1]


@pytest.mark.parametrize(
    "route",
    [
        "absolute-api",
        "alternate-api",
        "review-relative",
        "keyword-importlib",
        "review-module-alias",
        "sys-modules",
        "partial",
        "saved-default",
    ],
)
def test_review_replay_reports_prebound_routes(route, ctx, tmp_path, monkeypatch):
    path = tmp_path / "concepts_origin_probe.py"
    package = "src.easyicu" if route == "review-relative" else "tools.conformance"
    bindings = {"__package__": package}
    default = route == "saved-default"
    binding = ROUTES["absolute-api" if default else route]
    args = "ctx, spec, batch, raw=raw" if default else "ctx, spec, batch"
    source = f"{binding}\ndef kernel({args}):\n    return raw()"
    exec(compile(source, str(path), "exec"), bindings)
    result = replay_los(monkeypatch, ctx, kernel=bindings["kernel"])
    reason = f"product call load_concepts from {path}:{len(source.splitlines())}"
    assert result == f"FAIL {reason}"


def assert_batch_rejected(ctx, spec, reason):
    batch = ctx.stays.tolist()
    results, errors = {"L2": []}, {}
    core.run_layers(ctx, spec, batch, results, errors)
    assert errors == {"L2": {reason: (len(batch), 1)}}
    assert results == {"L2": []}


@pytest.mark.parametrize("runner", ["batch", "replay"])
def test_review_worker_loader_is_reported(runner, ctx, monkeypatch):
    def load(ctx, spec):
        [(args, options)] = requests(ctx, spec, "L2")
        raw = sys.modules["easyicu.api.concepts"].load_concepts
        table = raw(list(args[0]), **options)[spec.key]
        return core.unwrap(table).set_index(core.ID)[spec.key]

    def kernel(ctx, spec, batch):
        with ThreadPoolExecutor(max_workers=1) as executor:
            values = executor.submit(load, ctx, spec).result()
        if runner == "replay":
            tables = ctx.load([spec.key], batch)
            assert values.equals(tables[spec.key].set_index(core.ID)[spec.key])
        return values

    line = load.__code__.co_firstlineno + 3
    reason = f"product call load_concepts from {__file__}:{line}"
    if runner == "batch":
        spec = next(s for s in core.discover() if s.name == "los_icu")
        assert_batch_rejected(ctx, replace(spec, kernel=kernel), reason)
    else:
        assert replay_los(monkeypatch, ctx, kernel=kernel) == f"FAIL {reason}"


@pytest.mark.parametrize("target", ["load_concepts", "ConceptLoader.load_concepts"])
def test_review_legacy_loader_is_reported(ctx, target):
    legacy = import_module("easyicu.load_concepts")
    if target.startswith("ConceptLoader."):
        load = legacy.ConceptLoader("miiv", data_path=str(ctx.source)).load_concepts
    else:
        load = partial(legacy.load_concepts, src="miiv", data_path=str(ctx.source))

    def kernel(ctx, spec, batch):
        frames = load([spec.key], patient_ids=batch, merge_data=False, verbose=False)
        return frames[spec.key].groupby(core.ID)[spec.key].max()

    spec = core.ConceptSpec(
        "review_hr", "hr", (0, 24), "max", None, "", "", kernel=kernel
    )
    line = kernel.__code__.co_firstlineno + 1
    assert_batch_rejected(
        ctx, spec, f"product call load_concepts.{target} from {__file__}:{line}"
    )


def test_review_reference_cannot_use_context_load(ctx, monkeypatch):
    def reference(ctx, spec):
        table = ctx.load([spec.key], ctx.stays.tolist())[spec.key]
        return table.set_index(core.ID)[spec.key]

    result = replay_los(monkeypatch, ctx, reference=reference)
    line = reference.__code__.co_firstlineno + 1
    assert result == f"FAIL product call load_concepts from {__file__}:{line}"


@pytest.mark.parametrize(
    "module, caller",
    [
        ("tools.conformance.concepts_cov_ldcvm", "_unrelated"),
        (replay.__name__, "check"),
    ],
)
def test_review_dictionary_permission_is_scoped(module, caller):
    from easyicu.concept.loader import load_concept_dict_cached

    namespace = {"__name__": module, "load": load_concept_dict_cached}
    exec(f"def {caller}():\n    load()", namespace)
    with pytest.raises(CallOriginError, match="product call load_concept_dict_cached"):
        with guard_calls():
            namespace[caller]()
