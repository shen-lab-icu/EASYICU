"""Exercise loader call origins without running the AST gate first."""

import re
import sys
from dataclasses import replace

import pytest

from tests.conformance.replay_fixtures import synthetic_context
from tools import conformance
from tools.conformance import core
from tools.conformance import replay_selftest as replay
from tools.conformance.call_origin import CallOriginError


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
    package = "src.easyicu" if route == "relative-api" else "tools.conformance"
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
