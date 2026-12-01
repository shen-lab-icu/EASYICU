import io
from dataclasses import replace
from importlib import import_module
from pathlib import Path

import pytest
import yaml

from easyicu.concept.catalog import CONCEPT_GROUPS_INTERNAL
from easyicu.pi_engine import builder_definitions, config, discovery_safeguards, registry
from easyicu.pi_engine.contracts import EngineConfig, ToolContext, ToolResult, ToolSpec
from easyicu.pi_engine.tools_data import BuildTableParams, EmptyParams
from easyicu.resources import registered_definition, registered_derived_outcome_ids, registered_variant_ids

BUILD = "pe_data_build_table"
SOURCES = "pe_data_sources"
REPLICATE = "pe_replicate_external"
SKILLS = config._SKILLS_DIR
INSTALLED_TOOLS = registry.all_tools


def _families():
    result = {}
    for key in sorted(registered_variant_ids() | registered_derived_outcome_ids()):
        family = builder_definitions._rule_family(key, registered_definition(key), for_skill=True)
        if family is not None:
            result.setdefault(family, []).append(key)
    return result


def _ok(params, ctx):
    return ToolResult(status="ok", summary="Synthetic result", data={"value": "synthetic output"})


def _tool(name, params=EmptyParams, run=_ok):
    return ToolSpec(name, "data", "Synthetic tool", params, run)


def _context(path):
    return ToolContext("session", "run", path, {}, EngineConfig(engine="pi"), path / "guard.jsonl")


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    skills = tmp_path / "skills"
    skills.mkdir()
    monkeypatch.setattr(config, "_SKILLS_DIR", skills)
    monkeypatch.setattr(registry, "all_tools", lambda _: [_tool(BUILD, BuildTableParams), _tool(SOURCES)])
    return skills, _context(tmp_path)


def _skill(directory, name, *, tools=(), families=(), sections=None, newline="\n"):
    sections = {"body": "Static skill text."} if sections is None else sections
    meta = {
        "name": name,
        "description": "Synthetic guidance",
        "triggers": {"tools": list(tools), "families": list(families), "methods": {}},
        "sections": {anchor: anchor for anchor in sections},
    }
    body = "".join(f"\n## {anchor}\n{content}\n" for anchor, content in sections.items())
    text = f"---\n{yaml.safe_dump(meta)}---\n{body}"
    path = directory / f"{name}.md"
    path.write_bytes(text.replace("\n", newline).encode("utf-8"))
    return path


def _build(ctx, key, *, window=False, outcome=False):
    column = {"key": key}
    if window:
        column.update(window={"start_hours": 0, "end_hours": 24}, aggregation="mean")
    slot = "outcomes" if outcome else "concepts"
    return registry.dispatch(BUILD, {"name": "synthetic", slot: [column]}, ctx)


def test_family_anchor_closure():
    triggers, anchors = set(), set()
    for path in SKILLS.glob("*.md"):
        _, front, _ = path.read_text(encoding="utf-8").split("---", 2)
        metadata = yaml.safe_load(front)
        families = set(metadata["triggers"]["families"])
        triggers.update(families)
        for anchor in metadata["sections"]:
            if anchor.startswith("family_"):
                family = anchor.removeprefix("family_")
                assert family in families, "Family anchor must trigger its skill"
                anchors.add(family)
    expected = set(_families())
    assert anchors == expected, "Registered families and skill family anchors differ"
    assert triggers == expected, "Registered families and skill triggers differ"


def test_build_routes_each_registered_family(workspace):
    skills, ctx = workspace
    families = _families()
    _skill(skills, "families", families=families, sections={f"family_{f}": f for f in families})
    for family, keys in families.items():
        result = _build(ctx, keys[0])
        assert result.get("skills", [{}])[0].get("section") == f"family_{family}", family
    for key in set(CONCEPT_GROUPS_INTERNAL["outcome"]) - registered_variant_ids():
        result = _build(ctx, key, outcome=True)
        assert result.get("skills", [{}])[0].get("section") == "family_outcome"
    result = _build(ctx, "sep3")
    assert result.get("skills", [{}])[0].get("section") == "family_sepsis"



def test_windowed_build_adds_default_alongside_family(workspace, monkeypatch):
    _, ctx = workspace
    monkeypatch.setattr(config, "_SKILLS_DIR", SKILLS)
    result = registry.dispatch(
        BUILD,
        {
            "name": "synthetic",
            "concepts": [
                {
                    "key": "crea",
                    "window": {"start_hours": 0, "end_hours": 24},
                    "aggregation": "mean",
                },
                {"key": "age"},
            ],
        },
        ctx,
    )
    assert {item.get("section") for item in result.get("skills", [])} == {
        "family_labs",
        "windowed_default",
    }



def test_all_registered_methods_select_family_section(workspace, monkeypatch):
    _, ctx = workspace
    monkeypatch.setattr(config, "_SKILLS_DIR", SKILLS)
    methods = [
        replace(spec, params=EmptyParams, run=_ok)
        for spec in INSTALLED_TOOLS(ctx.config)
        if spec.name.startswith("pe_methods_")
    ]
    monkeypatch.setattr(registry, "all_tools", lambda _: methods)
    skill = SKILLS / "easyicu-study-design.md"
    front = yaml.safe_load(skill.read_text(encoding="utf-8").split("---", 2)[1])
    for family, tools in front["triggers"]["methods"].items():
        for tool in tools:
            result = registry.dispatch(f"pe_methods_{tool}", {}, ctx)
            assert result.get("skills", [{}])[0].get("section") == family


def test_rank_exact_then_narrow_glob_and_cap_at_two(workspace):
    skills, ctx = workspace
    family = "labs"
    _skill(skills, "a-broad", tools=["pe_data_*"])
    _skill(skills, "b-family", families=[family], sections={"family_labs": "Lab guidance."})
    _skill(skills, "c-narrow", tools=["pe_data_build_*"])
    _skill(skills, "z-exact", tools=[BUILD])
    pointers = _build(ctx, _families()[family][0]).get("skills", [])
    assert [item["skill"] for item in pointers] == ["z-exact", "c-narrow"]


def test_family_breaks_tie_between_exact_tool_matches(workspace):
    skills, ctx = workspace
    family = "labs"
    _skill(skills, "a-tool", tools=[BUILD], families=[family])
    _skill(skills, "z-family", tools=[BUILD], families=[family], sections={"family_labs": "Labs."})
    pointers = _build(ctx, _families()[family][0]).get("skills", [])
    assert [item["skill"] for item in pointers] == ["z-family", "a-tool"]


def test_excerpt_once_per_section_and_fresh_run(workspace):
    skills, ctx = workspace
    text = "sample " * 100
    _skill(skills, "guidance", tools=[SOURCES], sections={SOURCES: text})
    first = registry.dispatch(SOURCES, {}, ctx)["skills"][0]
    second = registry.dispatch(SOURCES, {}, ctx)["skills"][0]
    _skill(skills, "guidance", tools=[SOURCES], sections={SOURCES: "Changed."})
    fresh = registry.dispatch(SOURCES, {}, replace(ctx, run_id="fresh"))["skills"][0]
    excerpt = first.get("excerpt", "")
    assert excerpt and len(excerpt) <= 600 and excerpt.split()[-1] == "sample"
    assert second == {"skill": "guidance", "section": SOURCES}
    assert fresh == first


def test_excerpt_hard_cut_for_unspaced_text(workspace):
    skills, ctx = workspace
    _skill(skills, "guidance", tools=[SOURCES], sections={SOURCES: "字" * 601})
    pointer = registry.dispatch(SOURCES, {}, ctx).get("skills", [{}])[0]
    assert pointer.get("excerpt") == "字" * 600


def test_malformed_skill_is_skipped_with_warning(workspace, caplog):
    skills, ctx = workspace
    (skills / "broken.md").write_text("---\nname: [\n---\n", encoding="utf-8")
    _skill(skills, "valid", tools=[SOURCES], sections={SOURCES: "Valid guidance."})
    result = registry.dispatch(SOURCES, {}, ctx)
    assert result["status"] == "ok"
    assert [p["skill"] for p in result.get("skills", [])] == ["valid"]
    assert any("broken" in record.message for record in caplog.records)


def test_disabled_skills_match_loader_for_name_and_filename(workspace):
    skills, ctx = workspace
    _skill(skills, "disabled-stem", tools=[SOURCES])
    _skill(skills, "disabled-file", tools=[SOURCES])
    _skill(skills, "enabled", tools=[SOURCES])
    settings = EngineConfig(engine="pi", disabled_skills=("disabled-stem", "disabled-file.md"))
    assert len(config.load_skills(settings)) == 1
    result = registry.dispatch(SOURCES, {}, replace(ctx, config=settings))
    assert [p["skill"] for p in result.get("skills", [])] == ["enabled"]


def test_crlf_front_matter_routes_to_section(workspace):
    skills, ctx = workspace
    _skill(skills, "guidance", tools=[SOURCES], sections={SOURCES: "CRLF guidance."}, newline="\r\n")
    pointer = registry.dispatch(SOURCES, {}, ctx).get("skills", [{}])[0]
    assert pointer.get("excerpt") == "CRLF guidance."


def test_fenced_headings_do_not_end_section(workspace):
    skills, ctx = workspace
    content = "Before.\n\n````python\n# comment\n```\n## still fenced\n````\n\n~~~\n### comment\n~~~\n\nAfter."
    _skill(skills, "guidance", tools=[SOURCES], sections={SOURCES: content, "next": "Outside."})
    pointer = registry.dispatch(SOURCES, {}, ctx).get("skills", [{}])[0]
    assert pointer.get("excerpt") == content


def test_replication_subdispatch_keeps_outer_first_use(workspace, monkeypatch):
    skills, ctx = workspace
    _skill(skills, "guidance", tools=[SOURCES], sections={SOURCES: "Static guidance."})
    inner = []

    def replicate(params, ctx):
        inner.append(registry.dispatch(SOURCES, {}, ctx))
        return _ok(params, ctx)

    monkeypatch.setattr(registry, "all_tools", lambda _: [_tool(SOURCES), _tool(REPLICATE, run=replicate)])
    assert registry.dispatch(REPLICATE, {}, ctx)["status"] == "ok"
    assert inner[0]["status"] == "ok"
    assert "skills" not in inner[0]
    assert registry.dispatch(SOURCES, {}, ctx).get("skills", [{}])[0].get("excerpt")


def test_gateway_shares_first_use_across_tool_contexts(workspace, monkeypatch):
    skills, ctx = workspace
    _skill(skills, "guidance", tools=[SOURCES], sections={SOURCES: "Static guidance."})
    monkeypatch.chdir(ctx.workspace)
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "tools/pi_engine"))
    gateway_module = import_module("gateway_pi")
    monkeypatch.setattr(gateway_module, "bound_source", lambda *_: {})
    endpoint = Path("gateway.sock")
    with gateway_module.PiGateway(
        endpoint, run=ctx.workspace, stage="synthetic", config=ctx.config, allowed_tools={SOURCES},
        model="stub", stub=True, relay=None, api_key=None, proxy_env=None, node_bin=None,
        pi_modules=None, event_sink=io.StringIO(), guard_sink=io.StringIO(),
        events_cls=list, utc_now_fn=lambda: "",
    ) as gateway:
        first = gateway.dispatch_tool(SOURCES, {}).get("skills", [{}])[0]
        second = gateway.dispatch_tool(SOURCES, {}).get("skills", [{}])[0]
    assert first.get("excerpt")
    assert second == {"skill": "guidance", "section": SOURCES}


def test_pointer_added_only_after_guard_for_ok_results(workspace, monkeypatch):
    skills, ctx = workspace
    _skill(skills, "guidance", tools=[SOURCES], sections={SOURCES: "Static guidance."})
    original = registry._guard_result
    seen = []

    def inspect_guard(public, ctx, *, advisory, tool_name):
        seen.append(public.copy())
        return original(public, ctx, advisory=advisory, tool_name=tool_name)

    monkeypatch.setattr(registry, "_guard_result", inspect_guard)
    result = registry.dispatch(SOURCES, {}, ctx)
    assert "skills" not in seen[-1]
    assert result["status"] == "ok"
    assert result.get("skills", [{}])[0].get("excerpt") == "Static guidance."
    assert result["data"] == seen[-1]["data"]
    monkeypatch.setattr(registry, "_guard_result", lambda *_a, **_kw: ({}, "blocked"))
    assert "skills" not in registry.dispatch(SOURCES, {}, ctx)
    error = ToolResult(status="error", summary="Synthetic error")
    monkeypatch.setattr(registry, "_guard_result", original)
    monkeypatch.setattr(registry, "all_tools", lambda _: [_tool(SOURCES, run=lambda *_: error)])
    assert "skills" not in registry.dispatch(SOURCES, {}, ctx)


def test_exact_name_beats_glob_with_same_prefix(workspace):
    skills, ctx = workspace
    _skill(skills, "a-glob", tools=[f"{SOURCES}*"])
    _skill(skills, "z-exact", tools=[SOURCES])
    pointers = registry.dispatch(SOURCES, {}, ctx).get("skills", [])
    assert [pointer["skill"] for pointer in pointers] == ["z-exact", "a-glob"]


def test_real_method_aliases_share_first_excerpt(workspace, monkeypatch):
    _, ctx = workspace
    monkeypatch.setattr(config, "_SKILLS_DIR", SKILLS)
    methods = [
        replace(spec, params=EmptyParams, run=_ok)
        for spec in INSTALLED_TOOLS(ctx.config)
        if spec.name in {"pe_methods_cox", "pe_methods_iptw"}
    ]
    monkeypatch.setattr(registry, "all_tools", lambda _: methods)
    first = registry.dispatch("pe_methods_cox", {}, ctx).get("skills", [{}])[0]
    second = registry.dispatch("pe_methods_iptw", {}, ctx).get("skills", [{}])[0]
    assert first.get("section") == "survival"
    assert first.get("excerpt")
    assert second == {"skill": "easyicu-study-design", "section": "causal"}


def test_real_concept_aliases_share_excerpt_across_context_replacement(workspace, monkeypatch):
    _, ctx = workspace
    monkeypatch.setattr(config, "_SKILLS_DIR", SKILLS)
    first = _build(ctx, "gcs").get("skills", [{}])[0]
    second = _build(replace(ctx, session_id="replacement"), "angiotensin_ii_rate").get("skills", [{}])[0]
    assert first.get("section") == "family_neurological"
    assert first.get("excerpt")
    assert second == {"skill": "easyicu-data", "section": "family_cardiovascular"}


def test_rule_family_normalizes_skill_categories():
    for key, category, family in (
        ("delirium_positive", "neurology", "neurological"),
        ("peep", "ventilator", "ventilation"),
        ("tidal_vol", "ventilator", "ventilation"),
    ):
        registered = registered_definition(key)
        assert registered.category == category
        assert builder_definitions._rule_family(key, registered, for_skill=True) == family
        assert builder_definitions._rule_family(key, registered) is None


def test_utf8_bom_front_matter_routes_to_section(workspace):
    skills, ctx = workspace
    path = _skill(skills, "guidance", tools=[SOURCES], sections={SOURCES: "Read this."})
    path.write_bytes(b"\xef\xbb\xbf" + path.read_bytes())
    pointer = registry.dispatch(SOURCES, {}, ctx).get("skills", [{}])[0]
    assert pointer.get("excerpt") == "Read this."


def test_failed_audit_dispatch_preserves_first_excerpt(workspace, monkeypatch):
    skills, ctx = workspace
    _skill(skills, "guidance", tools=[BUILD], sections={BUILD: "Read this."})
    calls = []

    def run(params, context):
        calls.append(True)
        return _ok(params, context)

    def unavailable(*args):
        raise OSError

    monkeypatch.setattr(
        registry, "all_tools", lambda _: [_tool(BUILD, BuildTableParams, run)]
    )
    monkeypatch.setattr(discovery_safeguards, "observe", unavailable)
    discarded = _build(ctx, "crea")
    assert discarded.get("error_code") == "discovery_audit_failed"
    assert calls == []

    monkeypatch.setattr(discovery_safeguards, "observe", lambda n, a, c, run: run(n, a, c))
    visible = _build(ctx, "crea").get("skills", [{}])[0]
    assert visible.get("excerpt") == "Read this."
    assert calls == [True]


def test_first_use_cache_keeps_at_most_64_runs(workspace):
    skills, ctx = workspace
    _skill(skills, "guidance", tools=[SOURCES], sections={SOURCES: "Read this."})
    for index in range(65):
        result = registry.dispatch(SOURCES, {}, replace(ctx, run_id=f"run-{index}"))
        assert result["skills"][0].get("excerpt")
    assert len(registry._SKILL_USES) == 64
    evicted = registry.dispatch(SOURCES, {}, replace(ctx, run_id="run-0"))
    assert evicted["skills"][0].get("excerpt")



def test_gateway_reads_front_matter_and_excerpt_from_locked_skills(workspace, monkeypatch):
    packaged, ctx = workspace
    _skill(packaged, "guidance", tools=("pe_unrelated",), sections={SOURCES: "Packaged guidance."})
    locked = ctx.workspace / "locked_skills"
    nested = locked / "pi_skills"
    nested.mkdir(parents=True)
    _skill(nested, "guidance", tools=(SOURCES,), sections={SOURCES: "Locked snapshot guidance."})
    monkeypatch.chdir(ctx.workspace)
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "tools/pi_engine"))
    gateway_module = import_module("gateway_pi")
    monkeypatch.setattr(gateway_module, "bound_source", lambda *_: {})
    with gateway_module.PiGateway(
        Path("gateway.sock"), run=ctx.workspace, stage={}, config=ctx.config, allowed_tools={SOURCES},
        model="stub", stub=True, relay=None, api_key=None, proxy_env=None, node_bin=None,
        pi_modules=None, event_sink=io.StringIO(), guard_sink=io.StringIO(), events_cls=list,
        utc_now_fn=lambda: "", skills_dir=locked,
    ) as gateway:
        first = gateway.dispatch_tool(SOURCES, {})["skills"]
        second = gateway.dispatch_tool(SOURCES, {})["skills"]
    assert first == [{"skill": "guidance", "section": SOURCES, "excerpt": "Locked snapshot guidance."}]
    assert second == [{"skill": "guidance", "section": SOURCES}]


def test_all_emitted_real_skill_pointers_resolve_non_empty(workspace, monkeypatch):
    _, ctx = workspace
    monkeypatch.setattr(config, "_SKILLS_DIR", SKILLS)
    emitted, idx = {}, 0

    def collect(name, params):
        nonlocal idx
        idx += 1
        ctx_i = replace(ctx, run_id=f"rt-{idx}")
        for p in registry._skill_pointers(name, params, ctx_i).get("skills", []):
            if (sec := p.get("section")) is not None:
                k = (p["skill"], sec)
                emitted[k] = max(emitted.get(k, 0), len(p.get("excerpt", "")))

    for spec in INSTALLED_TOOLS(ctx.config):
        if spec.name != BUILD:
            collect(spec.name, EmptyParams())
    win = {"start_hours": 0, "end_hours": 24}
    bt = BuildTableParams.model_validate
    for keys in _families().values():
        k0 = keys[0]
        collect(BUILD, bt({"name": "s", "concepts": [{"key": k0}]}))
        wcol = {"key": k0, "window": win, "aggregation": "mean"}
        collect(BUILD, bt({"name": "s", "concepts": [wcol]}))
    collect(BUILD, bt({"name": "s", "outcomes": [{"key": "death"}]}))
    data_s = "cardiovascular demographics medications microbiology".split()
    data_s += "neurological renal respiratory severity".split()
    def_s = "aki labs outcome output sepsis vasopressors ventilation vitals".split()
    design_s = "causal descriptive missing multiplicity prediction survival".split()
    expected = {("easyicu-definitions", "windowed_default")}
    expected |= {("easyicu-data", f"family_{f}") for f in data_s}
    expected |= {("easyicu-definitions", f"family_{f}") for f in def_s}
    expected |= {("easyicu-study-design", s) for s in design_s}
    assert set(emitted) == expected and all(v > 0 for v in emitted.values())
