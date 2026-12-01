"""Headless S2432 launcher for EasyICU engine=pi."""
from __future__ import annotations
from argparse import ArgumentParser
import importlib
import json
import os
from datetime import datetime, timedelta, timezone
from itertools import count
from pathlib import Path
import re
import shutil
import subprocess
import sys
from threading import Thread
import time
from typing import Any
from deliverables_bridge import bridge_deliverables, scan_deliverables_smalln, write_run_receipt
from easyicu.pi_engine import sandbox as pi_sandbox
from easyicu.pi_engine.contracts import EngineConfig
from easyicu.research_agent.providers.cost import CostMeter
from gateway_pi import DEFAULT_MODEL, BudgetStopHandler, PiGateway, bound_source
from provider_budget import ProviderBudgetStop
from sandbox_pi import REPO_ROOT, TOOLS_DIR, agent_command, compute_leak_probe, import_s2432, leak_probe, node_binary, pi_node_modules, private_root, stop_started, target_paths
from stage_pi import stage_pi_run, stage_synthetic_run
import hashlib

_ENGINE_ROOTS = ("src/easyicu/pi_engine", "tools/pi_engine")


def engine_identity(repo: Path = REPO_ROOT, *, gateway: PiGateway | None = None, source: dict | None = None) -> dict[str, Any]:
    """Bind a run to the engine that produced it: git commit, dirty flag and a pi-engine tree digest.

    The digest is sha256 over sorted "path<TAB>sha256(bytes)" lines of every regular file under the engine roots
    (caches excluded), read from the working tree the run actually executed.
    """
    lines = []
    for top in _ENGINE_ROOTS:
        for path in sorted((repo / top).rglob("*")):
            relative = path.relative_to(repo)
            if path.is_file() and not path.is_symlink() and not {"__pycache__", "node_modules"} & set(relative.parts):
                lines.append(f"{relative.as_posix()}\t{hashlib.sha256(path.read_bytes()).hexdigest()}")
    git = ["git", "-C", str(repo)]
    commit = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=False).stdout.strip()
    status = subprocess.run([*git, "status", "--porcelain", "--", *_ENGINE_ROOTS], capture_output=True, text=True,
                            check=False).stdout
    # pi runs execute the source tree (no runner image), so a tracked edit anywhere under src/ (kernel included)
    # must also show up in the run record.
    source_status = subprocess.run([*git, "status", "--porcelain", "--untracked-files=no", "--", "src", "tools"],
                                   capture_output=True, text=True, check=False).stdout
    identity = {"commit": commit or None, "engine_tree_dirty": bool(status.strip()), "engine_tree_files": len(lines),
            "pi_engine_tree_sha256": hashlib.sha256("\n".join(lines).encode()).hexdigest(),
            "source_tree_dirty": bool(source_status.strip())}
    turns = gateway.sent_system_turns if gateway else {}
    digest, size = turns.get(0, (None, None))
    identity.update(sent_system_sha256=digest, sent_system_bytes=size)
    if digest is None:
        identity["sent_system_reason"] = ("stub_provider" if gateway and gateway.stub else "relay_provider" if gateway and gateway.relay else "system_prompt_unavailable")
    distinct = list(dict.fromkeys(value[0] for _, value in sorted(turns.items()) if value[0] is not None))
    if len(distinct) > 1:
        identity["sent_system_distinct"] = distinct
    if source is not None:
        identity["plan_sources"] = {k: v for k, v in source.items() if k != "path"}
        identity["source_binding"] = {"kind": source.get("binding", "public_demo"), "snapshot_id": source.get("snapshot_id"), **{k: source[k] for k in ("release", "source_id") if source.get(k)}}
    return identity

DEFAULT_SYSTEM_PROMPT = "You are an EasyICU engine=pi clinical research assistant. Use only registered pe_* tools, keep all reported counts aggregate-safe (>=10, rounded to 10), and write S2432 deliverables."
_QUESTIONNAIRE_TOOL = '{"name":"questionnaire","description":"Confirm data_source, study_design, or export checkpoint.","parameters":{"type":"object","required":["questions"],"properties":{"confirm_point":{"type":"string","enum":["data_source","study_design","export"]},"questions":{"type":"array","items":{"type":"object","required":["id","prompt","options"],"properties":{"id":{"type":"string"},"prompt":{"type":"string"},"options":{"type":"array","items":{"type":"object","required":["value","label"],"properties":{"value":{"type":"string"},"label":{"type":"string"}}}},"recommended":{"type":"string"}}}},"payload":{"type":"object","properties":{}}}}}'


def normalize_cpus_spec(spec: str | None) -> str | None:
    if not spec:
        return None
    m = re.fullmatch(r"(\d+)-(\d+)", spec.strip())
    return ",".join(str(c) for c in range(int(m.group(1)), int(m.group(2)) + 1)) if m and int(m.group(2)) >= int(m.group(1)) else spec.strip()


def discover_proxy_env(launch_mod) -> dict[str, str]:
    proxy = {k: v for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY") if (v := os.environ.get(k))}
    if proxy or os.environ.get("PI_ENGINE_INHERIT_S2432_PROXY", "1") == "0":
        return proxy
    try:
        return dict(launch_mod.host_codex()[1])
    except Exception:
        return {}


def check_codex_model(model: str, node_bin: Path, pi_modules: Path, launch_error_cls, proxy_env: dict[str, str] | None = None) -> list[str]:
    env = {**os.environ, **(proxy_env or {}), "PI_ENGINE_NODE_MODULES": str(pi_modules)}
    try:
        proc = subprocess.run([str(node_bin), str(TOOLS_DIR / "codex_bridge.mjs"), "--check", model], env=env, capture_output=True, text=True, timeout=30)
        data = json.loads(proc.stdout.strip().splitlines()[-1]) if proc.stdout.strip() else {}
    except (OSError, ValueError, subprocess.SubprocessError):
        raise launch_error_cls("model_check_failed") from None
    avail = [str(m) for m in data.get("available", []) if isinstance(m, str)]
    if proc.returncode != 0 or not data.get("ok") or model not in avail:
        raise launch_error_cls(f"model_unavailable:available={','.join(avail)}")
    return avail


def load_engine_config(config_json: str | None) -> EngineConfig:
    if not (raw := config_json or os.environ.get("PI_ENGINE_CONFIG_JSON")):
        return EngineConfig(engine="pi")
    if not isinstance(parsed := json.loads(raw), dict):
        raise ValueError("PI_ENGINE_CONFIG_JSON must decode to a JSON object")
    return EngineConfig.model_validate({"engine": "pi", **parsed})


def load_research_system_prompt(config: EngineConfig, *, allow_env: bool = True) -> str:
    if allow_env and (env_file := os.environ.get("PI_ENGINE_SYSTEM_PROMPT_FILE")) and Path(env_file).is_file():
        return Path(env_file).read_text(encoding="utf-8")
    registry = importlib.import_module("easyicu.pi_engine.registry")
    if callable(fn := getattr(registry, "research_system_prompt", None)):
        return str(fn(config))
    return p.read_text(encoding="utf-8") if (p := REPO_ROOT / "src/easyicu/pi_engine/system_prompt.md").is_file() else DEFAULT_SYSTEM_PROMPT


def filter_staged_skills(staged_skills_dir: Path, config: EngineConfig) -> list[Path]:
    if not staged_skills_dir.is_dir():
        return []
    disabled = {s.lower() for s in config.disabled_skills}
    return [p for p in sorted(staged_skills_dir.rglob("*.md")) if p.is_file() and not p.is_symlink() and not ({p.stem.lower(), p.relative_to(staged_skills_dir).with_suffix("").as_posix().lower()} & disabled) and not (p.name.lower() == "skill.md" and p.parent.name.lower() in disabled)]


def operational_count(value: int) -> int | None:
    return None if 0 < value < 10 else (value + 5) // 10 * 10


def _write_metered_receipt(root, receipt, usage, *, complete):
    output = usage["output_tokens"]
    inputs = sum(usage.values()) - output
    cost = None
    reason = "price_unavailable" if complete else "usage_unavailable"
    if complete and not receipt["offline_stub"]:
        cost = CostMeter().estimate_cost(receipt["model"], inputs, output)
    receipt["model_usage"] = {
        "schema_version": "easyicu.pi-run-usage/1",
        "model": receipt["model"],
        "input_tokens": inputs,
        "output_tokens": output,
        "cached_input_tokens": usage["cache_read_tokens"],
        "estimated_cost_usd": cost,
        "cost_reason_code": reason if cost is None else None,
    }
    write_run_receipt(root, receipt)


def replay_timing(root: Path, trace: list[dict[str, Any]], timing_mod, write_json) -> dict[str, Any]:
    compat = root / "runtime/timing-adapter"
    rollouts = compat / "work/.codex/sessions"
    rollouts.mkdir(parents=True, exist_ok=True)
    (rollouts / "rollout-timing.jsonl").write_text("\n".join(json.dumps(e) for e in trace) + "\n", encoding="utf-8")
    result = timing_mod.timing(compat)
    shutil.rmtree(compat)
    result.update(run=root.name, source="S2432 timing over engine=pi gateway timestamps", **{k: operational_count(result[k]) for k in ("model_calls", "tool_calls", "tool_calls_unpaired") if isinstance(result.get(k), int)})
    write_json(root / "timing.json", result)
    return result


def prepare_pi_config_bundle(
    root: Path, config: EngineConfig, *, locked: bool = False, stub: bool = False
) -> tuple[Path, Path, Path, list[dict[str, Any]]]:
    registry = importlib.import_module("easyicu.pi_engine.registry")
    bundle = root / "pi_config"
    bundle.mkdir(mode=0o700, exist_ok=True)
    catalog_entries = list(registry.catalog(config))
    if "questionnaire" not in config.disabled_tools:
        catalog_entries.append(json.loads(_QUESTIONNAIRE_TOOL))
    catalog_path, prompt_path, skills_dst = bundle / "tool_catalog.json", bundle / "system_prompt.md", bundle / "pi_skills"
    catalog_bytes = json.dumps(catalog_entries, separators=(",", ":")).encode("utf-8")
    if not stub and len(catalog_bytes) > 120_000:
        raise import_s2432("launch").LaunchError("tool_catalog_too_large")
    catalog_path.write_bytes(catalog_bytes)
    prompt_path.write_text(load_research_system_prompt(config, allow_env=not locked), encoding="utf-8")
    catalog_path.chmod(0o400)
    prompt_path.chmod(0o400)
    skills_dst.mkdir(mode=0o700, exist_ok=True)
    staged_src = root / "skills/pi_skills"
    for skill in filter_staged_skills(staged_src, config):
        dst = skills_dst / skill.relative_to(staged_src)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(skill, dst)
        dst.chmod(0o400)
    return prompt_path, catalog_path, skills_dst, catalog_entries


def run_engine_pi(qid: str, root: Path, *, arm: str = "pi", seed: int = 1, cpus_spec: str | None = None, model: str = DEFAULT_MODEL, stub: bool = False, synthetic: bool = False, config_json: str | None = None, skip_collect: bool = False, source_override: dict[str, str] | None = None, on_budget_stop: BudgetStopHandler | None = None) -> int:
    """Run an attempt. The host callback may return the offered action to retry a denied call."""
    launch_mod, meter_mod, stage_mod, timing_mod, collect_mod = (import_s2432(n) for n in ("launch", "meter", "stage", "timing", "collect"))
    LaunchError, root = launch_mod.LaunchError, root.resolve()
    locked = source_override is not None
    if not private_root(root):
        raise LaunchError("invalid_run_root")
    if normalized := normalize_cpus_spec(cpus_spec or os.environ.get("S2432_CPUS")):
        os.environ["S2432_CPUS"] = normalized
    if not (root / "stage.json").exists():
        if root.exists() or locked:
            raise LaunchError("run_dir_exists_without_stage")
        (stage_synthetic_run if synthetic else stage_pi_run)(qid, seed, root, arm=arm)
    stage = json.loads((root / "stage.json").read_text(encoding="utf-8"))
    if stage.get("arm") != arm or stage.get("qid") != qid or bool(stage.get("evo")) != locked:
        raise LaunchError("invalid_attempt_metadata")
    meter_mod.verify_stage(root, stage)
    relay = None if stub else (os.environ.get("PI_ENGINE_RELAY_BASE_URL") or os.environ.get("C180_RELAY_BASE_URL"))
    if not stub and not locked and not stage.get("literature_staged"):
        raise LaunchError("literature_packet_missing")
    api_key = os.environ.get("PI_ENGINE_RELAY_API_KEY") or os.environ.get("C180_RELAY_API_KEY")
    node_bin, modules = node_binary(), pi_node_modules()
    node_sha256 = stage_mod.sha256(node_bin)
    if (pin := os.environ.get("PI_ENGINE_NODE_SHA256") or os.environ.get("C180_NODE_SHA256")) and pin != node_sha256:
        raise LaunchError("runtime_sha256_mismatch")
    proxy_env = {} if stub else discover_proxy_env(launch_mod)
    if not stub and relay is None:
        check_codex_model(model, node_bin, modules, LaunchError, proxy_env)
    cpus = launch_mod.cpu_slot()
    os.sched_setaffinity(0, cpus)
    config = load_engine_config(config_json)
    prompt_path, catalog_path, skills_dir, catalog_entries = prepare_pi_config_bundle(
        root, config, locked=locked, stub=stub
    )
    if not (allowed_tools := {entry["name"] for entry in catalog_entries}):
        raise LaunchError("empty_tool_catalog")
    wall_seconds = int(os.environ.get("PI_ENGINE_WALL_SECONDS", str(meter_mod.WALL_SECONDS)))
    ticks = count()

    def event_time() -> str:
        if stub and locked:
            return (datetime(2000, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=next(ticks))).isoformat()
        return meter_mod.utc_now()

    with (root / "events.jsonl").open("x", encoding="utf-8") as events_sink, (root / "guard.jsonl").open("x", encoding="utf-8") as guard_sink:
        (root / "codex.stderr.log").touch(exist_ok=False)
        for name in ("runtime", "runtime/home", "runtime/tmp", "bridge", "private"):
            (root / name).mkdir(mode=0o700)
        bridge = root / "bridge"
        cmd = agent_command(root, bridge, node_bin, modules, system_prompt_file=prompt_path, tool_catalog_file=catalog_path, pi_skills_dir=skills_dir, model=model, effort="medium", max_nudges=0 if stub else 8, subagents=config.subagents, bound_db=stage.get("db"), questionnaire_enabled="questionnaire" not in config.disabled_tools)
        source = bound_source(root, stage) if source_override is None else source_override
        agent_hidden = leak_probe(cmd[: cmd.index("--")], target_paths())
        compute_hidden = compute_leak_probe(root, stage, config, source)
        meter_mod.write_json(root / "leak_check.json", {"agent_hidden": agent_hidden, "compute_hidden": compute_hidden})
        if not agent_hidden or not compute_hidden:
            raise LaunchError("leak_self_test_failed")
        fd = os.open(bridge, os.O_DIRECTORY)
        try:
            gateway = PiGateway(f"/proc/self/fd/{fd}/gateway.sock", run=root, stage=stage, config=config, allowed_tools=allowed_tools, model=model, stub=stub, relay=relay, api_key=api_key, proxy_env=proxy_env, node_bin=node_bin, pi_modules=modules, event_sink=events_sink, guard_sink=guard_sink, events_cls=meter_mod.Events, utc_now_fn=event_time, source_override=source_override, skills_dir=root / "skills/pi_skills" if locked else None, on_budget_stop=on_budget_stop)
        finally:
            os.close(fd)
        meter_mod.write_json(root / "work/engine_identity.json", engine_identity(source=gateway.source))
        with gateway:
            service = Thread(target=gateway.serve_forever, daemon=True)
            service.start()
            started, started_utc, failure, exit_code = time.monotonic(), meter_mod.utc_now(), None, 125
            gateway.stamp("event_msg", "task_started")
            gateway.audit(events_sink, {"type": "task.started", "timestamp": event_time() if locked else started_utc, "qid": qid, "arm": arm})
            try:
                with (root / "codex.stderr.log").open("wb") as stderr, subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=stderr) as proc:
                    expected = pi_sandbox._cmdline(proc.pid)
                    try:
                        proc.wait(timeout=wall_seconds)
                    except subprocess.TimeoutExpired:
                        failure = "wall_clock"
                        stop_started(proc, expected)
                        proc.wait()
                    exit_code = proc.returncode
            finally:
                gateway.stamp("event_msg", "task_complete")
                gateway.audit(events_sink, {"type": "task.complete", "timestamp": event_time(), "exit_code": exit_code})
                gateway.shutdown()
                service.join()
            gateway.write_replay(root / "work/code/pe_tool_replay.py")
            if not locked:
                gateway.write_failed_calls(root / "failed_tool_calls.json")
            rt_path = root / "runtime/receipts/run_receipt.json"
            try:
                rt_data = json.loads(rt_path.read_text(encoding="utf-8"))
            except (OSError, ValueError, RecursionError):
                rt_data = {}
            if not isinstance(rt_data, dict):
                rt_data = {}
            with gateway.lock:
                provider_stop = gateway.budget.stop
                budget_receipt = gateway.budget.receipt()
                complete = 0 < gateway.model_requests == gateway.events.usage_events
            billable = budget_receipt["billable_equivalent_tokens"]
            rt_stop = provider_stop["reason_code"] if provider_stop else (
                "wall_clock" if rt_data.get("stop_reason") == "wall_clock" else None
            )
            failure = failure or rt_stop or gateway.failure or ("missing_or_invalid_usage" if not gateway.events.usage_events or gateway.events.bad_usage_events else ("stub_sequence_incomplete" if stub and gateway.model_requests != len(gateway.stub_rounds) + 1 else None))
            cap_hit = failure in {"wall_clock", "provider_budget_exhausted"}
            exit_code = 124 if cap_hit else (125 if failure and not exit_code else exit_code)
            elapsed, timing_data = round(time.monotonic() - started, 3), replay_timing(root, gateway.trace, timing_mod, meter_mod.write_json)
            provider = "stub" if stub else ("relay" if relay else "openai-codex")
            source = gateway.source
            receipt = {
                "engine": "pi",
                "engine_identity": engine_identity(gateway=gateway, source=source),
                "arm": arm,
                "run_id": root.name,
                "qid": qid,
                "model": model,
                "provider": provider,
                "effort": "medium",
                "offline_stub": stub,
                "registry_mode": "easyicu.pi_engine.registry",
                "config": config.model_dump(),
                "tools_called": dict(sorted(gateway.tool_call_counts.items())),
                "guard_summary": dict(sorted(gateway.guard_status_counts.items())),
                "elapsed_seconds": elapsed,
                "timing": timing_data,
            }
            if config.subagents and rt_data:
                for key in ("review_rounds", "review_cap_hits"):
                    if key in rt_data:
                        receipt[key] = rt_data[key]
            receipt["provider_budget"] = budget_receipt
            if provider_stop:
                receipt["provider_stop"] = provider_stop
            if rt_stop:
                receipt["stop_reason"] = rt_stop
            if getattr(gateway, "scope_refusal", None):
                receipt["scope_refusal"] = gateway.scope_refusal
            if wh := (b := bridge_deliverables(root, stage, receipt)).get("withheld"):
                receipt.update(withheld=wh, next_action=b["next_action"])
            _write_metered_receipt(root, receipt, budget_receipt["usage"], complete=complete)
            meter_mod.write_json(root / "meter.json", {"arm": arm, "engine": "pi", "offline_stub": stub, "provider": provider, "requested_model": model, "effort": "medium", "registry_mode": "easyicu.pi_engine.registry", "start_utc": started_utc, "end_utc": meter_mod.utc_now(), "elapsed_seconds": elapsed, "exit_code": exit_code, "launch_error": failure, "wall_limit_seconds": wall_seconds, "token_limit": budget_receipt["limit"], "cap_hit": cap_hit, "cap_kind": failure if cap_hit else None, "token_cap_flag_record_only": billable > budget_receipt["limit"], "usage": {k: operational_count(v) for k, v in {**gateway.events.tokens, "total_tokens": gateway.events.total}.items()}, "tokens_billable_equivalent": operational_count(billable), "resolved_models": sorted(gateway.events.resolved_models), "model_receipt": "mismatch" if failure == "resolved_model_mismatch" else ("matched" if gateway.events.resolved_models else "unavailable"), "cpus": cpus, "binary_sha256": node_sha256, "small_cells": scan_deliverables_smalln(root)})
    if not skip_collect:
        collect_mod.collect_run(root)
    return exit_code


def main() -> None:
    p = ArgumentParser(description=__doc__)
    for name, kw in (("qid", {"nargs": "?", "default": None}), ("run_dir", {"type": Path}), ("--qid", {"dest": "qid_opt", "default": None}), ("--arm", {"default": "pi"}), ("--cpus", {"default": None}), ("--seed", {"type": int, "default": int(os.environ.get("PI_ENGINE_SEED", "1"))}), ("--model", {"default": os.environ.get("PI_ENGINE_MODEL", DEFAULT_MODEL)}), ("--stub", {"action": "store_true"}), ("--synthetic", {"action": "store_true"}), ("--config-json", {"default": None}), ("--skip-collect", {"action": "store_true"})):
        p.add_argument(name, **kw)
    args = p.parse_args()
    if not (qid := args.qid_opt or args.qid):
        p.error("qid is required")
    os.umask(0o077)

    def report_budget_stop(stop: ProviderBudgetStop) -> None:
        print(json.dumps({"stop": stop}, ensure_ascii=False), file=sys.stderr)

    try:
        code = run_engine_pi(qid, args.run_dir, arm=args.arm, seed=args.seed, cpus_spec=args.cpus, model=args.model, stub=args.stub, synthetic=args.synthetic, config_json=args.config_json, skip_collect=args.skip_collect, on_budget_stop=report_budget_stop)
    except Exception as exc:
        p.exit(125, f"launcher status {str(exc) if exc.__class__.__name__ == 'LaunchError' else type(exc).__name__}\n")
    print("attempt completed" if code == 0 else "attempt incomplete")
    raise SystemExit(code)


if __name__ == "__main__":
    main()
