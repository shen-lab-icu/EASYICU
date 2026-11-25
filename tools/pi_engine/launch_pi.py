"""Headless launcher for S2432 items through EasyICU engine=pi (PM7).

Reuses:
- C180 P launcher architecture (bwrap agent/compute isolation, leak self-test,
  Unix-socket gateway, headless pi 1.6.0 SDK).
- S2432 harness modules (stage.py, launch.py, meter.py, timing.py, collect.py,
  smalln_scan.py).
- easyicu.pi_engine.registry.dispatch (via registry_bridge fallback until PM4 lands).
"""

from __future__ import annotations

from argparse import ArgumentParser
import importlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from threading import Thread
import time
from typing import Any

from easyicu.pi_engine.contracts import EngineConfig
from deliverables_bridge import bridge_deliverables, scan_deliverables_smalln, write_run_receipt
from gateway_pi import DEFAULT_MODEL, PiGateway
import registry_bridge
from sandbox_pi import (
    agent_command,
    compute_command,
    compute_hidden_paths,
    leak_probe,
    node_binary,
    own_cmdline,
    pi_node_modules,
    private_root,
    s2432_harness_dir,
    stop_started,
    target_paths,
)
from stage_pi import stage_pi_run, stage_synthetic_run


def _import_s2432():
    harness = str(s2432_harness_dir())
    if harness not in sys.path:
        sys.path.insert(0, harness)
    launch_mod = importlib.import_module("launch")
    meter_mod = importlib.import_module("meter")
    stage_mod = importlib.import_module("stage")
    timing_mod = importlib.import_module("timing")
    collect_mod = importlib.import_module("collect")
    return launch_mod, meter_mod, stage_mod, timing_mod, collect_mod


def normalize_cpus_spec(spec: str | None) -> str | None:
    """Normalize a 4-core CPU spec like '332-335' or '332,333,334,335'."""
    if not spec:
        return None
    spec = spec.strip()
    range_match = re.fullmatch(r"(\d+)-(\d+)", spec)
    if range_match:
        lo, hi = int(range_match.group(1)), int(range_match.group(2))
        if hi >= lo:
            return ",".join(str(c) for c in range(lo, hi + 1))
    return spec


def discover_proxy_env() -> dict[str, str]:
    """Inherit HTTP(S) proxy from environment or same-UID Codex process (S2432 pattern)."""
    proxy: dict[str, str] = {}
    for key in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        if os.environ.get(key):
            proxy[key] = os.environ[key]
    if proxy or os.environ.get("PI_ENGINE_INHERIT_S2432_PROXY", "1") == "0":
        return proxy
    try:
        pids = subprocess.run(
            ["pgrep", "-u", str(os.getuid()), "-f", "codex.*(app-server|exec)"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.split()
    except OSError:
        return proxy
    for pid in pids:
        try:
            fields = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
        except OSError:
            continue
        for field in fields:
            name, sep, value = field.partition(b"=")
            if sep and name.lower() in (b"http_proxy", b"https_proxy"):
                proxy[os.fsdecode(name)] = os.fsdecode(value)
        if proxy:
            break
    return proxy


def load_engine_config(config_json: str | None) -> EngineConfig:
    raw = config_json or os.environ.get("PI_ENGINE_CONFIG_JSON")
    if not raw:
        return EngineConfig(engine="pi")
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError("PI_ENGINE_CONFIG_JSON must decode to a JSON object")
    parsed.setdefault("engine", "pi")
    return EngineConfig.model_validate(parsed)


def operational_count(value: int) -> int | None:
    return None if 0 < value < 10 else (value + 5) // 10 * 10


def replay_timing(root: Path, trace: list[dict[str, Any]], timing_mod, write_json) -> dict[str, Any]:
    """Compute timing.json via S2432's timing.py over gateway timestamps (aggregates only)."""
    compat = root / "runtime/timing-adapter"
    rollouts = compat / "work/.codex/sessions"
    rollouts.mkdir(parents=True, exist_ok=True)
    rollout = rollouts / "rollout-timing.jsonl"
    with rollout.open("w", encoding="utf-8") as handle:
        for event in trace:
            handle.write(json.dumps(event) + "\n")
    result = timing_mod.timing(compat)
    shutil.rmtree(compat)
    result["run"] = root.name
    result["source"] = "S2432 timing over engine=pi gateway timestamps"
    for key in ("model_calls", "tool_calls", "tool_calls_unpaired"):
        if isinstance(result.get(key), int):
            result[key] = operational_count(result[key])
    write_json(root / "timing.json", result)
    return result


def prepare_pi_config_bundle(root: Path, config: EngineConfig) -> tuple[Path, Path, Path, list[dict[str, Any]]]:
    """Materialize read-only system_prompt.md, tool_catalog.json, and filtered pi_skills."""
    bundle = root / "pi_config"
    bundle.mkdir(mode=0o700, exist_ok=True)
    catalog_entries = registry_bridge.catalog(config)
    catalog_path = bundle / "tool_catalog.json"
    catalog_path.write_text(json.dumps(catalog_entries, indent=2) + "\n", encoding="utf-8")
    catalog_path.chmod(0o400)

    prompt_text = registry_bridge.load_research_system_prompt(config)
    prompt_path = bundle / "system_prompt.md"
    prompt_path.write_text(prompt_text, encoding="utf-8")
    prompt_path.chmod(0o400)

    skills_dst = bundle / "pi_skills"
    skills_dst.mkdir(mode=0o700, exist_ok=True)
    staged_skills_src = root / "skills/pi_skills"
    for skill_file in registry_bridge.filter_staged_skills(staged_skills_src, config):
        rel = skill_file.relative_to(staged_skills_src)
        target = skills_dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(skill_file, target)
        target.chmod(0o400)

    return prompt_path, catalog_path, skills_dst, catalog_entries


def run_engine_pi(
    qid: str,
    root: Path,
    *,
    seed: int = 1,
    cpus_spec: str | None = None,
    model: str = DEFAULT_MODEL,
    stub: bool = False,
    synthetic: bool = False,
    config_json: str | None = None,
    skip_collect: bool = False,
) -> int:
    launch_mod, meter_mod, stage_mod, timing_mod, collect_mod = _import_s2432()
    LaunchError = launch_mod.LaunchError
    root = root.resolve()

    if not private_root(root):
        raise LaunchError("invalid_run_root")

    effective_cpus = cpus_spec or os.environ.get("S2432_CPUS")
    if effective_cpus:
        normalized = normalize_cpus_spec(effective_cpus)
        if normalized:
            os.environ["S2432_CPUS"] = normalized

    # Stage if not already staged.
    if not (root / "stage.json").exists():
        if root.exists():
            raise LaunchError("run_dir_exists_without_stage")
        if synthetic:
            stage_synthetic_run(qid, seed, root)
        else:
            stage_pi_run(qid, seed, root)

    stage = json.loads((root / "stage.json").read_text(encoding="utf-8"))
    if stage.get("arm") != "pi" or stage.get("qid") != qid:
        raise LaunchError("invalid_attempt_metadata")

    meter_mod.verify_stage(root, stage)
    if not stub and not stage.get("literature_staged"):
        raise LaunchError("literature_packet_missing")

    relay = None if stub else (
        os.environ.get("PI_ENGINE_RELAY_BASE_URL") or os.environ.get("C180_RELAY_BASE_URL")
    )
    if not stub and not relay:
        raise LaunchError("no_metered_model_relay")
    api_key = os.environ.get("PI_ENGINE_RELAY_API_KEY") or os.environ.get("C180_RELAY_API_KEY")

    node_bin = node_binary()
    modules = pi_node_modules()
    node_sha256 = stage_mod.sha256(node_bin)
    pin = os.environ.get("PI_ENGINE_NODE_SHA256") or os.environ.get("C180_NODE_SHA256")
    if pin and pin != node_sha256:
        raise LaunchError("runtime_sha256_mismatch")

    cpus = launch_mod.cpu_slot()
    os.sched_setaffinity(0, cpus)

    config = load_engine_config(config_json)
    prompt_path, catalog_path, skills_dir, catalog_entries = prepare_pi_config_bundle(root, config)
    allowed_tools = {entry["name"] for entry in catalog_entries}
    if not allowed_tools:
        raise LaunchError("empty_tool_catalog")

    wall_seconds = int(os.environ.get("PI_ENGINE_WALL_SECONDS", str(meter_mod.WALL_SECONDS)))

    # Reserve the attempt exclusively before creating runtime/bridge state.
    with (root / "events.jsonl").open("x", encoding="utf-8") as events_sink, (
        root / "guard.jsonl"
    ).open("x", encoding="utf-8") as guard_sink:
        (root / "codex.stderr.log").touch(exist_ok=False)
        for name in ("runtime", "runtime/home", "runtime/tmp", "bridge"):
            (root / name).mkdir(mode=0o700)
        bridge = root / "bridge"
        cmd = agent_command(
            root,
            bridge,
            node_bin,
            modules,
            system_prompt_file=prompt_path,
            tool_catalog_file=catalog_path,
            pi_skills_dir=skills_dir,
            model=model,
            effort="medium",
        )

        # C180 leak self-test on both agent and compute namespaces before launch.
        hidden = target_paths()
        agent_hidden = leak_probe(cmd[: cmd.index("--")], hidden)
        compute_cmd = compute_command(root, int(stage["seed"]), ["/bin/true"])
        compute_hidden = leak_probe(compute_cmd[: compute_cmd.index("--")], compute_hidden_paths())
        meter_mod.write_json(
            root / "leak_check.json",
            {"agent_hidden": agent_hidden, "compute_hidden": compute_hidden},
        )
        if not agent_hidden or not compute_hidden:
            raise LaunchError("leak_self_test_failed")

        proxy_env = {} if stub else discover_proxy_env()
        # Open directory FD to avoid Linux's 108-byte AF_UNIX socket path limit.
        fd = os.open(bridge, os.O_DIRECTORY)
        try:
            gateway = PiGateway(
                f"/proc/self/fd/{fd}/gateway.sock",
                run=root,
                stage=stage,
                config=config,
                allowed_tools=allowed_tools,
                model=model,
                relay=relay,
                api_key=api_key,
                proxy_env=proxy_env,
                event_sink=events_sink,
                guard_sink=guard_sink,
                events_cls=meter_mod.Events,
                utc_now_fn=meter_mod.utc_now,
            )
        finally:
            os.close(fd)

        with gateway:
            service = Thread(target=gateway.serve_forever, daemon=True)
            service.start()
            started = time.monotonic()
            started_utc = meter_mod.utc_now()
            gateway.stamp("event_msg", "task_started")
            failure: str | None = None
            exit_code = 125
            try:
                with subprocess.Popen(
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                ) as process:
                    expected = own_cmdline(process)
                    try:
                        process.wait(timeout=wall_seconds)
                    except subprocess.TimeoutExpired:
                        failure = "wall_clock"
                        stop_started(process, expected)
                        process.wait()
                    exit_code = process.returncode
            finally:
                gateway.stamp("event_msg", "task_complete")
                gateway.shutdown()
                service.join()

            failure = failure or gateway.failure
            if not failure and (not gateway.events.usage_events or gateway.events.bad_usage_events):
                failure = "missing_or_invalid_usage"
            if not failure and stub and gateway.model_requests != len(gateway.stub_rounds) + 1:
                failure = "stub_sequence_incomplete"
            if failure == "wall_clock":
                exit_code = 124
            elif failure and not exit_code:
                exit_code = 125

            elapsed = round(time.monotonic() - started, 3)
            timing_data = replay_timing(root, gateway.trace, timing_mod, meter_mod.write_json)
            registry_mode = "easyicu.pi_engine.registry" if registry_bridge.using_real_registry() else "pm7_stub_registry"

            receipt = {
                "engine": "pi",
                "run_id": root.name,
                "qid": qid,
                "model": model,
                "effort": "medium",
                "offline_stub": stub,
                "registry_mode": registry_mode,
                "config": config.model_dump(),
                "tools_called": dict(sorted(gateway.tool_call_counts.items())),
                "guard_summary": dict(sorted(gateway.guard_status_counts.items())),
                "elapsed_seconds": elapsed,
                "timing": timing_data,
            }
            write_run_receipt(root, receipt)
            bridge_deliverables(root, stage, receipt)
            small_cells = scan_deliverables_smalln(root)

            meter = {
                "arm": "pi",
                "engine": "pi",
                "offline_stub": stub,
                "requested_model": model,
                "effort": "medium",
                "registry_mode": registry_mode,
                "start_utc": started_utc,
                "end_utc": meter_mod.utc_now(),
                "elapsed_seconds": elapsed,
                "exit_code": exit_code,
                "launch_error": failure,
                "wall_limit_seconds": wall_seconds,
                "token_limit": meter_mod.TOKEN_LIMIT,
                "cap_hit": failure == "wall_clock",
                "cap_kind": "wall_clock" if failure == "wall_clock" else None,
                "token_cap_flag_record_only": gateway.events.billable > meter_mod.TOKEN_LIMIT,
                "usage": {
                    k: operational_count(v)
                    for k, v in {**gateway.events.tokens, "total_tokens": gateway.events.total}.items()
                },
                "tokens_billable_equivalent": operational_count(gateway.events.billable),
                "resolved_models": sorted(gateway.events.resolved_models),
                "model_receipt": (
                    "mismatch"
                    if failure == "resolved_model_mismatch"
                    else "matched"
                    if gateway.events.resolved_models
                    else "unavailable"
                ),
                "cpus": cpus,
                "binary_sha256": node_sha256,
                "small_cells": small_cells,
            }
            meter_mod.write_json(root / "meter.json", meter)

    if not skip_collect:
        collect_mod.collect_run(root)
    return exit_code


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("qid", help="S2432 question ID (e.g. DE1, E2_miiv, E3)")
    parser.add_argument("run_dir", type=Path, help="Run directory (outside /tmp and /dev/shm)")
    parser.add_argument("--cpus", default=None, help="4-core S2432_CPUS slot (e.g. 332,333,334,335)")
    parser.add_argument("--seed", type=int, default=int(os.environ.get("PI_ENGINE_SEED", "1")))
    parser.add_argument("--model", default=os.environ.get("PI_ENGINE_MODEL", DEFAULT_MODEL))
    parser.add_argument("--stub", action="store_true", help="Run offline with deterministic stub model (no provider)")
    parser.add_argument("--synthetic", action="store_true", help="Stage synthetic archive instead of real demo ZIP")
    parser.add_argument("--config-json", default=None, help="JSON override for EngineConfig ablation toggles")
    parser.add_argument("--skip-collect", action="store_true", help="Skip S2432 collect.py step")
    args = parser.parse_args()
    os.umask(0o077)
    try:
        code = run_engine_pi(
            args.qid,
            args.run_dir,
            seed=args.seed,
            cpus_spec=args.cpus,
            model=args.model,
            stub=args.stub,
            synthetic=args.synthetic,
            config_json=args.config_json,
            skip_collect=args.skip_collect,
        )
    except Exception as exc:  # noqa: BLE001 — never leak paths/values in tracebacks
        reason = str(exc) if exc.__class__.__name__ == "LaunchError" else type(exc).__name__
        parser.exit(125, f"launcher status {reason}\n")
    print("attempt completed" if code == 0 else "attempt incomplete")
    raise SystemExit(code)


if __name__ == "__main__":
    main()
