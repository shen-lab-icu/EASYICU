"""Run evaluator-supplied studies against a committed PI skills tree."""

from __future__ import annotations

from argparse import ArgumentParser
import importlib
import json
from math import isfinite
import os
from pathlib import Path
import re
import shutil
import signal
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import Annotated, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field

from easyicu.research_agent.canonical_json import canonical_sha256

from .config import skill_files, validate_privacy
from .contracts import EngineConfig, ResultsDocument
from .errors import mask
from .guard import _unsafe_text
from .tools_data import Refused, bind_snapshot, input_hashes as _files
from .validator_rules import RULES, read_rule

_TOKEN = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$", max_length=100)]
_TEXT = Annotated[str, Field(min_length=1, max_length=512)]
_LOCK_FIELDS = ("snapshot_id", "role", "registry_entry_sha256", "manifest_sha256")


class Study(BaseModel):
    model_config = ConfigDict(extra="forbid")
    snapshot_id: _TEXT
    split_lock: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    database: _TOKEN
    format: Literal["parquet", "csv", "csv.gz", "raw"] = "parquet"
    check_ids: list[_TOKEN]
    variable_ids: list[_TOKEN] = Field(default_factory=list)


class StubStudy(Study):
    snapshot_id: _TEXT = Field(validation_alias=AliasChoices("snapshot_id", "snapshot"))
    release: _TEXT | None = None
    restriction: _TEXT | None = None
    data_root: None = None


class Task(BaseModel):
    model_config = ConfigDict(extra="forbid")
    seed: int = Field(strict=True, ge=0, lt=2**32)
    model: _TEXT | None = None
    config: dict = Field(default_factory=dict)
    studies: dict[_TOKEN, Study] = Field(min_length=1)


class StubTask(Task):
    studies: dict[_TOKEN, StubStudy] = Field(min_length=1)


def launcher():
    directory = Path(__file__).resolve().parents[3] / "tools/pi_engine"
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
    return importlib.import_module("launch_pi")


def _git(root: Path, *args: str) -> bytes:
    return subprocess.check_output(
        ["git", "-C", str(root), *args], stderr=subprocess.DEVNULL
    )


def snapshot_skills(root: Path, destination: Path) -> dict[str, str]:
    try:
        if (
            Path(
                os.fsdecode(_git(root, "rev-parse", "--show-toplevel").rstrip())
            ).resolve()
            != root.resolve()
        ):
            raise Refused("invalid_skills_root")
        commit = _git(root, "rev-parse", "HEAD").decode().strip()
        tree = _git(root, "rev-parse", f"{commit}^{{tree}}").decode().strip()
        entries = _git(root, "ls-tree", "-rz", "--full-tree", tree).split(b"\0")
    except (OSError, subprocess.SubprocessError):
        raise Refused("invalid_skills_root") from None
    (destination / "rules").mkdir(parents=True)
    for entry in filter(None, entries):
        metadata, name = entry.split(b"\t", 1)
        relative = Path(os.fsdecode(name))
        is_rule = relative.parent == Path("rules") and relative.suffix == ".json"
        if not is_rule and (relative.suffix != ".md" or relative.parts[0] == "rules"):
            continue
        mode, _, blob = metadata.decode("ascii").split()
        if mode not in {"100644", "100755"} or (is_rule and relative.stem not in RULES):
            raise Refused("invalid_skills_member")
        member = destination / relative
        member.parent.mkdir(parents=True, exist_ok=True)
        member.write_bytes(_git(root, "cat-file", "blob", blob))
    try:
        for rule_id in RULES:
            read_rule(rule_id, skills_dir=destination)
    except ValueError:
        raise Refused("invalid_validator_rule") from None
    return {"commit": commit, "tree": tree}


def init_skills(root: Path) -> None:
    package = Path(__file__).parent
    root.mkdir(mode=0o700)
    for path in skill_files():
        target = root / path.relative_to(package / "skills")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    shutil.copytree(package / "rules", root / "rules")
    _git(root, "init", "--quiet")
    _git(root, "add", "--all")
    _git(
        root,
        "-c",
        "user.name=EasyICU",
        "-c",
        "user.email=easyicu@localhost",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "--quiet",
        "-m",
        "Seed PI skills and validator rules",
    )


def read_task(root: Path, *, stub: bool) -> Task:
    try:
        if (root / "task.json").is_symlink():
            raise ValueError
        task = (StubTask if stub else Task).model_validate_json(
            (root / "task.json").read_bytes()
        )
        for study in task.studies.values():
            if len(set(study.check_ids)) != len(study.check_ids) or len(
                set(study.variable_ids)
            ) != len(study.variable_ids):
                raise ValueError
    except (OSError, ValueError):
        raise Refused("invalid_task") from None
    return task


def _write(path: Path, doc: dict) -> None:
    path.write_text(
        json.dumps(doc, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def stage_study(
    root: Path,
    item: str,
    task: Path,
    study: Study,
    skills: Path,
    *,
    stub: bool,
    seed: int = 1,
    excluded: tuple[Path, ...] = (),
) -> dict[str, str]:
    source = {"database": study.database, "format": study.format}
    metadata = study.model_dump(include={"release", "restriction"}, exclude_none=True)
    if stub:
        source.update(binding="synthetic", path=str(root / "data/synthetic"))
    else:
        entry = bind_snapshot(
            study.snapshot_id, study.database, excluded=(task, skills, root, *excluded)
        )
        metadata = {"release": entry.release, "restriction": entry.restriction}
        source.update(
            binding="evaluator_snapshot",
            snapshot_id=entry.snapshot_id,
            role=entry.role,
            path=entry.path,
            registry_entry_sha256=canonical_sha256(entry.model_dump()),
            manifest_sha256=canonical_sha256(entry.manifest),
        )
    source.update(metadata)
    launch = launcher()
    staging = importlib.import_module("stage_pi")
    harness = launch.import_s2432("stage")
    for name in (
        "data/synthetic",
        "docs",
        "skills",
        *(f"work/{part}" for part in staging.WORKSPACE_SUBDIRS),
    ):
        (root / name).mkdir(parents=True, mode=0o700)
    staging.stage_pi_skills(root, skills)
    if (packet := task / "literature").is_dir():
        importlib.import_module("sandbox_pi").check_packet(packet)
        shutil.copytree(packet, root / "docs/literature")
    public = (
        study.model_dump(exclude={"data_root", "format"}, exclude_none=True) | metadata
    )
    prompt = (task / "prompt.md").read_text(encoding="utf-8")
    prompt += f"\n\nEvaluator study scope: {json.dumps(public, sort_keys=True)}\nLocal analysis RNG seed: {seed}.\n"
    prompt += (
        "Use the bound release through registered tools. Record cohort flow in check order and the headline "
        "estimate as effect. In a result table with id r1_checks, use check_id, status, value, support_n "
        "(distinct patients), and when applicable numerator, denominator, ci, level. Record failures explicitly. "
        "Give both supporting counts for percentages. In r1_variables use variable_id, kind, source, window, "
        "reason and affected_checks as applicable. "
        "Keep patient rows and identifiers out of code, results and logs. Produce a runnable analysis script.\n"
    )
    (root / "PROMPT.md").write_text(prompt, encoding="utf-8")
    hashes = {"prompt": harness.sha256(root / "PROMPT.md")}
    for key, folder in (("raw", "data"), ("docs", "docs"), ("skills", "skills")):
        manifest = root / folder / "SHA256SUMS"
        harness.write_manifest(manifest.parent, manifest)
        hashes[f"{key}_manifest"] = harness.sha256(manifest)
    _write(
        root / "stage.json",
        {"evo": True, "qid": item, "arm": "pi", "db": study.database, "sha256": hashes},
    )
    return source


def _table_rows(doc: dict, table_id: str, key: str) -> dict:
    matches = [table for table in doc.get("tables", []) if table["id"] == table_id]
    if len(matches) != 1:
        return {}
    rows, duplicates = {}, set()
    for row in matches[0]["rows"]:
        columns = matches[0]["columns"]
        if len(row) != len(columns) or len(columns) != len(set(columns)):
            continue
        record = dict(zip(columns, row, strict=True))
        identifier = record.get(key)
        if isinstance(identifier, str):
            if identifier in rows:
                duplicates.add(identifier)
            rows[identifier] = record
    return {
        identifier: row
        for identifier, row in rows.items()
        if identifier not in duplicates
    }


def _number(value) -> bool:
    return type(value) in (int, float) and isfinite(value)


def _count(value, minimum: int) -> int | None:
    return (value + 5) // 10 * 10 if type(value) is int and value >= minimum else None


def _check(check_id: str, doc: dict, row: dict, *, stub: bool, minimum: int) -> dict:
    failed = {"status": "failed", "reason": "check_unresolved"}
    if row and row.get("status") != "ok":
        return {"status": "failed", "reason": "recorded_check_failed"}
    value, ci, level = row.get("value"), row.get("ci"), row.get("level")
    support = _count(row.get("support_n"), minimum)
    if match := re.fullmatch(r"n([1-9][0-9]*)", check_id):
        position = int(match[1]) - 1
        flow = doc.get("cohort_flow", [])
        if position < len(flow):
            recorded = flow[position].get("n")
            if value is not None and value != recorded:
                return failed
            value = recorded
        value = _count(value, minimum)
        if stub and support is None:
            support = value
    if check_id == "effect":
        estimates = doc.get("estimates", {})
        estimate_id = "effect" if "effect" in estimates else "primary"
        if estimate := estimates.get(estimate_id):
            if estimate.get("supported") is not True:
                return {"status": "failed", "reason": "estimate_unsupported"}
            if any(
                estimate.get(key) is not None and _count(estimate[key], minimum) is None
                for key in ("n", "events")
            ):
                return {"status": "failed", "reason": "check_suppressed"}
            recorded = estimate.get("estimate")
            if value is not None and value != recorded:
                return failed
            value = recorded
            interval = doc.get("intervals", {}).get(estimate_id, {})
            if interval:
                recorded_ci = [interval.get("lower"), interval.get("upper")]
                if (ci is not None and ci != recorded_ci) or (
                    level is not None and interval.get("level") not in (None, level)
                ):
                    return failed
                ci, level = recorded_ci, interval.get("level") or level
            if stub and support is None:
                support = _count(estimate.get("n"), minimum)
        if ci is None:
            return failed
    if not _number(value) or support is None:
        return failed
    answer = {"status": "ok", "value": value, "support_n": support}
    if ci is not None or level is not None:
        if (
            not isinstance(ci, list)
            or len(ci) != 2
            or not all(map(_number, ci))
            or not ci[0] <= value <= ci[1]
            or not _number(level)
            or not 0 < level < 1
        ):
            return failed
        answer.update(ci=ci, level=level)
    if "numerator" in row or "denominator" in row:
        numerator = _count(row.get("numerator"), minimum)
        denominator = _count(row.get("denominator"), minimum)
        if (
            numerator is None
            or denominator is None
            or numerator > denominator
            or not 0 <= value <= 100
        ):
            return failed
        answer.update(numerator=numerator, denominator=denominator)
    return answer


def _study_result(
    root: Path, study: Study, source: dict[str, str], *, stub: bool, minimum: int
) -> dict:
    from deliverables_bridge import project_results_document

    typed = root / "work/results/result_tables.json"
    delivered = root / "work/deliverables/result_tables.json"
    raw = (
        ResultsDocument.model_validate_json(
            typed.read_bytes(), context={"min_cell": minimum}
        ).model_dump()
        if typed.is_file() and not typed.is_symlink()
        else {}
    )
    minimum = max(minimum, raw.get("min_cell", 10))
    doc = project_results_document(raw)
    if not stub:
        # Typed estimates give bounds. Only the recorded export or check row gives their level.
        export = (
            json.loads(delivered.read_bytes())
            if delivered.is_file() and not delivered.is_symlink()
            else {}
        )
        intervals = export.get("intervals")
        levels = (
            {row["id"]: row.get("level") for row in intervals}
            if isinstance(intervals, list)
            else {}
        )
        for identifier, interval in doc["intervals"].items():
            interval["level"] = levels.get(identifier)
    checks = _table_rows(raw, "r1_checks", "check_id")
    variables = _table_rows(raw, "r1_variables", "variable_id")
    result = {
        "snapshot": study.snapshot_id,
        **study.model_dump(include={"split_lock"}, exclude_none=True),
    }
    result.update(
        {key: source[key] for key in ("release", "restriction") if key in source}
    )
    result["checks"] = {
        name: _check(name, doc, checks.get(name, {}), stub=stub, minimum=minimum)
        for name in study.check_ids
    }
    result["variables"] = {
        name: _variable(variables.get(name, {}), study.check_ids)
        for name in study.variable_ids
    }
    return result


def _variable(row: dict, check_ids: list[str]) -> dict:
    kind, source = row.get("kind"), row.get("source")
    if isinstance(source, str) and source.strip() and not _unsafe_text(source):
        if kind == "api":
            return {"kind": kind, "source": source}
        window, reason, affected = (
            row.get("window"),
            row.get("reason"),
            row.get("affected_checks"),
        )
        if (
            kind == "raw"
            and all(
                isinstance(item, str) and item.strip() and not _unsafe_text(item)
                for item in (window, reason)
            )
            and isinstance(affected, list)
            and affected
            and all(check in check_ids for check in affected)
        ):
            return {
                "kind": kind,
                "source": source,
                "window": window,
                "reason": reason,
                "affected_checks": affected,
            }
    return {"kind": "unresolved", "reason": "definition_unresolved"}


def _failure_cause(attempt: Path, code: int, name: str | None) -> dict:
    cause = {"exit_code": code, "last_phase": None, "stderr_tail": ""}
    if name is not None:
        cause["study"] = name
    if code < 0 or code > 128:
        cause["signal"] = number = -code if code < 0 else code - 128
        try:
            cause["signal_name"] = signal.Signals(number).name
        except ValueError:
            pass
    for filename, field in (
        ("meter.json", "launch_error"),
        ("events.jsonl", "last_phase"),
    ):
        path = attempt / filename
        try:
            if path.is_symlink():
                continue
            if field == "launch_error":
                meter = json.loads(path.read_text())
                if not isinstance(meter, dict):
                    continue
                if isinstance(meter.get("cap_hit"), bool):
                    cause["cap_hit"] = meter["cap_hit"]
                if isinstance(meter.get("cap_kind"), str) and re.fullmatch(
                    r"[A-Za-z0-9_.-]{1,100}", meter["cap_kind"]
                ):
                    cause["cap_kind"] = meter["cap_kind"]
                value = meter.get(field)
            else:
                value = None
                for line in path.read_text().splitlines():
                    try:
                        phase = json.loads(line).get("type")
                        if isinstance(phase, str) and re.fullmatch(
                            r"[A-Za-z0-9_.-]{1,100}", phase
                        ):
                            value = phase
                    except (ValueError, AttributeError):
                        continue
            if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_.-]{1,100}", value):
                cause[field] = value
        except (OSError, ValueError, AttributeError):
            pass
    try:
        path = attempt / "codex.stderr.log"
        if not path.is_symlink():
            with path.open("rb") as stream:
                stream.seek(0, os.SEEK_END)
                start = max(0, stream.tell() - 65536)
                stream.seek(start)
                raw = stream.read(65536).decode("utf-8", errors="replace")
                if start:
                    raw = raw.partition("\n")[2]
                masked = mask(raw, limit=6 * len(raw))
                if len(masked) > 2048:
                    cut = len(masked) - 2048
                    masked = (
                        masked[cut:]
                        if masked[cut - 1].isspace()
                        else masked[cut:].partition(" ")[2]
                    )
                cause["stderr_tail"] = masked
    except OSError:
        pass
    return cause


def _private_dir(info) -> bool:
    return (
        stat.S_ISDIR(info.st_mode)
        and info.st_uid == os.getuid()
        and info.st_mode & 0o7777 == 0o700
    )


def _custody_copy(scratch: Path, keep: Path, original) -> None:
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open("/", flags)
    try:
        for part in keep.parts[1:-1]:
            try:
                child = os.open(part, flags, dir_fd=fd)
            except FileNotFoundError:
                os.mkdir(part, 0o700, dir_fd=fd)
                child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        if original is None:
            os.mkdir(keep.name, 0o700, dir_fd=fd)
        current = os.lstat(keep.name, dir_fd=fd)
        child = os.open(keep.name, flags, dir_fd=fd)
        os.close(fd)
        fd = child
        opened = os.fstat(fd)
        identity = (current.st_dev, current.st_ino)
        if (
            not _private_dir(current)
            or identity != (opened.st_dev, opened.st_ino)
            or original is not None
            and identity != original
            or not _private_dir(opened)
            or os.listdir(fd)
        ):
            raise OSError("custody changed")
        os.mkdir("attempt", 0o700, dir_fd=fd)
        child = os.open("attempt", flags, dir_fd=fd)
        os.close(fd)
        fd = child
        shutil.copytree(
            scratch,
            f"/proc/self/fd/{fd}/data",
            symlinks=True,
            ignore=shutil.ignore_patterns("skills", "gateway.sock", "pi_skills"),
        )
    finally:
        os.close(fd)


def _run(args) -> int:
    root, out, skills = (
        args.task_dir.resolve(),
        args.out_dir.resolve(),
        args.skills_dir.resolve(),
    )
    launch = launcher()
    selected = args.keep_failed_dir or (
        Path(value)
        if (value := os.environ.get("EASYICU_EVO_KEEP_FAILED_DIR"))
        else None
    )
    keep = Path(os.path.abspath(selected)) if selected else None
    if keep and (
        any(path.is_symlink() for path in (keep, *keep.parents))
        or not launch.private_root(keep)
        or (keep.exists() and (not _private_dir(keep.lstat()) or any(keep.iterdir())))
        or out.is_relative_to(keep)
        or keep.is_relative_to(out)
        or any(keep.is_relative_to(source) for source in (root, skills))
    ):
        return 1
    original = (
        (keep.stat().st_dev, keep.stat().st_ino) if keep and keep.exists() else None
    )
    if not launch.private_root(out) or any(
        out.is_relative_to(source) for source in (root, skills)
    ):
        return 1
    try:
        out.mkdir(mode=0o700)
    except OSError:
        return 1
    affinity = os.sched_getaffinity(0)
    temp, cause = None, None
    try:
        temp = TemporaryDirectory(
            prefix="evo-", dir=os.environ.get("TMPDIR") or out.parent
        )
        scratch = Path(temp.name)
        task = read_task(root, stub=args.stub)
        files = _files(root, task=True)
        if "prompt.md" not in files or task != read_task(root, stub=args.stub):
            raise Refused("invalid_task")
        config = EngineConfig.model_validate({"engine": "pi", **task.config})
        validate_privacy(config)
        if config.engine != "pi" or config.raw_tables_mode:
            raise Refused("invalid_run_config")
        config = config.model_copy(
            update={
                "disabled_tool_groups": tuple(
                    sorted(set(config.disabled_tool_groups) | {"ideas", "replicate"})
                ),
            }
        )
        snapshot = scratch / "skills"
        model = task.model or launch.DEFAULT_MODEL
        identity = snapshot_skills(skills, snapshot)
        attempts, locks = {}, {}
        for index, (name, study) in enumerate(sorted(task.studies.items())):
            attempt = scratch / str(index)
            source = stage_study(
                attempt,
                args.item,
                root,
                study,
                snapshot,
                stub=args.stub,
                seed=task.seed,
                excluded=(skills, out),
            )
            attempts[name] = attempt, source
            locks[name] = {key: source.get(key) for key in _LOCK_FIELDS}
        _write(
            out / "pre.lock",
            {
                "skills": identity,
                "engine": launch.engine_identity(),
                "item": args.item,
                "model": model,
                "config": config.model_dump(mode="json"),
                "task_files": files,
                "provider": "stub" if args.stub else "model",
                "seed": {"requested": task.seed, "honored": False},
                "studies": locks,
            },
        )
        results = {}
        for name, (attempt, source) in attempts.items():
            if _files(root, task=True) != files:
                raise Refused("task_changed")
            code = launch.run_engine_pi(
                args.item,
                attempt,
                seed=task.seed,
                model=model,
                stub=args.stub,
                config_json=config.model_dump_json(),
                skip_collect=True,
                source_override=source,
            )
            if code:
                cause = _failure_cause(
                    attempt, code, name if len(task.studies) > 1 else None
                )
                raise Refused("engine_run_failed")
            if _files(root, task=True) != files:
                raise Refused("task_changed")
            results[name] = _study_result(
                attempt,
                task.studies[name],
                source,
                stub=args.stub,
                minimum=config.min_cell,
            )
            deliverables = attempt / "work/deliverables"
            script = deliverables / "analysis.py"
            if not script.is_file() or script.is_symlink():
                raise Refused("analysis_script_missing")
            script_dir = out if len(task.studies) == 1 else out / name
            script_dir.mkdir(exist_ok=True, mode=0o700)
            shutil.copyfile(script, script_dir / "analysis.py")
            if not args.stub:
                receipt = attempt / "work/receipts/run_receipt.json"
                if not receipt.is_file() or receipt.is_symlink():
                    raise Refused("run_receipt_missing")
                shutil.copyfile(receipt, script_dir / "run_receipt.json")
            for name, path in (
                ("events.jsonl", attempt / "events.jsonl"),
                ("lineage.jsonl", deliverables / "lineage.jsonl"),
            ):
                with (out / name).open("ab") as sink:
                    sink.write(path.read_bytes() if path.is_file() else b"")
        _write(out / "result.json", results)
        _write(out / "post.lock", {"sha256": _files(out)})
        shutil.copytree(
            scratch,
            out / "runs",
            symlinks=True,
            ignore=shutil.ignore_patterns("skills", "gateway.sock"),
        )
    except Exception as exc:
        status = {
            "status": "failed",
            "reason": str(exc)
            if isinstance(exc, Refused)
            else "engine_infrastructure_failed",
        }
        if cause is not None:
            status["cause"] = cause
        if keep is not None:
            status["keep_source"] = "flag" if args.keep_failed_dir else "env"
        if keep is not None and temp is not None:
            try:
                _custody_copy(scratch, keep, original)
                status["kept_path"] = str(keep)
            except Exception:
                status["custody_error"] = "copy_failed"
        _write(out / "status.json", status)
        return 1
    finally:
        if temp is not None:
            temp.cleanup()
        os.sched_setaffinity(0, affinity)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--item", required=True)
    for directory in ("skills", "task", "out"):
        run.add_argument(f"--{directory}-dir", type=Path, required=True)
    run.add_argument("--stub", action="store_true")
    run.add_argument("--keep-failed-dir", type=Path)
    seed = commands.add_parser("init-skills")
    seed.add_argument("--skills-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "run":
        return _run(args)
    try:
        if not launcher().private_root(args.skills_dir.resolve()):
            return 1
        init_skills(args.skills_dir)
    except (OSError, subprocess.SubprocessError):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
