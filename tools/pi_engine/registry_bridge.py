"""Bridge to easyicu.pi_engine.registry with a contract-faithful stub fallback.

Once PM4 lands src/easyicu/pi_engine/registry.py, this module delegates directly
to easyicu.pi_engine.registry.{all_tools, catalog, dispatch}. Until then, it
collects TOOLS from whichever pi_engine tool modules have landed and exposes
minimal contract-compliant stub tools for offline dry runs.
"""

from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from easyicu.pi_engine.contracts import (
    Definition,
    EngineConfig,
    Estimate,
    FlowStep,
    ResultsDocument,
    ToolContext,
    ToolResult,
    ToolSpec,
)
from easyicu.pi_engine.guard import guard_output, log_guard

TOOL_MODULE_NAMES = (
    "easyicu.pi_engine.tools_data",
    "easyicu.pi_engine.tools_methods",
    "easyicu.pi_engine.tools_results",
    "easyicu.pi_engine.validators",
    "easyicu.pi_engine.sandbox",
)

DEFAULT_SYSTEM_PROMPT = """You are a clinical research assistant running under EasyICU engine=pi.
Use the registered pe_* tools to inspect the staged public demo source, run analyses,
validate deliverables, and produce reproducible aggregate-only research outputs.

Rules:
- Never output row-level patient records, identifiers, or timestamps.
- Counts must follow the aggregates-only policy (rounded to 10; n < 10 suppressed).
- Follow the workspace layout (tables/, results/, figures/, manuscript/, code/, receipts/)
  and produce the five S2432 deliverables under deliverables/: manuscript.pdf,
  references.bib, result_tables.json (following result_contract.md), analysis.py, run.log.
- Validators are advisory: fix verifiable issues and disclose any unresolved limitations.
"""


def _real_registry():
    try:
        mod = importlib.import_module("easyicu.pi_engine.registry")
    except ModuleNotFoundError:
        return None
    if all(hasattr(mod, attr) for attr in ("all_tools", "catalog", "dispatch")):
        return mod
    return None


def using_real_registry() -> bool:
    """Return True iff PM4's easyicu.pi_engine.registry is importable and active."""
    return _real_registry() is not None


def _discover_landed_tools() -> list[ToolSpec]:
    """Import any already-landed pi_engine tool modules and collect their TOOLS tuples."""
    found: list[ToolSpec] = []
    for mod_name in TOOL_MODULE_NAMES:
        try:
            mod = importlib.import_module(mod_name)
        except ModuleNotFoundError:
            continue
        tools = getattr(mod, "TOOLS", ())
        for spec in tools:
            if isinstance(spec, ToolSpec):
                found.append(spec)
    return found


# --- Minimal contract-faithful stub tools (used only until real tool modules land) ---


class _DescribeSourceParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    include_docs: bool = Field(default=True, description="Report available staged reference docs.")


def _run_stub_data_describe(params: _DescribeSourceParams, ctx: ToolContext) -> ToolResult:
    source_path = Path(str(ctx.source.get("path", "")))
    table_count = 0
    if source_path.is_dir():
        table_count = sum(1 for p in source_path.rglob("*.csv*"))
    docs_dir = ctx.workspace.parent / "docs"
    doc_names = (
        sorted(p.name for p in docs_dir.iterdir() if p.is_file() and p.name != "SHA256SUMS")
        if params.include_docs and docs_dir.is_dir()
        else []
    )
    return ToolResult(
        status="ok",
        summary=f"Staged demo source '{ctx.source.get('database', 'unknown')}' ready with {table_count} table files.",
        data={
            "database": str(ctx.source.get("database", "unknown")),
            "table_file_count": table_count,
            "docs_available": doc_names,
        },
        files=[],
    )


class _WriteStubResultsParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str = Field(default="Synthetic Aggregate Dry Run", max_length=200)
    analysis_n: int = Field(default=30, ge=10, le=1_000_000)


def _run_stub_results_write(params: _WriteStubResultsParams, ctx: ToolContext) -> ToolResult:
    """Write valid aggregate-only workspace artifacts and S2432 deliverables for stub dry runs."""
    ws = ctx.workspace
    for sub in ("results", "manuscript", "code", "deliverables", "tmp"):
        (ws / sub).mkdir(parents=True, exist_ok=True)

    n_val = (params.analysis_n // 10) * 10
    eligible_n = n_val + 10
    db_name = str(ctx.source.get("database", "miiv"))

    # 1. pi_engine ResultsDocument under results/result_tables.json (contracts.py)
    doc = ResultsDocument(
        question="Synthetic offline dry-run question placeholder.",
        database=db_name,
        cohort_flow=[
            FlowStep(step="eligible", n=eligible_n),
            FlowStep(step="analysis", n=n_val, excluded=10, reason="synthetic_exclusion"),
        ],
        definitions=[
            Definition(role="population", key="age", note="Adult ICU cohort (synthetic fixture)"),
            Definition(role="exposure", key="lact", note="Synthetic exposure fixture"),
            Definition(role="outcome", key="death", note="Synthetic outcome fixture"),
        ],
        estimates=[
            Estimate(
                id="primary",
                label="Synthetic primary estimate",
                measure="RR",
                estimate=1.20,
                ci_low=0.95,
                ci_high=1.50,
                p_value=0.12,
                n=n_val,
                events=10,
                method="synthetic_stub",
            )
        ],
        limitations=["Offline stub dry run; no clinical data analyzed."],
    )
    (ws / "results/result_tables.json").write_text(
        json.dumps(doc.model_dump(), indent=2) + "\n", encoding="utf-8"
    )

    # 2. S2432 result_contract.md JSON under deliverables/result_tables.json
    s2432_results = {
        "cohort_flow": [
            {"name": "eligible", "n": eligible_n, "excluded": 0, "denominator": eligible_n},
            {"name": "analysis", "n": n_val, "excluded": 10, "denominator": eligible_n},
        ],
        "definition_keys": {
            "cohort": "age",
            "exposure": "lact",
            "outcome": "death",
            "profiles": ["sofa"],
        },
        "exposure_summaries": {
            "overall": {"n": n_val, "denominator": n_val, "unit": "mmol/L", "mean": 2.4}
        },
        "outcomes": {
            "overall": {"n": n_val, "denominator": n_val, "events": 10, "rate": round(10 / n_val, 4)}
        },
        "estimates": {
            "primary": {
                "scale": "risk_ratio",
                "estimator": "synthetic_stub",
                "estimate": 1.2,
                "n": n_val,
            }
        },
        "intervals": {
            "primary": {"level": 0.95, "lower": 0.95, "upper": 1.5, "method": "wald"}
        },
        "missing_reasons": {},
    }
    (ws / "deliverables/result_tables.json").write_text(
        json.dumps(s2432_results, indent=2) + "\n", encoding="utf-8"
    )

    # 3. Runnable analysis.py under code/ and deliverables/
    analysis_src = (
        '"""Runnable aggregate analysis entry point (synthetic dry-run fixture)."""\n\n'
        "def main() -> dict:\n"
        f'    return {{"analysis_n": {n_val}, "status": "ok"}}\n\n'
        'if __name__ == "__main__":\n'
        "    main()\n"
    )
    (ws / "code/analysis.py").write_text(analysis_src, encoding="utf-8")
    (ws / "deliverables/analysis.py").write_text(analysis_src, encoding="utf-8")

    # 4. BibTeX references under manuscript/ and deliverables/
    bib_src = (
        "@article{synthetic_ref_2026,\n"
        "  author = {Synthetic Author},\n"
        "  title = {Offline Dry Run Background Reference},\n"
        "  journal = {Critical Care Methods},\n"
        "  year = {2026}\n"
        "}\n"
    )
    (ws / "manuscript/references.bib").write_text(bib_src, encoding="utf-8")
    (ws / "deliverables/references.bib").write_text(bib_src, encoding="utf-8")

    # 5. Aggregate-only run.log (no timestamps or row-level values)
    run_log_src = (
        "engine=pi offline stub dry run\n"
        f"database={db_name}\n"
        f"analysis_n={n_val}\n"
        "definitions=age,lact,death\n"
    )
    (ws / "deliverables/run.log").write_text(run_log_src, encoding="utf-8")

    # 6. Compile minimal valid PDF via pdflatex under manuscript/ and deliverables/
    tex_path = ws / "tmp/manuscript.tex"
    safe_title = "".join(ch for ch in params.title if ch.isalnum() or ch in " -_.") or "Dry Run"
    tex_path.write_text(
        "\\documentclass{article}\n"
        "\\pagestyle{empty}\n"
        "\\begin{document}\n"
        f"\\section*{{{safe_title}}}\n"
        f"Aggregate analysis cohort size n = {n_val}. Synthetic offline dry run.\n"
        "\\end{document}\n",
        encoding="utf-8",
    )
    subprocess.run(
        [
            "pdflatex",
            "-halt-on-error",
            "-interaction=batchmode",
            f"-output-directory={ws / 'tmp'}",
            str(tex_path),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=30,
        check=True,
    )
    shutil.copyfile(ws / "tmp/manuscript.pdf", ws / "manuscript/manuscript.pdf")
    shutil.copyfile(ws / "tmp/manuscript.pdf", ws / "deliverables/manuscript.pdf")

    return ToolResult(
        status="ok",
        summary=f"Wrote aggregate workspace outputs and 5 S2432 deliverables (analysis_n={n_val}).",
        data={"analysis_n": n_val, "deliverables_count": 5},
        files=[
            "results/result_tables.json",
            "manuscript/manuscript.pdf",
            "manuscript/references.bib",
            "code/analysis.py",
            "deliverables/result_tables.json",
            "deliverables/manuscript.pdf",
            "deliverables/references.bib",
            "deliverables/analysis.py",
            "deliverables/run.log",
        ],
    )


class _ValidateParams(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _run_stub_validators_check(_params: _ValidateParams, ctx: ToolContext) -> ToolResult:
    required = (
        "deliverables/manuscript.pdf",
        "deliverables/references.bib",
        "deliverables/result_tables.json",
        "deliverables/analysis.py",
        "deliverables/run.log",
    )
    missing = [rel for rel in required if not (ctx.workspace / rel).is_file()]
    return ToolResult(
        status="ok",
        summary=f"Advisory deliverable check complete: {len(required) - len(missing)}/5 present.",
        data={"advisory": True, "missing_count": len(missing), "present_count": len(required) - len(missing)},
        files=[],
    )


class _SandboxPythonParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    code: str = Field(min_length=1, max_length=100_000)


def _run_stub_sandbox_python(params: _SandboxPythonParams, ctx: ToolContext) -> ToolResult:
    """Minimal stub sandbox runner (runs inside the outer compute bwrap, own process group)."""
    if "\0" in params.code:
        return ToolResult(status="error", error_code="invalid_code", summary="Null byte in code.")
    proc = subprocess.Popen(
        [sys.executable, "-B", "-P", "-c", params.code],
        cwd=str(ctx.workspace),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        stdout_bytes, _ = proc.communicate(timeout=60)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, 9)
        except ProcessLookupError:
            pass
        proc.wait()
        return ToolResult(status="error", error_code="sandbox_timeout", summary="Sandbox timed out.")
    if proc.returncode != 0:
        return ToolResult(status="error", error_code="sandbox_nonzero", summary="Sandbox script exited non-zero.")
    return ToolResult(
        status="ok",
        summary=f"Sandbox script completed (stdout_bytes={len(stdout_bytes)}).",
        data={"stdout_bytes": len(stdout_bytes)},
        files=[],
    )


STUB_TOOLS: tuple[ToolSpec, ...] = (
    ToolSpec(
        name="pe_data_describe",
        group="data",
        description="Describe the staged demo source and available reference docs (aggregate metadata only).",
        params=_DescribeSourceParams,
        run=_run_stub_data_describe,
        mutating=False,
    ),
    ToolSpec(
        name="pe_results_write",
        group="results",
        description="Write aggregate results JSON, manuscript PDF, references, analysis script, and run log.",
        params=_WriteStubResultsParams,
        run=_run_stub_results_write,
        mutating=True,
    ),
    ToolSpec(
        name="pe_validators_check",
        group="validators",
        description="Run advisory structural checks on deliverables and report aggregate counts.",
        params=_ValidateParams,
        run=_run_stub_validators_check,
        mutating=False,
    ),
    ToolSpec(
        name="pe_sandbox_run_python",
        group="sandbox",
        description="Execute local Python code in the isolated workspace (aggregate-guarded output).",
        params=_SandboxPythonParams,
        run=_run_stub_sandbox_python,
        mutating=True,
    ),
)


def _filter_tools(tools: list[ToolSpec], config: EngineConfig) -> list[ToolSpec]:
    disabled_groups = set(config.disabled_tool_groups)
    if config.raw_tables_mode:
        disabled_groups.add("concepts")
    disabled_names = set(config.disabled_tools)
    seen: set[str] = set()
    filtered: list[ToolSpec] = []
    for spec in tools:
        if spec.group in disabled_groups or spec.name in disabled_names or spec.name in seen:
            continue
        seen.add(spec.name)
        filtered.append(spec)
    return filtered


def all_tools(config: EngineConfig) -> list[ToolSpec]:
    """Return enabled ToolSpecs using real registry if present, else landed tools or stubs."""
    real = _real_registry()
    if real is not None:
        return list(real.all_tools(config))
    landed = _discover_landed_tools()
    base_tools = landed if landed else list(STUB_TOOLS)
    return _filter_tools(base_tools, config)


def catalog(config: EngineConfig) -> list[dict[str, Any]]:
    """Return JSON-serializable tool catalog entries for pi customTools registration."""
    real = _real_registry()
    if real is not None:
        return list(real.catalog(config))
    entries: list[dict[str, Any]] = []
    for spec in all_tools(config):
        entries.append(
            {
                "name": spec.name,
                "group": spec.group,
                "description": spec.description,
                "parameters": spec.params.model_json_schema(),
            }
        )
    return entries


def dispatch(name: str, args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    """Dispatch a pe_* tool call through validation, execution, and the privacy guard.

    Never raises; exceptions become guarded error dicts per INTERFACES.md.
    """
    real = _real_registry()
    if real is not None:
        return dict(real.dispatch(name, args, ctx))

    def _finalize(raw_payload: dict[str, Any], detail: Any = None) -> dict[str, Any]:
        guarded, status = guard_output(raw_payload, ctx)
        log_guard(ctx, name if isinstance(name, str) else "unknown", status, detail)
        out = dict(guarded)
        out.setdefault("status", raw_payload.get("status", "error"))
        out.setdefault("summary", "")
        out.setdefault("data", {})
        out.setdefault("files", [])
        if "error_code" in raw_payload and raw_payload["error_code"] is not None:
            out.setdefault("error_code", raw_payload["error_code"])
        out["guard"] = status
        return out

    if not isinstance(name, str) or not isinstance(args, dict):
        return _finalize(
            {"status": "error", "error_code": "invalid_request", "summary": "Invalid tool request."},
            detail="invalid_request",
        )

    specs = {spec.name: spec for spec in all_tools(ctx.config)}
    spec = specs.get(name)
    if spec is None:
        return _finalize(
            {"status": "error", "error_code": "unknown_tool", "summary": f"Tool '{name}' is not enabled."},
            detail="unknown_tool",
        )

    try:
        parsed = spec.params.model_validate(args)
    except ValidationError:
        return _finalize(
            {"status": "error", "error_code": "invalid_params", "summary": f"Invalid parameters for '{name}'."},
            detail="invalid_params",
        )

    try:
        result = spec.run(parsed, ctx)
        if not isinstance(result, ToolResult):
            raise TypeError("Tool must return ToolResult")
        return _finalize(result.model_dump(), detail="ok" if result.status == "ok" else result.error_code)
    except Exception as exc:  # noqa: BLE001 — INTERFACES.md: dispatch never raises
        err_type = type(exc).__name__
        return _finalize(
            {"status": "error", "error_code": err_type, "summary": f"Tool execution failed ({err_type})."},
            detail=err_type,
        )


def load_research_system_prompt(config: EngineConfig) -> str:
    """Resolve the engine=pi research system prompt (PM4 override -> file -> clean default)."""
    env_file = os.environ.get("PI_ENGINE_SYSTEM_PROMPT_FILE")
    if env_file:
        path = Path(env_file)
        if path.is_file():
            return path.read_text(encoding="utf-8")

    # Auto-discover PM4's research prompt once it lands.
    for mod_name in ("easyicu.pi_engine.prompts", "easyicu.pi_engine.registry"):
        try:
            mod = importlib.import_module(mod_name)
        except ModuleNotFoundError:
            continue
        for fn_name in ("build_research_system_prompt", "get_research_system_prompt", "research_system_prompt"):
            fn = getattr(mod, fn_name, None)
            if callable(fn):
                try:
                    return str(fn(config))
                except TypeError:
                    return str(fn())
        for attr in ("RESEARCH_SYSTEM_PROMPT", "SYSTEM_PROMPT"):
            val = getattr(mod, attr, None)
            if isinstance(val, str) and val.strip():
                return val

    repo_prompt = Path(__file__).resolve().parents[2] / "src/easyicu/pi_engine/system_prompt.md"
    if repo_prompt.is_file():
        return repo_prompt.read_text(encoding="utf-8")
    return DEFAULT_SYSTEM_PROMPT


def filter_staged_skills(staged_skills_dir: Path, config: EngineConfig) -> list[Path]:
    """Return enabled skill markdown files under staged_skills_dir, honoring disabled_skills."""
    if not staged_skills_dir.is_dir():
        return []
    disabled = {s.lower() for s in config.disabled_skills}
    selected: list[Path] = []
    for path in sorted(staged_skills_dir.rglob("*.md")):
        if not path.is_file() or path.is_symlink():
            continue
        stem = path.stem.lower()
        rel_no_ext = path.relative_to(staged_skills_dir).with_suffix("").as_posix().lower()
        parent_name = path.parent.name.lower() if path.name.lower() == "skill.md" else ""
        if stem in disabled or rel_no_ext in disabled or (parent_name and parent_name in disabled):
            continue
        selected.append(path)
    return selected
