"""Bridge pi_engine workspace outputs into S2432 deliverables and write run_receipt.json.

Ensures runs produced by engine=pi can be validated by S2432's collect.py and
scored by 51bf's scorer identically to arms A/B/C.
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path
import shutil
import sys
from typing import Any

from sandbox_pi import s2432_harness_dir

REQUIRED_S2432_SECTIONS = (
    "cohort_flow",
    "definition_keys",
    "exposure_summaries",
    "outcomes",
    "estimates",
    "intervals",
    "missing_reasons",
)


def project_results_document(doc: dict[str, Any]) -> dict[str, Any]:
    """Project an easyicu.pi_engine.contracts.ResultsDocument dict into result_contract.md schema."""
    # If already carrying all 7 canonical S2432 sections, return a clean copy.
    if all(sec in doc for sec in REQUIRED_S2432_SECTIONS):
        return {sec: doc[sec] for sec in REQUIRED_S2432_SECTIONS}

    cohort_flow = []
    initial_n = None
    for step in doc.get("cohort_flow", []):
        if not isinstance(step, dict):
            continue
        n_val = step.get("n")
        if initial_n is None and isinstance(n_val, int):
            initial_n = n_val
        cohort_flow.append(
            {
                "name": step.get("step") or step.get("name") or "stage",
                "n": n_val,
                "excluded": step.get("excluded"),
                "denominator": initial_n,
                **({"reason": step["reason"]} if step.get("reason") else {}),
            }
        )

    definition_keys: dict[str, Any] = {}
    for item in doc.get("definitions", []):
        if not isinstance(item, dict):
            continue
        role = str(item.get("role", "other"))
        entry = {
            "key": item.get("key"),
            **({"variant": item["variant"]} if item.get("variant") else {}),
            **({"note": item["note"]} if item.get("note") else {}),
        }
        if role in definition_keys:
            existing = definition_keys[role]
            if not isinstance(existing, list):
                definition_keys[role] = [existing]
            definition_keys[role].append(entry)
        else:
            definition_keys[role] = entry

    estimates: dict[str, Any] = {}
    intervals: dict[str, Any] = {}
    missing_reasons: dict[str, Any] = {}
    for est in doc.get("estimates", []):
        if not isinstance(est, dict):
            continue
        est_id = str(est.get("id") or est.get("label") or f"estimate_{len(estimates) + 1}")
        estimates[est_id] = {
            "label": est.get("label"),
            "scale": est.get("measure"),
            "estimator": est.get("method"),
            "estimate": est.get("estimate"),
            "n": est.get("n"),
            "events": est.get("events"),
            "p_value": est.get("p_value"),
            "supported": est.get("supported", True),
        }
        if est.get("ci_low") is not None or est.get("ci_high") is not None:
            intervals[est_id] = {
                "level": 0.95,
                "lower": est.get("ci_low"),
                "upper": est.get("ci_high"),
                "method": est.get("method") or "reported",
            }
        if not est.get("supported", True) or est.get("unsupported_reason"):
            missing_reasons[est_id] = {
                "code": "unsupported",
                "explanation": est.get("unsupported_reason") or "Marked unsupported in ResultsDocument.",
            }

    exposure_summaries: dict[str, Any] = {}
    outcomes: dict[str, Any] = {}
    for tbl in doc.get("tables", []):
        if not isinstance(tbl, dict):
            continue
        tid = str(tbl.get("id") or f"table_{len(exposure_summaries) + len(outcomes) + 1}")
        target = outcomes if "outcome" in tid.lower() else exposure_summaries
        target[tid] = {
            "title": tbl.get("title"),
            "columns": tbl.get("columns", []),
            "rows": tbl.get("rows", []),
        }

    return {
        "cohort_flow": cohort_flow,
        "definition_keys": definition_keys,
        "exposure_summaries": exposure_summaries,
        "outcomes": outcomes,
        "estimates": estimates,
        "intervals": intervals,
        "missing_reasons": missing_reasons,
    }


def _copy_if_missing(src: Path, dst: Path) -> bool:
    if dst.is_file() and not dst.is_symlink() and dst.stat().st_size > 0:
        return False
    if src.is_file() and not src.is_symlink() and src.stat().st_size > 0:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        return True
    return False


def _write_aggregate_run_log(dst: Path, stage: dict[str, Any], receipt: dict[str, Any]) -> None:
    """Write a timestamp-free, aggregate-only run.log compatible with S2432 collect.py."""
    lines = [
        "EasyICU engine=pi aggregate execution receipt",
        f"qid={stage.get('qid', 'unknown')}",
        f"database={stage.get('db', 'unknown')}",
        f"source_id={stage.get('source_id', 'unknown')}",
        f"source_version={stage.get('source_version', 'unknown')}",
        f"archive_sha256={stage.get('archive_sha256', 'unknown')}",
        f"seed={stage.get('seed', 0)}",
        f"model={receipt.get('model', 'unknown')}",
        f"registry_mode={receipt.get('registry_mode', 'unknown')}",
        f"tool_calls_total={sum(receipt.get('tools_called', {}).values())}",
        f"guard_summary={json.dumps(receipt.get('guard_summary', {}), sort_keys=True)}",
    ]
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("\n".join(lines) + "\n", encoding="utf-8")


def bridge_deliverables(run: Path, stage: dict[str, Any], receipt: dict[str, Any]) -> dict[str, bool]:
    """Sync pi_engine workspace outputs into work/deliverables/ for S2432 collect.py."""
    work = run / "work"
    deliverables = work / "deliverables"
    deliverables.mkdir(parents=True, exist_ok=True)
    bridged: dict[str, bool] = {}

    # 1. manuscript.pdf & references.bib
    bridged["manuscript.pdf"] = _copy_if_missing(
        work / "manuscript/manuscript.pdf", deliverables / "manuscript.pdf"
    )
    bridged["references.bib"] = _copy_if_missing(
        work / "manuscript/references.bib", deliverables / "references.bib"
    )

    # 2. analysis.py (from work/code/analysis.py or first .py under work/code/)
    code_dst = deliverables / "analysis.py"
    if not (code_dst.is_file() and code_dst.stat().st_size > 0):
        candidate = work / "code/analysis.py"
        if not candidate.is_file() and (work / "code").is_dir():
            py_files = sorted(p for p in (work / "code").glob("*.py") if p.is_file() and not p.is_symlink())
            if py_files:
                candidate = py_files[0]
        bridged["analysis.py"] = _copy_if_missing(candidate, code_dst)
    else:
        bridged["analysis.py"] = False

    # 3. result_tables.json (project ResultsDocument -> result_contract.md if needed)
    res_dst = deliverables / "result_tables.json"
    res_src = work / "results/result_tables.json"
    if not (res_dst.is_file() and res_dst.stat().st_size > 0) and res_src.is_file() and not res_src.is_symlink():
        try:
            raw_doc = json.loads(res_src.read_text(encoding="utf-8"))
            if isinstance(raw_doc, dict):
                projected = project_results_document(raw_doc)
                res_dst.write_text(json.dumps(projected, indent=2) + "\n", encoding="utf-8")
                bridged["result_tables.json"] = True
            else:
                bridged["result_tables.json"] = False
        except (OSError, ValueError):
            bridged["result_tables.json"] = False
    else:
        bridged["result_tables.json"] = False

    # 4. run.log (aggregate-only, no ISO timestamps that trigger S2432 privacy scanner)
    log_dst = deliverables / "run.log"
    if not (log_dst.is_file() and log_dst.stat().st_size > 0):
        _write_aggregate_run_log(log_dst, stage, receipt)
        bridged["run.log"] = True
    else:
        bridged["run.log"] = False

    return bridged


def write_run_receipt(run: Path, receipt: dict[str, Any]) -> Path:
    """Write <ws>/receipts/run_receipt.json per INTERFACES.md."""
    dest = run / "work/receipts/run_receipt.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".json.new")
    tmp.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(dest)
    return dest


def scan_deliverables_smalln(run: Path) -> str:
    """Run S2432's smalln_scan.scan across all JSON files in work/deliverables/.

    Returns only a safe status string ('clear', 'flagged', or 'unavailable').
    """
    s2432_root = str(s2432_harness_dir().parent)
    if s2432_root not in sys.path:
        sys.path.insert(0, s2432_root)
    smalln_scan = importlib.import_module("smalln_scan")

    deliverables = run / "work/deliverables"
    if not deliverables.is_dir() or deliverables.is_symlink():
        return "unavailable"
    json_files = [p for p in sorted(deliverables.rglob("*.json")) if p.is_file() and not p.is_symlink()]
    if not json_files:
        return "unavailable"
    flagged = False
    try:
        for path in json_files:
            obj = json.loads(path.read_text(encoding="utf-8"))
            if smalln_scan.scan(obj):
                flagged = True
    except (OSError, ValueError, RecursionError):
        return "unavailable"
    return "flagged" if flagged else "clear"
