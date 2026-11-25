"""Persistence for host delivery and pipeline failure receipts."""

from __future__ import annotations

from collections.abc import Mapping
import json
from pathlib import Path
from typing import Any, Callable

from ..authority.evidence_store import _atomic_write_text
from ..contracts.product_files import HOST_DELIVERY_RECEIPT, HOST_DELIVERY_RECEIPT_SCHEMA, HostDeliveryKind, PlanDeliverables


def write_pipeline_failure_receipt(
    run_dir: Path,
    payload: Mapping[str, Any],
    *,
    relative: str = "diagnostics/research_pipeline_failure.json",
    check_path: Callable[[Path], Any] | None = None,
) -> str | None:
    target = run_dir / relative
    try:
        if check_path is not None:
            check_path(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write_text(
            target,
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
            expected_root=run_dir,
        )
    except OSError:
        return None
    return relative


def write_host_delivery_receipt(
    run_dir: Path, *, plan_sha256: str, owners: Mapping[HostDeliveryKind, str],
    deliveries: Mapping[HostDeliveryKind, dict],
    failures: Mapping[HostDeliveryKind, dict] | None = None,
    selection: PlanDeliverables | None = None,
) -> None:
    payload = {
        "schema_version": HOST_DELIVERY_RECEIPT_SCHEMA,
        "run_id": run_dir.name, "plan_sha256": plan_sha256,
        "planned_owners": dict(owners),
        "deliveries": dict(deliveries),
    }
    if failures:
        payload["failures"] = dict(failures)
    if selection is not None and selection.source == "system_default":
        payload["deliverables_selection"] = selection.model_dump(mode="json")
    _atomic_write_text(run_dir / HOST_DELIVERY_RECEIPT, json.dumps(payload, sort_keys=True), expected_root=run_dir)
