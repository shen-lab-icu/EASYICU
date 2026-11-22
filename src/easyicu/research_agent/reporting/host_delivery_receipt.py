"""Writer of the host-delivery receipt (the reporting owner of that file)."""

from __future__ import annotations

from collections.abc import Mapping
import json
from pathlib import Path

from ..authority.evidence_store import _atomic_write_text
from ..contracts.product_files import HOST_DELIVERY_RECEIPT, HOST_DELIVERY_RECEIPT_SCHEMA, HostDeliveryKind


def write_host_delivery_receipt(
    run_dir: Path, *, plan_sha256: str, owners: Mapping[HostDeliveryKind, str],
    deliveries: Mapping[HostDeliveryKind, dict],
    failures: Mapping[HostDeliveryKind, dict] | None = None,
) -> None:
    payload = {
        "schema_version": HOST_DELIVERY_RECEIPT_SCHEMA,
        "run_id": run_dir.name, "plan_sha256": plan_sha256,
        "planned_owners": dict(owners),
        "deliveries": dict(deliveries),
    }
    if failures:
        payload["failures"] = dict(failures)
    _atomic_write_text(run_dir / HOST_DELIVERY_RECEIPT, json.dumps(payload, sort_keys=True), expected_root=run_dir)
