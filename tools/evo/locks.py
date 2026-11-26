from hashlib import sha256
from json import loads
from pathlib import Path


class EditRefused(RuntimeError):
    pass


class IntegrityError(RuntimeError):
    pass


def _gate(ok, reason, error=EditRefused):
    if not ok:
        raise error(reason)


def load_evolve_manifest(path: Path) -> tuple[list[str], int]:
    raw = path.read_bytes()
    fields = path.with_name("evolve_manifest.sha256").read_text().split()
    if not fields or sha256(raw).hexdigest() != fields[0]:
        raise IntegrityError("manifest checksum")
    data = loads(raw)
    items, budget = data["evolve"], data["thresholdout_budget"]
    if not isinstance(items, list) or type(budget) is not int:
        raise IntegrityError("manifest fields")
    if set(items).intersection(data.get("denied_to_EVO", ())):
        raise IntegrityError("manifest denied to EVO")
    return items, budget


def lock_catalog(catalog, signed):
    if catalog:
        path, max_catalog_bytes = catalog
        try:
            with path.open("rb") as stream:
                data = stream.read(max_catalog_bytes + 1)
        except OSError:
            raise IntegrityError("catalog") from None
        _gate(len(data) <= max_catalog_bytes, "catalog", IntegrityError)
        signed["__catalog__/sha256"] = sha256(data).hexdigest()
        signed["__catalog__/bytes"] = str(len(data))


class _Stop(RuntimeError):
    pass


def run_binding(run_dir: Path, out: Path | None) -> dict:
    try:
        status = (out or run_dir) / "status.json"
        doc = loads(status.read_bytes()) if status.is_file() else {}
        if doc.get("status") == "failed":
            raise _Stop("isolation", doc["reason"])
        if out is None:
            return {}
        keys = ("snapshot_id", "role", "registry_entry_sha256", "manifest_sha256")
        studies = loads((out / "pre.lock").read_bytes())["studies"]
        locked = {name: {k: study[k] for k in keys} for name, study in studies.items()}
        if locked and all(
            b["role"] == "evolve" and all(b.values()) for b in locked.values()
        ):
            return {"studies": locked}
    except (AttributeError, KeyError, OSError, TypeError, ValueError):
        pass
    raise _Stop("isolation")


def run_audit(out):
    try:
        runs = sorted((out / "runs").iterdir(), key=lambda run: int(run.name))
        if not runs:
            raise FileNotFoundError
        receipt = "work/receipts/run_receipt.json"
        data = [loads((run / receipt).read_bytes())["engine_identity"] for run in runs]
        keys = ("sent_system_sha256", "sent_system_bytes")
        fields = {key: [row[key] for row in data] for key in keys}
        for lock in (out / "pre.lock", out / "post.lock"):
            fields[f"{lock.stem}_lock_sha256"] = sha256(lock.read_bytes()).hexdigest()
        return fields
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise IntegrityError(type(error).__name__) from None
