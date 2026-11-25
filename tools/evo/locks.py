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
