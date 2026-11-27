"""Check registered conformance product arms on synthetic data."""

import os
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from easyicu import api
from easyicu.pi_engine.tools_data import _ColumnError
from tests.conformance.replay_fixtures import cases, synthetic_context

from .core import NotEvaluable, discover, easyicu_arm, unwrap
from .run import quiet


def digest(frame):
    return sha256(frame.to_parquet()).hexdigest()


def check(ctx, spec, layer):
    direct, checks = api.load_concepts, []

    def compare(keys, **options):
        receipt = {}

        def run(request):
            try:
                tables = direct(keys, **request)
            except Exception as exc:
                return type(exc), exc
            return {key: digest(unwrap(item)) for key, item in tables.items()}, tables

        expected, _ = run(options | {"aggregate": False, "availability_sink": receipt})
        actual, tables = run(options)
        checks.append(
            options.get("aggregate") is False
            and expected == actual
            and receipt == options["availability_sink"]
        )
        if isinstance(tables, Exception):
            raise tables
        return tables

    batch = ctx.stays.tolist()
    try:
        with patch.object(api, "load_concepts", compare):
            values, unknown = easyicu_arm(ctx, spec, batch, layer=layer)
    except (NotEvaluable, _ColumnError, RuntimeError, TypeError):
        return bool(checks) and all(checks), None
    return bool(checks) and all(checks) and unknown.equals(
        values.reindex(batch).isna()
    ), values


def verify(ctx):
    for spec, expected in [(s, None) for s in discover() if s.diagnose] + list(cases()):
        for layer in ("L1", "L2") if spec.l1 else ("L2",):
            name = f"{spec.name}[{spec.window},{spec.missing_components}] {layer}"
            if spec.key == "charlson":
                yield name, "SKIP standalone comorbidity API"
                continue
            ctx.layer, ctx.scratch = layer, {"batch_frames": {}}
            try:
                if spec.key in ("kdigo_creat", "kdigo_uo"):
                    spec.reference(ctx, spec)
                ok, values = check(ctx, spec, layer)
                if expected is not None:
                    got = values.reindex(ctx.stays).to_numpy()
                    ok &= digest(expected.assign(value=got)) == digest(expected)
                status = "PASS matched unavailable" if values is None else "PASS"
                yield name, status if ok else "FAIL parquet or request mismatch"
            except Exception as exc:
                yield name, f"FAIL {type(exc).__name__}"


def main():
    with TemporaryDirectory(dir=os.environ["TMPDIR"]) as scratch:
        with quiet(), synthetic_context(Path(scratch)) as ctx:
            results = list(verify(ctx))
        for name, status in results:
            print(f"{name} {status}")
    return int(any(status.startswith("FAIL") for _, status in results))


if __name__ == "__main__":
    raise SystemExit(main())
