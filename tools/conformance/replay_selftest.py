"""Check registered conformance arms and witnesses on synthetic data."""

import os
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd
from easyicu import api
from easyicu.concept.availability_signal import table_availability
from easyicu.scores.comorbidity import load_comorbidity
from tests.conformance.replay_fixtures import (
    cases,
    expected_outputs,
    requests,
    synthetic_context,
)

from . import concepts_charlson_ldchar as charlson
from .core import diagnose, discover, easyicu_arm
from .run import quiet


def digest(frame):
    return sha256(frame.to_parquet()).hexdigest()


def snapshot(tables):
    if isinstance(tables, pd.DataFrame):
        return digest(tables)
    return {
        key: (digest(getattr(item, "data", item)), table_availability(item, key))
        for key, item in tables.items()
    }


def check(ctx, spec, layer):
    batch = ctx.stays.tolist()
    calls = []
    component = spec.key == "charlson" and spec.kernel
    module, loader = (
        (charlson, "load_comorbidity") if component else (api, "load_concepts")
    )
    expected = requests(ctx, spec, layer)
    direct = getattr(module, loader)

    def capture(*args, **options):
        assert len(calls) < len(expected), "extra public request"
        declared_args, declared_options = expected[len(calls)]
        receipt = {} if component else options["availability_sink"]
        assert isinstance(receipt, dict) and not receipt, "availability sink"
        keys = args[0] if not component else ()
        comparable = (
            args
            if component
            else ((keys,) if isinstance(keys, str) else tuple(keys), *args[1:])
        )
        assert comparable == declared_args, "keys or comorbidity arguments"
        actual_options = {k: v for k, v in options.items() if k != "availability_sink"}
        differing = {
            k
            for k in actual_options.keys() | declared_options.keys()
            if actual_options.get(k, ...) != declared_options.get(k, ...)
        }
        assert not differing, ", ".join(sorted(differing))
        assert component or options.get("aggregate") is False, "aggregate"
        tables = direct(*args, **options)
        calls.append((snapshot(tables), receipt.copy()))
        return tables

    with patch.object(module, loader, capture):
        values, unknown = easyicu_arm(ctx, spec, batch, layer=layer)
    reference = load_comorbidity if component else api.load_concepts
    for (args, options), actual in zip(expected, calls, strict=True):
        receipt = {}
        args = args if component else (list(args[0]),)
        tables = reference(
            *args, **options, **({} if component else {"availability_sink": receipt})
        )
        assert actual == (snapshot(tables), receipt), "raw parquet or availability"
    return values, unknown


def check_projection(ctx, values, unknown, expected):
    assert expected.notna().any(), "fixture has no observations"
    assert sorted(values.index) == sorted(expected.index), "projection membership"
    actual = values.reindex(expected.index).astype(float).to_numpy()
    frame = pd.DataFrame({"value": actual}, index=expected.index)
    assert digest(frame) == digest(expected.to_frame("value")), "projected parquet"
    assert unknown.equals(expected.reindex(ctx.stays).isna()), "unknown mask"


def arms():
    for spec in discover():
        for layer in ("L1", "L2") if spec.l1 else ("L2",):
            yield spec, layer
    yield from cases()


def verify(ctx):
    if not __debug__:
        raise RuntimeError("Replay checks require assertions")
    expected = expected_outputs(ctx.stays)
    for spec, layer in arms():
        name = f"{spec.name}[{spec.window},{spec.missing_components}] {layer}/{spec.aggregation}"
        if spec.key == "death":
            yield name, "SKIP mortality reads a prohibited field"
            continue
        ctx.layer, ctx.scratch = layer, {"batch_frames": {}}
        try:
            needs_reference = spec.diagnose or spec.key in ("kdigo_creat", "kdigo_uo")
            ref = spec.reference(ctx, spec) if needs_reference else None
            values, unknown = check(ctx, spec, layer)
            check_projection(ctx, values, unknown, expected[name])
            diagnose(ctx, spec, ref, values)
            yield name, "POPULATED"
        except Exception as exc:
            detail = (
                str(exc)
                if isinstance(exc, AssertionError) and len(str(exc)) < 80
                else type(exc).__name__
            )
            yield name, f"FAIL {detail}"


def main():
    with TemporaryDirectory(dir=os.environ["TMPDIR"]) as scratch:
        with quiet(), synthetic_context(Path(scratch)) as ctx:
            results = list(verify(ctx))
    counts = Counter(status.split()[0] for _, status in results)
    for name, status in results:
        print(f"{name} {status}")
    labels = ("populated", "unavailable", "skip", "fail")
    print(" ".join(f"{label}={counts[label.upper()]}" for label in labels))
    return int(counts["FAIL"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
