"""Check registered conformance arms and witnesses on synthetic data."""

import json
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
    DATA,
    cases,
    expected_outputs,
    requests,
    synthetic_context,
)

from . import concepts_charlson_ldchar as charlson
from .call_origin import CallOriginError, check_call, guard_calls
from .core import diagnose, discover, easyicu_arm
from .run import quiet


SKIPS = {
    "hospital_mortality[None,available_criteria] L1/max",
    "hospital_mortality[None,available_criteria] L2/max",
}


def expected_witnesses():
    """Expand shared expectations keyed by full arm labels."""
    expected = {}
    for line in (DATA / "replay_witnesses.jsonl").read_text().splitlines():
        arms, witnesses = json.loads(line)
        for arm in arms:
            assert arm not in expected, "duplicate witness declaration"
            expected[arm] = witnesses
    return expected


def check_witnesses(ctx, actual, expected):
    if actual is None:
        actual = {}
    assert isinstance(actual, dict) and actual.keys() == expected.keys(), (
        "diagnostic names"
    )
    for name, (owner, mask) in actual.items():
        expected_owner, bits = expected[name]
        assert owner == expected_owner, "diagnostic owner"
        assert isinstance(mask, pd.Series) and mask.index.equals(ctx.stays), (
            "diagnostic cohort"
        )
        assert pd.api.types.is_bool_dtype(mask), "diagnostic mask type"
        flags = {"0": False, "1": True, "-": pd.NA}
        assert mask.astype("boolean").array.equals(
            pd.array([flags[bit] for bit in bits], dtype="boolean")
        ), "diagnostic mask"


def digest(frame):
    return sha256(frame.to_parquet()).hexdigest()


def snapshot(tables):
    if isinstance(tables, pd.DataFrame):
        return digest(tables)
    return {
        key: (digest(getattr(item, "data", item)), table_availability(item, key))
        for key, item in tables.items()
    }


def _query_receipt(component, args, options):
    receipt = {}
    if component:
        tables = load_comorbidity(*args, **options)
    else:
        tables = api.load_concepts(list(args[0]), **options, availability_sink=receipt)
    return snapshot(tables), receipt


@guard_calls()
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
        check_call(loader)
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
    for (args, options), actual in zip(expected, calls, strict=True):
        assert actual == _query_receipt(component, args, options), (
            "raw parquet or availability"
        )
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
    witnesses = expected_witnesses()
    if not expected or SKIPS & expected.keys() or witnesses.keys() - expected.keys():
        yield "inventory", "FAIL invalid fixture declarations"
        return
    inventory, seen = expected.keys() | SKIPS, set()
    for spec, layer in arms():
        name = f"{spec.name}[{spec.window},{spec.missing_components}] {layer}/{spec.aggregation}"
        if name not in inventory or name in seen:
            detail = "duplicate" if name in seen else "undeclared"
            yield name, f"FAIL {detail} arm"
            continue
        seen.add(name)
        if (name in SKIPS) != (spec.key == "death"):
            yield name, "FAIL skip identity"
            continue
        if name in SKIPS:
            yield name, "SKIP mortality reads a prohibited field"
            continue
        ctx.layer, ctx.scratch = layer, {"batch_frames": {}}
        try:
            needs_reference = spec.diagnose or spec.key in ("kdigo_creat", "kdigo_uo")
            with guard_calls():
                ref = spec.reference(ctx, spec) if needs_reference else None
            values, unknown = check(ctx, spec, layer)
            check_projection(ctx, values, unknown, expected[name])
            check_witnesses(
                ctx, diagnose(ctx, spec, ref, values), witnesses.get(name, {})
            )
            yield name, "POPULATED"
        except Exception as exc:
            detail = (
                str(exc)
                if isinstance(exc, CallOriginError)
                or (isinstance(exc, AssertionError) and len(str(exc)) < 80)
                else type(exc).__name__
            )
            yield name, f"FAIL {detail}"
    for name in sorted(inventory - seen):
        yield name, "FAIL missing arm"


def main():
    with TemporaryDirectory(dir=os.environ["TMPDIR"]) as scratch:
        with quiet(), synthetic_context(Path(scratch)) as ctx:
            try:
                results = list(verify(ctx))
            except CallOriginError as exc:
                results = [("inventory", f"FAIL {exc}")]
    counts = Counter(status.split()[0] for _, status in results)
    for name, status in results:
        print(f"{name} {status}")
    labels = ("populated", "unavailable", "skip", "fail")
    print(" ".join(f"{label}={counts[label.upper()]}" for label in labels))
    return int(counts["FAIL"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
