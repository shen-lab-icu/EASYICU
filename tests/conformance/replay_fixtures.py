import json
from contextlib import contextmanager
from pathlib import Path

import duckdb
import pandas as pd

from easyicu.pi_engine.builder_aki import AKI_REFERENCE_VALUES
from easyicu.resources import registered_definition
from tools.conformance.core import ID, ConceptSpec, Context

DATA = Path(__file__).with_name("data")


@contextmanager
def synthetic_context(root):
    with duckdb.connect(config={"threads": 1, "temp_directory": str(root)}) as db:
        for name in ("replay_sources.sql", "replay_reference.sql"):
            db.execute((DATA / name).read_text())
        for schema in ("mimiciv_icu", "mimiciv_hosp"):
            for (table,) in db.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_schema = ?",
                [schema],
            ).fetchall():
                frame = db.table(f"{schema}.{table}").df()
                output = root / f"{table}.parquet"
                if table == "labevents":
                    frame = frame.assign(
                        storetime=frame.charttime, labevent_id=range(len(frame))
                    )
                    output = root / "labevents/1.parquet"
                    output.parent.mkdir()
                frame.to_parquet(output, index=False)
        stays = db.sql("SELECT stay_id FROM mimiciv_icu.icustays ORDER BY stay_id").df()
        yield Context(db, root, pd.Index(stays[ID]))


def cases():
    for name, key, window, reducer, layers in (
        ("two_draws_and_cross_stay", "anion_gap", (-6, 24), "min", ("L2",)),
        ("missing_observation", "anion_gap", (0, 23), "min", ("L1", "L2")),
        ("pinned_heart_rate", "hr", (0, 24), "max", ("L1", "L2")),
        ("mapped_auxiliary_sepsis", "sep3_sofa1", (-6, 24), "max", ("L1",)),
    ):
        pins = {"hr": "v1"} if key == "hr" else None
        spec = ConceptSpec(
            name,
            key,
            window,
            reducer,
            None,
            "",
            "",
            l1="L1" in layers,
            closed_end=key == "anion_gap",
            definition_versions=pins,
        )
        for layer in layers:
            yield spec, layer


def requests(ctx, spec, layer):
    if spec.key == "charlson" and spec.kernel:
        return [
            (
                ("miiv", str(ctx.source)),
                dict(system="charlson", patient_ids=ctx.stays.tolist(), verbose=False),
            )
        ]
    contract = json.loads((DATA / "replay_requests.json").read_text())
    options = dict(
        contract["options"], data_path=ctx.source, patient_ids={ID: ctx.stays.tolist()}
    )
    if spec.definition_versions:
        options["definition_versions"] = spec.definition_versions.copy()
    key = "kdigo_aki" if spec.key in AKI_REFERENCE_VALUES else spec.key
    definition = registered_definition(key)
    grid = (
        "1h"
        if definition and (definition.sub_concepts or definition.depends_on)
        else None
    )
    arms = contract[layer].get(spec.name, [([key], grid)])
    return [((tuple(keys),), dict(options, interval=grid)) for keys, grid in arms]


def expected_outputs(stays):
    outputs = json.loads((DATA / "replay_expected.json").read_text())
    series = {arm: pd.Series(values, index=stays) for arm, values in outputs.items()}
    return {arm: s[s.ne("-")].astype(float) for arm, s in series.items()}
