"""Bind the legacy hospital follow-up endpoint to Pi's verified source."""

from dataclasses import replace
from functools import partial
import json
from pathlib import Path

from pandas.api.types import infer_dtype

from easyicu.research_agent.acquisition import hospital_mortality_followup as followup
from easyicu.research_agent.canonical_json import canonical_sha256, sha256_file
from easyicu.webserver import raw_source_authority as authority

KEYS = frozenset(followup.HOSPITAL_MORTALITY_FOLLOWUP_COLUMNS[1:])
_ID_KINDS = {"empty", "integer", "floating", "mixed-integer-float"}
META = b"easyicu.pi_engine.hospital_followup"


class Refused(Exception):
    """Its message is a stable, value-free refusal code."""

    def __init__(self, code, cause=None):
        super().__init__(code)
        self.cause = cause


def authorize(source, database, grouping, time_varying=True, *, view=None):
    from .tools_data import bind_snapshot

    if grouping is not True or time_varying is not True:
        raise Refused("hospital_followup_analysis_required")
    try:
        if source.get("binding") == "evaluator_snapshot":
            entry = bind_snapshot(source["snapshot_id"], database)
            grant = entry.model_dump()
            run = partial(derive, Path(entry.path), database, entry.manifest)
        else:
            binding = authority.resolve_raw_hospital_source_binding(
                export_path=source["path"], database=database.removesuffix("_demo")
            )
            grant = binding.public_receipt()
            if view is not None:
                manifest = view / binding.export_manifest_file
                if sha256_file(manifest) != binding.export_manifest_sha256:
                    raise ValueError
                root = Path(source["path"]).resolve()
                binding = replace(
                    binding,
                    icustays_path=view / binding.icustays_path.relative_to(root),
                    admissions_path=view / binding.admissions_path.relative_to(root),
                )
            run = binding.materialize_hospital_mortality_followup
    except (AttributeError, KeyError, TypeError, ValueError, OSError) as err:
        cause = err.code if isinstance(err, authority.RawSourceAuthorityError) else None
        raise Refused("hospital_followup_authority_required", cause) from None
    return run, json.dumps([database, grouping, canonical_sha256(grant)]).encode()


def reopen(raw, source, params=None):
    try:
        database, grouping, _ = json.loads(raw)
    except (TypeError, ValueError):
        raise Refused("hospital_followup_authority_required") from None
    use = getattr(params, "time_varying", False)
    if authorize(source, database, grouping, use)[1] != raw:
        raise Refused("hospital_followup_authority_changed")


def valid(outcomes, concepts, hours):
    selected = [c for c in outcomes if c.key in KEYS]
    if any(c.key in KEYS for c in concepts):
        return False
    if selected and (len(selected) != len(KEYS) or hours is not None):
        return False
    return not any(
        c.window or c.absence == "assessable_negative" or c.definition_versions
        for c in selected
    )


def derive(source, database, manifest):
    family = authority._database(database.removesuffix("_demo"))
    if (profile := authority._HOSPITAL_SOURCE_PROFILES.get(family)) is None:
        raise authority._hospital_followup_unsupported(family)
    root = authority._regular_directory(source, label="raw source root")
    bindings = []
    for table in profile["tables"]:
        path = authority._regular_descendant(root, f"{table}.parquet", label=table)
        expected = manifest[path.name] if manifest is not None else None
        columns, digest = authority._table_schema_and_digest(
            path, table=table, expected_digest=expected
        )
        authority._require_table_schema(set(columns), table=table)
        bindings.append((path, digest, table))
    read = authority._read_verified_table
    tables = [read(path, digest, table=table) for path, digest, table in bindings]
    if family == "eicu":
        return followup.derive_eicu_hospital_mortality_followup(tables[0])
    return followup.derive_mimic_iv_hospital_mortality_followup(*tables)


def attach(table, flow, endpoint, id_col):
    ids = table[id_col]
    outcomes = endpoint.frame.set_index("stay_id")
    declared = set(outcomes.index) | set(endpoint.exclusions["stay_id"])
    numeric = infer_dtype(ids) in _ID_KINDS
    if not numeric or not ids.is_unique or not set(ids) <= declared:
        code = "hospital_followup_source_coverage_incomplete"
        raise authority.RawSourceAuthorityError(code, code)
    kept = table.loc[ids.isin(outcomes.index)].join(outcomes, on=id_col)
    flow["hospital_followup"] = {"n": len(kept), "excluded": len(table) - len(kept)}
    return kept
