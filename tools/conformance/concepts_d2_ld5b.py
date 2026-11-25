"""Additional native-input LD5 mechanisms."""

from dataclasses import replace
from functools import lru_cache
from pathlib import Path
import re

import pandas as pd

from . import concepts_sepsis_sofa_vent_vaso as d1
from . import core


def equiv_results(ctx, spec):
    from easyicu.concept.interval_nee import ITEMS, KEY, interval_nee_peak
    from easyicu.datasource import FilterOp, FilterSpec, ICUDataSource, registered_source_config

    native = spec.kernel(ctx, spec, ctx.stays.tolist())
    product = ctx.load([KEY], ctx.stays.tolist(), tables=True)[KEY]
    loader = ICUDataSource(registered_source_config(core.DATABASE), base_path=ctx.source)
    scope = FilterSpec("stay_id", FilterOp.IN, ctx.stays.tolist())
    clocks = loader.load_table("icustays", columns=["stay_id", "intime"], filters=[scope]).data
    events = loader.load_table(
        "inputevents", columns=["stay_id", "itemid", "starttime", "endtime", "rate", "rateuom", "patientweight"],
        filters=[scope, FilterSpec("itemid", FilterOp.IN, ITEMS)],
    ).data
    variants = {
        "D1": native,
        "concurrent_native_factors": product.data.set_index(core.ID)[KEY],
    }
    for name, options in {
        "sum_of_peaks": {"concurrent": False},
        "raw_hourly_intensity": {"hourly": True},
        "dopamine_100": {"dopamine": 100},
        "omit_extra_phenyl": {"extra_phenyl": False},
    }.items():
        variants[name] = interval_nee_peak(events, clocks, **options).set_index(core.ID)[KEY]
    return variants


def score_inputs(ctx, keys):
    return {key: ctx.load([key], ctx.stays.tolist(), tables=True, interval="1h")[key] for key in keys}


def sepsis_results(ctx, specs, los):
    from easyicu.concept.callbacks import ConceptCallbackContext, execute_concept_callback

    keys = ctx.stays.tolist()
    tables = score_inputs(ctx, ("sofa", "susp_inf"))
    call = ConceptCallbackContext("sep3", None, pd.Timedelta(hours=1), None, None, keys, {})
    versions = {
        "D1": {},
        "any_si": {"si_window": "any"},
        "zero_baseline": {"baseline_sofa": "zero"},
    }
    frames = {label: execute_concept_callback("sep3", tables, replace(call, kwargs=options)).data
              for label, options in versions.items()}
    return {spec.name: {label: d1.first_positive(frame, "sep3", spec.window, keys,
                                                onset=spec.name.endswith("onset"), los=los)
                       for label, frame in frames.items()} for spec in specs}


def sofa_results(ctx, spec):
    from easyicu.concept.callbacks import ConceptCallbackContext, execute_concept_callback

    keys = ctx.stays.tolist()
    components = ["sofa_resp", "sofa_coag", "sofa_liver", "sofa_cardio", "sofa_cns", "sofa_renal"]
    tables = score_inputs(ctx, components)
    call = ConceptCallbackContext("sofa", None, pd.Timedelta(hours=1), None, None, keys, {})
    versions = {
        "D1": (tables, {}),
        "complete_components": (tables, {"sofa_missing": "complete_components_v1"}),
        "no_lookback": (tables, {"win_length": pd.Timedelta(hours=1)}),
    }
    pafi = ctx.load(["sofa_resp"], keys, tables=True, interval="1h", sofa_resp_pf="fio2_4h_v1")["sofa_resp"]
    versions["pf_fio2_4h"] = (tables | {"sofa_resp": pafi}, {})
    variants = {}
    for name, (inputs, options) in versions.items():
        table = execute_concept_callback("sofa_score", inputs, replace(call, kwargs=options))
        variants[name] = core.reduce_window(table, "sofa", spec.window, spec.aggregation, table.index_column)
    return variants


@lru_cache(maxsize=1)
def mimicode_antibiotic_regex():
    pattern = r"LOWER\(drug\) LIKE '%([^'%]+)%'"
    reference = next((core.LANE / "vendor").glob(
        "mimic-code-*/mimic-iv/concepts_duckdb/medication/antibiotic.sql"
    ))
    names = re.findall(pattern, reference.read_text().split("ELSE 0", 1)[0])
    if not names:
        raise ValueError("Stock antibiotic name selector unavailable")
    return "|".join(re.escape(name) for name in sorted(set(names)))


def restrict_raw(loader, target, column, keep):
    read = loader.datasource._load_raw_frame

    def filtered(table, columns, *args, **kwargs):
        if table != target:
            return read(table, columns, *args, **kwargs)
        extra = columns is not None and column not in columns
        selected = [*columns, column] if extra else columns
        data = read(table, selected, *args, **kwargs)
        data = data.loc[keep(data[column])]
        return data.drop(columns=column) if extra else data

    loader.datasource._load_raw_frame = filtered


def si_input_results(ctx, spec, los):
    from easyicu.base import BaseICULoader
    from easyicu.concept.schema import ConceptDictionary

    repository = Path(__file__).resolve().parents[2]
    dictionary = ConceptDictionary.from_json(repository / "src/easyicu/data/concept-dict.json")
    abx = dictionary["abx"]
    rx, administered = abx.sources[core.DATABASE]
    routes = {"OU", "OS", "OD", "AU", "AS", "AD", "TP"}
    conditions = {
        "restricted_routes": ("prescriptions", "route", lambda s: (
            s.notna() & ~s.isin(routes) & ~s.str.contains("ear|eye", case=False, na=False)
        )),
        "named_specimens": ("microbiologyevents", "spec_type_desc", lambda s: s.notna()),
        "timestamped_specimens": ("microbiologyevents", "charttime", lambda s: s.notna()),
    }
    sources = {
        "custom_native_control": [rx, administered],
        "prescriptions_only": [rx],
        "inputevents_only": [administered],
        "reference_drug_names": [replace(rx, regex=mimicode_antibiotic_regex()), administered],
    }
    variants = {}
    for label in (*sources, *conditions):
        definitions = dict(dictionary.items())
        if label in sources:
            definitions["abx"] = replace(abx, sources=abx.sources | {core.DATABASE: sources[label]})
        loader = BaseICULoader(ctx.source, database=core.DATABASE, dict_path=ConceptDictionary(definitions))
        if label in conditions:
            restrict_raw(loader, *conditions[label])
        tables = loader.load_concepts(
            ["susp_inf"], patient_ids={core.ID: ctx.stays.tolist()}, interval="1h", aggregate=False,
            r_compatible=False, merge=False, align_to_admission=True, concept_workers=1, parallel_workers=1,
        )
        variants[label] = d1.first_positive(tables["susp_inf"].data, "susp_inf", spec.window, ctx.stays.tolist(), los=los)
    return variants
