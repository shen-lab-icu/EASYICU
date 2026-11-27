from pathlib import Path

import pandas as pd
import pytest

from easyicu.concept import ConceptResolver
from easyicu.config import DataSourceConfig
from easyicu.resources import load_dictionary
from easyicu.table import ICUTable


BALANCE = ("fluid_balance", "fluid_balance_cumulative")
MIXED_HOURLY = [
    (1, 0.5, 100),
    (1, 1.5, 20),
    (1, 2, -35),
    (2, 0.5, 0),
    (2, 1.5, -10),
]


class FluidSource:
    base_path = Path(".")

    def __init__(self, urine="empty"):
        self.urine = urine
        self.config = DataSourceConfig(
            name="synthetic_fluid",
            tables={
                name: {
                    "defaults": {
                        "id_var": "stay_id",
                        "index_var": "charttime",
                        "val_var": "value",
                    }
                }
                for name in ("intake", "urine", "drain")
            },
        )

    def load_table(self, table_name, *, columns=None, filters=None, verbose=False):
        if table_name == "urine" and self.urine in ("absent", "failed"):
            raise (FileNotFoundError if self.urine == "absent" else ValueError)()
        rows = {
            "intake": [(1, 0.5, 100), (2, 0.5, 0), (4, 0.5, None)],
            "urine": (
                [(1, 1.5, -20), (2, 1.5, 10), (3, 1.5, 25), (4, 1.5, 25)]
                if self.urine == "mixed"
                else [(3, 1.5, 25), (4, 1.5, 25)]
                if self.urine == "foreign"
                else []
            ),
            "drain": [(1, 2.0, 35), (3, 2.0, 70), (4, 2.0, 80)],
        }[table_name]
        frame = pd.DataFrame(rows, columns=["stay_id", "charttime", "value"]).astype(
            {"stay_id": "int64", "charttime": "float64", "value": "float64"}
        )
        return ICUTable(
            data=frame,
            id_columns=["stay_id"],
            index_column="charttime",
            value_column="value",
        )


def _resolver(*, mapped=True):
    from easyicu.concept.schema import (
        ConceptDefinition,
        ConceptDictionary,
        ConceptSource,
    )

    packaged = load_dictionary(include_sofa2=False)
    definitions = {key: packaged[key] for key in BALANCE}
    for key, table in {
        "total_input_ml": "intake",
        "urine": "urine",
        "other_output_ml": "drain",
    }.items():
        sources = (
            {"synthetic_fluid": [ConceptSource(table=table, value_var="value")]}
            if mapped or key != "urine"
            else {}
        )
        definitions[key] = ConceptDefinition(name=key, sources=sources, units="mL")
    return ConceptResolver(ConceptDictionary(definitions))


def _load(resolver, source, names=BALANCE):
    return resolver.load_concepts(
        list(names),
        data_source=source,
        merge=False,
        r_compatible=False,
        align_to_admission=False,
        interval=pd.Timedelta(minutes=30),
        concept_workers=1,
        verbose=False,
    )


def _values(result, key):
    return list(
        result[key]
        .data[["stay_id", "charttime", key]]
        .itertuples(index=False, name=None)
    )


@pytest.mark.parametrize("urine", ["empty", "foreign"])
def test_evaluated_empty_urine_preserves_the_eligible_key_union(urine):
    result = _load(_resolver(), FluidSource(urine))
    assert _values(result, BALANCE[0]) == [(1, 0.5, 100), (1, 2, -35), (2, 0.5, 0)]
    assert _values(result, BALANCE[1]) == [(1, 0.5, 100), (1, 2, 65), (2, 0.5, 0)]


@pytest.mark.parametrize("urine", ["absent", "failed", "unmapped"])
def test_unavailable_urine_does_not_turn_into_zero(urine):
    result = _load(_resolver(mapped=urine != "unmapped"), FluidSource(urine))
    assert all(result[key].data.empty for key in BALANCE)


@pytest.mark.parametrize("current", ["absent", "mixed"])
def test_empty_cache_is_not_evidence_of_a_successful_read(current):
    source = FluidSource()
    resolver = _resolver()
    assert _load(resolver, source, ["urine"])["urine"].data.empty
    source.urine = current
    result = _load(resolver, source)
    if current == "absent":
        assert all(result[key].data.empty for key in BALANCE)
    else:
        assert _values(result, BALANCE[0]) == MIXED_HOURLY


def test_signed_urine_and_stay_local_cumulative_sum():
    result = _load(_resolver(), FluidSource("mixed"))
    assert _values(result, BALANCE[0]) == MIXED_HOURLY
    assert _values(result, BALANCE[1]) == [
        (1, 0.5, 100),
        (1, 1.5, 120),
        (1, 2, 85),
        (2, 0.5, 0),
        (2, 1.5, -10),
    ]


def test_both_packaged_defaults_are_v2():
    dictionary = load_dictionary(include_sofa2=False)
    assert [dictionary[key].definition_version for key in BALANCE] == ["v2", "v2"]
