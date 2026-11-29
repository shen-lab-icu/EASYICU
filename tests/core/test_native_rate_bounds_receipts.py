import pandas as pd
import pytest

from easyicu.concept import ConceptResolver
from easyicu.io.data_quality import source_bounds_warnings
from easyicu.resources import load_dictionary
from easyicu.source_bounds import collect_bounds_drops, merge_bounds_drops
from tests.support.bucket_storage import write_fixture_parquet
from tests.support.eicu_source import _eicu_source


@pytest.mark.parametrize("interval", [None, "1h"], ids=["native", "hourly"])
@pytest.mark.parametrize("layout", ["unfiltered", "filtered", "batched"])
def test_native_rate_bounds_receipts(tmp_path, interval, layout):
    dictionary = load_dictionary()
    name = "adh_rate"
    ceiling = dictionary[name].maximum
    infusion = pd.DataFrame(
        dict(
            infusionoffset=[0, 30],
            drugrate=[2 * ceiling, 0.0],
            drugname="Vasopressin (units/min)",
        )
    )
    source = _eicu_source(tmp_path, "eicu", infusiondrug=infusion)
    id_column, stays = "patientunitstayid", list(range(1, 13))
    for table in ("patient", "infusiondrug"):
        path = tmp_path / f"{table}.parquet"
        template = pd.read_parquet(path)
        rows = [template.assign(**{id_column: stay}) for stay in stays]
        write_fixture_parquet(pd.concat(rows, ignore_index=True), path, index=False)

    groups = [None] if layout == "unfiltered" else [stays]
    if layout == "batched":
        groups = [stays[:6], stays[6:]]
    counts, values = {}, []
    options = dict(interval=interval, merge=False, r_compatible=False)
    for group in groups:
        patient_ids = None if group is None else {id_column: group}
        with collect_bounds_drops() as batch:
            tables = ConceptResolver(dictionary).load_concepts(
                [name], source, patient_ids=patient_ids, **options
            )
        counts = merge_bounds_drops(counts, batch)
        values.extend(tables[name].data[name].tolist())

    assert values == ([] if interval is None else pytest.approx([2 * ceiling] * 12))
    fields = ("dropped_values", "stays_all_out_of_bounds", "stays_read")
    expected = {"infusiondrug": dict(zip(fields, (0, 0, 12)))}
    if interval is None:
        expected["native_rate_output"] = dict(zip(fields, (12, 12, 12)))
    assert counts == {name: expected}
    assert source_bounds_warnings({"synthetic": counts}) == []
