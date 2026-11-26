"""Additional first-day conformance rows using the established lab harness."""
from dataclasses import replace

from tools.conformance.core import ConceptSpec
from tools.conformance import concepts_labs_vitals as base

# Measurement relation, value column, stock first-day relation.
LAB_COLUMNS = {
    'bun': ('chemistry', 'bun', 'lab'),
    'hgb': ('complete_blood_count', 'hemoglobin', 'lab'),
    'hct': ('complete_blood_count', 'hematocrit', 'lab'),
    'inr_pt': ('coagulation', 'inr', 'lab'),
    'pt': ('coagulation', 'pt', 'lab'),
    'ptt': ('coagulation', 'ptt', 'lab'),
    'cl': ('chemistry', 'chloride', 'lab'),
    'bicar': ('chemistry', 'bicarbonate', 'lab'),
    'ca': ('chemistry', 'calcium', 'lab'),
    'alb': ('chemistry', 'albumin', 'lab'),
    'anion_gap': ('chemistry', 'aniongap', 'lab'),
    'ck': ('enzyme', 'ck_cpk', 'lab'),
    'ckmb': ('enzyme', 'ck_mb', 'lab'),
    'alt': ('enzyme', 'alt', 'lab'),
    'ast': ('enzyme', 'ast', 'lab'),
    'alp': ('enzyme', 'alp', 'lab'),
    'ph': ('bg', 'ph', 'bg'),
    'po2': ('bg', 'po2', 'bg'),
    'pco2': ('bg', 'pco2', 'bg'),
    'pafi': ('bg', 'pao2fio2ratio', 'bg'),
    # These measurements lack a matching stock first-day column.
    'fio2': ('bg', 'fio2', None),
    'lymph': ('blood_differential', 'lymphocytes', None),
    'neut': ('blood_differential', 'neutrophils', None),
    'crp': ('inflammation', 'crp', None),
}

# The shared event builder reads only the first two fields; the shared
# stock-table reference reads the fourth field as the first-day table suffix.
for key, (table, column, stock) in LAB_COLUMNS.items():
    base.LABS[key] = (table, column, ('min', 'max'), stock, None, None, None, (), ())
base.VITALS['dbp'] = ('dbp', ('min', 'max'), (), ())


def reference(ctx, spec):
    """Use stock first-day tables where present, otherwise replay their window."""
    if spec.key == 'dbp' or LAB_COLUMNS[spec.key][2] is not None:
        return base._reference(ctx, spec)
    stock = spec.name.endswith('_stock')
    events = base._events(spec.key, -6 if stock else 0, closed_end=stock)
    return base._query(ctx, f'SELECT stay_id, {spec.aggregation}(value) AS value '
                            f'FROM ({events}) events GROUP BY stay_id')['value']


def make_specs():
    specs = []
    for key, (table, column, stock) in LAB_COLUMNS.items():
        for aggregation in ('min', 'max'):
            spec = ConceptSpec(
                f'{key}_{aggregation}', key, (0, 24), aggregation, reference,
                f'EasyICU {key} vs measurement/{table}.sql {column}.',
                'concept/builder', l1=False,
            )
            specs.append(spec)
            stock_ref = f'firstday/first_day_{stock}.sql' if stock else f'measurement/{table}.sql replay'
            specs.append(replace(spec, name=f'{key}_{aggregation}_stock',
                                 window=(-6, 24),
                                 definition=f'{stock_ref}: stock first-day bounds.'))
    for aggregation in ('min', 'max'):
        spec = ConceptSpec(f'dbp_{aggregation}', 'dbp', (0, 24), aggregation,
                           reference, 'measurement/vitalsign.sql dbp.',
                           'concept/builder', l1=False)
        specs.extend((spec, replace(spec, name=f'dbp_{aggregation}_stock',
                                    window=(-6, 24),
                                    definition='firstday/first_day_vitalsign.sql dbp.')))
    return specs


CHART_COLUMNS = {
    'peep': ('ventilator_setting', 'peep', ('min', 'max')),
    'tidal_vol': ('ventilator_setting', 'tidal_volume_observed', ('min', 'max')),
    'fio2_set': ('ventilator_setting', 'fio2', ('min', 'max')),
}


def chart_reference(ctx, spec):
    table, column, _ = CHART_COLUMNS[spec.key]
    stock = spec.name.endswith('_stock')
    start = -6 if stock else 0
    operator = '<=' if stock else '<'
    agg = spec.aggregation
    sql = f"""
        SELECT s.stay_id, {agg}(e.{column}) AS value
        FROM stays s JOIN mimiciv_derived.{table} e ON e.stay_id = s.stay_id
        WHERE e.charttime >= s.intime + INTERVAL '{start} hours'
          AND e.charttime {operator} s.intime + INTERVAL '24 hours'
          AND e.{column} IS NOT NULL
        GROUP BY s.stay_id
    """
    return base._query(ctx, sql)['value']


def chart_specs():
    specs = []
    for key, (table, column, aggregations) in CHART_COLUMNS.items():
        for agg in aggregations:
            spec = ConceptSpec(f'{key}_{agg}', key, (0, 24), agg, chart_reference,
                               f'measurement/{table}.sql {column}.',
                               'concept/builder', l1=False)
            stock = f'measurement/{table}.sql replay'
            specs.extend((spec, replace(spec, name=f'{key}_{agg}_stock', window=(-6, 24),
                                        definition=f'{stock}: stock first-day bounds.')))
    return specs


CONCEPTS = make_specs() + chart_specs()
