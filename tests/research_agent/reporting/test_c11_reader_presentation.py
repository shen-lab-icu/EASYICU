from types import SimpleNamespace as NS

import pytest

from easyicu.research_agent.reporting import manuscript_post, manuscript_tables


def test_registered_group_codes_do_not_reach_reader_table_notes(monkeypatch, tmp_path):
    labels = {'arm=xcode': 'Alpha category', 'arm=ycode': 'Beta category'}
    spec = NS(group_by='arm', group_levels=['xcode', 'ycode'], variables=[], p_values_required=False)
    plan = NS(display_labels=labels, steps=[NS(step_id='step', table_one_spec=spec, planned_analysis_role=None)])
    record = NS(kind='table', produced_by_step='step', relative_path='table_one.csv', evidence_id='synthetic', sha256='digest')
    source = [dict(group=g, denominator_n='20', group_missing_excluded_n='0') for g in ('Overall', 'xcode', 'ycode')]
    monkeypatch.setattr(manuscript_tables, '_load_verified_table_one_source', lambda **kwargs: source)
    monkeypatch.setattr(manuscript_tables, '_group_columns', lambda *args, **kwargs: (('Characteristic', 'Alpha category', 'Beta category'), ()))
    table, _, _ = manuscript_tables._table_one_tables(plan=plan, evidence_records=[record], run_dir=tmp_path)[0]
    reader = ' '.join((*table.columns, *table.notes))
    assert 'Alpha category' in reader and 'Beta category' in reader
    assert 'xcode' not in reader and 'ycode' not in reader


@pytest.mark.parametrize(('phrase', 'expected'), [
    ('patient age', 'a'), ('hour', 'an'), ('unit', 'a'), ('MRI', 'an'),
    ('apple', 'an'), ('measurement', 'a'),
])
def test_article_choice_uses_spoken_initial_sound(phrase, expected):
    assert manuscript_post._indefinite_article(phrase) == expected


def test_registered_variance_method_is_displayed_in_protocol_table():
    body = NS(item_labels={'variance_estimator': 'Variance method'})
    columns, rows = manuscript_tables._protocol_rows(body, [{'item': 'variance_estimator', 'specification': 'cluster_robust'}])
    reader = ' '.join((*columns, *(cell for row in rows for cell in row)))
    assert 'cluster_robust' not in reader
    assert 'Cluster-robust' in reader
