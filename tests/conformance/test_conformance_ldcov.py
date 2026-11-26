from datetime import datetime, timedelta
from unittest.mock import patch

import duckdb
import pytest

from tools.conformance import concepts_labs_vitals as base
from tools.conformance import concepts_ldcov as extra
from tools.conformance.core import discover


def test_discovery_and_matching_windows():
    try:
        discovered = discover()
        names = [spec.name for spec in discovered]
        assert all(names.count(spec.name) == 1 for spec in extra.CONCEPTS)
        for key in (*extra.LAB_COLUMNS, 'dbp'):
            for agg in ('min', 'max'):
                standard = next(x for x in extra.CONCEPTS if x.name == f'{key}_{agg}')
                stock = next(x for x in extra.CONCEPTS if x.name == f'{key}_{agg}_stock')
                assert standard.window == (0, 24)
                assert stock.window == (-6, 24)
                assert standard.key == stock.key == key
                assert standard.aggregation == stock.aggregation == agg
                assert standard.reference is stock.reference is extra.reference
    except Exception as exc:
        pytest.fail(type(exc).__name__, pytrace=False)


def test_stock_reference_and_measurement_replay():
    try:
        for name in ('bun_min_stock', 'ph_max_stock', 'dbp_min_stock'):
            spec = next(x for x in extra.CONCEPTS if x.name == name)
            with patch.object(base, '_reference', return_value='matched') as ref:
                assert extra.reference(None, spec) == 'matched'
                assert ref.call_count == 1
        for name in ('crp_min', 'crp_min_stock'):
            spec = next(x for x in extra.CONCEPTS if x.name == name)
            with patch.object(base, '_events', return_value='SELECT 1 AS stay_id, 1 AS value') as events:
                with patch.object(base, '_query', return_value={'value': 'matched'}):
                    assert extra.reference(None, spec) == 'matched'
                    assert events.call_args.kwargs['closed_end'] == name.endswith('_stock')
                    assert events.call_args.args[1] == (-6 if name.endswith('_stock') else 0)
    except Exception as exc:
        pytest.fail(type(exc).__name__, pytrace=False)


def test_real_event_window_and_admission_linkage():
    try:
        db = duckdb.connect(':memory:')
        db.execute('CREATE SCHEMA mimiciv_derived')
        db.execute('CREATE TABLE stays (stay_id VARCHAR, subject_id VARCHAR, hadm_id VARCHAR, intime TIMESTAMP, outtime TIMESTAMP)')
        db.execute('CREATE TABLE mimiciv_derived.inflammation (subject_id VARCHAR, hadm_id VARCHAR, charttime TIMESTAMP, crp DOUBLE)')
        start = datetime(2020, 1, 1)
        db.execute('INSERT INTO stays VALUES (?, ?, ?, ?, ?)', ['stay', 'subject', 'admission', start, start + timedelta(days=3)])
        samples = [(-7, 90), (-6, 8), (-1, 7), (0, 5), (23, 3), (24, 1), (25, 80)]
        for offset, value in samples:
            db.execute('INSERT INTO mimiciv_derived.inflammation VALUES (?, ?, ?, ?)', ['subject', 'admission', start + timedelta(hours=offset), value])
        db.execute('INSERT INTO mimiciv_derived.inflammation VALUES (?, ?, ?, ?)', ['other', 'other', start, 99])
        def minimum(begin, closed):
            sql = base._events('crp', begin, closed_end=closed)
            return db.execute(f'SELECT min(value) FROM ({sql}) e').fetchone()[0]
        assert minimum(0, False) == 3
        assert minimum(-6, True) == 1
        assert minimum(-6, False) == 3
    except Exception as exc:
        pytest.fail(type(exc).__name__, pytrace=False)


def test_chart_reference_uses_matched_bounds_and_stock_height():
    try:
        for name in ('peep_min', 'peep_min_stock', 'tidal_vol_max',
                     'fio2_set_max_stock'):
            spec = next(x for x in extra.CONCEPTS if x.name == name)
            with patch.object(base, '_query', return_value={'value': 'matched'}) as query:
                assert extra.chart_reference(None, spec) == 'matched'
                sql = query.call_args.args[1]
                assert 'ventilator_setting' in sql
                assert ("INTERVAL '-6 hours'" in sql) == name.endswith('_stock')
                assert ('<= s.intime' in sql) == name.endswith('_stock')
    except Exception as exc:
        pytest.fail(type(exc).__name__, pytrace=False)


def test_stock_tables_and_reference_columns():
    try:
        for name, table, column in (
            ('bun_max_stock', 'first_day_lab', 'bun_max'),
            ('hgb_min_stock', 'first_day_lab', 'hemoglobin_min'),
            ('inr_pt_max_stock', 'first_day_lab', 'inr_max'),
            ('ph_min_stock', 'first_day_bg', 'ph_min'),
            ('pafi_min_stock', 'first_day_bg', 'pao2fio2ratio_min'),
            ('dbp_max_stock', 'first_day_vitalsign', 'dbp_max'),
        ):
            spec = next(x for x in extra.CONCEPTS if x.name == name)
            with patch.object(base, '_query', return_value={'value': 'matched'}) as query:
                assert extra.reference(None, spec) == 'matched'
                sql = query.call_args.args[1]
                assert table in sql
                assert column in sql
    except Exception as exc:
        pytest.fail(type(exc).__name__, pytrace=False)
