from types import SimpleNamespace

import pandas as pd
import pytest

from easyicu.concept import ConceptResolver
from easyicu.concept.schema import ConceptDefinition, ConceptDictionary
from easyicu.table import ICUTable


class SyntheticResolver(ConceptResolver):
    def __init__(self):
        super().__init__(
            ConceptDictionary(
                {
                    name: ConceptDefinition(name, {}, sub_concepts=inputs, callback=callback)
                    for name, callback, inputs in (
                        ("sofa", "sofa_score", ["component"]),
                        ("susp_inf", "susp_inf", ["component"]),
                        ("sep3", "sep3", ["sofa", "susp_inf"]),
                    )
                }
            )
        )
        self.sofa_calls = 0

    def _load_recursive_concept(self, name, definition, source, **kwargs):
        if name == "sofa":
            self.sofa_calls += 1
            stays = kwargs["patient_ids"]
            values = [(stay, float(hour), 2.0 if hour >= 10 else 0.0) for stay in stays for hour in range(21)]
            frame = pd.DataFrame(values, columns=["stay_id", "index", "sofa"])
        elif name == "susp_inf":
            stays = kwargs["patient_ids"]
            frame = pd.DataFrame({"stay_id": stays, "index": [12.0] * len(stays), name: True})
        else:
            return super()._load_recursive_concept(name, definition, source, **kwargs)
        return ICUTable(frame, ["stay_id"], "index", name)


@pytest.fixture
def extraction():
    resolver = SyntheticResolver()
    source = SimpleNamespace(config=SimpleNamespace(name="miiv", id_col="stay_id", class_prefix="miiv"))

    def load(name, cache=None, stays=(1, 2), **options):
        calls = {} if cache is None else {"sofa_cache": cache}
        return resolver.load_concepts(
            [name],
            source,
            verbose=False,
            merge=False,
            patient_ids=list(stays),
            r_compatible=False,
            interval=pd.Timedelta(hours=1),
            keep_components=True,
            **calls,
            **options,
        )[name].data

    return resolver, load


def test_sep3_result_matches_uncached(extraction):
    _, load = extraction
    baseline = load("sep3")
    cache = {}
    load("sofa", cache, win_length=pd.Timedelta(hours=24))
    result = load("sep3", cache)
    assert not baseline.empty
    pd.testing.assert_frame_equal(baseline, result)


def test_same_request_scores_once(extraction):
    resolver, load = extraction
    cache = {}
    load("sofa", cache, win_length=pd.Timedelta(hours=24))
    load("sep3", cache)
    assert resolver.sofa_calls == 1


def test_changed_window_options_or_stays_score_again(extraction):
    resolver, load = extraction
    cache = {}
    load("sofa", cache)
    load("sep3", cache, win_length=pd.Timedelta(hours=12))
    assert resolver.sofa_calls == 2
    load("sep3", cache, full_window=True)
    assert resolver.sofa_calls == 3
    load("sep3", cache, stays=(2,))
    assert resolver.sofa_calls == 4


def test_a_fresh_extraction_starts_empty(extraction):
    resolver, load = extraction
    first = {}
    load("sofa", first)
    load("sep3", first)
    second = {}
    load("sep3", second)
    load("sofa", second)
    assert resolver.sofa_calls == 2


def test_request_key_fields_and_canonical_order():
    from easyicu.concept import _sofa_request_key

    def key(ids, interval="hour", aggregator="auto", align=True, **options):
        return _sofa_request_key(ids, interval, aggregator, align, options)

    original = key(["alpha"], keep_components=True, worst_val_fun="max")
    assert original is not None
    assert original[0] is list
    assert original != key(["alpha"], interval="minute", keep_components=True, worst_val_fun="max")
    assert original != key(["alpha"], aggregator="sum", keep_components=True, worst_val_fun="max")
    assert original != key(["alpha"], align=False, keep_components=True, worst_val_fun="max")
    assert original != key(["alpha"], keep_components=False, worst_val_fun="max")
    assert original != key(["alpha"], keep_components=True, worst_val_fun="min")
    assert original != key(("alpha",), keep_components=True, worst_val_fun="max")
    assert original == key(["alpha"], worst_val_fun="max", keep_components=True)
    assert key({"a": ["synthetic"]}) is not None
    assert key({"a": ["synthetic"], "b": ["synthetic"]}) is None
    assert key(None) is None
    assert key(["alpha"], unsupported=[]) is None


def test_active_minute_grid_distinguishes_cache_key():
    from easyicu.concept import _sofa_request_key
    from easyicu.concept.minute_resolution import minute_rate_grid

    args = (["alpha"], "hour", "auto", True, {})
    assert _sofa_request_key(*args) is not None
    baseline = _sofa_request_key(*args)
    with minute_rate_grid({"_minute_resolution": True}, pd.Timedelta(minutes=30)):
        active = _sofa_request_key(*args)
    assert active is not None
    assert active != baseline


def test_cached_tables_do_not_alias(extraction):
    resolver, load = extraction
    cache = {}
    first = load("sofa", cache)
    expected = first.copy(deep=True)
    first.iloc[0, -1] = -1
    second = load("sofa", cache)
    pd.testing.assert_frame_equal(second, expected)
    second.iloc[0, -1] = -2
    third = load("sofa", cache)
    pd.testing.assert_frame_equal(third, expected)
    assert resolver.sofa_calls == 1


def test_skip_cache_disables_supplied_and_automatic_cache(extraction):
    resolver, load = extraction
    cache = {}
    load("sofa", cache, _skip_concept_cache=True)
    load("sofa", cache, _skip_concept_cache=True)
    assert not cache
    assert resolver.sofa_calls == 2


def test_cache_is_scoped_to_resolver_source_and_dictionary(extraction):
    import copy
    import inspect

    resolver, load = extraction
    source = inspect.getclosurevars(load).nonlocals["source"]
    stays = inspect.signature(load).parameters["stays"].default
    cache = {}

    def run(r, s):
        return r.load_concepts(
            ["sofa"], s, verbose=False, merge=False, patient_ids=list(stays),
            r_compatible=False, interval=pd.Timedelta(hours=1),
            keep_components=True, sofa_cache=cache,
        )

    run(resolver, source)
    assert len(cache) == 1
    run(resolver, copy.copy(source))
    assert len(cache) == 2
    other = SyntheticResolver()
    other.dictionary = resolver.dictionary
    run(other, source)
    assert len(cache) == 3
    resolver.dictionary = copy.deepcopy(resolver.dictionary)
    run(resolver, source)
    assert len(cache) == 4


def test_minute_recursion_forwards_cache(extraction, monkeypatch):
    import inspect

    resolver, load = extraction
    source = inspect.getclosurevars(load).nonlocals["source"]
    stays = inspect.signature(load).parameters["stays"].default
    original = resolver._load_single_concept
    cache = {}
    observed = []

    def wrapped(*args, **kwargs):
        observed.append(kwargs.get("sofa_cache"))
        return original(*args, **kwargs)

    monkeypatch.setattr(resolver, "_load_single_concept", wrapped)
    resolver.load_concepts(
        ["sofa"], source, verbose=False, merge=False, patient_ids=list(stays),
        r_compatible=False, interval=pd.Timedelta(minutes=30),
        keep_components=True, sofa_cache=cache, _minute_resolution=True,
    )
    assert len(observed) >= 2
    assert all(item is cache for item in observed)


def test_cache_guard_rejects_other_callback(extraction):
    resolver, load = extraction
    cache = {}
    load("sofa", cache)
    assert len(cache) == 1
    resolver.dictionary.get("sofa").callback = "different_score"
    load("sofa", cache)
    assert resolver.sofa_calls == 2


def test_cache_guard_rejects_non_sofa_name(extraction):
    resolver, load = extraction
    cache = {}
    resolver.dictionary.get("susp_inf").callback = "sofa_score"
    load("susp_inf", cache)
    assert not cache


def test_skip_cache_does_not_auto_allocate(extraction, monkeypatch):
    import inspect

    resolver, load = extraction
    source = inspect.getclosurevars(load).nonlocals["source"]
    stays = inspect.signature(load).parameters["stays"].default
    original = resolver._load_single_concept
    observed = []

    def wrapped(*args, **kwargs):
        observed.append(kwargs.get("sofa_cache"))
        return original(*args, **kwargs)

    monkeypatch.setattr(resolver, "_load_single_concept", wrapped)
    resolver.load_concepts(
        ["sofa", "sep3"], source, verbose=False, merge=False,
        patient_ids=list(stays), r_compatible=False,
        interval=pd.Timedelta(hours=1), keep_components=True,
        _skip_concept_cache=True,
    )
    assert observed
    assert all(item is None for item in observed)


def test_grouped_auto_allocates_cache(extraction, monkeypatch):
    import inspect

    resolver, load = extraction
    source = inspect.getclosurevars(load).nonlocals['source']
    stays = inspect.signature(load).parameters['stays'].default
    original = resolver._load_single_concept

    def without_concept_cache(*args, **kwargs):
        if args[0] == 'sep3':
            resolver._concept_data_cache.clear()
            resolver._raw_concept_cache.clear()
            resolver._shared_inputs.clear()
        return original(*args, **kwargs)

    monkeypatch.setattr(resolver, '_load_single_concept', without_concept_cache)
    monkeypatch.setattr(resolver, '_active_requested_result', lambda *args, **kwargs: None)
    resolver.load_concepts(
        ['sofa', 'sep3'], source, verbose=False, merge=False,
        patient_ids=list(stays), r_compatible=False, win_length=pd.Timedelta(hours=24),
        interval=pd.Timedelta(hours=1), keep_components=True,
    )
    assert resolver.sofa_calls == 1


def test_minute_load_reuses_sofa_and_separates_hourly(extraction, monkeypatch):
    import inspect

    resolver, load = extraction
    source = inspect.getclosurevars(load).nonlocals['source']
    stays = inspect.signature(load).parameters['stays'].default
    cache = {}
    monkeypatch.setattr(resolver, '_active_requested_result', lambda *args, **kwargs: None)
    options = dict(
        verbose=False, merge=False, patient_ids=list(stays), r_compatible=False,
        interval=pd.Timedelta(minutes=30), keep_components=True, sofa_cache=cache,
    )

    def clear_other_caches():
        resolver._concept_data_cache.clear()
        resolver._raw_concept_cache.clear()
        resolver._shared_inputs.clear()

    resolver.load_concepts(['sofa'], source, _minute_resolution=True,
                           win_length=pd.Timedelta(hours=24), **options)
    clear_other_caches()
    resolver.load_concepts(['sep3'], source, _minute_resolution=True, **options)
    assert resolver.sofa_calls == 1
    clear_other_caches()
    resolver.load_concepts(['sofa'], source, win_length=pd.Timedelta(hours=24), **options)
    assert resolver.sofa_calls == 2
    clear_other_caches()
    resolver.load_concepts(['sofa'], source, _minute_resolution=True,
                           win_length=pd.Timedelta(hours=24), **options)
    assert resolver.sofa_calls == 2


def test_patient_id_dict_cache_guard(extraction):
    import inspect

    resolver, load = extraction
    source = inspect.getclosurevars(load).nonlocals['source']
    stays = inspect.signature(load).parameters['stays'].default
    cache = {}
    options = dict(
        verbose=False, merge=False, r_compatible=False,
        interval=pd.Timedelta(hours=1), keep_components=True, sofa_cache=cache,
    )
    multi = {'stay_id': list(stays), 'subject_id': list(stays)}
    resolver.load_concepts(['sofa'], source, patient_ids=multi, **options)
    resolver.load_concepts(['sofa'], source, patient_ids=multi, **options)
    assert len(cache) == 0
    assert resolver.sofa_calls == 2
    single = {'stay_id': list(stays)}
    resolver.load_concepts(['sofa'], source, patient_ids=single, **options)
    resolver.load_concepts(['sofa'], source, patient_ids=single, **options)
    assert len(cache) == 1
    assert resolver.sofa_calls == 3


def test_minute_grid_separates_sofa_cache_entries(extraction, monkeypatch):
    import inspect

    import easyicu.concept as concept
    from easyicu.concept.minute_resolution import minute_rate_grid

    resolver, load = extraction
    source = inspect.getclosurevars(load).nonlocals['source']
    stays = inspect.signature(load).parameters['stays'].default
    cache = {}
    monkeypatch.setattr(resolver, '_active_requested_result', lambda *args, **kwargs: None)
    monkeypatch.setattr(concept, 'minute_resolution_requested', lambda *args: False)
    options = dict(
        verbose=False, merge=False, patient_ids=list(stays), r_compatible=False,
        interval=pd.Timedelta(minutes=30), keep_components=True, sofa_cache=cache,
        _minute_resolution=True, win_length=pd.Timedelta(hours=24),
    )

    def clear_other_caches():
        resolver._concept_data_cache.clear()
        resolver._raw_concept_cache.clear()
        resolver._shared_inputs.clear()

    with minute_rate_grid({'_minute_resolution': True}, options['interval']):
        resolver.load_concepts(['sofa'], source, **options)
    clear_other_caches()
    resolver.load_concepts(['sofa'], source, **options)
    assert resolver.sofa_calls == 2
    clear_other_caches()
    hourly = {**options, 'interval': pd.Timedelta(hours=1)}
    resolver.load_concepts(['sofa'], source, **hourly)
    assert resolver.sofa_calls == 3
    clear_other_caches()
    with minute_rate_grid({'_minute_resolution': True}, options['interval']):
        resolver.load_concepts(['sofa'], source, **options)
    assert resolver.sofa_calls == 3
