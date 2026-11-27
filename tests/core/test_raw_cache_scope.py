from easyicu.concept import ConceptResolver


def test_missing_kwargs_use_default_raw_cache_scope():
    assert ConceptResolver._raw_cache_scope(None) == ConceptResolver._raw_cache_scope({})
