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
