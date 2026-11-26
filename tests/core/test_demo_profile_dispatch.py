import pandas as pd
import pytest

from easyicu import api
from easyicu.databases.profiles import iter_database_profiles
from easyicu.patient_filter import PatientFilter


def test_all_registered_demo_profiles_dispatch_to_parent(monkeypatch):
    for profile in iter_database_profiles():
        if profile.parent_key:
            cohort = PatientFilter(profile.key, "/unused")
            loader = f"_load_{'mimic3' if profile.parent_key == 'mimic' else profile.parent_key}_demographics"
            marker = pd.DataFrame()
            monkeypatch.setattr(cohort, loader, lambda: marker)
            assert cohort._load_demographics() is marker
            assert cohort.database == profile.key


@pytest.mark.parametrize("family", ["eicu", "mimic"])
def test_public_cohort_keeps_demo_identity_and_dispatches(family, monkeypatch):
    loader = f"_load_{'mimic3' if family == 'mimic' else family}_demographics"
    marker = pd.DataFrame()
    monkeypatch.setattr(PatientFilter, loader, lambda self: marker)

    def select(self, **kwargs):
        assert self.database == f"{family}_demo"
        assert self._load_demographics() is marker
        return [7]

    monkeypatch.setattr(PatientFilter, "filter", select)
    assert api.filter_patients(database=f"{family}_demo", data_path="/unused") == [7]


def test_unsupported_source_retains_typed_reason():
    with pytest.raises(ValueError, match="^unsupported_database:synthetic_unknown"):
        PatientFilter("synthetic_unknown")
