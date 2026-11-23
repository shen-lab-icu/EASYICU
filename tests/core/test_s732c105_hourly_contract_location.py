"""Contract location is explicit and its bytes remain pinned."""

from hashlib import sha256

import pytest

from easyicu.concept import thesis_support as support


@pytest.fixture
def configured_contract(tmp_path, monkeypatch):
    source = b'{"synthetic": "contract"}'
    path = tmp_path / "contract.json"
    path.write_bytes(source)
    monkeypatch.setenv("EASYICU_HOURLY_CONTRACT_PATH", str(path))
    monkeypatch.setattr(support, "_HOURLY_CONTRACT_SHA256", sha256(source).hexdigest())
    return path


def test_configured_contract_with_matching_digest_is_accepted(configured_contract):
    assert support.read_hourly_contract() == {"synthetic": "contract"}


def test_unconfigured_contract_fails_closed(monkeypatch):
    monkeypatch.delenv("EASYICU_HOURLY_CONTRACT_PATH", raising=False)
    with pytest.raises(support.PinnedInputError) as error:
        support.read_hourly_contract()
    assert error.value.reason_code == "frozen_hourly_contract_path_unconfigured"


def test_missing_contract_fails_closed(configured_contract, monkeypatch, tmp_path):
    old_location = tmp_path / "old.json"
    old_location.write_bytes(configured_contract.read_bytes())
    monkeypatch.setattr(support, "_HOURLY_CONTRACT_PATH", old_location, raising=False)
    configured_contract.unlink()
    with pytest.raises(support.PinnedInputError) as error:
        support.read_hourly_contract()
    assert error.value.reason_code == "frozen_hourly_contract_unreadable"


def test_contract_with_wrong_digest_fails_closed(configured_contract):
    configured_contract.write_bytes(b'{}')
    with pytest.raises(support.PinnedInputError) as error:
        support.read_hourly_contract()
    assert error.value.reason_code == "frozen_hourly_contract_sha256_mismatch"


def test_relative_contract_path_fails_closed(monkeypatch):
    monkeypatch.setenv("EASYICU_HOURLY_CONTRACT_PATH", "contract.json")
    with pytest.raises(support.PinnedInputError) as error:
        support.read_hourly_contract()
    assert error.value.reason_code == "frozen_hourly_contract_path_not_absolute"
