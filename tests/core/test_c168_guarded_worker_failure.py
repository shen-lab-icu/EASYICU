from types import SimpleNamespace
import os

import pytest

from easyicu.api import extraction


class SyntheticFailure(Exception):
    def __init__(self, message):
        super().__init__(message)
        self.reason_code = "synthetic_reason"


def fail_picklable(_size, _directory):
    raise SyntheticFailure("synthetic failure")


def fail_unpicklable(_size, _directory):
    exc = SyntheticFailure("synthetic unpicklable failure")
    exc.local = lambda: None
    raise exc


def hard_exit(_size, _directory):
    os._exit(3)


def _run(operation, tmp_path):
    return extraction.run_guarded_extraction(
        operation, database="synthetic", module="synthetic_module", cohort_size=0,
        batch_size=1, budget=SimpleNamespace(budget_mb=1000000), data_path=str(tmp_path),
        publish=lambda *_: None,
    )


def test_picklable_failure_keeps_type_fields_and_worker_traceback(tmp_path):
    with pytest.raises(SyntheticFailure) as caught:
        _run(fail_picklable, tmp_path)
    assert caught.value.args == ("synthetic failure",)
    assert caught.value.reason_code == "synthetic_reason"
    assert "fail_picklable" in "\n".join(caught.value.__notes__)


def test_unpicklable_failure_has_typed_fallback(tmp_path):
    with pytest.raises(extraction.ExtractionWorkerError) as caught:
        _run(fail_unpicklable, tmp_path)
    error = caught.value
    assert error.original_type.endswith(".SyntheticFailure")
    assert error.original_message == "synthetic unpicklable failure"
    assert error.reason_code == "synthetic_reason"
    assert "fail_unpicklable" in error.worker_traceback


def test_hard_exit_has_distinct_typed_reason(tmp_path):
    with pytest.raises(extraction.ExtractionWorkerExitError) as caught:
        _run(hard_exit, tmp_path)
    assert caught.value.exit_code == 3
    assert caught.value.rss_guard_tripped is False
    assert caught.value.reason_code == "extraction_worker_exited"
