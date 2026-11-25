import logging
from types import SimpleNamespace

from easyicu.api import extraction
from easyicu.webserver.jobs import JobManager


class SyntheticFailure(Exception):
    reason_code = "synthetic_reason"


def fail_in_worker(_size, _directory):
    raise SyntheticFailure("synthetic message")


def test_job_error_has_reason_and_message_but_not_traceback(tmp_path, caplog):
    manager = JobManager()
    job = manager.reserve("extract")

    def fail(_job):
        return extraction.run_guarded_extraction(
            fail_in_worker, database="synthetic", module="invented_module", cohort_size=0,
            batch_size=1, budget=SimpleNamespace(budget_mb=1000000), data_path=str(tmp_path),
            publish=lambda *_: None,
        )

    with caplog.at_level(logging.ERROR):
        manager.run_reserved(job.id, fail)
    assert "synthetic_reason" in job.error
    assert "synthetic message" in job.error
    assert "fail_in_worker" not in job.error
    assert "fail_in_worker" in caplog.text
