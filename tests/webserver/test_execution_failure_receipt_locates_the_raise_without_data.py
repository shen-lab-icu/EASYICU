"""Privacy and location contract for execution-failure receipts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from easyicu.research_agent.authority.run_input import RunInputIdentityError
from easyicu.webserver import agent_pipeline_runs as web
from easyicu.webserver.execution_failure import (
    call_with_failure_location,
    execution_failure_diagnostic,
)
from easyicu.webserver.stop_next_actions import safe_stop_coordinates

_PATIENT_SENTINEL = "PT_SYNTH_8841209"
_PATH_SENTINEL = "/private/hospital/cohort_secret_dir"
_NUMBER_SENTINEL = "73910482"
_LOCAL_VAR_SENTINEL = "local_patient_marker_xyz"
_SOURCE_TEXT_SENTINEL = "SOURCE_LINE_SENTINEL_MARKER"


def _make_raiser(module_name: str, *, filename: str = "/private/hospital/cohort_secret_dir/synthetic_mod.py"):
    """Compile a helper whose frame reports ``module_name`` at deterministic lines."""
    source = (
        "def call_nested(fn, *args, **kwargs):\n"
        "    local_secret = 'local_patient_marker_xyz'\n"
        "    return fn(*args, **kwargs)  # SOURCE_LINE_SENTINEL_MARKER\n"
        "\n"
        "def raise_error(exc_cls, *args):\n"
        "    local_secret = 'local_patient_marker_xyz'\n"
        "    raise exc_cls(*args)  # SOURCE_LINE_SENTINEL_MARKER\n"
    )
    ns: dict[str, object] = {"__name__": module_name}
    exec(compile(source, filename, "exec"), ns)
    return ns["call_nested"], ns["raise_error"]


def _assert_no_sentinels(rendered: str) -> None:
    for sentinel in (
        _PATIENT_SENTINEL,
        _PATH_SENTINEL,
        _NUMBER_SENTINEL,
        _LOCAL_VAR_SENTINEL,
        _SOURCE_TEXT_SENTINEL,
    ):
        assert sentinel not in rendered


def test_easyicu_nested_raise_records_class_and_location_without_data(tmp_path: Path) -> None:
    call_outer, _ = _make_raiser("easyicu.synthetic_outer")
    _, raise_inner = _make_raiser("easyicu.synthetic_inner")

    with pytest.raises(RunInputIdentityError) as caught:
        call_with_failure_location(
            lambda *, progress_callback: (
                progress_callback({"phase": "execute", "step_id": "adjusted_association", "status": "running"}),
                call_outer(
                    raise_inner,
                    RunInputIdentityError,
                    f"patient={_PATIENT_SENTINEL} path={_PATH_SENTINEL} n={_NUMBER_SENTINEL}",
                    _PATIENT_SENTINEL,
                    _PATH_SENTINEL,
                    int(_NUMBER_SENTINEL),
                ),
            ),
            runner_kind="host",
        )

    exc = caught.value
    diagnostic = execution_failure_diagnostic([exc])
    assert diagnostic["exception_type"] == "UnclassifiedError"
    assert diagnostic["exception_class"] == "RunInputIdentityError"
    assert diagnostic["raised_at"] == {
        "top": "easyicu.synthetic_inner:7",
        "easyicu": "easyicu.synthetic_inner:7",
    }
    _assert_no_sentinels(json.dumps(diagnostic))

    rel = web._record_pipeline_failure(
        wrapper_dir=tmp_path,
        study={"id": "synthetic"},
        provider={},
        exc=exc,
        code="research_pipeline_execution_failed",
        execution_retry_id=None,
    )
    assert rel is not None
    persisted = json.loads((tmp_path / rel).read_text(encoding="utf-8"))
    assert persisted["typed_failure"]["exception_class"] == "RunInputIdentityError"
    assert persisted["typed_failure"]["raised_at"] == {
        "top": "easyicu.synthetic_inner:7",
        "easyicu": "easyicu.synthetic_inner:7",
    }
    _assert_no_sentinels(json.dumps(persisted))

    resume_rel = web._write_review_resume_failure_diagnostic(
        wrapper_dir=tmp_path,
        exc=exc,
        code="research_pipeline_approved_run_failed",
        review_resumable=False,
    )
    assert resume_rel is not None
    resume_persisted = json.loads((tmp_path / resume_rel).read_text(encoding="utf-8"))
    assert resume_persisted["typed_failure"]["exception_class"] == "RunInputIdentityError"
    assert resume_persisted["typed_failure"]["raised_at"] == {
        "top": "easyicu.synthetic_inner:7",
        "easyicu": "easyicu.synthetic_inner:7",
    }
    _assert_no_sentinels(json.dumps(resume_persisted))

    # Browser projections must NOT gain exception_class or raised_at.
    assert "exception_class" not in safe_stop_coordinates(persisted["typed_failure"])
    assert "raised_at" not in safe_stop_coordinates(persisted["typed_failure"])
    for projection_name in ("quality_gate.json", "source_run_manifest.json", "run_context.json", "evidence_ledger.json"):
        proj_text = (tmp_path / projection_name).read_text(encoding="utf-8")
        assert "exception_class" not in proj_text
        assert "raised_at" not in proj_text
        _assert_no_sentinels(proj_text)


def test_third_party_frame_under_easyicu_and_standalone_third_party(tmp_path: Path) -> None:
    call_easyicu, _ = _make_raiser("easyicu.synthetic_caller")
    _, raise_third_party = _make_raiser("thirdparty_pkg.numeric_solver")

    # Third-party raise called from inside an easyicu frame.
    with pytest.raises(ValueError) as caught_nested:
        call_easyicu(
            raise_third_party,
            ValueError,
            f"bad {_PATIENT_SENTINEL} at {_PATH_SENTINEL} ({_NUMBER_SENTINEL})",
        )
    nested_diag = execution_failure_diagnostic([caught_nested.value])
    assert nested_diag["exception_type"] == "ValueError"
    assert nested_diag["exception_class"] is None
    assert nested_diag["raised_at"] == {
        "top": "thirdparty_pkg.numeric_solver:7",
        "easyicu": "easyicu.synthetic_caller:3",
    }
    _assert_no_sentinels(json.dumps(nested_diag))

    # Standalone third-party raise with no easyicu frame on the traceback.
    with pytest.raises(ValueError) as caught_standalone:
        raise_third_party(
            ValueError,
            f"standalone {_PATIENT_SENTINEL} {_PATH_SENTINEL} {_NUMBER_SENTINEL}",
        )
    standalone_diag = execution_failure_diagnostic([caught_standalone.value])
    assert standalone_diag["exception_type"] == "ValueError"
    assert standalone_diag["exception_class"] is None
    assert standalone_diag["raised_at"] == {
        "top": "thirdparty_pkg.numeric_solver:7",
        "easyicu": None,
    }
    _assert_no_sentinels(json.dumps(standalone_diag))

    rel = web._record_pipeline_failure(
        wrapper_dir=tmp_path,
        study={"id": "synthetic"},
        provider={},
        exc=caught_nested.value,
        code="research_pipeline_execution_failed",
        execution_retry_id=None,
    )
    assert rel is not None
    persisted = json.loads((tmp_path / rel).read_text(encoding="utf-8"))
    assert persisted["typed_failure"]["raised_at"] == {
        "top": "thirdparty_pkg.numeric_solver:7",
        "easyicu": "easyicu.synthetic_caller:3",
    }
    _assert_no_sentinels(json.dumps(persisted))


@pytest.mark.parametrize("link_mode", ["__cause__", "__context__", "cause_attr"])
def test_wrapped_exception_chain_reports_innermost_raise(link_mode: str) -> None:
    _, raise_inner = _make_raiser("easyicu.synthetic_root")
    _, raise_outer = _make_raiser("easyicu.synthetic_wrapper")

    def run_wrapped(*, progress_callback):
        progress_callback({"phase": "execute", "step_id": "primary_fit", "status": "running"})
        try:
            raise_inner(RunInputIdentityError, f"root {_PATIENT_SENTINEL}")
        except RunInputIdentityError as inner:
            if link_mode == "__cause__":
                try:
                    raise_outer(RuntimeError, f"outer {_PATH_SENTINEL}")
                except RuntimeError as outer:
                    raise outer from inner
            elif link_mode == "__context__":
                raise_outer(RuntimeError, f"outer {_PATH_SENTINEL}")
            else:
                wrapper = RuntimeError(f"outer {_PATH_SENTINEL}")
                wrapper.cause = inner
                raise wrapper from None

    with pytest.raises(RuntimeError) as caught:
        call_with_failure_location(run_wrapped, runner_kind="docker")

    chain = web._pipeline_exception_chain(caught.value)
    diagnostic = execution_failure_diagnostic(chain)
    assert diagnostic["phase"] == "execute"
    assert diagnostic["step_id"] == "primary_fit"
    assert diagnostic["runner_kind"] == "docker"
    assert diagnostic["exception_class"] == "RunInputIdentityError"
    assert diagnostic["raised_at"] == {
        "top": "easyicu.synthetic_root:7",
        "easyicu": "easyicu.synthetic_root:7",
    }
    _assert_no_sentinels(json.dumps(diagnostic))


def test_hostile_dynamic_local_and_third_party_class_names_are_never_recorded() -> None:
    class LocalSecretClass(Exception):
        pass

    hostile_cases = [
        type("A" * 81, (Exception,), {}),
        type("Hostile Name With Spaces", (Exception,), {}),
        type("Hostile Name With Spaces", (Exception,), {"__module__": "easyicu.webserver.execution_failure"}),
        type("A" * 81, (Exception,), {"__module__": "easyicu.webserver.execution_failure"}),
        type("SpoofedEasyicuSecret", (Exception,), {"__module__": "easyicu.webserver.execution_failure"}),
        type("ThirdPartyCustomError", (Exception,), {"__module__": "thirdparty_pkg.errors"}),
        LocalSecretClass,
    ]
    for cls in hostile_cases:
        err = cls(f"secret {_PATIENT_SENTINEL}")
        diag = execution_failure_diagnostic([err])
        assert diag["exception_type"] == "UnclassifiedError"
        assert diag["exception_class"] is None
        rendered = json.dumps(diag)
        assert cls.__name__ not in rendered
        _assert_no_sentinels(rendered)


def test_invalid_module_names_and_line_numbers_degrade_to_null() -> None:
    _, raise_bad_path_mod = _make_raiser("/etc/secret/path")
    with pytest.raises(ValueError) as caught_bad:
        raise_bad_path_mod(ValueError, _PATIENT_SENTINEL)
    diag_bad = execution_failure_diagnostic([caught_bad.value])
    assert diag_bad["raised_at"] == {"top": None, "easyicu": None}
    assert "/etc/secret/path" not in json.dumps(diag_bad)

    long_mod = "easyicu." + "a" * 120
    _, raise_long_mod = _make_raiser(long_mod)
    with pytest.raises(ValueError) as caught_long:
        raise_long_mod(ValueError, _PATIENT_SENTINEL)
    diag_long = execution_failure_diagnostic([caught_long.value])
    assert diag_long["raised_at"] == {"top": None, "easyicu": None}
    assert long_mod not in json.dumps(diag_long)

    # Invalid innermost module under an easyicu caller degrades top to null while keeping easyicu.
    call_easyicu, _ = _make_raiser("easyicu.synthetic_caller")
    _, raise_angle = _make_raiser("<string>")
    with pytest.raises(ValueError) as caught_angle:
        call_easyicu(raise_angle, ValueError, _PATIENT_SENTINEL)
    diag_angle = execution_failure_diagnostic([caught_angle.value])
    assert diag_angle["raised_at"] == {"top": None, "easyicu": "easyicu.synthetic_caller:3"}
    assert "<string>" not in json.dumps(diag_angle)

    # Unraised exception yields nulls; non-positive / boolean line numbers degrade to null.
    from easyicu.webserver.execution_failure import _format_frame_location

    assert execution_failure_diagnostic([ValueError(_PATIENT_SENTINEL)])["raised_at"] == {"top": None, "easyicu": None}
    for bad_line in (0, -5, True, False, None, "42"):
        assert _format_frame_location("easyicu.synthetic_ok", bad_line) is None
