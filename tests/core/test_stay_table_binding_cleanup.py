"""Storage holds are reclaimed when a nested resolver call is interrupted."""

import linecache
import sys

import pytest

from easyicu import concept
from easyicu.concept import ConceptResolver
from easyicu.resources import load_dictionary
from easyicu.storage_binding import active_unit, live_units


def test_a_denied_nested_call_releases_storage_even_if_cleanup_is_interrupted():
    resolver = ConceptResolver(load_dictionary())
    denial = PermissionError("synthetic read denial")
    interrupted = KeyboardInterrupt()
    units = []

    @concept._in_binding_unit
    def denied(_resolver):
        unit = active_unit()
        units.append(unit)
        unit.caches["synthetic"] = object()
        raise denial

    @concept._in_binding_unit
    def outer(resolver):
        denied(resolver)

    with pytest.raises(PermissionError) as error:
        outer(resolver)
    assert error.value is denial
    assert live_units() == ()
    assert units.pop().caches == {}

    def interrupt_release(frame, event, _arg):
        if (
            event == "line"
            and frame.f_code.co_filename == concept.__file__
            and frame.f_code.co_name == "wrapper"
            and linecache.getline(frame.f_code.co_filename, frame.f_lineno)
            .strip()
            .startswith("release_unit(unit)")
        ):
            raise interrupted
        return interrupt_release

    previous_trace = sys.gettrace()
    sys.settrace(interrupt_release)
    try:
        with pytest.raises(KeyboardInterrupt) as error:
            outer(resolver)
    finally:
        sys.settrace(previous_trace)

    assert error.value is interrupted
    assert error.value.__context__ is denial
    assert active_unit() is None
    assert live_units() == ()
    assert units[0].caches == {}
