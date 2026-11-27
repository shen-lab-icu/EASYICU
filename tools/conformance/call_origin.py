"""Enforce the shared product call path while conformance callbacks run."""

from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from functools import partial
from importlib import import_module
from inspect import unwrap
from operator import attrgetter
from sys import _getframe
from threading import RLock
from types import FunctionType

LOADERS = (
    ("api.concepts", "load_concepts"),
    ("api", "load_concept_cached"),
    ("base", "BaseICULoader.load_concepts"),
    ("concept.loader", "load_concept_dict_cached"),
    ("scores.comorbidity", "load_comorbidity"),
)
ROOTS = ("easyicu", "src.easyicu")
CORE = "tools.conformance.core"
REPLAY = "tools.conformance.replay_selftest"
ARM = (CORE, "easyicu_arm")
CHARLSON = ("tools.conformance.concepts_charlson_ldchar", "_comp_kernel")
MEDICATION = "tools.conformance.concepts_cov_ldcvm"
ACTIVE = ContextVar("conformance_call_origin", default=None)
LOCK = RLock()


class ConformanceError(Exception):
    pass


class CallOriginError(ConformanceError):
    """A loader call originated outside the approved harness path."""


def origin(frame):
    module = getattr(frame.f_globals.get("__spec__"), "name", None)
    return module or frame.f_globals.get("__name__", ""), frame.f_code.co_qualname


def check_call(target, depth=1):
    if (failures := ACTIVE.get()) is None:
        return
    frame = _getframe(depth)
    module, function = origin(frame)
    # Follow product internals and the replay receipt recorder to their caller.
    capture = (REPLAY, "check.<locals>.capture")
    while (
        module.removeprefix("src.").split(".")[0] == "easyicu"
        or (module, function) == capture
    ):
        frame = frame.f_back
        module, function = origin(frame)
    # Shared L1 builder, L2 table options, and independent replay receipt query.
    if (module, function) in (ARM, (CORE, "Context.load"), (REPLAY, "check")):
        return
    if target == "load_comorbidity" and (module, function) == CHARLSON:
        # The registered component kernel owns the Charlson column projection.
        frame = frame.f_back
        if origin(frame) == ARM:
            return
    if target == "load_concept_dict_cached" and module == MEDICATION:
        return  # Medication reference attribution reads the source definitions.
    location = f"{frame.f_code.co_filename}:{frame.f_lineno}"
    failures.append(f"product call {target} from {location}")
    raise CallOriginError(failures[0])


def guarded_code(function, target):
    code = function.__code__
    original = FunctionType(code, function.__globals__, closure=function.__closure__)
    original.__defaults__ = function.__defaults__
    original.__kwdefaults__ = function.__kwdefaults__

    def trampoline(*args, **kwargs):
        validate, load = (None, None)  # Filled in through the code constants.
        validate()
        return load(*args, **kwargs)

    body = trampoline.__code__
    calls = (partial(check_call, target, 2), original)
    return body.replace(co_consts=(None, calls), co_freevars=code.co_freevars)


@contextmanager
def guard_calls():
    """Keep aliases and pre-bound references on the same guarded function object."""
    if ACTIVE.get() is not None:
        yield
        return
    with LOCK, ExitStack() as restore:
        for module, target in LOADERS:
            find = attrgetter(target)
            functions = {find(import_module(f"{root}.{module}")) for root in ROOTS}
            functions |= {unwrap(function) for function in functions}
            for function in functions:
                restore.callback(setattr, function, "__code__", function.__code__)
                function.__code__ = guarded_code(function, target)
        failures = []
        token = ACTIVE.set(failures)
        try:
            yield
        finally:
            ACTIVE.reset(token)
            if failures:
                raise CallOriginError(failures[0]) from None
