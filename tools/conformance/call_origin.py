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
    ("load_concepts", "load_concepts"),
    ("load_concepts", "ConceptLoader.load_concepts"),
    ("base", "BaseICULoader.load_concepts"),
    ("concept.loader", "load_concept_dict_cached"),
    ("scores.comorbidity", "load_comorbidity"),
)
ROOTS = ("easyicu", "src.easyicu")
CORE = "tools.conformance.core"
REPLAY = "tools.conformance.replay_selftest"
ARM = (CORE, "easyicu_arm")
CONTEXT_LOAD = (CORE, "Context.load")
RECEIPT_TARGETS = {
    "load_concepts": "easyicu.api.concepts",
    "load_comorbidity": "easyicu.scores.comorbidity",
}
CHARLSON = ("tools.conformance.concepts_charlson_ldchar", "_comp_kernel")
MEDICATION = "tools.conformance.concepts_cov_ldcvm"
ACTIVE = ContextVar("conformance_call_origin", default=None)
LOCK = RLock()
# The loader hooks span threads. Workers without ACTIVE still report to this run.
RUN_FAILURES = None


class ConformanceError(Exception):
    pass


class CallOriginError(ConformanceError):
    """A loader call originated outside the approved harness path."""


def origin(frame):
    module = getattr(frame.f_globals.get("__spec__"), "name", None)
    return module or frame.f_globals.get("__name__", ""), frame.f_code.co_qualname


def allowed(target, frame, caller, product_entry):
    if caller == ARM:
        return True
    if caller == CONTEXT_LOAD:
        # L2 kernels can use the shared table options from inside the arm.
        frame = frame.f_back
        while frame is not None:
            if origin(frame) == ARM:
                return True
            frame = frame.f_back
    if caller == (REPLAY, "_query_receipt") and origin(frame.f_back) == (
        REPLAY,
        "check",
    ):
        # Authorize the two receipt entry points and their delegated product calls.
        if product_entry is not None:
            return product_entry in RECEIPT_TARGETS.values()
        return target in RECEIPT_TARGETS
    if target == "load_comorbidity" and caller == CHARLSON:
        return origin(frame.f_back) == ARM  # The component owns its column projection.
    # Medication reference attribution reads source definitions in these two helpers.
    return target == "load_concept_dict_cached" and caller in (
        (MEDICATION, "_source"),
        (MEDICATION, "_rate_hourly"),
    )


def check_call(target, depth=1):
    if (failures := RUN_FAILURES) is None:
        return
    frame = _getframe(depth)
    product_entry = None
    # Follow product internals and the replay receipt recorder to their caller.
    capture = (REPLAY, "check.<locals>.capture")
    while True:
        caller = origin(frame)
        product = caller[0].removeprefix("src.")
        if product.partition(".")[0] == "easyicu":
            product_entry = product
        elif caller != capture:
            break
        frame = frame.f_back
    if ACTIVE.get() is failures and allowed(target, frame, caller, product_entry):
        return
    if caller == CONTEXT_LOAD or (target == "load_comorbidity" and caller == CHARLSON):
        frame = frame.f_back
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
    global RUN_FAILURES
    if RUN_FAILURES is not None and ACTIVE.get() is RUN_FAILURES:
        yield
        return
    with LOCK, ExitStack() as restore:
        for module, target in LOADERS:
            find = attrgetter(target)
            label = f"{module}.{target}" if module == "load_concepts" else target
            functions = {find(import_module(f"{root}.{module}")) for root in ROOTS}
            functions |= {unwrap(function) for function in functions}
            for function in functions:
                restore.callback(setattr, function, "__code__", function.__code__)
                function.__code__ = guarded_code(function, label)
        failures = []
        token = ACTIVE.set(failures)
        RUN_FAILURES = failures
        try:
            yield
        finally:
            RUN_FAILURES = None
            ACTIVE.reset(token)
            if failures:
                raise CallOriginError(failures[0]) from None
