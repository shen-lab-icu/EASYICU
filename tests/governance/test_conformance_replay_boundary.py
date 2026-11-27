"""Keep the production value path in the shared conformance loader."""

import ast
from importlib.util import resolve_name
from pathlib import Path

import pytest
from easyicu._public_api import ALL_EXPORTS

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "tools/conformance"
ALLOWED = {
    # Reference lab attribution and procedure-status contrast.
    "cov_ldcvh": "datasource._lab_query",
    "cov_ldcvt": (
        "concept.callback_apply._drop_excluded_statuses resources.registered_definition "
        "concept.mimic_support.support_evidence"
    ),
    # Reference-side rate sensitivities, prescription eligibility and source selectors.
    "cov_ldcvm": (
        "concept.dose_rate.collapse_spans concept.dose_rate.interval_rates "
        "concept.dose_rate.source_rate_scope concept.eicu_medication_evidence._positive_dose "
        "concept.loader.load_concept_dict_cached utils.callback_utils.normalize_mv_rate"
    ),
    # Standalone public comorbidity API, only inside the component kernel.
    "charlson_ldchar": "scores.comorbidity.load_comorbidity",
    # Standalone rate and data-source sensitivity control.
    "d2_ld5": (
        "datasource.FilterOp datasource.FilterSpec datasource.ICUDataSource "
        "datasource.registered_source_config concept.recorded_norepi.recorded_norepi_peak"
    ),
    # Standalone interval NEE and respiratory callback/definition perturbations.
    "d2_ld5b": (
        "datasource.FilterOp datasource.FilterSpec datasource.ICUDataSource "
        "datasource.registered_source_config concept.interval_nee.ITEMS concept.interval_nee.KEY "
        "concept.interval_nee.interval_nee_peak concept.callbacks.ConceptCallbackContext "
        "concept.callbacks.execute_concept_callback base.BaseICULoader concept.schema.ConceptDictionary"
    ),
    "d2_ld5si": "concept.mimic_prescription_time.prescription_exposure",  # Selector contrast.
    "d2_ld5v": "api.concepts.load_concepts",  # Public native ventilation comparator.
}
ENTRY_POINTS = {"call_origin", "core", "run", "replay_selftest", "export_ledger"}
ARM_IMPORTS = {
    f"tools.conformance.core.{name}"
    for name in "ConceptSpec ID compare_tables equal hours project_aki_stage r10 reduce_window unwrap".split()
}
LAB_IMPORTS = {
    f"tools.conformance.concepts_labs_vitals.{n}"
    for n in ("_explained", "_linked", "_query")
}
D2_IMPORTS = (
    "core run concepts_sepsis_sofa_vent_vaso concepts_d2_ld5 concepts_d2_ld5b.si_input_results "
    "concepts_d2_ld5b.equiv_results concepts_d2_ld5b.sepsis_results concepts_d2_ld5b.sofa_results"
).split()
REFLECTIVE = (
    "__import__ import_module importlib exec eval __globals__ __builtins__".split()
)


def module_path(module, root):
    parts = module.split(".")
    if not all(part.isidentifier() for part in parts):
        return None
    if parts[:2] == ["tools", "conformance"]:
        path = root.joinpath(*parts[2:])
    elif parts[0] == "easyicu":
        path = (REPO / "src").joinpath(*parts)
    else:
        path = REPO.joinpath(*parts)
    for candidate in (path / "__init__.py", path.with_suffix(".py"), path):
        if candidate.exists():
            return candidate.resolve()


def reexports(path):
    bindings = {}
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                bindings[alias.asname or alias.name] = (
                    "." * node.level + (node.module or ""),
                    alias.name,
                )
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name if alias.asname else alias.name.split(".")[0]
                bindings[alias.asname or name] = (name, None)
    return bindings


def import_target(module, member, root, seen=frozenset()):
    path = module_path(module, root)
    binding = (path or module, member)
    if path is None or member is None or binding in seen:
        return binding
    if path == REPO / "src/easyicu/__init__.py" and member in ALL_EXPORTS:
        exported = ALL_EXPORTS[member]
    else:
        exported = reexports(path).get(member) if path.is_file() else None
    if exported:
        package = module if path.name == "__init__.py" else module.rpartition(".")[0]
        origin, name = exported
        return import_target(
            resolve_name(origin, package), name, root, seen | {binding}
        )
    child = module_path(f"{module}.{member}", root) if member.isidentifier() else None
    return (child, None) if child else binding


def violations(stem, source, root=ROOT, package="tools.conformance"):
    allowed = {f"easyicu.{name}" for name in ALLOWED.get(stem, "").split()}
    local = ARM_IMPORTS
    if stem == "ldcov":
        local = local | LAB_IMPORTS
    if stem.startswith("d2_") and stem in ALLOWED:
        local = local | {f"tools.conformance.{name}" for name in D2_IMPORTS}
    permitted = set()
    for name in allowed | local:
        module, _, member = name.rpartition(".")
        path = module_path(name, ROOT)
        permitted.add((path, None) if path else (module_path(module, ROOT), member))
    for node in ast.walk(ast.parse(source)):
        name = getattr(node, "id", getattr(node, "attr", getattr(node, "value", None)))
        if name in REFLECTIVE:
            yield node.lineno, name
        if isinstance(node, ast.Call) and node.args:
            loader = getattr(node.func, "id", getattr(node.func, "attr", ""))
            literal = getattr(node.args[0], "value", None)
            if loader in {"import_module", "__import__"} and isinstance(literal, str):
                if literal.startswith(".") and len(node.args) == 2:
                    base = getattr(node.args[1], "value", None)
                    if isinstance(base, str):
                        try:
                            literal = resolve_name(literal, base)
                        except ImportError:
                            continue
                if path := module_path(literal, root):
                    yield node.lineno, str(path)
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            module = getattr(node, "module", None) or ""
            level = getattr(node, "level", 0)
            try:
                module = resolve_name("." * level + module, package)
            except ImportError:
                yield node.lineno, "." * level + module
                continue
            for alias in node.names:
                name = f"{module}.{alias.name}" if module else alias.name
                imported = (module, alias.name) if module else (alias.name, None)
                origin = import_target(*imported, root)
                top = name.split(".")[0]
                scoped = top in {"tools", "src", "easyicu"} or isinstance(
                    origin[0], Path
                )
                renamed = alias.asname or alias.name != origin[1]
                if (
                    top in ENTRY_POINTS | {"importlib", "builtins"}
                    or top.startswith("concepts_")
                    or (scoped and origin not in permitted)
                    or (
                        stem == "charlson_ldchar"
                        and origin[1] == "load_comorbidity"
                        and renamed
                    )
                ):
                    yield node.lineno, name


def boundary(root):
    # Include every local helper that could supply a transitive import.
    return [
        (path.name, *failure)
        for path in root.rglob("*.py")
        if path.parent != root or path.stem not in ENTRY_POINTS
        for failure in violations(
            path.stem.removeprefix("concepts_")
            if path.parent == root and path.stem.startswith("concepts_")
            else "",
            path.read_text(),
            root,
            ".".join(("tools.conformance", *path.parent.relative_to(root).parts)),
        )
    ]


def test_conformance_arms_use_shared_product_loader():
    assert boundary(ROOT) == []
    tree = ast.parse((ROOT / "concepts_charlson_ldchar.py").read_text())
    kernel = next(
        node for node in tree.body if getattr(node, "name", "") == "_comp_kernel"
    )

    def uses(node):
        return {
            item
            for item in ast.walk(node)
            if isinstance(item, ast.Name) and item.id == "load_comorbidity"
        }

    calls = {call.func for call in ast.walk(kernel) if isinstance(call, ast.Call)}
    assert uses(tree) and uses(tree) <= calls


def test_boundary_rejects_new_product_imports():
    imports = """
from easyicu.concept.callbacks import _callback_sirs as replay
import easyicu.concept.callbacks as callbacks
from easyicu import concept
from easyicu.api import load_concepts
"""
    assert len(list(violations("new_replay", imports))) == 4


def test_boundary_checks_dynamic_and_transitive_imports(tmp_path):
    aliased = 'import importlib as il\nil.import_module(".api.concepts", "src.easyicu")'
    assert (2, str(REPO / "src/easyicu/api/concepts.py")) in violations("", aliased)
    assert list(violations("probe", '__import__("easyicu.concept.callbacks")'))
    (tmp_path / "concepts_probe.py").write_text("from .proxy import replay")
    (tmp_path / "proxy.py").write_text(
        "from easyicu.concept.callbacks import _callback_sirs as replay"
    )
    assert sorted(boundary(tmp_path)) == [
        ("concepts_probe.py", 1, "tools.conformance.proxy.replay"),
        ("proxy.py", 1, "easyicu.concept.callbacks._callback_sirs"),
    ]


@pytest.mark.parametrize(
    "source",
    [
        'from .core import importlib as bridge\ngetattr(bridge, "import_module")("easyicu.api")',
        "from tools.conformance import core as bridge",
        "from .concepts_charlson_ldchar import load_comorbidity as raw",
        "from tools.conformance.concepts_charlson_ldchar import _comp_kernel as raw",
        "from .concepts_d2_ld5v import easy_reduce",
        "import tools.conformance.concepts_d2_ld5v as comparator",
    ],
    ids=["reflection", "core-module", "charlson", "charlson-kernel", "d2", "d2-module"],
)
def test_boundary_rejects_unsupported_harness_imports(tmp_path, source):
    probe = tmp_path / "concepts_probe.py"
    probe.write_text(source)
    assert (probe.name, 1) in [(file, line) for file, line, _ in boundary(tmp_path)]


@pytest.mark.parametrize(
    "source",
    [
        "from src.easyicu.scores.comorbidity import load_comorbidity as charlson_raw",
        "from src.easyicu.api import load_concepts as raw",
        "from src.easyicu import load_concepts as raw",
        "from src.easyicu import api as api_alias\nraw = api_alias.load_concepts",
    ],
    ids=["review-charlson", "review-api", "lazy-export", "module-attribute"],
)
def test_boundary_rejects_alternate_product_imports(tmp_path, source):
    probe = tmp_path / "concepts_probe.py"
    probe.write_text(source)
    assert [(file, line) for file, line, _ in boundary(tmp_path)] == [(probe.name, 1)]
