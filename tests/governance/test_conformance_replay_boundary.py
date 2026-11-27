"""Keep the production value path in the shared conformance loader."""

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2] / "tools/conformance"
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
    "d2_ld5v": "api.load_concepts",  # Public native ventilation comparator.
}
ENTRY_POINTS = {"core", "run", "replay_selftest", "export_ledger"}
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


def violations(stem, source):
    allowed = {f"easyicu.{name}" for name in ALLOWED.get(stem, "").split()}
    local = ARM_IMPORTS
    if stem == "ldcov":
        local = local | LAB_IMPORTS
    if stem.startswith("d2_") and stem in ALLOWED:
        local = local | {f"tools.conformance.{name}" for name in D2_IMPORTS}
    for node in ast.walk(ast.parse(source)):
        name = getattr(node, "id", getattr(node, "attr", getattr(node, "value", None)))
        if name in REFLECTIVE:
            yield node.lineno, name
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            module = getattr(node, "module", None) or ""
            level = getattr(node, "level", 0)
            module = f"tools.conformance.{module}".rstrip(".") if level else module
            for alias in node.names:
                name = f"{module}.{alias.name}" if module else alias.name
                root = name.split(".")[0]
                if (
                    level > 1
                    or root in ENTRY_POINTS | {"importlib", "builtins"}
                    or root.startswith("concepts_")
                    or (root == "tools" and name not in local)
                    or (root == "easyicu" and name not in allowed)
                    or (
                        stem == "charlson_ldchar" and root == "easyicu" and alias.asname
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
    aliased = 'import importlib as il\nil.import_module("easyicu.concept.callbacks")'
    assert list(violations("probe", aliased))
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
