"""Keep the production value path in the shared conformance loader."""

import ast
from pathlib import Path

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


def violations(stem, source):
    allowed = {f"easyicu.{name}" for name in ALLOWED.get(stem, "").split()}
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.Name, ast.Attribute)):
            name = node.id if isinstance(node, ast.Name) else node.attr
            if name in {"__import__", "import_module", "importlib", "exec", "eval"}:
                yield node.lineno, name
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            module = getattr(node, "module", None)
            for alias in node.names:
                name = f"{module}.{alias.name}" if module else alias.name
                if (
                    name.split(".")[-1] in ENTRY_POINTS - {"core", "run"}
                    or name.split(".")[0] in {"importlib", "builtins"}
                    or (name.split(".")[0] == "easyicu" and name not in allowed)
                ):
                    yield node.lineno, name


def boundary(root):
    # Include every local helper that could supply a transitive import.
    return [
        (path.name, *failure)
        for path in root.rglob("*.py")
        if path.parent != root or path.stem not in ENTRY_POINTS
        for failure in violations(path.stem.removeprefix("concepts_"), path.read_text())
    ]


def test_conformance_arms_use_shared_product_loader():
    assert boundary(ROOT) == []
    tree = ast.parse((ROOT / "concepts_charlson_ldchar.py").read_text())
    kernel = next(
        node for node in tree.body if getattr(node, "name", "") == "_comp_kernel"
    )

    def uses(node):
        return {
            item.lineno
            for item in ast.walk(node)
            if isinstance(item, ast.Name) and item.id == "load_comorbidity"
        }

    assert uses(tree) == uses(kernel) != set()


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
    assert boundary(tmp_path) == [
        ("proxy.py", 1, "easyicu.concept.callbacks._callback_sirs")
    ]
