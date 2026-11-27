"""Keep the production value path in the shared conformance loader."""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "tools/conformance"
ALLOWED = {
    # Reference lab attribution and procedure-status contrast.
    "cov_ldcvh": "datasource._lab_query",
    "cov_ldcvt": "concept.callback_apply._drop_excluded_statuses resources.registered_definition",
    # Reference-side rate sensitivities, prescription eligibility and source selectors.
    "cov_ldcvm": (
        "concept.dose_rate.collapse_spans concept.dose_rate.interval_rates "
        "concept.dose_rate.source_rate_scope concept.eicu_medication_evidence._positive_dose "
        "concept.loader.load_concept_dict_cached utils.callback_utils.normalize_mv_rate"
    ),
    # Existing stage projection and standalone public comorbidity API.
    "renal": "pi_engine.builder_aki.apply_aki_mode",
    "charlson_ldchar": "scores.comorbidity.load_comorbidity",
    # D2 deliberately perturbs product inputs, callbacks or definitions as controls.
    "d2_ld5": (
        "datasource.FilterOp datasource.FilterSpec datasource.ICUDataSource "
        "datasource.registered_source_config concept.recorded_norepi.recorded_norepi_peak"
    ),
    "d2_ld5b": (
        "datasource.FilterOp datasource.FilterSpec datasource.ICUDataSource "
        "datasource.registered_source_config concept.interval_nee.ITEMS concept.interval_nee.KEY "
        "concept.interval_nee.interval_nee_peak concept.callbacks.ConceptCallbackContext "
        "concept.callbacks.execute_concept_callback base.BaseICULoader concept.schema.ConceptDictionary"
    ),
    "d2_ld5si": "concept.mimic_prescription_time.prescription_exposure",
    "d2_ld5v": "api.load_concepts",
}


def violations(stem, source):
    allowed = {f"easyicu.{name}" for name in ALLOWED.get(stem, "").split()}
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        module = getattr(node, "module", None)
        for alias in node.names:
            name = f"{module}.{alias.name}" if module else alias.name
            if name.split(".")[0] == "easyicu" and name not in allowed:
                yield node.lineno, name


def test_conformance_arms_use_shared_product_loader():
    assert not [
        (path.name, *failure)
        for path in ROOT.glob("concepts_*.py")
        for failure in violations(path.stem.removeprefix("concepts_"), path.read_text())
    ]


def test_boundary_rejects_new_product_imports():
    imports = """
from easyicu.concept.callbacks import _callback_sirs as replay
import easyicu.concept.callbacks as callbacks
from easyicu import concept
from easyicu.api import load_concepts
"""
    assert len(list(violations("new_replay", imports))) == 4
