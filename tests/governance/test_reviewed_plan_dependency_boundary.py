"""Reviewed method selection and binding stay behind the orchestration owner."""

from tools.research_agent_module_graph import DEFAULT_PACKAGE_NAME, build_snapshot


def test_pipeline_routes_reviewed_methods_through_orchestration():
    package = DEFAULT_PACKAGE_NAME
    pipeline = f"{package}.pipeline"
    owner = f"{package}.orchestration.reviewed_requirements"
    method_modules = {
        f"{package}.planning.primary_result_contract",
        f"{package}.planning.target_trial_configuration",
    }
    edges = build_snapshot()["edges"]
    pipeline_targets = {target for source, target in edges if source == pipeline}
    owner_targets = {target for source, target in edges if source == owner}

    assert not method_modules & pipeline_targets
    assert owner in pipeline_targets
    assert method_modules <= owner_targets
