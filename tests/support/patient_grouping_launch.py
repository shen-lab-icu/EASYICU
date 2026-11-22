"""Check the planning launch's pre-acquisition and runtime grouping bindings."""

import ast


def patient_dependence_assignments(tree: ast.AST) -> tuple[str, str]:
    assignments = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Call)
        and ast.unparse(node.value.func) == "run_patient_grouping.runtime_patient_dependence"
    ]
    assert len(assignments) == 2
    targets = []
    for assignment in sorted(assignments, key=lambda node: node.lineno):
        (target,) = assignment.targets
        assert isinstance(target, ast.Name)
        call = assignment.value
        assert [ast.unparse(arg) for arg in call.args] == [
            "patient_grouping", "validated_analysis_design",
        ]
        assert {kw.arg: ast.unparse(kw.value) for kw in call.keywords} == {
            "study": "candidate_planning_study",
        }
        targets.append(target.id)
    pre_acquisition, runtime = targets
    assert pre_acquisition != runtime
    return pre_acquisition, runtime
