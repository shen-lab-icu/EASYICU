from subprocess import check_output as output

import pytest
from easyicu.pi_engine.evo import init_skills
from tools.evo.edits import EditRefused, GitApplier, inventory


def test_init_skills_layout(tmp_path):
    init_skills(root := tmp_path / "seed")
    output(["sh", "-ec", ">README.md && git add . && git commit -qm README"], cwd=root)
    files = output(["git", "ls-files", ":!README.md"], cwd=root).decode().splitlines()
    units = {unit["path"]: unit["kind"] for unit in inventory(root)}
    assert units == {p: "validator" if p.endswith(".json") else "skill" for p in files}
    patch = "--- a/{path}\n+++ b/{path}\n@@ -21,2 +21,3 @@\n ---\n+Fixture\n \n"
    GitApplier(units).apply(root, patch.format(path="easyicu-data.md"), "Edit skill")
    for path in ("x.json", "docs/x.md", "README.md"):
        with pytest.raises(EditRefused, match="^path$"):
            GitApplier([path]).changed_units(root, patch.format(path=path))
