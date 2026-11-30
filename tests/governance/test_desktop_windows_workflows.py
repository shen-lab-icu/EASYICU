"""Offline event, artifact provenance and draft-only Windows delivery contracts."""

import json
import re

import pytest

import yaml

from tests.support.desktop_bundle import ROOT
from tools.ci_trigger_table import CASES, cell, guard, trigger


def workflow(name):
    return yaml.safe_load((ROOT / f".github/workflows/{name}.yml").read_text())


def test_acceptance_is_reusable_and_independently_dispatchable():
    acceptance = workflow("windows_laptop_acceptance")
    triggers = acceptance[True]
    # A single same-run caller replaces the second completion listener.
    assert set(triggers) == {"workflow_dispatch", "workflow_call"}
    call = triggers["workflow_call"]["inputs"]
    assert {key for key, spec in call.items() if spec.get("required")} == {"installer_run_id", "ref"}
    assert acceptance["permissions"] == {"contents": "read", "actions": "read"}


def test_every_installer_trigger_calls_acceptance_after_the_windows_build():
    caller = workflow("desktop_windows_build")["jobs"]["acceptance"]
    assert caller["needs"] == "installer"
    assert "if" not in caller
    assert caller["uses"] == "./.github/workflows/windows_laptop_acceptance.yml"
    assert caller["with"]["installer_run_id"] == "${{ format('{0}', github.run_id) }}"
    assert caller["with"]["ref"] == "${{ github.sha }}"
    assert "secrets" not in caller


@pytest.mark.parametrize(("event", "ref"), [
    ("schedule", "refs/heads/main"), ("push", "refs/tags/v0.1.11"),
])
def test_automatic_acceptance_uses_the_reviewed_script_without_dispatch_inputs(event, ref):
    installer = workflow("desktop_windows_build")
    assert trigger(installer[True], event, ref) == "yes"
    inputs = installer["jobs"]["acceptance"]["with"]
    cassette_expr = inputs["model_cassette"].removeprefix("${{").removesuffix("}}").strip()
    guarded, fallback = cassette_expr.split(" || ", 1)
    condition, quoted_path = guarded.split(" && ", 1)
    assert fallback == "inputs.model_cassette || ''"
    assert guard(condition, event, ref) and guard(inputs["synthetic_source"], event, ref)
    assert not guard(condition, "workflow_dispatch", ref)
    assert not guard(inputs["synthetic_source"], "workflow_dispatch", ref)
    path = quoted_path.strip("'")
    assert path == "tests/fixtures/desktop_m1/scripted_cassette.json"
    assert (ROOT / path).is_file()
    called = workflow("windows_laptop_acceptance")
    assert called[True]["workflow_call"]["inputs"]["synthetic_source"] == {"type": "boolean", "default": False}
    step = next(s for s in called["jobs"]["acceptance"]["steps"] if "--desktop-first-result" in s.get("run", ""))
    assert step["env"]["MODEL_CASSETTE_PATH"] == "${{ inputs.model_cassette }}"
    assert step["env"]["SYNTHETIC_SOURCE"] == "${{ inputs.synthetic_source }}"
    assert "@('--model-cassette', $env:MODEL_CASSETTE_PATH)" in step["run"]
    assert "$replayArgs += '--synthetic-source'" in step["run"] and "exit $result" in step["run"]


def test_acceptance_downloads_the_completed_runs_artifact_and_matching_sources():
    job = workflow("windows_laptop_acceptance")["jobs"]["acceptance"]
    steps = job["steps"]
    checkout = next(s for s in steps if s.get("uses", "").startswith("actions/checkout@"))
    assert checkout["with"]["ref"] == "${{ inputs.ref || github.sha }}"
    download = next(s for s in steps if s.get("uses", "").startswith("actions/download-artifact@"))
    assert download["with"]["name"] == "EasyICU-windows-x64"
    assert download["with"]["run-id"] == "${{ inputs.installer_run_id }}"
    assert download["with"]["github-token"] == "${{ github.token }}"
    assert download["if"] == "inputs.installer_run_id != ''"
    build = next(s for s in steps if s.get("name") == "Build the candidate desktop installer")
    assert build["if"] == "inputs.installer_run_id == ''"
    runtime = next(s for s in steps if "--runtime-only" in s.get("run", ""))
    assert runtime["if"] == download["if"]
    install = next(s for s in steps if s.get("name") == "Install and run desktop first-result acceptance")
    assert "verify_desktop_artifact.py windows" in install["run"]
    # The driver runs the app's owners in-process, in the frozen app's UTF-8 mode.
    assert "& $runtime -I -X utf8 tools/windows_laptop_acceptance.py" in install["run"]
    assert "--source-commit" in install["run"]
    assert install["env"]["SOURCE_COMMIT"] == "${{ steps.candidate.outputs.sha }}"
    candidate = next(s for s in steps if s.get("id") == "candidate")
    assert "$sha = git rev-parse HEAD" in candidate["run"]
    assert install["env"]["MEMORY_PRESSURE_GB"] == "${{ inputs.memory_pressure_gb }}"
    assert job["env"]["EASYICU_DISABLE_PROVIDER_ENV_FILE"] == "1"
    assert "secrets." not in json.dumps(job)


def test_release_is_tag_push_only_draft_and_uses_the_smoked_installers():
    build = workflow("desktop_windows_build")
    release = build["jobs"]["release"]
    assert release["needs"] == ["installer", "macos"]
    assert release["if"] == "github.event_name == 'push' && startsWith(github.ref, 'refs/tags/v')"
    assert release["permissions"] == {"contents": "write"}
    assert build["permissions"] == {"contents": "read"}
    steps = release["steps"]
    downloads = [s for s in steps if s.get("uses", "").startswith("actions/download-artifact@")]
    assert [d["with"]["name"] for d in downloads] == ["EasyICU-windows-x64", "EasyICU-macos-arm64"]
    for download in downloads:
        assert "run-id" not in download["with"]  # This exact tag build, never a latest-branch lookup.
    create = next(s for s in steps if "gh release create" in s.get("run", ""))
    assert create["env"]["GH_TOKEN"] == "${{ github.token }}"
    assert create["env"]["RELEASE_TAG"] == "${{ github.ref_name }}"
    for flag in ("--draft", "--verify-tag", "--generate-notes"):
        assert flag in create["run"]
    # --verify-tag already pins the release to the pushed tag; --target made the job fail with HTTP 403 (S3089).
    assert "--target" not in create["run"]
    assert '"$installer" "$dmg" "$releaseDir\\SHA256SUMS.txt"' in create["run"]
    for platform in ("windows", "macos"):
        assert f"verify_desktop_artifact.py {platform}" in create["run"]
    assert create["run"].count('--source-commit "$env:GITHUB_SHA"') == 2
    # A 0.x preview is labelled Pre-release and never becomes Latest.
    assert "if ($env:RELEASE_TAG -like 'v0.*') { $stage = @('--prerelease') }" in create["run"]
    assert "build_windows.py" not in json.dumps(release)
    assert "build_macos.py" not in json.dumps(release)
    assert set(re.findall(r"secrets\.(\w+)", json.dumps(build))) == {"TAURI_SIGNING_PRIVATE_KEY"}
    assert "secrets." not in json.dumps(release)
    assert "pages" not in json.dumps(build).lower()
    for job in ("installer", "macos"):
        # There is no code-signing step or credentials path in the unsigned build; the only signing-related
        # step is the updater-artifact switch, which runs only when the updater key secret is configured (X36).
        assert all(
            "signing" not in step.get("name", "").lower() or "updater artifacts" in step.get("name", "").lower()
            for step in build["jobs"][job]["steps"]
        )


def test_macos_dmg_is_smoked_from_the_installed_app_before_it_is_retained():
    build = workflow("desktop_windows_build")
    job = build["jobs"]["macos"]
    assert job["runs-on"] == "macos-15"
    steps = job["steps"]
    names = [step.get("name", "") for step in steps]
    smoke = next(step for step in steps if "smoke_macos.py" in step.get("run", ""))
    assert "python -I desktop/scripts/smoke_macos.py --dmg" in smoke["run"]
    assert "EasyICU 临床 profile" in smoke["run"]
    artifact = next(step for step in steps if step.get("with", {}).get("name") == "EasyICU-macos-arm64")
    assert artifact.get("if", "success()") == "success()"
    assert "dmg/*.dmg" in artifact["with"]["path"] and "build-inputs.json" in artifact["with"]["path"]
    assert names.index(smoke["name"]) < names.index(artifact["name"])
    assert any("build_macos.py" in step.get("run", "") for step in steps)
    # A newer dev9 push cancels an unfinished branch build; tag builds always finish.


def test_ci_has_a_nightly_exhaustive_run():
    ci = workflow("ci")
    assert ci[True]["schedule"] == [{"cron": "17 19 * * *"}]
    assert ci["run-name"] == (
        "CI · ${{ github.event_name == 'workflow_dispatch' && inputs.checkpoint_reason || github.event_name }}"
        " · ${{ github.ref_name }}"
    )


@pytest.mark.parametrize(("case", "matrix"), enumerate((
    "3.11×5", "3.11×5", "3.11×5", "3.11/3.12×5", "3.11/3.12×5", "3.11/3.12×5",
)))
def test_ci_keeps_five_shards_and_adds_python312_only_for_exhaustive_events(case, matrix):
    job = workflow("ci")["jobs"]["test"]
    assert cell(job, "run", *CASES[case]) == f"run:{matrix}"


@pytest.mark.parametrize("job", ("figure2-history", "figure2-sealed-v4"))
def test_figure2_replays_only_run_on_exhaustive_events(job):
    condition = workflow("ci")["jobs"][job].get("if", "1")
    assert [guard(condition, *case) for case in CASES] == [False, False, False, True, True, True]


@pytest.mark.parametrize(("job", "lock"), (
    ("installer", "requirements-windows-x64-py311.lock"),
    ("macos", "requirements-macos-arm64-py311.lock"),
))
def test_desktop_caches_use_the_platform_locks_and_exclude_first_party_rust_outputs(job, lock):
    steps = workflow("desktop_windows_build")["jobs"][job]["steps"]
    actions = {step["uses"].split("@")[0]: step for step in steps if "uses" in step}
    python = actions["actions/setup-python"]["with"]
    node = actions["actions/setup-node"]["with"]
    rust = actions["Swatinem/rust-cache"]
    assert (python["cache"], python["cache-dependency-path"]) == ("pip", f"desktop/{lock}")
    assert (node["cache"], node["cache-dependency-path"]) == ("npm", "desktop/package-lock.json")
    assert re.fullmatch(r"Swatinem/rust-cache@[a-f0-9]{40}", rust["uses"])
    assert rust["with"] == {
        "workspaces": "desktop/src-tauri -> ${{ steps.cargo-target.outputs.path }}",
        "cache-workspace-crates": False,
        "cache-bin": False,
    }
    target = next(step for step in steps if step.get("id") == "cargo-target")
    assert '.relative("desktop/src-tauri", process.env.CARGO_TARGET_DIR)' in target["run"]


@pytest.mark.parametrize("name", (
    "ci", "desktop_windows_build", "frontend_contracts_ci",
    "pi_workspace_security_ci", "research_runner_image_ci",
))
def test_superseded_branch_runs_cancel_and_tag_runs_get_their_own_group(name):
    concurrency = workflow(name)["concurrency"]
    assert concurrency["cancel-in-progress"] == "${{ !startsWith(github.ref, 'refs/tags/') }}"
    assert concurrency["group"] == (
        "${{ github.workflow }}-${{ github.event_name }}-"
        "${{ startsWith(github.ref, 'refs/tags/') && github.run_id || github.ref }}"
    )
