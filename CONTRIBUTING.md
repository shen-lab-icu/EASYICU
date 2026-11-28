# Contributing to EasyICU

Thanks for helping improve EasyICU. This repository supports both research-facing features and reusable open-source infrastructure, so we aim to keep changes reviewable and reproducible.

## Local setup

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -e ".[dev,webapp]"
```

## Before opening a pull request

1. Run the task-scope guard described below and retain its `scope_sha256` in
   the pull-request evidence.
2. Run `pytest -q` for the default fast gate (`pytest.ini` skips `slow` by default).
   Before any freeze/release, run the full suite unfiltered with `pytest -q -m ''`.
3. Update `README.md` / `README_zh.md` if user-facing behavior changed.
4. Keep AI-related changes explicitly advisory and human-confirmed in both code and docs.
5. Prefer small, reviewable patches over broad unrelated refactors.
6. Complete the repository pull request template, including the exact focused
   test commands, evidence class, claim ceiling, and deliberately excluded scope.
7. For a release candidate, complete [`docs/release_checklist.md`](docs/release_checklist.md)
   against the exact candidate commit. A checklist without linked evidence is
   not a passed gate.

## Concurrent work and commit scope

Concurrent agents or developer sessions stay in the canonical checkout and
work serially by default; a new task does not authorize a new branch or
worktree (see AGENTS.md). A dedicated linked worktree per task is allowed only
as an explicitly approved exception.
Record the full starting HEAD before editing, stage only the task-owned files,
then run the repository guard immediately before every commit:

```bash
python tools/verify_git_task_scope.py \
  --base-head <40-character-starting-head> \
  --allow path/to/owned_file.py \
  --allow tests/test_owned_contract.py
```

The canonical checkout is accepted by default, as required by AGENTS.md. The
command fails closed when HEAD moved, no changes are staged, an unmerged path
exists, or any staged, unstaged, or untracked path falls outside the exact
allowlist. For an explicitly approved linked-worktree task, pass
`--require-linked-worktree`. Paste the passing JSON receipt or at least its
`scope_sha256` into the pull request.

## Pull request guidance

- Explain the user-facing motivation for the change.
- Call out any database-specific assumptions or limitations.
- Request an independent reviewer before merge and require the repository's
  checks to pass on the exact pull-request HEAD.
- The maintained Web UI is the native FastAPI app. The legacy Streamlit package was removed from the active package boundary; recover it from git history only for archive forensics.
- Mention any follow-up work that remains intentionally out of scope.

## Risk-based independent review

The change author cannot satisfy an independent-review requirement. Before
merge, name and obtain approval from the relevant domain reviewer when a change
affects:

- clinical definitions, thresholds, units, missingness, or treatment semantics:
  an ICU clinician;
- database mappings, extraction, transformation, or temporal alignment: an ICU
  database engineer or epidemiologic data reviewer;
- statistical methods or manuscript-facing results: a methods reviewer;
- credentials, process isolation, filesystem access, network access, or hostile
  input handling: a security reviewer.

Until repository-valid domain handles are registered in `CODEOWNERS`, record
the reviewer explicitly in the pull request. Do not invent a team handle or use
the PR author as the only domain reviewer.

Report suspected vulnerabilities through [`SECURITY.md`](SECURITY.md), using
synthetic fixtures and redacted logs only.

## Concept definitions

Follow the [concept definition change process](docs/DEFINITION_CHANGE_PROCESS.md)
for versioning, review, and changes to defaults.

## Data flow

See [Data flow](docs/DATA_FLOW.md).
