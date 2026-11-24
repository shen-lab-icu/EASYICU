STATUS: DONE

## Owners and changes

- Base `reporting/manuscript_method_facts.py:70` projected the context’s source and a materialization digest. Base `authority/provenance.py:465` registered extraction metadata without software or release identity. Paths here are relative to `src/easyicu/research_agent/` unless shown in full.
- Version and source commit use imported-code identity in `src/easyicu/code_identity.py:190`. The build stamp comes from `setup.py:37` and is read at `src/easyicu/code_identity.py:146`.
- The image comes from `execution/runner.py:2346` and its validated bundle at `execution/runner.py:2616`. The kernel probe is at `execution/kernel_identity.py:349`. `src/easyicu/webserver/execution_retry.py:79` inspects a candidate for retry. `pipeline.py:3344` passes the already validated bundle to provenance registration.
- Database release comes from the selected registration in `src/easyicu/webserver/sources.py:165` and its frozen launch projection in `research_context/export_selection.py:103` and `research_context/builder.py:1155`.
- `authority/provenance.py:435` adds sibling `easyicu.run-reproducibility/1`. It records version, commit, source-tree modification status, immutable image ID, and database release, with typed unavailability reasons and digests binding the context and data provenance. Existing data-provenance v1/v2 bytes retain their schema. The writer freezes the sibling once and reuses it on retry.
- `reporting/manuscript_method_facts.py:97` projects the verified values. `reporting/manuscript_post.py:1427` requires exact cited Software lines in STRICT mode. Full identifiers stay in evidence. Methods prints abbreviated commit and image IDs, with the image scoped to initialization. The materialization digest stays in the audit record when a version or commit is available.
- `tools/replay_manuscript_gates.py:145` admits the new metadata-only evidence. The kernel manifest is identical at 578 members.

## Tests and mutations

Used `~/easyicu_dev9/venv311/bin/python -m pytest -q -p no:cacheprovider --tb=line --basetemp="$TMPDIR/bt_<n>" <file>` with the requested `PYTHONPATH` and one file per invocation. Module graph used `-m ""`. The new `test_c150_run_reproducibility.py` failed at the base and passed with the change. Adjacent reporting, provenance, replay, session-resume, governance, dependency-direction and kernel tests passed. Ruff passed on the touched Python files. Per-file commands and statuses are in `$TMPDIR/c150-checks.sh` and `$TMPDIR/c150-checks/`.

- `test_c145_reader_contract.py`, `test_manuscript_method_facts.py`, `test_run_data_provenance.py`, `test_data_provenance.py`, `test_r13_code_identity_provenance.py`, and replay owner tests passed. The offline snapshot retained the synthetic reproducibility fields.
- `test_static_architecture_policy.py`, `test_research_agent_module_graph.py`, `test_repository_hygiene.py`, `test_arch_measure.py`, `test_package_dependency_directions.py`, and `test_execution_kernel_identity.py` passed.
- `test_pipeline_authority_regressions.py` and `test_pipeline.py::test_pipeline_end_to_end_synthetic_cohort` passed. The latter used `-m ""`.

| Synthetic test | Assertion that failed with the scratch mutation |
| --- | --- |
| `test_new_run_registers_and_binds_software_and_release` | With the exact cited-line check removed, altering the image failed to raise the expected error at line 117. |
| `test_missing_release_uses_source_reason_and_no_inferred_value` | Without the source-specific reason branch, the typed reason assertion failed at line 125. |
| `test_legacy_v2_text_is_preserved_and_version_supersedes_the_digest` | Without digest suppression when software identity is known, the digest-absence assertion failed at line 156. |
| `test_wrong_provenance_binding_cannot_release_host_facts` | Without the data-provenance digest check, the no-release assertion failed at line 180. |
| `test_retry_preserves_the_original_host_identity` | Without reuse of the frozen identity, rerunning code-identity capture triggered the assertion at line 186. |

## Synthetic Software excerpt

Before, legacy v2. “The registered database was MIMIC-IV (release unrecorded). The cohort materialization implementation is identified by the digest recorded in the run data provenance [synthetic identifier].”

After. “The registered database was MIMIC-IV (release not recorded by the source). The EasyICU version was 0.8.7. The EasyICU source commit was [synthetic identifier] (abbreviated). The validated analysis runner image ID at run initialization was [synthetic identifier] (abbreviated).”

## Offline replay

Ran `tools/replay_manuscript_gates.py --explain` from the frozen base and `tools/calibrate_manuscript_replay.py --explain --compare` with `--corpus artifacts/corpus/corpus.json` and the supplied `--proof-root`. The calibrated baseline matched the frozen base. Rounded coverage was 20 of 80 manifest entries. Replay covers the archives resolvable by the corpus attribution rules.

| Replay check | Base → current | Per-record increases |
| --- | --- | --- |
| Blocked | 20 → 20 | None newly blocked |
| Passed or draft with open items | Suppressed → suppressed | No delivery transitions |
| `MANUSCRIPT_REGISTERED_LABEL_LEAK` | Suppressed → suppressed | None |
| `MANUSCRIPT_PRIMARY_RESULT_COVERAGE_INCOMPLETE` | Suppressed → suppressed | None |
| `MANUSCRIPT_UNVERIFIED_EVIDENCE` | Suppressed → suppressed | None |
| `MANUSCRIPT_METHOD_RECORD_CONTRADICTION` | Suppressed → suppressed | None |

Per-record outcomes and gate counts are in `$TMPDIR/c150-replay-per-record.json`. LLM-required replays were counted as replay limits. The full segmented suite is a merge-batch check.
