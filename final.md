STATUS: DONE

## Trace and fix

- `plan_revision_intent.py:83` parses the live card response and `plan_decisions.py:5598` recovers a stored confirmation. `agent_pipeline_runs.py:6336` carries both into the revision. The choice reaches the acquisition roster at `agent_pipeline_runs.py:7834` and the question-review declarations at `agent_pipeline_runs.py:9338`. At base, `src/easyicu/webserver/scientific_runtime_projection.py:2341` sealed an empty alternate roster and `src/easyicu/research_agent/authority/current_case_scientific_runtime.py:1852` bound only the primary inputs. This left the owner check at `src/easyicu/research_agent/planning/question_requirements.py:2457` without a model for the additional exposure.
- `agent_pipeline_runs.py:9137` supplies the saved decision and acquisition column mapping to `scientific_runtime_projection.py:2172`. `current_case_scientific_runtime.py:1854` registers a required model step for each additional exposure, carrying the primary endpoint, landmark, adjustment roster and dependence. `schema.py:2174` admits its typed obligation on rehydration. `landmark_spline_executor.py:153` executes the existing spline suite for each exposure, with exposure-qualified product keys for the additional models. The primary keeps its canonical product keys. The saved `primary_and_secondary` choice registers the additional fit as a sensitivity owner.
- The targeted change in `plan_decisions.py:5331` uses the metadata check in `research_launch_scientific.py:1537` to show a typed source limitation on the card and withhold the affected options. The confirmation endpoint checks the same card at `plan_decisions.py:5477`.

## Archived planning replay

| Replay | Result |
| --- | --- |
| M1 RC3m, final saved choice | Both selected exposures have executable owners. The restored association is covered, all other stated requirements retain their valid dispositions, and repair clears. |
| M1 RC3m, earlier saved choice | Both exposure owners are found. This draft still stops on independently uncovered complete-case clauses. |
| E1 RC3m | Revised clauses covered and repair clears. |
| DE1 RC3m | Scientific and delivery clauses covered and repair clears. |
| M3 RC3m, confirmed | Whole question restored as covered and repair clears. |

Extended C147's offline tooling to rebuild the signed projection from archived context metadata and replay the saved choice. The replay uses an empty schema fixture. Estimation and failure behavior were exercised with synthetic data. [Planning replay summary](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_155/planning-summary.json) · [Offline reproducer](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_155/replay_planning.py)

## Verification

The new `tests/webserver/test_s732c155_separate_landmark_exposure_owners.py` failed first on the isolated base and passed with the fix. The base could neither receive the typed decision in the projection nor emit the card limitation. [Failing-first results](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_155/failing-first.tsv)

| Regression | Scratch mutation and failing assertion |
| --- | --- |
| Separate model and restored association | Disable generation of the signed exposure steps. The primary and secondary role roster assertion fails. |
| Primary only | Remove the only-primary exclusion. The equality assertion against the original single-exposure projection fails. |
| Primary and sensitivity | Assign every extra fit to the secondary role. The sensitivity role roster assertion fails. |
| Source without the additional exposure | Disable the card's source limitation. The `exposure_arrangement_source_unavailable` assertion fails. |

[Mutation results](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_155/mutation-results.tsv)

Ran each named or adjacent file with `PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD" ~/easyicu_dev9/venv311/bin/python -m pytest -q <file> --basetemp="$TMPDIR/bt_<file>_<batch>" --tb=no -p no:cacheprovider --show-capture=no -rN`. The module graph used `-m ""`. C141, C147, C12, C130, C136, governance, dependency directions, kernel identity, and the adjacent importer sweep passed. Ruff and `git diff --check` passed. Kernel path membership matches the base. The full segmented suite remains the merge-batch gate. [Per-file results](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_155/verified-tests.tsv)

## S2023 manuscript corpus

Ran `tools/replay_manuscript_gates.py` and `tools/calibrate_manuscript_replay.py` with the copied corpus, supplied proof root, `--explain`, and `--compare` against the pre-change replay. Resolved 20 records rounded to the nearest ten. Replay coverage depends on attributable archives and usable proofs. No manuscripts were newly blocked, newly passed, newly delivered as drafts, or lost. For every replayed record, the counts of `MANUSCRIPT_REGISTERED_LABEL_LEAK`, `MANUSCRIPT_PRIMARY_RESULT_COVERAGE_INCOMPLETE`, `MANUSCRIPT_UNVERIFIED_EVIDENCE`, and `MANUSCRIPT_METHOD_RECORD_CONTRADICTION` held steady. [Replay per record](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_155/artifacts/corpus/committed-replay-per-record.json) · [Calibration per record](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_155/artifacts/corpus/committed-calibration-per-record.json)
