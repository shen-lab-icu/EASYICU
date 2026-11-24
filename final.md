STATUS: DONE

## Root cause and plan authority

- DE1 registered the adjusted association as **primary**, as recorded in `approved_executable_plan_revision_2.json:516`. The signed landmark step calls the adjusted runner (`execution/runners/landmark_categorical_association_executor.py:368` at base).
- The base fitter raised on a non-converged fit (`execution/runners/adjusted_association_executor.py:799`). The host wrote `deterministic_standard_blocked` (`execution/phase.py:5223`). Readiness counted the failed step (`reporting/readiness.py:512`, `:539`), producing the stop recorded in `run_status.json:6`.

## Changes

- `contracts/{association_execution,dependence,model_terms,declared_product}.py`, `execution/runners/{adjusted_association,landmark_categorical_association}_executor.py` and `methods/ordered_trends.py` carry typed non-estimability for separation, nonconvergence, insufficient event support and singular cluster covariance. The diagnostic receipt contains the fit-support information. Separation is checked on the realized design even when the optimizer returns a finite fit. Event support uses the smaller outcome class and the realized parameter count (`execution/runners/adjusted_association_executor.py:733`).
- An approved optional-covariate roster permits one reduced logistic fit on the same rows. The receipt labels that estimate as a sensitivity result. The original model retains its non-estimable disposition. For imputed analyses, the owner records that disposition with its fit diagnostics.
- `gates/{contract,step_contract}.py` and `execution/{candidate_loop,final_validation,phase,phase_support,run_coordination}.py` validate the host result and defer its dependent steps. The completion gate credits only verified model dispositions and linked dependency skips (`reporting/completion.py:483`, `reporting/readiness.py:467`).
- `reporting/{completion,readiness,manuscript_answer_coverage,manuscript_draft_delivery,manuscript_finding_classes,manuscript_surface,write_phase}.py` carries reasons into Results and Limitations. A missing registered primary yields `primary_adjusted_model_not_estimable` and a watermarked `draft_with_open_items` when the rest passes. Strict numeric and evidence checks still apply.

## Tests and mutation proof

- Each pytest command selected one file and used `--basetemp="$TMPDIR/bt_*"` with the specified interpreter and PYTHONPATH. The module graph ran with `-m ""`.
- `tests/research_agent/core/test_adjusted_model_non_estimability.py`: all cases failed against the isolated base and passed on the branch. The base separated scaffold raised `AdjustedAssociationError`, the other new paths lacked the typed runner or fallback schema.
- Adjacent files: 432 selected files finished with no unresolved failures. The figure-credit, reader-label, and clustered imputation compatibility regressions were corrected. A transient causal-delivery collection error cleared on base and branch reruns. The per-file results are in private `$TMPDIR/c131-replay/adjacent-final.tsv`.
- Governance passed for `test_static_architecture_policy.py`, `test_research_agent_module_graph.py`, `test_repository_hygiene.py`, and `test_arch_measure.py`.
- `test_package_dependency_directions.py`, `test_execution_kernel_identity.py`, and `ruff check --no-cache` on touched Python files passed. Kernel membership stayed 578 with the same paths. The protected write-stage functions kept their base lengths.

| Synthetic case | Removed or changed guard in a scratch copy | Failing assertion or error |
|---|---|---|
| Separated secondary | Exact host-result admission | No contract errors |
| Separated secondary | Completion credit for linked skips | `gate["execution_complete"]` |
| Separated secondary | Queue deferral and, separately, session deferral | Independent tail visited and, separately, session completed |
| Sparse primary | Typed open-item feedback | Expected primary open-item code |
| Allowed reduced fit | Approved fallback dispatch and, separately, diagnostic-only value shape | Repair exists and, separately, the primary-effect reader returns no estimate |
| Well-conditioned | Return of an estimable fit | `primary_estimate` remains present |
| Quasi-separation | Design feasibility check for an apparently converged fit | `estimable is False` failed because the field was absent |
| Nonconvergence | Known optimizer-failure classification | Runner raised before returning the typed reason |
| Singular cluster covariance | Cluster-support and rank checks | Runner raised before returning the typed reason |

## Offline replay

- Ran `tools/replay_manuscript_gates.py` and `tools/calibrate_manuscript_replay.py` with `--corpus artifacts/corpus/corpus.json --proof-root "$PROOFS" --scratch "$TMPDIR/c131-replay" --explain` and compared each result against its own base replay via `--compare`.
- The corpus has 83 attribution records. Replay matched 17 saved pipeline runs and resolved 17 dispositions. `replay_llm_call_required` is a replay limit. This unit exercised the failure path with synthetic data and reviewed the saved DE1 plan. A fresh DE1 execution was outside the permitted data access.
- Newly blocked 0, newly delivered 0. Passed and watermarked draft deliveries totaled 0 at base and 0 on the branch. All record dispositions and blocking reasons stayed the same. No tracked integrity-code count rose for any record.
- Per-record counts for the four tracked integrity codes are in private `$TMPDIR/c131-replay/comparison-calibrated.json`. Totals are shown below.

| Tracked code | Base → branch |
|---|---|
| `MANUSCRIPT_REGISTERED_LABEL_LEAK` | 8 → 8 |
| `MANUSCRIPT_PRIMARY_RESULT_COVERAGE_INCOMPLETE` | 5 → 5 |
| `MANUSCRIPT_UNVERIFIED_EVIDENCE` | 3 → 3 |
| `MANUSCRIPT_METHOD_RECORD_CONTRADICTION` | 0 → 0 |

The full segmented merge suite is the batch gate. This unit ran the required governance and adjacent tests within its allowed scope.
