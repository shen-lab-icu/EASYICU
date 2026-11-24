STATUS: DONE

## Delivered reader defects

| Defect | Owner, cause, and fix |
| --- | --- |
| Calibration interpretation | `reporting/prediction_report_facts.py:275` used the sign of the displayed slope deviation and the intercept. The host and `audits/manuscript_claims.py:739` now use the same direction rule. The audit rejects contrary prose tied to a verified metric citation or numeric footnote. The same host output describes ranking via AUROC and prediction error via the Brier score. |
| Unnamed robustness row | `execution/runners/robustness_figure_executor.py:761` sent shaped specification IDs to the generic missing-label projector. The table renderer uses the source row's registered sensitivity axis when the supplied display label resolves to a placeholder. |
| Duplicate calibration | `reporting/prediction_report_facts.py:435`, `:503` and `:540` projected primary and downstream copies independently. The secondary projection omits each matching displayed value when input lineage establishes the same evaluation. Distinct displayed values and their numeric authority remain available. |
| Missing estimator | `reporting/prediction_manuscript_methods.py:340` projected design, split and preparation while omitting the fitted estimator recorded at `execution/runners/prediction_model_executor.py:818`. Statistical analysis now names the estimator from the verified performance table. |
| Repeated Background and bare figure callout | The reader removed repeated Conclusions while `reporting/manuscript_quality.py:358` generated bare callouts. `reporting/manuscript_surface.py:761` and `:789` remove verbatim Background/Introduction overlap and attach a standalone Results reference to its preceding prose. `reporting/latex.py:379` applies the projections to the delivered PDF. |
| Descriptive-only continuous outcome | `reporting/descriptive_report_facts.py:1776` only projected ordered-group summaries. It now carries the estimate registered at `execution/runners/ordered_stratified_executor.py:649` as an unadjusted trend effect and its meaning. `reporting/write_phase.py:2885` places the verified fact before binding. |
| Prediction figure window | `reporting/manuscript_figures.py:368` and `:397` add a qualified endpoint to prediction captions when the registered clinical label or its named derivation window supplies it. The delivered PDF uses that caption. |

The calibration tolerance is an absolute deviation of **0.01**, inclusive, from slope **1** or intercept **0** (`audits/manuscript_claims.py:51`). Slope **1.002** and intercept **−0.002** are close to ideal. Slope **0.80** is below ideal, consistent with overfitting. Slope **1.25** is above ideal. Intercepts **−0.20** and **0.20** are below and above zero respectively. These are wording thresholds. `reporting/manuscript_quality.py:2139` cuts truncation excerpts at a word boundary so a clipped decimal cannot appear to be a new number.

## Tests and mutation proof

Used the requested venv and worktree PYTHONPATH. Each file ran separately with `python -m pytest FILE -q --tb=line --basetemp="$TMPDIR/bt_c144_NAME"`. Module graph also used `-m ""`. Every case in `tests/research_agent/reporting/test_c144_reader_calibration.py` failed on the base source and passed with the fix. Base and final evidence are in private scratch `c144_final_base.log`, `c144_dedup_base.log` and `c144_done.log`.

| New case | Guard removed in scratch and failed check |
| --- | --- |
| Calibration PDF, near | Removed calibration interpretation projection or the tolerance. Expected close-to-ideal wording failed. |
| Calibration PDF, below | Removed interpretation projection or the below-slope overfitting clause. Expected below-ideal wording with the overfitting qualification failed. Restoring the old excerpt slice also blocked this PDF. |
| Calibration PDF, above | Removed interpretation projection. Expected above-ideal wording failed. |
| Contradictory Writer direction | Removed the registered direction audit. The strict-bound contrary slope produced no error finding. |
| Executed estimator | Removed estimator projection. The Methods name assertion failed. |
| Shared calibration | Removed shared-evaluation suppression. The one-slope-occurrence assertion failed. |
| Bare figure reference | Removed callout integration. The parenthetical Results-reference assertion failed. |
| Background repeat | Removed Background deduplication. The single-occurrence assertion failed. |
| Endpoint window | Removed caption qualification. The full endpoint-window assertion failed. |
| Robustness label | Removed the registered-axis fallback. The missing-data specification assertion failed. |
| Continuous effect | Removed trend fact projection. The registered effect-size assertion failed. |

Owner and adjacent pytest outcomes are listed per file in private scratch `c144_validation.tsv`. Static architecture, module graph, repository hygiene, architecture measure, package dependency directions, kernel identity and `ruff check --no-cache` passed. The full segmented suite remains a merge-batch check.

## Offline replays

| Replay | Outcome |
| --- | --- |
| Archived E3 | The available reader stage removed Background overlap, integrated the figure reference, and projected the registered continuous trend effect. The archived robustness label is embedded in the saved figure. The new label is verified through the delivered synthetic PDF. |
| Archived M2 | The saved contradictory direction was rejected and the host projection rendered close-to-ideal wording. The available stages removed duplicate calibration metrics, supplied the estimator and qualified prediction captions, and integrated the figure reference. |
| Archive delivery gates | `tools/replay_manuscript_gates.py --explain --compare` still encountered missing protected cohort proofs and archived numeric provenance findings. Full archived PDF regeneration remains unverified. |
| S2023 corpus83 | Direct before/after replay and `tools/calibrate_manuscript_replay.py --explain --compare` completed using the supplied proof root. About 20 records resolved and all were already blocked at base. There were no newly blocked, newly delivered or newly watermarked records. The private `c144-replay/corpus_delivery_metrics.tsv` records each outcome and the counts for `MANUSCRIPT_REGISTERED_LABEL_LEAK`, `MANUSCRIPT_PRIMARY_RESULT_COVERAGE_INCOMPLETE`, `MANUSCRIPT_UNVERIFIED_EVIDENCE` and `MANUSCRIPT_METHOD_RECORD_CONTRADICTION`. No tracked count rose. |

The calibrated replay used private source snapshots of producing tips in place of additional Git worktrees. Exact replay coverage and typed diagnostics are in private scratch `c144-replay/replay_summary.json` and `calibrated.json`.
