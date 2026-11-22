STATUS: STOP pre-existing module-graph inventory and cycle failures

| Test | Cause | Fix | Before → after |
| --- | --- | --- | --- |
| `test_post_binding_writer_recovery.py` | Fixture. The shared strict Writer scaffold printed bare variable names in its title, keywords and prose. The source context supplied distinct reader labels. | Use the fixture's display labels in `test_post_binding_writer_recovery.py` and synchronize the matching repair inputs. | `bt_1` fail → `bt_11` and `bt_31` pass |
| `test_u40_host_convergence_and_claim_feedback.py` | Interaction. Both receipts reached host convergence. Host definition refill printed the raw variable name, so the C16 reader gate rejected the converged draft with `blocking_validator:manuscript_reader_labels`. | `manuscript_labels.py` uses the registered prose-safe display label in the host definition and keeps its quoted definition verbatim. C7 delivers remaining gaps as open items in the watermarked draft. | `bt_20` fail → `bt_32` pass |
| `test_c16_reader_labels.py` | Interaction. C21's Table 1 projection assumed every descriptor supplied an optional unit. | `manuscript_tables.py` treats an absent attribute as an unspecified unit. The registered-label leak and missing-label checks both run. | `bt_30` fail → `bt_13` pass |
| `test_reporting_write_phase_boundary.py` | Interaction. The merged reader and prediction additions exceeded the existing phase and binding stage limits. | `write_phase.py` extracts registered content projection, the reader label audit and delivery preparation into helpers within the same module. | `bt_40` fail → `bt_34` pass |
| `test_reader_label_host_convergence.py` | Interaction regression using a synthetic variable and registered display label. | New test checks the host definition wording and verifies that directly exposing the key still blocks. | `bt_50` fails on host sentence → `bt_15` pass |

Every failing recovery case used the shared strict Writer fixture. The U40 receipts now record the `draft_with_open_items` outcome and retain the truncated or incomplete section as a researcher item. U40 still rejects changes to registered authority and protected unbound numerics.

### Commands and results

Every pytest row uses the guarded local interpreter, one target per command.

```sh
export PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD"
"$HOME/easyicu_dev9/venv311/bin/python" -m pytest -q -p no:cacheprovider --tb=short -r fEsx --basetemp="$TMPDIR/bt_$N" "$TARGET"
"$HOME/easyicu_dev9/venv311/bin/ruff" check src tests --no-cache
```

Reporting filenames resolve under `tests/research_agent/reporting/`.

| Basetemp suffix | Target | Result |
| --- | --- | --- |
| 1, 11, 31 | `test_post_binding_writer_recovery.py` | Fail → Pass |
| 20, 32 | `test_u40_host_convergence_and_claim_feedback.py` | Fail → Pass |
| 30, 13 | `test_c16_reader_labels.py` (before only `::test_reader_delivery_blocks_registered_keys_and_surfaces_missing_names`) | Fail → Pass |
| 40, 34 | `test_reporting_write_phase_boundary.py` (before only `::test_write_phase_keeps_stages_bounded`) | Fail → Pass |
| 50, 15 | `test_reader_label_host_convergence.py` | Fail → Pass |
| 36 | `test_manuscript_required_section_refill.py` | Pass |
| 37 | `test_required_section_open_items.py` | Pass |
| 38 | `test_u31_manuscript_host_convergence.py` | Pass |
| 39 | `test_manuscript_editorial_draft_delivery.py` | Pass |
| 41 | `test_prediction_manuscript_reporting.py` | Pass |
| 22 | `test_c16_reader_article.py` | Pass |
| 23 | `tests/research_agent/figures/test_c16_reader_figure_layout.py` | Pass |
| 24 | `test_manuscript_quality.py` | Pass |
| 25 | `test_manuscript_tables.py` | Pass |
| 46 | `test_registered_demo_manuscript_source.py` | Pass |
| 27 | `tests/research_agent/core/test_package_dependency_directions.py` | Pass |
| 48 | `tests/governance/test_research_agent_module_graph.py` (append `-m ''`) | Fails on pre-existing acyclicity and baseline assertions |

Ruff and `git diff --check` passed.

### Remaining blocker

Rebuilding the production import graph with the base versions of the edited source files gives the same snapshot as the current source. The merged base already exceeds the checked-in `module_count`, `cyclic_module_count` and `largest_scc_size` limits. The checked-in baseline remains in force. The production edits use existing modules.
