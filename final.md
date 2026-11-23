STATUS: STOP archived manuscript inputs unavailable for complete corpus replay

## Changes

- `administrative_authority.py`, `replication/envelope.py`, `manuscript_sections.py`, and `write_phase.py` put the execution roster in the host-owned Use of AI tools declaration. Recorded display names are preferred and plain identifiers are the fallback. The bound manuscript retains the declaration and its document digest.
- `manuscript_surface.py`, `manuscript_provenance.py`, and `screens-agent-report-reader.js` keep draft instructions in a dedicated appendix. The reviewed bound Markdown already had separate draft and audit headings. The browser projection had flattened appendix entries into ordinary paragraphs. The reader drops stray registered editorial entries and the PDF source retains the appendix list.
- `manuscript_labels.py` preserves an existing qualifier during registered label expansion. `manuscript_surface.py` collapses adjacent repeated qualifiers in reader prose, including across a soft wrap.
- `manuscript_method_facts.py` raises a Methods editorial item for unresolved categorical levels even when a Table 1 variable has a general description. Existing registered descriptions remain bound.
- `tools/replay_manuscript_gates.py` recognizes the host declaration during numeric replay and retains the historical parser when calibrating against producing tips. Kernel membership and sealed paths were preserved. The two constrained writer functions did not grow.

## Tests and mutation proof

All new Python and browser tests failed on the base and passed on the candidate. Each scratch mutation failed at the assertion shown.

| New test | Guard removed | Failing assertion |
| --- | --- | --- |
| `test_host_model_disclosure_uses_administrative_section` | Host placement, then declaration exclusion from the scientific label audit | Dedicated heading present, then no scientific label finding for the roster |
| `test_open_items_are_a_reader_appendix` | Stray registered item filter, then structured appendix projection | Instruction absent before the appendix, then absent from ordinary prose segments |
| `test_registered_label_preserves_existing_qualifier` | Registered label expansion prefix handling | Follow-up uses a single qualifier |
| `test_reader_collapses_immediately_repeated_qualifiers` | Adjacent qualifier cleanup in the reader projection | The rendered Methods sentence has a single qualifier |
| `test_table_category_needs_definitions_even_with_a_variable_description` | Unresolved-level check in the category definition owner | A nonblocking missing-definition finding exists |
| `the article renders editorial items in a dedicated escaped list` | Browser handling of the appendix block | Instruction appears in a dedicated, escaped list |

Python commands used the unit venv and `PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD`. Scratch mutation commands selected the individual test by node ID. The base and mutation logs are in the private directory.

```sh
"$HOME/easyicu_dev9/venv311/bin/python" -m pytest tests/research_agent/reporting/test_c110_reader_disclosures.py --basetemp="$TMPDIR/bt_11038" -q --tb=short
"$HOME/easyicu_dev9/venv311/bin/python" -m pytest tests/research_agent/reporting/test_replay_protected_cohort_proofs.py --basetemp="$TMPDIR/bt_11037" -q --tb=short
node --test tests/js/c110_manuscript_editorial_appendix.test.js
"$HOME/easyicu_dev9/venv311/bin/python" -m pytest "$file" --basetemp="$TMPDIR/bt_adj_$index" -q --tb=no
node --test "$spec"
node tests/js/agent_render_security.test.js src/easyicu/webserver/static/js/screens-agent-render.js
```

Adjacent results are listed per file in the private `adjacent_final.tsv`. The historical replay calibration passed after the compatibility fix. The only final adjacent failure, `test_every_writer_section_states_the_analyzed_population`, reproduced on the base with the same missing Writer prompt phrase, “around the ANALYZED POPULATION above”. It is absent from `KNOWN_FAILURES.md`. The unit did not run the full segmented suite. The reviewed archive's Markdown and LaTeX source checks passed.

## Offline corpus replay

The manifest was checked in full. Run attribution and the alternate manifest could not resolve the entries marked `other_run_not_found` or `unknown_run_attribution_uncertain`. Their count rounds to 10. All attributable archives were replayed offline with `tools/replay_manuscript_gates.py --corpus "$private/corpus_full_available.json" --scratch "$scratch" --output "$json"`, then compared with `tools/replay_gate_code_diff.py --replay "$base" base "$base_json" --replay "$candidate" C110 "$candidate_json"`.

| Offline replay | Base | Candidate | Change |
| --- | --- | --- | --- |
| Archives replayed | 70 | 70 | Same archives |
| Delivered, including watermarked drafts | suppressed | suppressed | Unchanged |
| Blocked | 70 | 70 | Unchanged |
| Newly blocked manuscripts | | | None |
| Newly appearing integrity codes | | | None |

Counts are rounded or suppressed. The gate-code comparison had no changed rows. Product commit `9840809ecb0`.
