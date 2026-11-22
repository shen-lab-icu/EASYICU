STATUS: DONE

## Product changes

- `src/easyicu/research_agent/reporting/manuscript_finding_classes.py:26` classifies the required-section finding as editorial. The audit records the gap as a quality error, and draft eligibility checks evidence and numeric authority.
- `src/easyicu/research_agent/reporting/manuscript_audit_repair.py:1034` retains the registered Results and Conclusion refills. `manuscript_audit_repair.py:1417` schedules a refill for a newly exposed gap after host cleanup and checks the existing authority on rebind. `manuscript_audit_repair.py:2317` preserves blocking diagnostics when delivery fails eligibility.
- `src/easyicu/research_agent/reporting/manuscript_draft_delivery.py:141` uses the canonical section in “Section X needs researcher completion.” The digest-bound receipt and appendix both retain the typed item, including for empty sections. The existing publication path renders the watermarked draft.
- `tests/research_agent/reporting/test_required_section_open_items.py:16` covers a gap exposed after cleanup, refill before delivery, an empty section, and publication with the named item, watermark, and BibTeX.
- `tests/research_agent/reporting/test_post_binding_writer_recovery.py:398`, `test_post_binding_writer_recovery.py:461`, `test_post_binding_writer_recovery.py:553`, `test_post_binding_writer_recovery.py:595`, `test_post_binding_writer_recovery.py:738`, and `test_post_binding_writer_recovery.py:1547` supply synthetic citations and admissible prose to the recovery fixtures. The loss-guard fixtures at `test_post_binding_writer_recovery.py:831` and `test_post_binding_writer_recovery.py:881` isolate the rejection threshold. Delivery cases at `test_post_binding_writer_recovery.py:914` persist the bound manuscript so the disk check runs.

## Failing first

- The new end-to-end regression failed on the base at `manuscript_audit_repair.py:1806`. Host cleanup reached the audit, then rejected the draft containing the required-section gap. The regression passes with the refill and delivery changes.
- The added editorial-class table entry failed with the base classifier at `test_manuscript_finding_classes.py:47` and passes with the updated classifier.
- The baseline U40, U31, editorial-delivery, and post-binding recovery invocations failed. The baseline required-section and finding-class files passed.

## Assertion edits

Paths in this table are relative to `tests/research_agent/reporting/`.

| Location | Updated expectation |
|---|---|
| `test_manuscript_finding_classes.py:36` | Add the required-section code to the known editorial table. |
| `test_manuscript_required_section_refill.py:296` | Audit still reports every incomplete section, including Results. The code class is editorial. |
| `test_manuscript_required_section_refill.py:301` | Missing refill sources leave named Results and Conclusion open items in the delivered draft. The separate assertion checks rejection of unregistered numbers. |
| `test_post_binding_writer_recovery.py:480` | Exhausted reinsertion delivers a clean draft with a typed Results open item. Check rejected attempts, budget, removal history, and exact persisted binding. |
| `test_post_binding_writer_recovery.py:522` | Shared structural and numeric repair budget ends in a clean draft when the original binding is safe. Check each attempt’s disposition and absence of the rejected number. |
| `test_post_binding_writer_recovery.py:1027` and `test_post_binding_writer_recovery.py:1069` | Include the required Results floor in the exact audit-code lists. |
| `test_post_binding_writer_recovery.py:1117` | A persisted clean draft with an unresolved Results gap is delivered after bounded repair. The receipt retains both Results findings. |
| `test_post_binding_writer_recovery.py:1131` | Authority mutation on rebind has a rejected receipt and a typed authority stop. The authority gate blocks publication. |
| `test_post_binding_writer_recovery.py:1260` | Deliver the original clean draft while keeping typed findings from incomplete repair responses in rejected attempt history. |

## Verification

Each pytest command used one file from `tests/research_agent/reporting/`.

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD" \
  ~/easyicu_dev9/venv311/bin/python -m pytest "tests/research_agent/reporting/$file" \
  -q -p no:cacheprovider --basetemp="$TMPDIR/$base" --tb=line
```

| File | Basetemp | Result |
|---|---|---|
| `test_u40_host_convergence_and_claim_feedback.py` | `bt_26` | Pass |
| `test_u31_manuscript_host_convergence.py` | `bt_27` | Pass |
| `test_manuscript_editorial_draft_delivery.py` | `bt_28` | Pass |
| `test_manuscript_required_section_refill.py` | `bt_29` | Pass |
| `test_required_section_open_items.py` | `bt_31` | Pass |
| `test_manuscript_finding_classes.py` | `bt_33` | Pass |
| `test_post_binding_writer_recovery.py` (also `-r f`) | `bt_38` | Pass |

`RUFF_NO_CACHE=true ~/easyicu_dev9/venv311/bin/ruff check src tests` and `git diff --check` passed. The local renderer produced a PDF whose extracted text includes the watermark, appendix, and named section item. BibTeX was present. All requested checks completed.
