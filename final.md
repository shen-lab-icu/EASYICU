STATUS: DONE

## Root cause

The synthetic scaffold reproduced numeric sentence loss followed by an incomplete
manuscript. STRICT filtering removes untraceable sentences from the repair
scaffold (base `write_phase.py:2551` and `write_phase.py:2571`). The old
exhaustion fallback could fill cohort prose and a descriptive baseline
Conclusion (base `manuscript_host_convergence.py:784` and
`manuscript_host_convergence.py:808`). The audit checked for prose and skipped
interpretation checks on an empty Conclusion (base `manuscript_quality.py:1816`
and `manuscript_quality.py:1899`). Editorial delivery could fill empty slots with
placeholders before appending the open items (base `manuscript_draft_delivery.py:503`).
The reproduction required no truncation or change to writer budgets
(base `manuscript_sections.py:556` and `manuscript_sections.py:649`).

## Changes

- `manuscript_audit_repair.py`, `manuscript_host_convergence.py`, and
  `write_phase.py` refill Results from registered facts after writer repair is
  exhausted. Conclusion uses carried primary claims or a number-free statement
  about the registered held-out metrics. The full STRICT binding runs again.
- `prediction_report_facts.py` and `descriptive_report_facts.py` tie model
  performance prose and numeric claims to the same active, digest-verified table.
- `manuscript_quality.py`, `manuscript_sections.py`, and
  `manuscript_finding_classes.py` enforce minimum substantive prose in
  Abstract, Methods, Results, Discussion, and Conclusion. Prediction Results
  also need distinct bound numeric sentences and a metric in Model performance.
  Remaining gaps block delivery with `MANUSCRIPT_REQUIRED_SECTION_INCOMPLETE`.

## Verification

From the worktree, with pytest output filtered to statuses and source locations:

```bash
PYTHONPATH="$PWD/src:$PWD" ~/easyicu_dev9/venv311/bin/python -m pytest -q --tb=short tests/research_agent/reporting/test_manuscript_required_section_refill.py --basetemp="$TMPDIR/bt_10"
PYTHONPATH="$PWD/src:$PWD" ~/easyicu_dev9/venv311/bin/python -m pytest -q --tb=short tests/research_agent/reporting/test_manuscript_required_section_refill.py --basetemp="$TMPDIR/bt_12"
```

- Base failed at `test_manuscript_required_section_refill.py:208` (missing
  registered metrics), `test_manuscript_required_section_refill.py:298` (missing
  completeness findings), and `test_manuscript_required_section_refill.py:308`
  (missing typed stop when the table was absent).
- Fixed run passed. It checked table-to-prose bindings, required section floors,
  rejection of an unbound number, editorial-only delivery, and an unchanged
  complete draft.
- Compiled the synthetic editorial draft with local LaTeX. Extracted PDF text
  showed the draft watermark and open items. Audit and numeric provenance were
  in the separate appendix. `git diff --check` passed.

The local M2 artifacts include planning and gate summaries. The original
manuscript, PDF, and writer receipts were unavailable, so attribution of the
original shortfall remains unverified.
