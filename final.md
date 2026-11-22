STATUS: DONE

## Changes

- `src/easyicu/research_agent/planning/question_requirements.py` judges the
  delivery list and editorial clause independently, including in saved
  mixed requirements. The extraction contract can now state a standalone
  `claim_boundary_statement`, verified against the full quote and owned
  by manuscript Limitations.
- `src/easyicu/research_agent/planning/requirement_coverage.py` recognizes
  generic diagnostics and sensitivity requests and verifies both through
  typed measurement-audit and sensitivity owners. The host delivery
  contract in `contracts/product_files.py` supplies the run product kinds
  and their coverage reason.
- `tests/research_agent/planning/test_s732c13_delivery_and_editorial_requirements.py`
  exercises mixed and standalone clauses, saved-record replay, delivery
  selection, missing typed owners, and the forward action for uncovered
  scientific work.

## Verification

The synthetic mixed quote was blocked on the base code even though the
delivery-only span resolved through `RUN_DELIVERABLES`. Standalone editorial
wording and the combined diagnostic and sensitivity request were only
attested. Every final synthetic case failed at its assertion against the base
code. The same file passed with the patch. The C3 and U37 suites passed.

Rejudging the stored E2 review against its saved plan metadata verified
the delivery products, assigned the editorial clause to Limitations,
and verified both scientific checks. No question-requirement stop remained.
The replay covered the plan review. Manuscript generation was outside
the verification.

Each pytest command used the following prefix.

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD \
  ~/easyicu_dev9/venv311/bin/python -m pytest -p no:cacheprovider --tb=short -q
```

| Additional arguments | Result |
| --- | --- |
| `--basetemp="$TMPDIR/bt_7" tests/research_agent/planning/test_s732c13_delivery_and_editorial_requirements.py` | Failed as expected on base |
| `--basetemp="$TMPDIR/bt_8" tests/research_agent/planning/test_s732c13_delivery_and_editorial_requirements.py` | Passed |
| `--basetemp="$TMPDIR/bt_9" tests/research_agent/planning/test_u37_requirement_judge_and_exposure_choice.py` | Passed |
| `--basetemp="$TMPDIR/bt_10" tests/webserver/copilot/test_s732c3_requirement_forward_actions.py` | Passed |
