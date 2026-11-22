STATUS: DONE

## Reproduction

- The synthetic question in `tests/webserver/test_c12_question_abbreviations.py` uses bilirubin in a Cox analysis and requests a proportional-hazards test plus a reporting rule for non-proportional hazards. On the base revision, `study_intent.py` matched `PH` case-insensitively in its phrase table and emitted the clinical concept `ph`. The launch code joined those study concepts with the catalog concepts, carrying `ph` into planning.
- The saved plan and requirements metadata reproduced the same mismatch. A read-only replay with the fix verified typed coverage of the PH requirements on the saved plan.

## Changes

- `src/easyicu/research_agent/research_context/question_abbreviations.py` defines typed clinical, statistical, and ambiguous readings for PH, HR, and PLR. It checks the local clause first and falls back to the question when the clause has no contextual evidence.
- `src/easyicu/webserver/study_intent.py` binds clinical concepts only from the clinical readings of these abbreviations. The launch coordinates consume that result through the existing extractor calls.
- `src/easyicu/research_agent/planning/question_requirements.py` checks standalone and compound PH clauses through `survival_ph_diagnostics_owner_steps`. Older bindings are ignored only when the question uses PH exclusively as a statistical term. Clinical input requirements remain subject to the owner’s input check. A missing diagnostic, RMST, or time-varying output leaves the requirement `not_covered` and yields the existing revision card.
- `tests/webserver/test_c12_question_abbreviations.py` covers the launch coordinates, abbreviation readings, typed owner evidence, incomplete outputs, the revision card, and clinical pH in a survival question.

## Failing-first and verification

Each file ran in a separate command with this form. The captured results below are aggregate test outcomes.

```bash
PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD" ~/easyicu_dev9/venv311/bin/python \
  -m pytest "$file" -q --tb=no -p no:cacheprovider --basetemp="$TMPDIR/$base"
```

| Test file | Basetemp | Result |
| --- | --- | --- |
| `tests/webserver/test_c12_question_abbreviations.py` | `bt_11` | Base revision, all failed |
| `tests/webserver/test_c12_question_abbreviations.py` | `bt_12` | Fixed revision, all passed |
| `tests/research_agent/planning/test_u37_requirement_judge_and_exposure_choice.py` | `bt_13` | Passed |
| `tests/webserver/copilot/test_u37_capability_gap_and_arrangement_cards.py` | `bt_14` | Passed |
| `tests/webserver/copilot/test_s732c3_requirement_forward_actions.py` | `bt_15` | Passed |
| `tests/webserver/test_webserver_study_intent.py` | `bt_16` | Passed |
| `tests/research_agent/planning/test_typed_question_requirement_coverage.py` | `bt_17` | Passed |

Verification was offline and limited to synthetic tests and saved planning metadata. No outstanding implementation or verification blockers.
