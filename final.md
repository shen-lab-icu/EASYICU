STATUS: DONE

### Cause

The nested `run_status.json` and wrapper `quality_gate.json` preserve completed analysis in the failed runs. The wrapper `manuscript_draft.json` has an empty preview. The manuscript audit receipts record binding-filter rejection and required-section exhaustion. The stored critique is blocked, and neither run has an open-items delivery receipt.

The first failed check is receipt lookup. `contracts/product_files.py:471` returns an empty receipt for the missing `host_delivery_receipt.json`, so the plan digest check at `contracts/product_files.py:506` cannot verify any delivery. The independent preview reader also rejects `manuscript_provenance.json.manuscript_sha256` at `webserver/agent_pipeline_runs.py:4110`. It matches the audited candidate digest in `manuscript_quality_audit.json` and differs from the final `manuscript_scaffold_bound.md` digest. Provenance schema, integrity flags, and run and plan bindings agree with their respective contracts.

The Writer persists candidate provenance at `reporting/write_phase.py:3096`. Audit repair raises before publication at `reporting/manuscript_audit_repair.py:2340`, and `pipeline.py:7118` replaces the bound file with a strict-stop marker. This is a deterministic consequence of candidate rejection. The control reached publication with a matching bound digest, preview receipt, renderer receipt, and appendix digest. Its bound text exceeds the preview length cap. The failed runs stopped before appendix or PDF creation. These artifacts establish the Writer path difference. They cannot establish model causation.

### Changes

- `reporting/completion.py` records `strict_evidence_enforcement_failed` and the provenance digest field in a failure receipt. Analysis remains completed and the rejected preview remains withheld.
- `contracts/product_files.py` and `reporting/write_phase.py` share the atomic receipt writer.
- `webserver/agent_pipeline_runs.py` projects the specific reason for stored runs and ignores an optional appendix that disappears during reading while verifying the required PDF documents.
- `tests/webserver/test_article_preview_delivery_strict_stop.py` exercises the strict Writer stop and optional appendix behavior.

### Verification

Both commands used `PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD` and `~/easyicu_dev9/venv311/bin/python -m pytest`.

- Before — `tests/webserver/test_article_preview_delivery_strict_stop.py -q --tb=short --basetemp="$TMPDIR/bt_2"`. The strict-stop regression received the generic reason. The appendix regression raised `FileNotFoundError`.
- After — `tests/webserver/test_article_preview_delivery_strict_stop.py -q -v --tb=no --basetemp="$TMPDIR/bt_3"`. The regressions passed. The PDF and preview also verified with a missing or digest-mismatched appendix.
- `git diff --check` passed. Read-only artifact checks verified the control preview and confirmed that the failed previews are withheld.

The supplied control archive omits the PDF binary. PDF byte verification used a synthetic run. No live model runs were made.
