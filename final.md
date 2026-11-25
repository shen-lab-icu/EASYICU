STATUS: STOP test LOC reached the mandatory stop threshold before product implementation

The existing test file has new import/CLI and instrumented-lock regression tests; product files were not changed. The tests currently fail on the base behavior and must not be merged as a completed fix. The LOC plan is in the private directory's `PLAN_LOC.md`.

- Test fmtloc: 40 rounded, per `$TMPDIR/fmtloc.log` (last line: `test fmtloc: 40 rounded`). No product lines were changed.
- Failing-first: `$TMPDIR/failing-first.log` records `pytest exit 1`, `import stdout assertion: failed`, and `lock-held assertion: failed`; its last line is `<10 suppressed failed, <10 suppressed deselected`. Counts are redacted to satisfy the privacy prefix, so the unredacted pytest summary is not logged.
- Mutation proof: not run; neither product guard exists yet. The observed failures are baseline failures, not a post-fix mutation check.
- CLI parity is included after the import assertion but has not yet been reached successfully. Stub E2E and receipt metadata, lint, governance and broad-suite runs remain outstanding. No corpus replay was performed; the requested main-module guard is still outstanding.

| S2682-L point | Notes |
| --- | --- |
| (i) Plan first | Written in the private directory before editing. |
| (ii) Stop at 90% | Stopped after measuring the test diff at the threshold. |
| (iii) Off-limits surfaces | No product or off-limits surface changed. |
| (iv) Broad suite last | Not run: product work stopped unfinished. |
