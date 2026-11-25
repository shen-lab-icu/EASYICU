STATUS: STOP test LOC stop threshold reached before product changes

The test extensions are incomplete and unverified. No product files were changed.
The NUL rejection and service line wrap remain to be implemented. The test changes
in `tests/pi_engine/test_c204_snapshot_registry.py` extend the I/O observer and add
an unselected NUL case; `tests/pi_engine/test_c205_manifest_cache.py` adds a
future-mtime case with a mocked aged ctime. The TOCTOU was not changed.

Formatted net LOC, measured against the requested base by the log below:
- Product: `product fmtloc: +0`; tests: `tests fmtloc: +8`.
- Log: `/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_204d/fmtloc.log`.

No pytest, lint, governance, or corpus replay commands were run. Failing-first
and passing evidence is unavailable, and the modified tests may fail. No corpus
replay results are available; the intended gate is registry path NUL validation.

| Mutation | Result |
| --- | --- |
| Remove NUL check | Not run; check not implemented |
| Drop `builtins.open` observer and inject read | Not run |
| Replace `max(sig[3:])` with `sig[4]` | Not run |

| S2682-L point | Notes |
| --- | --- |
| (i) Plan first | `PLAN_LOC.md` was written in the private directory before code edits. |
| (ii) Stop at 90% | Stopped after measuring the separate test LOC at its cap. |
| (iii) Off-limits surfaces | No schema, Turn-1, catalog, sealed, or kernel files changed. |
| (iv) Broad suite last | Not run because the unit stopped before implementation. |
