STATUS: STOP — plain v4 collection requires changes outside the authorized file scope

HEAD: first line of `v3offline_final.log` in the private directory.

No routing change was made. Plain pytest does not load `tests/support/figure2_versioned_ci.py`, so changing that plugin and the policy node mapping alone cannot alter ordinary collection. Before routing, the v4 module's projector rejects the modified live v3 test against the existing policy source hash. Resolving this without rebinding a digest needs authorization to update the projector and ordinary pytest hook, plus any necessary governance assertions, while preserving the seal checks.

Failing-first: `failing_first_v4.log` in the private directory records the base commit; its last line is `pytest exit 2`, caused by `Figure2 original contract source changed; mapping must be reviewed`. The requested v4 failure list therefore predates the current collection failure.

Final-commit checks, logs in the private directory:
- `v3offline_final.log`: `pytest exit 0`.
- `v3rubric_final.log`: `pytest exit 0`.
- `v4plain_final.log`: `pytest exit 2`.

The remaining checks, routed run, final sealed-runner verification, mutation proofs and lint are incomplete. No gates were added, so corpus replay was not applicable. The retirement changelog line was not added because retirement is incomplete.

Guard audit: `guard_audit_final.log` records the prior audit's unresolved `PYTHONPATH` launch expression. The audit does not identify an unguarded process. The sealed runner invokes isolated Python with `-I`, and its replay child environment omits `PYTHONPATH`; those archive subprocesses therefore do not inherit the Python-path guard. The guard was not changed.

| NOTES | Result |
| --- | --- |
| (i) Plan | `PLAN_LOC.md` is in the private directory. |
| (ii) Stop | No product or test code changed; product and test fmtloc are both zero. |
| (iii) Scope | No off-limits source or seal was changed. |
| (iv) Broad suite | Incomplete because plain collection is blocked. |
