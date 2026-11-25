STATUS: STOP test LOC estimate exceeds the standing cap and plan-first tolerance

The plan is in the private directory's `PLAN_LOC.md`. The import probe, CLI parity check, and instrumented lock check together exceed the separately capped test budget. The product changes were not started.

Cut list: split the bridge regression and lock regression into separate units with independent test budgets, or authorize a larger test LOC cap. Keep all required checks and mutation proofs.

| S2682-L point | Notes |
| --- | --- |
| Plan first | Written before code; estimated test LOC exceeds the cap. |
| Stop at the threshold | No product or test changes made. |
| Off-limits surfaces | Untouched. |
| Broad suite last | Not run; no implementation was made. |

| Mutation | Result |
| --- | --- |
| Remove main-module guard | Not run; no guard or regression test added. |
| Remove assignment lock | Not run; no lock or regression test added. |

Failing-first evidence, pytest, governance, lint, corpus replay, and stub receipt: not run because the plan-first rule required stopping. No gate was added or tightened. There is no receipt `sent_system_bytes` to report.
