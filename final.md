STATUS: STOP — required broad replay, parity and evidence remain incomplete

Changes: `tests/support/node.py` closes the temporary script before launch, shares compatibility/check processing, and widens the process annotation. `tests/webserver/copilot/test_pi_copilot_node_extended.py` adds mode guards, CommonJS argv and compatibility coverage.

Evidence logs are in `/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_211c/`. Each starts with this commit's hash. Privacy filtering suppresses test counts and failure details other than the exception line; consequently the requested verbatim pytest count summaries and exact count parity cannot be supplied.

| Test file or check | Log | Observed last line |
| --- | --- | --- |
| `test_pi_copilot_node_extended.py` | `extended.log` | `pytest exit 0` |
| `test_pi_copilot_node_program_stdin.py` | `stdin.log` | `pytest exit 0` |
| scoped ruff on both changed Python files | `ruff.log` | `All checks passed!` |
| Failing first, base helper with new tests in scratch | `base.log` | `pytest exit 1` |

The base log records `E   Failed: DID NOT RAISE RuntimeError` for each new parametrized case.

| Scratch mutation: removed guard | Log | Failure line and last line |
| --- | --- | --- |
| stdin compatibility check | `retry.log` | `E   Failed: DID NOT RAISE RuntimeError`; `pytest exit 1` |
| script-file plus stdin guard | `guard_stdin.log` | `E   Failed: DID NOT RAISE ValueError`; `pytest exit 1` |
| script-file plus module guard | `guard_module.log` | `E   Failed: DID NOT RAISE ValueError`; `pytest exit 1` |
| background plus check guard | `guard_check.log` | `E   Failed: DID NOT RAISE ValueError`; `pytest exit 1` |
| background without script-file guard | `guard_background.log` | `E   Failed: DID NOT RAISE ValueError`; `pytest exit 1` |

| NOTES | Result |
| --- | --- |
| (i) Plan first | `PLAN_LOC.md` in private directory was written before code; `loc.log` reports rounded formatted added test LOC and product LOC. |
| (ii) Stop threshold | Test additions remain below the stop threshold; see `loc.log`. |
| (iii) Off-limits surfaces | Only the named helper, named test file and this report changed. |
| (iv) Broad suite last | Incomplete: the required list includes `tests/pi_engine/test_w3_subagents.py`, whose cleanup signals process groups without the required `/proc` command-line check. Only the files above were run after the change. |

The older C211 mutation suite was not replayed. The archive replay tool exists, but corpus replay and comparison were not run; the changed check is the Node `--import` compatibility check. No claim about manuscript blocks or delivery parity can be made. Other required per-file tests, exact before/after counts and verbatim pytest summaries remain unverified; privacy constraints prohibit recording unsuppressed small counts. No patient-level data or external network was intentionally accessed.
