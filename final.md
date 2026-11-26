STATUS: STOP product LOC stop threshold reached

Implementation commit: cb698218f545fa6108ed3b3d504d192b2b9ca878 (report commit is recorded by the first line of the logs).

- `tools/run_figure2_sealed_v4_ci.py`: share extraction with the historical v3 seal, and verify its archived digest, manifest bytes, suite projection and safety protocol offline.
- `tests/governance/test_figure2_sealed_v3_offline.py`: cover archive binding, wrong coordinates, and scorer-byte mutation.
- `tests/benchmarks/figure2_canonical9/evaluator/test_paper_rubric_v3.py`: replace the live-tree binding assertion with the archive assertion.
- Seal commit: `19838db1fdd262e11b9bf7fe0b52a1b2afc0e5fc`.
- Seal tree: `a8d9052f95176810bd853eb8546fcc8dbbab4ca2`.
- Seal digest: `8d146e10dfa02f43af1540dd4a018df5e6b6bf05838e1f55db30806884593911`.
- Failing first: `failing_first.log` is intentionally from the base commit; its last line is `pytest exit 1` and its summary is `4 failed in 0.04s`. It predates the implementation.
- Final-commit test results: not established. The scheduled checks were still running when the LOC stop was reached; logs from before this report commit are stale for final verification.
- Mutation proof, archived manuscript corpus replay, final-commit pytest checks, base comparison for v4 failures, and final lint/format checks remain outstanding. The report must not be treated as merge-ready.
- The existing v3 test has an unrelated pre-existing formatting issue; preliminary `ruff format --check` flags it. No other v3 test was changed to address that issue.
- tag archive/figure2-v3-seal: pending user yes.

| Standing rule | Note |
| --- | --- |
| (i) Plan | `PLAN_LOC.md` is in the private directory. |
| (ii) Stop | `loc.log`: `product nonblank formatted lines: added 52, removed 5, net 47`; the stop threshold was reached. |
| (iii) Scope | No off-limits surface was intentionally edited. |
| (iv) Broad suite | Pending final-commit results. |

Test LOC: `loc.log` reports `changed existing test: added 13, removed 7, net 6` and `new test nonblank formatted lines: 39`. These are nonblank formatted-line counts; no dedicated fmtloc executable was available.
