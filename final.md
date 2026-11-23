STATUS: DONE

Rounded counts in comments and docstrings. Updated the matcher, sealed-artifact
allowlist, identifier checker and salted-pin config. Updated the provenance
governance test and added the count-context governance test.

| Area | Strict blocking before → after | Broad blocking before → after | Files changed |
| --- | ---: | ---: | ---: |
| src | 40 → 0 | 120 → 0 | 30 |
| tests | 50 → 0 | 150 → 0 | 60 |
| tools | 0 → 0 | <10 → 0 | <10 |
| scripts | 0 → 0 | <10 → 0 | <10 |
| Total blocking | 100 → 0 | 270 → 0 | |

Counts are independently rounded. Allowlisted hits were strict 0 → <10 and broad
<10 → <10. Matcher false-positive spans by class were identifier references and
lists 20, measurement units and dimensions 20, source and ordinal references <10,
settings and thresholds <10, signed scalars <10, inline code <10, and same-line
mentions without a count relationship 170. Pins stayed at 20, with 0 retired.

All 90 comment-only Python files were AST-identical after stripping docstrings.
Non-Python cleanup passed the comment-only diff check. No JavaScript changed.
Sealed scorer files, explicit scorer core, rubrics, catalog and evidence store
were byte-identical. Existing allowlist entries were retained and sealed paths
were made explicit. The package-wide scorer digest already differed from its
manifest on the base and changes with source comment bytes. Kernel membership,
architecture LOC baselines and comment-only file line counts were unchanged.

Failing first used the base matcher in scratch. Every new context test failed
there and passed with the final checker. The updated pin test failed on the
base config contract and passed with pins. A same-size replacement failed and
removing the pinned occurrence passed.

Scratch mutation assertions failed as expected. Removing the reference guard
failed ordinal-reference and source-location. Removing the identifier guard
failed identifier-list and observation-reference. Removing measurement, settings,
signed-value, and inline-code guards failed unit, configuration, signed-scalar,
and code respectively. Restoring loose context failed separate-clause,
classifier, and the repository exit-status assertion. Removing series linkage
failed mixed-context span equality. A bare ceiling failed the pin failure-status
assertion, exact-set enforcement failed the removal success-status assertion,
and removing the provenance digest check failed the allowlist failure-status assertion.

Each row used `~/easyicu_dev9/venv311/bin/python -m pytest -q -p no:cacheprovider --tb=no --color=no --basetemp=$TMPDIR/bt_<label>` with the prescribed PYTHONPATH and plugin autoload disabled.

- PASS `tests/governance/test_no_unrounded_count_comments.py`
- PASS `tests/governance/test_comment_identifier_provenance.py`
- PASS `tests/governance/test_comment_count_context.py`
- PASS `tests/governance/test_static_architecture_policy.py`
- PASS `tests/governance/test_research_agent_module_graph.py -m ""`
- PASS `tests/governance/test_repository_hygiene.py`
- PASS `tests/governance/test_arch_measure.py`
- PASS `tests/research_agent/authority/test_execution_kernel_identity.py`
- PASS `tests/core/test_runtime_configuration.py`

Ruff, compileall, whitespace and both CLI modes passed. Full-suite validation is
batch-level. Corpus replay was waived.
