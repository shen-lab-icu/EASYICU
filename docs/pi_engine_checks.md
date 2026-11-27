# Pi-Engine Checks and Advisory Screening

The `pi_engine` layer provides structured validation tools (`pe_validators_*`,
`pe_numeric_audit_manuscript`) and an optional static analysis-code screen
(`easyicu.pi_engine.leakage_scan.scan_analysis_code`).

## Structured validators

- **`pe_validators_*`**: Non-blocking structured checks over `ResultsDocument`
  schema conformance, cohort-flow arithmetic, definition completeness, exposure
  and outcome timing, adjustment-set integrity, viability, plausibility,
  replication claims, and reporting checklists (STROBE, RECORD, TRIPOD+AI,
  TARGET).
- **`pe_numeric_audit_manuscript`**: Audits reported manuscript numbers against
  recorded aggregate tables and receipts.

## Analysis-code leakage screen (`leakage_scan.py`)

`easyicu.pi_engine.leakage_scan.scan_analysis_code` is an
**advisory screen; does not guarantee absence of leakage**.

- **Non-blocking contract:** The scanner returns an immutable tuple of
  `LeakageFinding` records (`code`, `line`, `symbol`), never raises on
  malformed or deeply nested input, and never blocks execution, manuscript
  rendering, or package export. No production caller turns its output into a
  blocking finding or status.
- **Canonical patterns screened (advisory only):**
  - `pre_split_fit`: fitting a transformer or estimator on data shared with a
    subsequent `train_test_split`, `cross_val_score`, `cross_validate`, or
    `*KFold`/`*Split` call in the same scope, fitting on an unsplit matrix
    after `train_test_split` without rebinding it, or passing full-data
    `fit_transform` output directly into cross-validation.
  - `outcome_predictor_leakage`: passing declared outcome or post-outcome
    columns directly as predictors or formula terms.
  - `identifier_feature_leakage`: passing identifier columns (for example
    `subject_id` or `stay_id`) directly as predictors or formula terms.

### Known false-negative limits

Because `scan_analysis_code` performs a lightweight, single-scope AST pass, it
has known blind spots and **does not guarantee absence of leakage**:

1. **H1 — Derived-column outcome proxies:** Outcome or post-outcome values
   transformed and assigned to a new column (for example
   `df["proxy"] = df["outcome"] * w`, chained or augmented assignments,
   `df.assign(p=lambda d: ...)`, row-filtered copies, keyword-argument
   transforms, or attribute-style `df.outcome` reads) are not tracked into
   downstream predictors.
2. **H2 — Callable, `partial`, `lambda`, and dynamic split aliases:** Variable
   aliases to split functions (`splitter = train_test_split`),
   `functools.partial` wrappers, `lambda` or `def` wrappers, multi-hop bound
   `.split` aliases, attribute aliases (`cfg.sp = train_test_split`), and
   subscript/dict dispatch (`ops["sp"](X, y)`) are not resolved as split
   boundaries.
3. **H3 — Multi-split, inter-procedural, and dynamic-attribute flows:** An
   unrelated earlier split can mask separate `scaler.fit(X)` /
   `scaler.transform(X)` calls before cross-validation; post-transform
   wrapping/slicing, matrix or scaler aliases, inter-procedural helper
   functions spanning separate function bodies, and dynamic attribute access
   (`getattr`, `setattr`, dynamic indexing) are outside the static screen.

Researchers remain responsible for verifying train/test separation, patient-level
splitting, and predictor provenance independently of this advisory screen.
