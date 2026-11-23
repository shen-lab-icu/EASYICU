STATUS: DONE

`agents/reporting.py` restores the shared problem-specific narrative rule and missing citation, numeric, execution, literature, and output instructions. The Writer-only `providers/prompts/v1/writer.txt` trims repeated prose to pay for the restore. `test_writer_problem_specific_narrative.py` checks the whole narrative and boundary instructions in every section.

## Instruction audit

Compared the real system and user messages at `d01994e21` and `e32b71d28` using the same synthetic context and plan, with default and compact requests for Title and Keywords, Abstract, Introduction, Methods, Results, Discussion, Limitations, and Conclusion. All had the same C92 removals. User-rule names below refer to headings in `agents/reporting.py`.

| Shortened pre-C92 sentence | Before C92 | After C92 at base tip | Duplicate location or restore |
|---|---|---|---|
| Evidence tokens are inline footnotes. Write the actual number and cite it. | Present | Shortened | System Writer guide inline citation rule and examples, plus Numeric Authority and Scientific Claim rules. |
| Use single braces. Repeat separate tokens for multiple owners, with no lists or semicolons inside a token. | Present | Shortened | Citation Rule retains single braces and now specifies one ID per token. System Writer guide requires all owners. |
| Every empirical sentence about cohort, exposures, outcomes, models, robustness, missingness or quality needs evidence. | Present | Shortened | System Writer guide applies its per-sentence evidence rule to these topics in every section. |
| Keywords and data/code availability, funding and conflicts are exempt from evidence citations. Never use a placeholder as a noun. | Present | Missing | Restored both in Citation Rule. |
| Omit a sentence if its number is unavailable. If the exact value and owner are absent, omit the sentence without estimating. | Present | Shortened | System Writer guide requires deletion of unsupported numeric claims. Numeric Authority requires the literal and owner. |
| Copy only the exact digest value and cite its owner. Do not calculate, infer, transform or reconstruct numbers from the digest or context. | Present | Retained in brief | Numeric Authority. |
| Host-verified display rounding allows integer counts and limited decimals. Never print machine-precision tails. | Present | Partial | Numeric Authority preserves rounding and restores canonical verification and the precision warning. |
| Name every statistic in the same sentence. Avoid vague labels such as score or range when the metric is known. | Present | Partial | Numeric Authority restores exact statistic and same-sentence wording. |
| Context supplies study semantics only. Use derived values only when explicitly registered in the digest. | Present | Retained in brief | Numeric Authority. |
| Only the executed-method boundary establishes execution. A boundary of none permits no completed-method claim. | Present | Partial | Execution Authority restores the explicit none case. |
| Plans, literature applications, sensitivity IDs and preferences are no proof. Claim implementation only with an executed result or typed contract. | Present | Partial | Execution Authority restores sensitivity IDs and both required forms of proof. The examples fall under the rule for any method. |
| Alignment, following, consistency and use of principles still claim implementation. Avoid them for unexecuted methods. | Present | Partial | Execution Authority restores both omitted formulations under the rule requiring executed-method evidence. |
| When plans differ from execution, describe what ran and its interpretation limit. Claim LLM-written code only when recorded in the digest. | Present | Partial | Execution Authority retains plan/execution scope and restores the exact generation-mode source. |
| Cite prior work with an exact run-bound key. Prior work and mechanisms require literature support. A comparison needs both citation types. | Present | Retained in brief | Literature Rule and the System Writer guide's run-bound key allow-list. |
| Cite prior knowledge and current-run mechanisms, strengths or limitations with their respective source types. Omit unsupported statements. | Present | Partial | Literature Rule restores the source-to-token mapping. Output Discipline restores silent omission. |
| Introduction and Discussion each cite an available direct comparator. Methods cites an available method source. Methods cites a governing typed application alongside its choice when supplied. | Present | Partial | Literature Rule retains the comparator and method source rules and restores the Methods scope and minimum for typed applications. |
| PRISMA evidence supports the search process only. Never invent authors, papers, comparisons, mechanisms or keys. | Present | Partial | Literature Rule retains PRISMA scope and restores the no-invention rule. |
| Return finished prose only. Exclude reasoning, plans, notes, commentary and bullets restating the digest. Omit unsupported sentences silently. | Present | Partial | Output Discipline restores the exclusions and silent omission. |
| Organize around the analyzed population, time zero, exposure or representation, estimand and failure modes. Avoid generic praise and interchangeable prose. | Present | Partial | Original Problem-Specific Narrative Rule restored verbatim. |
| If the primary clinical contrast is unavailable or blocked, state its scientific boundary and consequence once. | Present | Partial | Original Problem-Specific Narrative Rule restored verbatim. |
| Follow the requested length and paragraph structure. | Present | Repeated line removed | Each section's own instruction supplies its length and structure requirements in the same request. |

## Verification

- Failing first on the base tip. The existing population test failed at `around the ANALYZED POPULATION above`. The new test failed at the narrative heading. Both passed after restoration.
- Scratch mutations of `test_every_writer_section_has_problem_specific_narrative_rules`. Removing the population-through-failure-modes and anti-filler instructions failed the full narrative assertion. Removing the blocked-or-unavailable contrast instruction failed the boundary-once assertion.
- One file per command with `PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD" ~/easyicu_dev9/venv311/bin/python -m pytest FILE -q --basetemp="$TMPDIR/bt_NAME"`. Mutation runs loaded a verified scratch copy of the Writer module.
- Passed `test_a_manuscript_states_the_population_it_analyzed.py`, `test_writer_problem_specific_narrative.py`, `test_writer_section_size_receipts.py`, `test_reporting_prompt_budget.py`, `test_writer_prompt_budget_recovery.py`, `test_writer_digest_v2.py`, `test_package_dependency_directions.py`, and `tests/research_agent/integration/test_pipeline.py -m "" -k writer`.
- Passed reporting importers include `test_a_manuscript_repair_tells_the_writer_what_to_fix.py`, `test_a_writer_transport_failure_names_its_stop.py`, `test_c16_reader_article.py`, `test_manuscript_baseline_coverage.py`, `test_manuscript_policy_composition.py`, `test_manuscript_sections.py`.
- Additional passing reporting importers include `test_manuscript_truncation_and_baseline_host_fill.py`, `test_publication_skills.py`, `test_u14_descriptive_manuscript_audit_and_repair.py`, `test_writer_egress_small_cell.py`, `test_writer_literature_citation_wrappers.py`, and `test_post_binding_writer_recovery.py`.
- Ruff on both Python files and `git diff --check` passed. Kernel manifest and all member bytes match the base (578 paths). The two named manuscript functions are byte-identical. Sealed paths and ratchets were untouched.

## Offline sizing and replay

- `tools/writer_prompt_sizes.py` reconstruction on C92's saved selection (about 40 measurable runs) gave maximum Abstract **53,420 → 53,390 bytes**, and all sections **55,890 → 55,860 bytes**. Every measured initial request preserved the **8,000-byte** reserve under the **64,000-byte** ceiling. No compact retry or fallback occurred.
- C92 wide-digest synthetic Abstract **35,040 → 35,010 bytes**. Its synthetic context, methods, and literature growth fixtures were serialized as run inputs and reconstructed at **34,500 → 34,470 bytes**. The latter fixture's existing literature-owner overflow continued its typed fallback.
- C92's **19,000-byte** allocation is the remainder with all three owner budgets full. The existing total-limit check permits spare owner budget to absorb costs such as long section instructions and labels. The largest corpus instruction-plus-other receipt was **26,370 → 26,340 bytes**. This restore reduces the same-request transport cost and keeps the existing allocation and preflight behavior.
- `tools/replay_manuscript_gates.py --corpus <C92 corpus manifest> --scratch <private dir> --output <private JSON>` ran at both tips with `--compare <base JSON>` on the final run. About 20 eligible inputs replayed. No manuscript became newly blocked or newly delivered, gate reasons matched, and deliveries including watermarked drafts did not decrease. The full segmented suite is batch verification.
