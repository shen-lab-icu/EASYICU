STATUS: DONE_OVER_BUDGET 212
Base: 702191f69; implementation commit: 969dc300ffa3; report commit: HEAD.
LOC: product 78 + new contract test 134 = 212; existing-test additions 11; conservative total 223.
a. Empty estimates are audited as no_estimates: src/easyicu/pi_engine/validators_w2b.py:824, src/easyicu/pi_engine/validators_w2b.py:888.
b. Versioned additive reader and writer: src/easyicu/pi_engine/validators_w2b.py:744, tools/pi_engine/gateway_pi.py:139.
c. Unreadable artifacts and unknown major versions return typed failures: src/easyicu/pi_engine/validators_w2b.py:816.
d. Ordered call rows, continuation and passed string-ID remaps: tools/pi_engine/gateway_pi.py:78, tools/pi_engine/gateway_pi.py:121.
e. Informational fields: src/easyicu/pi_engine/validators_w2b.py:733, src/easyicu/pi_engine/skills/easyicu-disclosure.md:35.
Existing-test assertion edits: tests/pi_engine/test_b3_replay_e2e.py:227, tests/pi_engine/test_b3_replay_e2e.py:241, tests/pi_engine/test_b3_replay_e2e.py:422.
Base contract (exit 1): 12 failed in 6.26s
Head test_b3_g9a_contract.py (exit 0): 12 passed in 5.70s
Head test_b3_analysis_two_sections.py (exit 0): 4 passed in 9.21s
Head test_b3_replay_e2e.py (exit 0): 10 passed in 78.67s (0:01:18)
Head test_b3_review_fixes.py (exit 0): 3 passed in 6.79s
Head test_g9_record_inputs.py (exit 0): 26 passed in 5.01s
Head test_g9_review.py (exit 0): 8 passed in 5.58s
Mutation a: remove replay_status assignment -> test_empty_estimates_is_audited fails (exit 1).
Mutation b: disable major-version guard -> test_unreadable_or_future_version fails (exit 1).
Mutation c: replace unreadable reason -> test_unreadable_or_future_version fails (exit 1).
Mutation d: replace continue with break -> test_writer_continues_and_preserves_only_passed_refs fails (exit 1).
Mutation d remap: remove passed guard -> test_writer_continues_and_preserves_only_passed_refs fails (exit 1).
Sealed check: exit 0, 0 BLOCKING; ruff check: exit 0.
Turn 1 base_run: system_prompt_bytes=3113, catalog_bytes=97249, skills_index_bytes=unavailable, skills_appended_bytes=32921, static_total_bytes=133293, sha=0f1390bb6f34.
Turn 1 head_run_final: system_prompt_bytes=3113, catalog_bytes=97249, skills_index_bytes=unavailable, skills_appended_bytes=32759, static_total_bytes=133131, sha=0f1390bb6f34.
Corrected meter reports appended skills, not skills_index_bytes; stub run has no pilot token line.
Cut list: reuse an existing synthetic replay harness; consolidate reader exception handling; reduce repeated contract fixtures while preserving each required case.
