STATUS: DONE

## Producer trace

The archived E3 scaffold, bound Markdown, and reader payload carry `{[@key]}` syntax. The archived payload maps the wrapped key to the first reference. An in-memory replay of the reader's key-to-ordinal substitution reproduces `{[1]}` and, after normalization, preserves the same citation keys and order without the wrapper.

The synthetic Writer response reproduces the full path. Section output previously passed the braces through to scaffold assembly. The writer phase saves that scaffold, and the reader numbers only the bracketed key, leaving the surrounding braces. See `src/easyicu/research_agent/agents/reporting.py:436`, `src/easyicu/research_agent/reporting/write_phase.py:2330`, `src/easyicu/research_agent/reporting/manuscript_reader.py:97`, and `src/easyicu/webserver/static/js/screens-agent-report-reader.js:228`.

The sealed binder consumes both braces on doubled evidence placeholders, and scientific-claim expansion emits a single evidence placeholder. The provenance projection's numeric-wrapper strip runs before literature numbering. See `src/easyicu/research_agent/authority/evidence_store.py:3281`, `src/easyicu/research_agent/authority/evidence_store.py:3328`, `src/easyicu/research_agent/authority/manuscript_claim_policy.py:1236`, and `src/easyicu/research_agent/reporting/manuscript_provenance.py:243`.

## Changed files

- `src/easyicu/research_agent/reporting/manuscript_literature.py:86` normalizes braces around exact single or grouped citation markers and preserves their keys.
- `src/easyicu/research_agent/agents/reporting.py:436` normalizes each Writer response before scaffold assembly and checkpointing.
- `src/easyicu/research_agent/reporting/write_phase.py:2603` applies the same normalization to incoming scaffolds before the existing literature checks, including on resume.
- `tests/research_agent/reporting/test_writer_literature_citation_wrappers.py:31` exercises strict evidence binding and reference numbering. The legacy binding regression also checks removal of unknown citations and preservation of other braces and evidence tokens.

## Verification

The baseline reached the intended failing assertions `Reader ordinal retained its Writer braces` and `Legacy citation retained its Writer braces`. The same synthetic cases passed after the fix. The setup-only attempts used `bt_1` and `bt_2` while correcting the synthetic database profile.

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD" ~/easyicu_dev9/venv311/bin/python -m pytest -q -p no:cacheprovider --basetemp="$TMPDIR/bt_3" tests/research_agent/reporting/test_writer_literature_citation_wrappers.py
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD" ~/easyicu_dev9/venv311/bin/python -m pytest -q -p no:cacheprovider --basetemp="$TMPDIR/bt_4" tests/research_agent/reporting/test_writer_literature_citation_wrappers.py
```

`git diff --check` passed. Both C11 reader strips remain in place. The earliest accessible archived text is the persisted scaffold. The original provider response was unavailable, and browser numbering was verified through its ordinal substitution using the archived payload and the synthetic reader.

An early file inventory printed internal artifact identifiers in tool output. Subsequent artifact checks reported aggregate presence only.
