# Concept definition change process

Concept definitions are versioned. Treat a change in meaning or default output
as a reviewed definition change, including changes inherited from an input or
callback. This process describes contributor checks; it does not itself change
a definition or the default.

## Identity and current limits

The identity is `definition_id@version`: the resolver returns a concept key
and its current version ([definition_identity.py:218](../src/easyicu/concept/definition_identity.py#L218)).
It uses the default version when an entry has none and rejects a requested
version other than the current one. The definition digest includes the entry
and its registered callback ([definition_identity.py:240](../src/easyicu/concept/definition_identity.py#L240)).
The current resolver does **not** offer historical versions side by side; retain
the prior release or commit and its environment for reproduction, and verify
reproducibility before claiming it. A new version must never silently replace
an old one: document the transition and the route to the old behavior.

## Before merge

1. Describe the old and proposed meanings, affected databases, units, windows,
   missingness and downstream concepts. Supply synthetic evidence and a reason
   for the change, with a reference appropriate to the concept.
2. Perform **DEF_DIFF** between the base and proposed commits. Compare the
   entries in [concept-dict.json](../src/easyicu/data/concept-dict.json) and
   [sofa2-dict.json](../src/easyicu/data/sofa2-dict.json), the relevant
   computation and callback changes, and the two versions of the
   [concept digest lock](../src/easyicu/data/concept-digests.LOCK.json).
   List added, removed and changed identities and digests; inspect the source
   diff for meaning changes that the lock may not capture. Include the findings
   and any unchanged dependants reviewed in the pull request.
3. Record the version transition and reproduction evidence in the changelog as
   described below. Request the domain review described in
   [CONTRIBUTING.md](../CONTRIBUTING.md#risk-based-independent-review).
   **Any change to a default definition requires the project owner's explicit
   approval before merge.** Record that approval in the pull request.
4. Review the digest lock update alongside the definition change. The
   [reseal tool](../tools/reseal_concept_dict.py#L607) has a digest-only preview
   and an apply mode requiring consent; preview counts do not explain semantic
   differences. The [governance test](../tests/governance/test_concept_definition_digests.py#L40)
   checks digest drift, the version transition and the changelog against a
   trusted base when configured, and checks the rendered lock against the
   candidate. The [CI test job](../.github/workflows/ci.yml#L176) supplies a
   base and runs that test. Review the lock and test results; resealing alone
   is not approval of the definition.

## Changelog entry

Under [CHANGELOG.md:22](../CHANGELOG.md#L22), add a single-line entry in the
shape of the existing entries, replacing the placeholders with verified facts:

> - `id@vN → @vN+1`: reason for change, [reference](https://github.com/eth-mds/ricu). Results computed with @vN are reproducible with EasyICU &lt;version&gt;.

Use a link to the actual supporting citation, and name a release only after
checking that it reproduces the prior definition. The current governance test
specifically matches the EasyICU 0.1.5 reproducibility wording
([test:15](../tests/governance/test_concept_definition_digests.py#L15)); a
future release transition may need an accompanying governance-test update.

Recognised references include ricu and mimic-code (see the
[conformance ledger](../tools/conformance/reference_ledger.tsv)), and Sepsis-3
and KDIGO (see the [clinical conformance matrix](clinical_conformance_matrix.md#L7)).
A reference is evidence for review, not proof that an implementation conforms.

## Not yet automated

There is no repository tool or test found that produces a semantic DEF_DIFF
between two commits. The digest test compares a trusted lock with live
candidate definitions, while the manual review above must identify and explain
source-level effects. It also does not establish owner approval or historical
reproducibility. The current drift test expects the old identity to be
unselectable ([test:54](../tests/governance/test_concept_definition_digests.py#L54));
side-by-side historical selection would require a separate implementation and
corresponding governance changes.
