# IM1: Demand and Novelty Signals for Idea Mining

## STATUS
PASS (base `bdeb229e4`, branch `s732/cim1`).

## Files and Line Counts

| File | Role | Lines | Budget Impact |
| --- | --- | ---: | --- |
| `src/easyicu/pi_engine/ideas_signals.py` | New `ideas` tool module (`pe_ideas_demand`, `pe_ideas_novelty`) | 482 | +482 product lines |
| `src/easyicu/pi_engine/contracts.py` | Add `"ideas"` to `ToolGroup` Literal | 129 (+1) | +1 product line |
| `src/easyicu/pi_engine/registry.py` | Append `"ideas_signals"` to `_TOOL_MODULES` | 94 (+1/-1) | +1 modified product line |
| `src/easyicu/pi_engine/skills/easyicu-study-design.md` | Ranking, evidence, and `addressed` policy rules | 40 (+4; 8172 B) | +3 content lines (<=10) |
| `tests/pi_engine/test_im1_signals.py` | Offline recorded-fixture test suite | 400 | Test (excluded) |
| `tests/pi_engine/test_m4_registry.py` | Isolate `ideas_signals` in fake-module registry fixture | 98 (+1) | Test (excluded) |

- Product line total: **484 / 500** (`<= 500`).
- Skill lines added: **3 content lines / 10** (`<= 10`; skill file 40 lines <= 60, 8172 bytes <= 8192).
- Untouched forbidden/parallel files: `pi_runner.mjs`, `gateway_pi.py`, validators, `tools_methods_w6*`, `validators_w2b*`, `replicate*`, `ideas.py`/`ideas_cli.py`, and all sealed files.

## Reused Owners (`file:line`)

- `src/easyicu/research_agent/literature.py:89` (`_pace_pubmed_request`), `:771` (`PubMedLiteratureClient`), `:823` (`_with_etiquette`), `:3066` (`parse_pubmed_esummary`) — PubMed E-utilities transport, pacing, and esummary parsing (`tool=easyicu-eval`, no `email` parameter, honors proxy env).
- `src/easyicu/research_agent/discovery/idea_mining_pubmed.py:156` (`_clean_literature_phrase`), `:173` (`_pubmed_phrase_clause`), `:281` (`_prior_art_phrase_facets`), `:298` (`_prior_art_synonym_phrases`) — PubMed clause and semantic synonym/facet expansion.
- `src/easyicu/research_agent/discovery/idea_mining_feasibility_tier.py:416` (`classify_feasibility_tier`) — Feasibility tier classification.
- `src/easyicu/pi_engine/tools_data.py:260` (`_public_count`), `:369` (`_build_table`) — Aggregate rounding/suppression (`round_to=10`, `<10` suppressed) and optional existing demo table probe (no new probe written).
- `src/easyicu/research_agent/providers/factory.py:572` (`build_provider_client`) and `src/easyicu/research_agent/providers/protocol.py:19` (`LLMMessage`) — Product-model query reformulation and reranking (no embedding model downloaded).
- `src/easyicu/pi_engine/guard.py:59` (`_identifier`), `:64` (`_blob`), `:74` (`_unsafe_text`), `:86` (`safe_file_part`), `:180` (`guard_output`) — Privacy guard enforcement and guard-safe tool-output projection.
- `src/easyicu/pi_engine/workspace.py:47` (`atomic_write`) — Atomic workspace writes.
- `src/easyicu/pi_engine/tools_results.py:202` (`_search_literature`) — Guard-compatible dict-keyed literature tool return plumbing.

## Output Schema

### `<ws>/results/ideas/<request_id>.signals.json`
```json
{
  "schema_version": "easyicu.pi_engine.ideas_signals/1",
  "request_id": "<safe_slug>",
  "ideas": [
    {
      "idea": "<idea_key>",
      "demand": {
        "score": 0.5,
        "sources": [
          {
            "id": "PMID:... | NCT... | null",
            "source": "pubmed_guideline | pubmed_review | clinicaltrials",
            "title": "<string | null>",
            "year": 2024,
            "quote": "<verbatim substring | null>",
            "quote_field": "abstract | brief_summary | title | null",
            "quote_offset": 0
          }
        ],
        "target_trial_candidates": [
          {
            "id": "NCT... | null",
            "nct_id": "NCT... | null",
            "source": "clinicaltrials",
            "title": "<string | null>",
            "condition": "<string | null>",
            "intervention": "<string | null>",
            "comparator": "<string | null>",
            "primary_outcome": "<string | null>",
            "status": "<string | null>",
            "year": 2025,
            "quote": "<verbatim substring | null>",
            "quote_field": "brief_summary | title | null",
            "quote_offset": 0
          }
        ]
      },
      "novelty": {
        "grade": "novel | partially_addressed | addressed | null",
        "nearest_prior_work": {
          "id": "PMID:... | DOI:... | NCT... | null",
          "source": "pubmed | medrxiv | clinicaltrials",
          "title": "<string | null>",
          "year": 2023,
          "quote": "<verified verbatim substring | null>",
          "quote_field": "abstract | brief_summary | title | null",
          "quote_offset": 0
        },
        "quotes": [],
        "queries": ["<3 to 5 semantic reformulations>"],
        "reranker": "product_model | lexical_fallback | unavailable"
      },
      "feasibility": {
        "tier": "executable | T1_reextract | T2_new_concept | T3_not_in_db | null",
        "n": "int (rounded to 10) | '<10' | null",
        "events": "int (rounded to 10) | '<10' | null"
      }
    }
  ]
}
```

### `<ws>/results/ideas/query_log.jsonl`
One JSON object per query:
```json
{"timestamp": "2026-11-25T10:00:00Z", "source": "pubmed_guideline", "query": "...", "hit_count": 12}
```
Unknown or unavailable fields are strictly `null`; no IDs or counts are fabricated.

## Tests and Verification

- `pytest tests/pi_engine/test_im1_signals.py -v`: **8 passed, 0 failed** (100% offline recorded HTTP fixtures; `urllib.request.urlopen` blocked by autouse fixture).
- `pytest tests/pi_engine/ -q`: **296 passed, 0 failed**.
- `ruff check src/easyicu/pi_engine/ideas_signals.py src/easyicu/pi_engine/contracts.py src/easyicu/pi_engine/registry.py tests/pi_engine/test_im1_signals.py tests/pi_engine/test_m4_registry.py`: **All checks passed**.
- `lint-imports`: **7 contracts kept, 0 broken**.
- `pytest tests/governance/ -q`: **738 passed, 3 skipped**, 4 pre-existing `s732/pi-engine` baseline failures unrelated to IM1 (`test_figure2_versioned_ci.py`, `test_held_out_sources_stay_closed.py` citing `test_pm2_skills.py`, and `test_test_organization.py` ×2 for `pi_engine/` directory and node runner). All comment-count, identifier-provenance, static-architecture, module-graph, and hygiene checks passed.

### S2015 Mutation Proof Table (`M1`–`M7`)

| ID | Requirement / Target | Single-Fault Mutation | Status | Killed By |
| --- | --- | --- | --- | --- |
| M1 | Demand parsing per source | Drop ClinicalTrials.gov `comparator` extraction (`comparator = None`) | KILLED | `test_demand_parsing_each_source_etiquette_and_guard_pass` |
| M2 | Novelty grade & quote traceability | Skip verbatim substring check in `_verify_quote` | KILLED | `test_novelty_grade_product_model_rerank_and_quote_traceability` |
| M3 | Query log fields | Omit `hit_count` in `_log_query` | KILLED | `test_query_log_fields_for_all_sources` |
| M4 | Small-cell suppression | Skip suppressing `events` when `n < 10` | KILLED | `test_suppression_and_rounding_below_ten` |
| M5 | `disabled_tool_groups=["ideas"]` | Misassign `pe_ideas_demand` group from `"ideas"` to `"results"` | KILLED | `test_disabled_tool_groups_ideas_toggle` |
| M6 | Guard pass | Bypass `_guard_safe_str` inline-count sanitization | KILLED | `test_demand_parsing_each_source_etiquette_and_guard_pass`, `test_suppression_and_rounding_below_ten` |
| M7 | Unknown fields null | Fabricate `0.0` demand score on total source outage instead of `None` | KILLED | `test_unknown_fields_are_null_and_outage_never_invents` |

## Live Smoke Hit Counts (1 rate-limited query per source, `tool=easyicu-eval`, no email)

- PubMed (`pubmed_guideline`): `hit_count = 71` (0 transport failures)
- ClinicalTrials.gov API v2 (`clinicaltrials`): `hit_count = 182`
- medRxiv API (`medrxiv`, 14-day window): `hit_count = 0` (HTTP 200 valid JSON `collection` parsed cleanly)
