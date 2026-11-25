"""Validation suite for the PMP paraphrase test set (tests/pi_engine/paraphrase/)."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from typing import Any

import pytest

from easyicu.pi_engine.contracts import ResultsDocument
from tests.pi_engine.paraphrase import (
    EXPECTED_BY_KIND,
    EXPECTED_VALUES,
    KINDS,
    LANGS,
    REQUIRED_CASE_KEYS,
    load_cases,
)

CJK_RE = re.compile(r"[\u4e00-\u9fff]")
INT7_RE = re.compile(r"\b\d{7,}\b")
FORBIDDEN_ID_KEYS = {
    "subject_id",
    "hadm_id",
    "stay_id",
    "icustay_id",
    "patientunitstayid",
    "patientid",
    "admissionid",
}


def _fact_key(case: dict[str, Any]) -> str:
    """Extract canonical ``<prefix>__<fact_slug>`` key from case ``id``."""
    parts = case["id"].split("__")
    assert len(parts) == 5, f"Unexpected case id format: {case['id']!r}"
    return f"{parts[0]}__{parts[1]}"


def _hydrate_results_document(fragment: dict[str, Any]) -> ResultsDocument:
    payload: dict[str, Any] = {
        "question": "Synthetic neutral ICU paraphrase test case",
        "database": "synthetic_icu",
        "cohort_flow": [],
        "definitions": [],
        "estimates": [],
    }
    payload.update(fragment)
    return ResultsDocument.model_validate(payload)


def test_loader_api_and_isolation() -> None:
    all_none = load_cases(None)
    all_str = load_cases("all")
    assert all_none == all_str
    assert 140 <= len(all_none) <= 180

    combined: list[dict[str, Any]] = []
    for kind in KINDS:
        subset = load_cases(kind)
        assert len(subset) > 0
        assert all(c["kind"] == kind for c in subset)
        combined.extend(subset)
    assert combined == all_none

    # Language filter
    for kind in KINDS:
        en_cases = load_cases(kind, lang="en")
        zh_cases = load_cases(kind, lang="zh")
        assert len(en_cases) + len(zh_cases) == len(load_cases(kind))
        assert all(c["lang"] == "en" for c in en_cases)
        assert all(c["lang"] == "zh" for c in zh_cases)

    # Error handling
    with pytest.raises(ValueError):
        load_cases("nonexistent_kind")
    with pytest.raises(ValueError):
        load_cases("numeric_binding", lang="fr")

    # Deep-copy isolation
    sample = load_cases("numeric_binding")
    original_text = sample[0]["text"]
    sample[0]["text"] = "MUTATED"
    sample[0]["results_json_fragment"]["estimates"][0]["estimate"] = -999.0
    reloaded = load_cases("numeric_binding")
    assert reloaded[0]["text"] == original_text
    assert reloaded[0]["results_json_fragment"]["estimates"][0]["estimate"] != -999.0


def test_case_schema_and_contracts_compatibility() -> None:
    cases = load_cases()
    seen_ids: set[str] = set()
    seen_texts: set[tuple[str, str]] = set()

    for case in cases:
        assert set(case.keys()) == REQUIRED_CASE_KEYS, f"Bad keys in {case.get('id')}"

        cid = case["id"]
        assert isinstance(cid, str) and cid.strip() == cid and len(cid) > 0
        assert cid not in seen_ids, f"Duplicate case id: {cid}"
        seen_ids.add(cid)

        kind = case["kind"]
        assert kind in KINDS

        lang = case["lang"]
        assert lang in LANGS

        text = case["text"]
        assert isinstance(text, str) and text.strip() == text and len(text) >= 15
        assert (kind, text) not in seen_texts, f"Duplicate text in {kind}: {text}"
        seen_texts.add((kind, text))

        if lang == "zh":
            assert CJK_RE.search(text), f"Chinese case lacks CJK characters: {cid}"
        else:
            assert not CJK_RE.search(text), f"English case contains CJK characters: {cid}"

        expected = case["expected"]
        assert expected in EXPECTED_VALUES
        assert expected in EXPECTED_BY_KIND[kind], (
            f"Unexpected label {expected!r} for kind {kind!r} in {cid}"
        )

        fragment = case["results_json_fragment"]
        assert isinstance(fragment, dict) and len(fragment) > 0
        assert any(k in fragment for k in ("estimates", "cohort_flow", "tables", "definitions"))
        doc = _hydrate_results_document(fragment)
        assert doc.schema_version == "easyicu.pi_engine.results/1"


@pytest.mark.parametrize("kind", KINDS)
def test_counts_balance_and_paraphrase_minima_per_kind(kind: str) -> None:
    cases = load_cases(kind)
    pos_label, neg_label = EXPECTED_BY_KIND[kind]

    # Minimum overall count per kind
    assert len(cases) >= 30

    # Overall positive / negative balance per kind
    expected_counts = Counter(c["expected"] for c in cases)
    assert expected_counts[pos_label] == expected_counts[neg_label], (
        f"Imbalanced positives/negatives in {kind}: {expected_counts}"
    )

    # Language counts and per-language balance
    for lang in LANGS:
        lang_cases = [c for c in cases if c["lang"] == lang]
        assert len(lang_cases) >= 12
        lang_expected = Counter(c["expected"] for c in lang_cases)
        assert lang_expected[pos_label] == lang_expected[neg_label], (
            f"Imbalanced {lang} cases in {kind}: {lang_expected}"
        )

    # Per-fact requirement: >= 3 EN and >= 2 ZH paraphrases, with positive and negative cases
    by_fact: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for case in cases:
        by_fact[_fact_key(case)].append(case)

    assert len(by_fact) >= 3
    for fact_key, fact_cases in by_fact.items():
        en_pos = [c for c in fact_cases if c["lang"] == "en" and c["expected"] == pos_label]
        en_neg = [c for c in fact_cases if c["lang"] == "en" and c["expected"] == neg_label]
        zh_pos = [c for c in fact_cases if c["lang"] == "zh" and c["expected"] == pos_label]
        zh_neg = [c for c in fact_cases if c["lang"] == "zh" and c["expected"] == neg_label]

        assert len(en_pos) >= 3, f"{fact_key} has <3 EN positive paraphrases"
        assert len(en_neg) >= 3, f"{fact_key} has <3 EN negative paraphrases"
        assert len(zh_pos) >= 2, f"{fact_key} has <2 ZH positive phrasings"
        assert len(zh_neg) >= 2, f"{fact_key} has <2 ZH negative phrasings"


def test_required_feature_coverage() -> None:
    # 1. numeric_binding features
    nb = load_cases("numeric_binding")
    nb_texts = "\n".join(c["text"] for c in nb)
    nb_pos_texts = "\n".join(c["text"] for c in nb if c["expected"] == "match")
    assert "–" in nb_pos_texts  # en-dash
    assert " to " in nb_pos_texts  # 'to' range form
    assert "1,230" in nb_pos_texts
    assert "1.23" in nb_pos_texts and any(
        e.get("estimate") == 1.234
        for c in nb
        for e in c["results_json_fragment"].get("estimates", [])
    )
    assert "24.6%" in nb_pos_texts and "0.246" in nb_pos_texts
    assert "IQR" in nb_pos_texts and "四分位距" in nb_pos_texts
    assert "P < 0.001" in nb_pos_texts and "0.0004" in nb_pos_texts
    assert "风险比 1.23，95% 置信区间 1.01–1.50；共 1,230 例" in nb_texts

    # 2. overclaim features (causal + independent in EN and ZH)
    oc_findings = "\n".join(c["text"] for c in load_cases("overclaim") if c["expected"] == "finding")
    assert "independent" in oc_findings.lower()
    assert "独立" in oc_findings
    assert any(w in oc_findings.lower() for w in ("reduced", "prevents", "caused", "causal"))
    assert any(w in oc_findings for w in ("证明", "证实", "降低了", "因果"))

    # 3. calibration_direction features (over- and under-estimation + reversals in EN and ZH)
    cd = load_cases("calibration_direction")
    cd_texts = "\n".join(c["text"] for c in cd)
    assert "overestimated" in cd_texts.lower() and "underestimated" in cd_texts.lower()
    assert "高估" in cd_texts and "低估" in cd_texts
    assert "slope" in cd_texts.lower() and "斜率" in cd_texts

    # 4. method_names features (PSM, IPTW, Cox, KM, landmark in EN and required ZH forms)
    mn_pos = "\n".join(c["text"] for c in load_cases("method_names") if c["expected"] == "match")
    for token in (
        "propensity score matching",
        "inverse probability of treatment weighting",
        "Cox proportional hazards regression",
        "Kaplan–Meier",
        "landmark",
        "倾向性评分匹配",
        "逆概率加权",
        "逆处理概率加权",
        "Cox 比例风险回归",
        "Kaplan–Meier 曲线",
        "地标分析",
    ):
        assert token in mn_pos, f"Missing required method-name phrasing: {token!r}"


def test_privacy_hygiene_no_identifiers_or_long_ints() -> None:
    cases = load_cases()
    serialized = json.dumps(cases, ensure_ascii=False)
    assert not INT7_RE.search(serialized), "Found 7+ digit integer in synthetic test set"
    lowered = serialized.lower()
    for key in FORBIDDEN_ID_KEYS:
        assert key not in lowered, f"Forbidden identifier key {key!r} found in paraphrase set"
