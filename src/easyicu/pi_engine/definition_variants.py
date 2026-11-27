import re

from easyicu.api.concepts import registered_definition_versions

_SOFA = ("zero baseline SOFA", "baseline SOFA of zero", "absolute SOFA ≥ 2")
_KDIGO = ("mimic-code v3.0.1", "mimic-code")
_RRT = ("CRRT as stage 3", "stage 3 for CRRT")
_NEE = (("interval NEE",), (), ("concurrent NEE",))
_DESCRIPTORS = {
    ("sep3", "zero_baseline"): (("EasyICU zero-baseline SOFA",), ("sepsis",), _SOFA),
    ("kdigo_aki", "mimic_code_v3_0_1"): (_KDIGO, ("aki", "kdigo"), _RRT),
    ("age", "raw_anchor_age"): (("anchor_age",), (), ("raw anchor age",)),
    ("norepi_equiv", "norepi_equiv_interval_v1"): _NEE,
}
_CLAUSES = r"[;?!]|\.(?=\s|$)|\b(?:but|whereas|however)\b"
_NEGATED = r"\b(?:not|never|no|[a-z]+n t|without|avoid|exclud(?:e|ing)|ignore)\b"
_REQUEST = r"\b(?:use|using|per|based on|according to|following|as in) (?:the )?"


def _words(text: str) -> str:
    text = text.lower().replace("≥", " at least ").replace(">=", " at least ")
    text = " ".join(re.findall(r"[a-z0-9]+", text))
    return re.sub(
        r"\bitem ?ids? (\d+(?: (?:and )?\d+)*)",
        lambda match: "itemids-" + "-".join(sorted(re.findall(r"\d+", match[1]))),
        text,
    )


def stated_definitions(question: str, source: str) -> dict[str, dict]:
    advice = {}
    for clause in re.split(_CLAUSES, question.lower()):
        text = f" {_words(re.split(r'rather than|instead of', clause)[0])} "
        if re.search(_NEGATED, text):
            continue
        for (key, version), (refs, terms, phrases) in _DESCRIPTORS.items():
            direct = any(f" {_words(phrase)} " in text for phrase in phrases)
            named = any(f" {_words(term)} " in text for term in (key, *terms))
            requested = any(
                re.search(rf"{_REQUEST}{_words(ref)} (?!v?\d)", text)
                for ref in (*refs, version, f"{key}@{version}")
            )
            entry = registered_definition_versions(key, source).get(version)
            if entry and (direct or named and requested):
                advice[entry["definition_id"]] = {
                    "code": "stated_definition",
                    "definition_id": entry["definition_id"],
                    "definition_versions": entry["pin"],
                    "reference": refs[0],
                }
    return advice


def record_pinned_definitions(record: dict, pins: dict[str, str] | None) -> None:
    for key, version in (pins or {}).items():
        family = "kdigo_aki" if key.startswith("kdigo_") else key
        if descriptor := _DESCRIPTORS.get((family, version)):
            identity = f"{key}@{version}"
            record.setdefault("definition_references", {})[identity] = descriptor[0][0]
            if key in (record["key"], record["source_concept"]):
                record["definition_id"] = identity
