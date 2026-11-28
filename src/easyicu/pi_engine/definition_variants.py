import re


_SOFA = ("zero baseline SOFA", "baseline SOFA of zero", "absolute SOFA ≥ 2")
_KDIGO = ("mimic-code v3.0.1", "mimic-code")
_RRT = ("CRRT as stage 3", "stage 3 for CRRT")
_NEE = (("interval NEE",), ("nee", "norepinephrine equivalent"), ("concurrent NEE",))
_DESCRIPTORS = {
    ("sep3", "zero_baseline"): (("EasyICU zero-baseline SOFA",), ("sepsis",), _SOFA),
    ("kdigo_aki", "mimic_code_v3_0_1"): (_KDIGO, ("aki", "kdigo"), _RRT),
    ("age", "raw_anchor_age"): (("anchor_age",), ("anchor age",), ("raw anchor age",)),
    ("norepi_equiv", "norepi_equiv_interval_v1"): _NEE,
}
_CLAUSES = r"[;?!]|\.(?=\s|$)|\b(?:but|whereas|however)\b|\band (?=(?:define|use|apply|classify|follow|exclude)\b)"
_NEGATED = r"\b(?:not|never|no|[a-z]+n['’]t|without|avoid|exclud(?:e|ing)|ignore)\b"
_CONTRAST = r"\b(?:rather than|instead of)\b"
_VERSION_SUFFIX = r"(?!(?:s )?(?:version )?v?\s*\d)"
_REQUEST = r"\b(?:use|using|apply|follow|per|with|based on|according to|following|as in) (?:[a-z]+ ){0,2}"


def _words(text: str) -> str:
    text = text.lower().replace("≥", " at least ").replace(">=", " at least ")
    text = re.sub(r"(?:['’]s)?\s+(?:version\s+)?v?\s*(\d+(?:\.\d+)+)\b", r" v\1", text)
    text = re.sub(r"\bsofa\s*(?:=|of)\s*0\b(?!\.\d)", "sofa of zero", text)
    text = " ".join(re.findall(r"[a-z0-9]+", text))
    return re.sub(
        r"\bitem ?ids? (\d+(?: (?:and )?\d+)*)",
        lambda match: "itemids-" + "-".join(sorted(re.findall(r"\d+", match[1]))),
        text,
    )


def stated_definitions(question: str, source: str) -> dict[str, dict]:
    from easyicu.pi_engine.tools_data import registered_definition_versions

    advice = {}
    for clause in re.split(_CLAUSES, question.lower()):
        positive = re.sub(rf"(?:^|,)[^,]*{_NEGATED}[^,]*|{_CONTRAST}[^,]*", ",", clause)
        text = f" {_words(positive)} "
        for (key, version), (refs, terms, phrases) in _DESCRIPTORS.items():
            direct = any(f" {_words(phrase)} " in text for phrase in phrases)
            named = any(f" {_words(term)} " in text for term in (key, *terms))
            requested = any(
                re.search(rf"{_REQUEST}{_words(ref)} {_VERSION_SUFFIX}", text)
                for ref in (*refs, version, f"{key}@{version}")
            )
            entry = registered_definition_versions(key, source).get(version)
            if entry and (direct or named and requested):
                advice[entry["definition_id"]] = {
                    "code": "stated_definition",
                    "definition_id": entry["definition_id"],
                    "stated_versions": entry["pin"],
                    "reference": refs[0],
                }
    return advice


def record_pinned_definitions(record: dict, pins: dict[str, str] | None) -> None:
    for key, version in (pins or {}).items():
        family = "kdigo_aki" if key.startswith("kdigo_") else key
        targets = (record["key"], record["source_concept"])
        if key not in targets and family not in targets:
            continue
        if descriptor := _DESCRIPTORS.get((family, version)):
            identity = f"{key}@{version}"
            record.setdefault("definition_references", {})[identity] = descriptor[0][0]
            if key in targets:
                record["definition_id"] = identity
