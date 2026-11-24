"""Read a pre-plan proposal from the question and registered trial contracts."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field, replace
from itertools import combinations
from typing import Any, Literal, Mapping

from easyicu.concept.export_metadata import concept_declares_event_status
from easyicu.databases import normalize_database_key
from easyicu.outcome_availability import (
    FIXED_HORIZON_MORTALITY_ENDPOINTS,
    OUTCOME_CONCEPT_SUPPORTED_DATABASES,
    FixedHorizonMortalityEndpoint,
    StatedHorizonMention,
    fixed_horizon_mortality_endpoint,
    fixed_horizon_mortality_endpoint_stated_by,
    stated_mortality_horizon_mentions,
    stated_mortality_setting_mentions,
    stated_mortality_settings,
)
from easyicu.research_agent.canonical_json import canonical_sha256
from easyicu.research_agent.contracts.target_trial_design import (
    MAX_GRACE_PERIOD_HOURS,
    MAX_TIME_ZERO_HOURS,
    MIN_TIME_ZERO_HOURS,
    TARGET_TRIAL_HOST_POLICY,
)
from easyicu.research_agent.planning.primary_result_contract import (
    PROPENSITY_REQUEST,
    PROPENSITY_WORDS,
    has_baseline_propensity_timing,
    named_propensity_estimators,
    propensity_effect_scale,
    propensity_estimand_supported,
)
from easyicu.research_agent.planning.target_trial_spec import MAX_TREATMENT_CONCEPTS
from easyicu.research_agent.planning.treatment_capture import (
    CaptureEntry,
    packaged_treatment_capture_registry,
)
from easyicu.utils.death_time_semantics import DEATH_STATUS
from easyicu.webserver.causal_trial_design import (
    question_treatment_concepts,
    supported_treatment_classes,
)
from easyicu.webserver.causal_trial_reading import (
    CausalTrialReading,
    causal_trial_reading,
    normalize_causal_trial_reading,
    reading_rests_on,
    time_zero_spans,
)
from easyicu.webserver.typed_choices import confirm_choice, revise_option
from easyicu.webserver.primary_cohort import ADULT_AGE_FLOOR_YEARS
from easyicu.webserver.study_intent import (
    concept_named_by,
    full_span_concepts,
)
from easyicu.webserver.target_trial_connectives import (
    EN_CONNECTIVES,
    ZH_CONNECTIVES,
)
from easyicu.webserver.target_trial_setup import (
    TargetTrialSetupError,
    TargetTrialStatement,
    read_target_trial_statement,
    target_trial_family_declared,
)

# A Chinese population topic may also use 患者中 without its opening 在.
_POPULATION = re.compile(
    r"(?:(?:in|among)\s+(?:(?P<en_qualifier>adult)\s+patients?|(?P<en_noun>adults?)|patients?|stays)"
    r"\s+with\s+(?P<en>[^,，.;；。?!？！]{2,100})"
    r"|(?:在\s*)?(?P<zh_adult>成人|成年)?\s*(?P<zh>[^,，.;；。?!？！、]{2,100}?)患者(?:中|人群))"
    r"\s*[,，.;；。?!？！]",
    re.IGNORECASE,
)
_TIME_ZERO_DIRECTIVE = re.compile(r"\b(?:set|define) $", re.IGNORECASE)
_OUTCOME_ORIGIN = re.compile(
    r"\b(?:from|after|since|following|post|starting at|as of)[ \-‐–—]+"
    r"(?:the )?ICU[ \-‐–—]+admission\b"
    r"|(?P<zh>(?:自|从)\s*入(?:住)?\s*ICU\s*(?:[后後]\s*(?:起算|算起|起)?|起算|算起|起)"
    r"|入(?:住)?\s*ICU\s*[后後])",
    re.IGNORECASE,
)
_CLAUSE_END = ",.。;?!"
_OUTCOME_PREFIX_BOUNDARY = re.compile(
    rf"(?:[{re.escape(_CLAUSE_END)}]|\b(?:for|compare)|比较|对比)$", re.IGNORECASE,
)
_OUTCOME_JOIN = re.compile(r"\s+and\s+|\s*[和及与]\s*", re.IGNORECASE)
_TRIAL_METHOD_SENTENCE = re.compile(
    r"(?:^|(?<=[.。?!]))\s*(?:"
    r"(?:use|apply)\s+(?P<en>target[\s-]+trial\s+emulation)"
    r"|(?:采用|使用)\s*(?P<zh>目标试验模拟))(?=[.。?!;；]|$)",
    re.IGNORECASE,
)
# The proposal uses the earliest supported landmark and a short initiation
# window. The timing is a study design choice, not a clinical standard.
_DEFAULT_GRACE_HOURS = 6
_EXPLICIT_CLOCK = re.compile(
    r"\btime[\s-]+zero\s+(?:as|at|is|of|set|defined|=)\s*"
    r"|(?:时间)?零点\s*(?:为|是|设为|定为|取|在)|\b(?:hour|day)\s+\d",
    re.IGNORECASE,
)
_EXPLICIT_WINDOW = re.compile(
    r"\d\s*(?:h(?:r|our)?s?|days?|分钟|小时|天)\b|\d\s*(?:分钟|小时|天)"
    r"|\b(?:grace|initiation)\s+(?:period|window)\s+(?:of|is|=)",
    re.IGNORECASE,
)
_GENERIC_DEATH = re.compile(r"\b(?:all[- ]cause\s+)?(?:mortality|deaths?)\b|(?:全因)?死亡(?:率)?", re.I)
_STATED_ADJUSTMENT = re.compile(
    r"\b(?:adjust\w*|control\w*)\s+(?:for|by)\b|\b(?:no|without)\s+adjustment\b"
    r"|(?:调整|校正|控制)(?!混杂因素)|不(?:调整|校正)",
    re.IGNORECASE,
)
_TRIAL_METHOD_SUFFIX = re.compile(
    r"\busing\s+target[\s-]+trial(?:\s+emulation)?(?=[.?!;]|$)", re.IGNORECASE,
)
_WEIGHTING_SENTENCE = re.compile(
    rf"(?:(?:^|(?<=[.。?!;；]))\s*(?:use\s+|(?:采用|使用)\s*)|(?<!without )\busing\s+)"
    rf"{PROPENSITY_WORDS}(?:\s*(?:or|或)\s*{PROPENSITY_WORDS})?(?=[.。?!;；]|$)",
    re.IGNORECASE,
)
_ANCILLARY_TREATMENT = re.compile(
    r"(?:^|(?<=[.。?!;；]))\s*(?:"
    r"(?:also\s+)?(?:assess|evaluate|consider)\s+(?P<en>[^,.;!?。；！？]{2,100}?)"
    r"\s+as\s+(?:an?\s+)?(?:ancillary|secondary)\s+treatment"
    r"|(?:另行|另外|同时)?(?:评估|考察)(?P<zh>[^,.;!?。；！？]{2,100}?)作为(?:辅助|次要)治疗"
    r")(?=[.。?!;；]|$)", re.IGNORECASE,
)
_CONTROL_REQUEST = re.compile(r"\b(?:positive|negative)[\s-]+controls?\b|(?:阳性|阴性|正向|负向)对照", re.I)
_DEFER_WITHOUT_CLOCK = re.compile(
    r"\s*(?:versus|vs\.?|against)\s+(?P<defer>(?:deferring|delaying|not starting)(?:\s+it)?)"
    r"(?=\s*(?:for\b|[,.;?!]|$))", re.IGNORECASE,
)
_PUNCTUATION = "".join(
    sorted({
        unicodedata.normalize("NFKC", token)
        for token in (*EN_CONNECTIVES, *ZH_CONNECTIVES) if not token.isalpha()
    })
)
_CONNECTIVES = re.compile(
    "|".join([
        rf"(?<!\w)(?:{'|'.join(word for word in EN_CONNECTIVES if word.isalpha())})(?!\w)",
        *(word for word in ZH_CONNECTIVES if word.isalpha()),
        rf"[{re.escape(_PUNCTUATION)}]",
    ]),
    re.IGNORECASE,
)
_LINE_BREAK = re.compile(r"[\n\r\v\f\x1c-\x1e\x85\u2028\u2029]")

_Span = tuple[int, int]
MissingTrialKey = Literal[
    "treatment", "strategies", "time_zero", "grace_period", "outcome",
    "eligibility", "adjustment", "protocol", "unread_words", "treatment_capture", "source_capability", "controls",
]


@dataclass(frozen=True)
class _Question:
    original: str
    text: str
    offsets: list[_Span]

    @classmethod
    def read(cls, original: str) -> _Question:
        folded = unicodedata.normalize("NFKC", original)
        pieces = [unicodedata.normalize("NFKC", char) for char in original]
        offsets = [
            (index, index + 1)
            for index, piece in enumerate(pieces)
            for _ in piece
        ]
        if "".join(pieces) != folded:
            # Composition or combining-mark reordering can cross character boundaries.
            # Attribute the rewritten suffix to the whole original range it came from.
            offsets = []
            previous = ""
            for end in range(1, len(original) + 1):
                current = unicodedata.normalize("NFKC", original[:end])
                shared = 0
                while shared < min(len(previous), len(current)) and previous[shared] == current[shared]:
                    shared += 1
                start = offsets[shared][0] if shared < len(offsets) else end - 1
                offsets[shared:] = [(start, end)] * (len(current) - shared)
                previous = current
        characters = []
        collapsed = []
        for match in re.finditer(r"\s+|\S", folded):
            start, end = match.span()
            if match.group().isspace():
                if start == 0 or end == len(folded):
                    continue
                characters.append(" ")
            else:
                characters.append(match.group())
            collapsed.append((offsets[start][0], offsets[end - 1][1]))
        return cls(original, "".join(characters), collapsed)

    def quote(self, start: int, end: int) -> str:
        return self.original[self.offsets[start][0]:self.offsets[end - 1][1]]

    def text_with_line_breaks(self) -> str:
        """Restore clause breaks while keeping the normalized span offsets."""
        return "".join(
            "\n" if char == " " and _LINE_BREAK.search(self.original, start, end) else char
            for char, (start, end) in zip(self.text, self.offsets)
        )

    def unread(self, spans: list[_Span]) -> list[str]:
        """Quote gaps with residual content, keeping connective words between residues."""
        connective = [False] * len(self.text)
        for match in _CONNECTIVES.finditer(self.text):
            start, end = match.span()
            connective[start:end] = [True] * (end - start)
        residual = []
        previous = 0
        for start, end in [*sorted(spans), (len(self.text), len(self.text))]:
            if any(
                not connective[index] and not self.text[index].isspace()
                for index in range(previous, start)
            ):
                left, right = previous, start
                trim = _PUNCTUATION.replace(".", "") + " "
                while self.text[left] in trim:
                    left += 1
                while self.text[right - 1] in trim:
                    right -= 1
                residual.append(self.quote(left, right))
            previous = max(previous, end)
        return residual


@dataclass(frozen=True)
class TargetTrialProposal:
    elements: list[dict[str, Any]]
    missing: list[MissingTrialKey]
    statement: TargetTrialStatement | None
    unread_words: list[str]
    continue_in_conversation: bool = False
    treatment_choices: list[dict[str, Any]] = field(default_factory=list)
    limitations: list[dict[str, str]] = field(default_factory=list)
    method_choice: dict[str, Any] | None = None
    alternative_statement: TargetTrialStatement | None = None

    def confirmation_digest(self) -> str | None:
        statement = self.statement or self.alternative_statement
        if statement is None:
            return None
        digest = statement.request()["request_sha256"]
        if self.method_choice or self.limitations:
            return canonical_sha256({
                "request_sha256": digest, "method_choice": self.method_choice,
                "limitations": self.limitations,
            })
        return digest

    def method_switch_receipt(self) -> dict[str, Any] | None:
        if not self.method_choice or self.alternative_statement is None:
            return None
        return {
            "actor": "user",
            "requested_methods": self.method_choice["requested_methods"],
            "selected_method": self.method_choice["confirm_action"],
            "basis": self.method_choice["recommendation_reason"]["en"],
        }

    def public(self, revision: int) -> dict[str, Any]:
        return {
            "elements": self.elements,
            "missing": self.missing,
            "unread_words": self.unread_words,
            "continue_in_conversation": self.continue_in_conversation,
            "treatment_choices": self.treatment_choices,
            "expected_revision": revision,
            "digest": self.confirmation_digest(),
            **({"limitations": self.limitations} if self.limitations else {}),
            **({"method_choice": self.method_choice} if self.method_choice else {}),
        }


def _indication_concept(words: str) -> str | None:
    concepts = full_span_concepts(words)
    concept = next(iter(concepts)) if len(concepts) == 1 else None
    return concept if isinstance(concept, str) and concept_declares_event_status(concept) else None


def _class_names(row: Mapping[str, Any]) -> set[str]:
    label = row["label_en"].casefold()
    return {
        row["id"].casefold(), row["label_zh"].casefold(), label,
        label.removesuffix("s"),
    }


def _loose_treatment(question: str) -> re.Match[str] | None:
    """Locate an explicit registry class next to an initiation cue."""
    names = {name for row in supported_treatment_classes() for name in _class_names(row)}
    if not names:
        return None
    alternatives = "|".join(map(re.escape, sorted(names, key=lambda name: (-len(name), name))))
    matches = list(re.finditer(
        rf"(?<![a-z0-9_])(?P<cue>early|start(?:ing)?|initiat(?:e|ing)|早期(?:启动|使用)?|启动|开始)"
        rf"[\s-]*(?P<treatment>{alternatives})(?![a-z0-9_])(?:\s+strategies\b)?",
        question, re.IGNORECASE,
    ))
    return matches[0] if len(matches) == 1 else None


def _capture_entries(database: str) -> list[CaptureEntry]:
    registry = packaged_treatment_capture_registry().registry
    return [
        entry
        for entry in registry.entries
        if entry.database == database
        and entry.absent_in_capture == "absent_row_is_no_event"
    ]


def _class_capture(agents: frozenset[str] | None, entries: list[CaptureEntry]) -> tuple[str, ...] | None:
    if not agents:
        return None
    eligible = [entry for entry in entries if set(entry.agents) <= agents]
    # Prefer the unique smallest exact cover. A broader capture changes the treatment.
    for size in range(1, min(len(eligible), MAX_TREATMENT_CONCEPTS) + 1):
        covers = [
            tuple(entry.concept for entry in group)
            for group in combinations(eligible, size)
            if {agent for entry in group for agent in entry.agents} == agents
        ]
        if covers:
            return covers[0] if len(covers) == 1 else None
    return None


def _capture_classes(entries: list[CaptureEntry]) -> list[dict[str, Any]]:
    registry = packaged_treatment_capture_registry().registry
    return [
        {"id": row["id"], "label_en": row["label_en"], "label_zh": row["label_zh"],
         "concepts": list(capture), "basis": "prepared_export"}
        for row in supported_treatment_classes()
        if (capture := _class_capture(registry.class_agents(row["id"]), entries))
    ]


def _intake_treatment(
    study: Mapping[str, Any], question: _Question, database: str,
) -> tuple[_Span, tuple[tuple[str, ...], str]] | None:
    """Use the source-checked exposure concept with its exact question wording."""
    concept = study.get("primary_exposure_concept")
    quote = str(study.get("primary_exposure") or "")
    if not isinstance(concept, str) or not concept or not quote or quote not in question.original:
        return None
    words = _Question.read(quote).text
    start = question.text.find(words)
    if not words or start < 0 or question.text.find(words, start + 1) >= 0:
        return None
    entries = [entry for entry in _capture_entries(database) if entry.concept == concept]
    if len(entries) != 1:
        return None
    registry = packaged_treatment_capture_registry().registry
    agents = frozenset(entries[0].agents)
    classes = [name for name in registry.treatment_classes if registry.class_agents(name) == agents]
    if agents and len(classes) == 1:
        return (start, start + len(words)), ((concept,), classes[0])
    return None


def _treatment(
    question: str, reading: CausalTrialReading, database: str
) -> tuple[tuple[str, ...], str] | None:
    if reading.treatment is None:
        return None
    registry = packaged_treatment_capture_registry().registry
    start, end = reading.treatment
    words = question[start:end].casefold().strip()
    explicit_classes = {
        row["id"]
        for row in supported_treatment_classes()
        if words in _class_names(row)
    }
    entries = _capture_entries(database)
    if len(explicit_classes) == 1:
        name = next(iter(explicit_classes))
        capture = _class_capture(registry.class_agents(name), entries)
        return (capture, name) if capture else None
    # A named drug must not expand to a wider class or to a broader capture.
    names = full_span_concepts(words)
    concepts = question_treatment_concepts(question, reading)
    selected = [entry for entry in entries if entry.concept in concepts]
    agents = frozenset(agent for entry in selected for agent in entry.agents)
    exact_classes = [
        name
        for name in registry.treatment_classes
        if registry.class_agents(name) == agents
    ]
    if (
        set(concepts) != names
        or set(concepts) != {entry.concept for entry in selected}
        or len(exact_classes) != 1
    ):
        return None
    return tuple(entry.concept for entry in selected), exact_classes[0]


def _draft_concepts(
    source: Mapping[str, Any], database: str, *, allow_database_only: bool,
) -> tuple[frozenset[str], bool]:
    from fastapi import HTTPException

    from easyicu.research_agent.acquisition.catalog import build_database_capability_catalog
    from easyicu.webserver.catalog import _registered_source_concepts

    # This existing catalog owner reads only the prepared-export manifest
    # and checks member presence. Database mappings are a proposal basis
    # when there is no verified package inventory.
    try:
        registered = _registered_source_concepts(dict(source))
    except (HTTPException, OSError, ValueError):
        return frozenset(), False
    if registered is not None:
        return registered, True
    if allow_database_only:
        return frozenset(build_database_capability_catalog(database).ids()), False
    return frozenset(), False


def _default_confounders(concepts: frozenset[str], database: str) -> list[dict[str, str]]:
    from easyicu.research_agent.planning.confounder_menu import (
        DEFAULT_MAX_MENU_COVARIATES,
        load_confounder_dictionary,
    )

    dictionary = load_confounder_dictionary()
    return [
        {
            "name": name,
            "clinical_rationale": "Candidate admission demographic that may affect treatment decisions and prognosis.",
            "source": "design_choice",
        }
        for name in sorted(concepts)
        if (entry := dictionary.get(name)) is not None
        and entry.target == "id_tbl"
        and entry.category == "demographics"
        and not getattr(entry, "requires_explicit_opt_in", False)
        and not getattr(entry, "depends_on", None)
        and not getattr(entry, "sub_concepts", None)
        and not getattr(entry, "source_channel_priority", None)
        and not any(
            item.index_var or item.ids for item in getattr(entry, "sources", {}).get(database, ())
        )
    ][:DEFAULT_MAX_MENU_COVARIATES]


def _default_endpoint(
    question: str, confirmed_label: Any, concepts: frozenset[str], database: str,
) -> tuple[FixedHorizonMortalityEndpoint, str, _Span, bool] | None:
    # Do not overwrite an explicit horizon, an already selected conflicting
    # endpoint, or a question that asks about multiple death settings.
    if stated_mortality_horizon_mentions(question):
        return None
    settings = stated_mortality_setting_mentions(question)
    generic = list(_GENERIC_DEATH.finditer(question))
    if len(settings) > 1 or len(generic) != 1:
        return None
    if confirmed_label:
        selected = str(confirmed_label).strip()
        stated_setting = bool(settings) and stated_mortality_settings(selected) == (settings[0].endpoint,)
        if not (_GENERIC_DEATH.fullmatch(selected) or stated_setting):
            return None
    span = (settings[0].start, settings[0].end) if settings else generic[0].span()
    for endpoint in sorted(FIXED_HORIZON_MORTALITY_ENDPOINTS.values(), key=lambda row: row.horizon_days):
        if (
            {endpoint.event_concept, endpoint.followup_concept} <= concepts
            and database in OUTCOME_CONCEPT_SUPPORTED_DATABASES.get(endpoint.event_concept, ())
        ):
            return endpoint, f"{endpoint.horizon_days}-day all-cause mortality from ICU admission", span, bool(settings)
    return None


def _proposal_adjustments(
    study: Mapping[str, Any], question: _Question,
) -> tuple[list[dict[str, str]], list[_Span]]:
    rows = study.get("stated_adjustments") or ()
    if any(
        isinstance(row, Mapping) and row.get("field") == "stated_adjustments"
        for row in study.get("stated_variables_unread") or ()
    ):
        return [], []
    if not rows or any(
        not isinstance(row, Mapping)
        or row.get("source_status") != "available"
        or not row.get("concept")
        or not row.get("words")
        or not row.get("variable")
        or str(row["words"]) not in question.original
        for row in rows
    ):
        return [], []
    by_quote: dict[str, set[str]] = {}
    for row in rows:
        words = _Question.read(str(row["words"])).text
        by_quote.setdefault(words, set()).add(str(row["concept"]))

    spans = []
    for words, concepts in by_quote.items():
        span = _adjustment_span(question.text, words, concepts)
        if span is None:
            return [], []
        spans.append(span)
    return (
        [
            {
                "name": str(row["concept"]),
                "clinical_rationale": str(row["words"])
                if len(str(row["words"])) >= 16
                else "Baseline adjustment requested by the researcher.",
                "source": "question",
            }
            for row in rows
        ],
        spans,
    )


def _adjustment_span(question: str, words: str, concepts: set[str]) -> _Span | None:
    """Read a stated list of exact variable names and its adjustment syntax."""
    # The two clause forms permit timing connectors only with an adjustment verb.
    prefix = (
        r"(?:(?:在|经)\s*)?(?:调整|校正|矫正|控制)\s*"
        r"|(?<!\w)(?:after\s+)?(?:adjust(?:ed|ing|ment)?\s+(?:for|by)|"
        r"controll?(?:ed|ing)\s+for|accounting\s+for)\s+"
    )
    join = r"(?:\s*[,、]\s*(?:and\s+)?|\s+and\s+|\s*[和与及]\s*)"
    end = r"(?:\s*[后後](?=\s*(?:[,。;!?]|比较|对比|$)))?(?![a-z0-9_])"
    cue = re.match(prefix, words, re.IGNORECASE)
    if cue is None:
        return None
    body = re.sub(r"\s*[后後]$", "", words[cue.end():])
    readings = [full_span_concepts(name) for name in re.split(join, body, flags=re.IGNORECASE)]
    if any(len(names) != 1 for names in readings) or set().union(*readings) != concepts:
        return None
    body = re.escape(body)
    pattern = re.compile(rf"(?:{prefix}){body}{end}", re.IGNORECASE)
    matches = [
        match.span() for match in pattern.finditer(question) if words in match.group()
    ]
    return matches[0] if len(matches) == 1 else None


def _fixed_outcome(
    wording: _Question,
    confirmed_label: Any,
    database: str,
    other_spans: list[_Span],
) -> tuple[
    FixedHorizonMortalityEndpoint,
    StatedHorizonMention,
    list[tuple[FixedHorizonMortalityEndpoint | None, StatedHorizonMention]],
] | None:
    # Read the primary from its confirmation when the question states more
    # than one horizon. Its proof remains the exact words of the question.
    label_wording = _Question.read(str(confirmed_label or ""))
    label = label_wording.text
    confirmed = {
        fixed_horizon_mortality_endpoint_stated_by(item.horizon)
        for item in stated_mortality_horizon_mentions(
            label_wording.text_with_line_breaks(), exact_mortality=True,
        )
    }
    registered = fixed_horizon_mortality_endpoint(label)
    if registered is not None:
        confirmed.add(registered)
    if (
        label
        and not confirmed
        and (
            stated_mortality_settings(label)
            or concept_named_by(label, include_catalog_labels=True) != DEATH_STATUS
        )
    ):
        return None
    outcome_text = wording.text_with_line_breaks()
    mentions = [
        (fixed_horizon_mortality_endpoint_stated_by(item.horizon), item)
        for item in stated_mortality_horizon_mentions(outcome_text)
    ]
    candidates = {endpoint for endpoint, _ in mentions}
    if confirmed:
        candidates = candidates & confirmed if len(confirmed) == 1 else set()
    if len(candidates) != 1:
        return None
    endpoint = next(iter(candidates))
    if endpoint is None or database not in OUTCOME_CONCEPT_SUPPORTED_DATABASES.get(
        endpoint.event_concept, ()
    ):
        return None
    exact_mentions = set(stated_mortality_horizon_mentions(outcome_text, exact_mortality=True))
    exact_candidates = [item for candidate, item in mentions if candidate == endpoint and item in exact_mentions]
    if not exact_candidates:
        return None
    primary = exact_candidates[0]
    cover_all = all(item in exact_mentions for _, item in mentions)
    if len(mentions) > 1 and registered != endpoint:
        question = wording.text
        folded_label = label.casefold()
        for item in exact_candidates:
            span = _mortality_span(question, item)
            adjacent = tuple(
                _mortality_span(question, neighbor) for _, neighbor in mentions if neighbor != item
            ) if cover_all else ()
            attached = _outcome_span(question, endpoint, span, other_spans, adjacent)
            if folded_label in {question[slice(*part)].casefold() for part in (span, attached)}:
                primary = item
                break
        else:
            return None
    return endpoint, primary, mentions if cover_all else [(endpoint, primary)]


def _mortality_span(question: str, mention: StatedHorizonMention) -> _Span:
    end = mention.end
    if question[end:end + 1] == "率" and question[end - 1] in "亡死":
        end += 1
    return mention.start, end


def _outcome_span(
    question: str,
    endpoint: FixedHorizonMortalityEndpoint | None,
    span: _Span,
    other_spans: list[_Span],
    adjacent: tuple[_Span, ...] = (),
    *,
    cover_join: bool = False,
) -> _Span:
    """Read the endpoint with an immediately attached, encoded ICU origin."""
    start, end = span
    if endpoint is None or endpoint.time_origin != "icu_admission":
        return start, end

    def independent(begin: int, stop: int) -> bool:
        return all(stop <= left or begin >= right for left, right in (*other_spans, *adjacent))

    def joined_right(stop: int) -> int | None:
        return next(
            (left for left, _ in adjacent if _OUTCOME_JOIN.fullmatch(question, stop, left)),
            None,
        )

    prefixes = [
        (match.start(), previous)
        for match in _OUTCOME_ORIGIN.finditer(question, 0, start)
        if question[match.end():start].strip() in (("", "的") if match["zh"] else ("",))
        and independent(match.start(), start)
        and (
            (previous := next(
                (right for _, right in adjacent if _OUTCOME_JOIN.fullmatch(question, right, match.start())),
                None,
            )) is not None
            or not (before := question[:match.start()].rstrip())
            or _OUTCOME_PREFIX_BOUNDARY.search(before)
        )
    ]
    suffix = _OUTCOME_ORIGIN.match(question, end + int(question[end:end + 1] == " "))
    if suffix and (
        (
            (after := question[suffix.end():].lstrip())
            and after[0] not in _CLAUSE_END
            and joined_right(suffix.end()) is None
        )
        or not independent(end, suffix.end())
    ):
        suffix = None
    if prefixes and suffix is None:
        origin_start, previous = prefixes[-1]
        start = previous if cover_join and previous is not None else origin_start
    if suffix and not prefixes:
        end = suffix.end()
    if cover_join and (following := joined_right(end)) is not None:
        end = following
    return start, end


def _trial_reading(study: Mapping[str, Any], wording: _Question) -> CausalTrialReading | None:
    reading = causal_trial_reading(wording.text)
    if reading is not None or not target_trial_family_declared(study):
        return reading
    try:
        stored = normalize_causal_trial_reading(study.get("causal_trial_reading"))
    except ValueError:
        return None
    if not stored or not reading_rests_on(stored, wording.original):
        return None
    # The intake record establishes intent. It carries quotes without the
    # offsets and typed values needed to mark trial coordinates as read.
    return CausalTrialReading(source=stored["source"], elements=())


def _ancillary_treatment_limitations(
    wording: _Question, reading: CausalTrialReading, database: str, concepts: frozenset[str],
    covered: list[_Span],
) -> list[dict[str, str]]:
    """Record an explicit ancillary clause whose exact treatment capture is unavailable."""
    limitations = []
    for match in _ANCILLARY_TREATMENT.finditer(wording.text):
        span = match.span(match.lastgroup)
        capture = _treatment(wording.text, replace(reading, treatment=span), database)
        if capture and set(capture[0]) <= concepts:
            continue
        covered.append(match.span())
        quote = wording.quote(*span)
        limitations.append({
            "code": "ancillary_treatment_unavailable",
            "text": f"The selected source has no verified treatment definition for the ancillary treatment “{quote}”. The primary treatment comparison remains the scope of this plan.",
            "text_zh": f"所选数据源无法核验辅助治疗“{quote}”的定义。计划保留主要治疗比较。",
        })
    return limitations


def _method_confirmation(requested: dict[str, str], *, has_alternative: bool, grace_period: bool) -> dict[str, Any]:
    if grace_period:
        en = "Treatment can start during the grace period. A baseline propensity score cannot assign those strategies at time zero. Clone, censor and weight accounts for adherence after time zero."
        zh = "治疗可在宽限期内启动，基线倾向评分无法在零时点分配这些策略。克隆、删失和加权可处理零时点后的策略依从性。"
    else:
        en = "The baseline propensity analysis requires verified binary treatment at time zero, a pretreatment adjustment set and a compatible outcome and effect scale."
        zh = "基线倾向评分分析需要已核验的零时点二分类治疗、治疗前调整集，以及受支持的结局与效应尺度。"
    options = [
        revise_option(
            key, f"Keep {quote} and revise the design", f"保留 {quote} 并修订设计",
            f"Keep {quote} as the primary estimator. Revise the data or design to provide a baseline treatment contrast and a supported outcome model: ",
            f"保留 {quote} 为主要估计方法。请修订数据或设计，提供基线治疗比较及受支持的结局模型：",
        )
        for key, quote in requested.items()
    ]
    metadata: dict[str, Any] = {
        "recommendation_reason": {"en": en, "zh": zh},
        "forward_action": options[0]["option_id"],
        "propensity_unavailable_reason": "post_baseline_strategy" if grace_period else "baseline_coordinates_unverified",
    }
    if has_alternative:
        alternate = TARGET_TRIAL_HOST_POLICY["method"]
        metadata.update(confirm_choice(alternate, en, zh))
        options.insert(0, {
            "option_id": alternate, "kind": "decision",
            "label_en": "Confirm switch to clone, censor and weight",
            "label_zh": "确认改用克隆、删失和加权",
            "effect_en": "Record the change of estimator and compile the trial for review.",
            "effect_zh": "记录估计方法变更，并编译试验供审核。",
        })
    return {"requested_methods": list(requested), "options": options, **metadata}


def baseline_propensity_choice(study: Mapping[str, Any]) -> dict[str, Any] | None:
    """Preview the baseline method using source and study metadata only."""
    question = str(study.get("question") or "")
    methods = named_propensity_estimators(question)
    source = study.get("data_source")
    if (len(methods) != 1 or not has_baseline_propensity_timing(question)
            or not propensity_estimand_supported(question, methods[0]) or not isinstance(source, Mapping)):
        return None
    from easyicu.research_agent.acquisition.catalog import build_database_capability_catalog, catalog_endpoint
    from easyicu.webserver import study_contexts
    from easyicu.webserver.catalog import _registered_source_concepts
    from easyicu.webserver.study_scientific_configuration import ScientificConfiguration

    configuration = ScientificConfiguration.inspect(study)
    treatment = configuration.executable_primary_exposure()
    outcome = configuration.executable_target_outcome()
    covariates = configuration.covariates()
    roles = study.get("covariate_temporal_roles") or {}
    if (
        not treatment or not outcome or treatment == outcome
        or configuration.covariate_selection() != "exact" or not covariates
        or not set(covariates) <= set(roles)
        or any(roles[name] not in {"baseline_static", "at_or_before_time_zero"} for name in covariates)
        or {treatment, outcome} & set(covariates)
        or study_contexts.primary_cohort_selection_mode(study) != "all_input_rows"
    ):
        return None
    try:
        database = normalize_database_key(str(source.get("database") or ""))
    except KeyError:
        return None
    available = _registered_source_concepts(dict(source))
    if available is None or not {treatment, outcome, *covariates} <= available:
        return None
    catalog = {item.concept_id: item for item in build_database_capability_catalog(database).concepts}
    if treatment not in catalog or catalog[treatment].column_role != "event_status" or outcome not in catalog:
        return None
    endpoint = catalog_endpoint(catalog[outcome], column=outcome)
    scale = propensity_effect_scale(question, endpoint.kind if endpoint else None)
    if scale is None:
        return None
    method = methods[0]
    return {"estimator": method, "effect_scale": scale}


def target_trial_proposal(study: Mapping[str, Any]) -> TargetTrialProposal | None:
    wording = _Question.read(str(study.get("question") or ""))
    question = wording.text
    reading = _trial_reading(study, wording)
    source = study.get("data_source")
    if (
        reading is None
        or not isinstance(source, Mapping)
        or not source.get("database")
        or not source.get("path")
    ):
        return None
    try:
        database = normalize_database_key(str(source["database"]))
    except KeyError:
        return None

    evidence = {item.element: wording.quote(item.start, item.end) for item in reading.elements}
    elements: list[dict[str, Any]] = []
    missing: list[MissingTrialKey] = []
    covered: list[_Span] = []

    def add(
        key: str, quote: str, *, default: bool = False, typed: Any = None, basis: str = "",
    ) -> dict[str, str]:
        origin = "design_choice" if default else "question"
        row: dict[str, Any] = {"key": key, "value": quote, "source": origin}
        if typed is not None:
            row["typed_value"] = typed
        if basis:
            row["basis"] = basis
        elements.append(row)
        return {"quote": quote[:160], "source": origin}

    spec: dict[str, Any] = {}
    intake = _intake_treatment(study, wording, database) if reading.treatment is None else None
    loose = _loose_treatment(question) if reading.treatment is None and intake is None else None
    if loose:
        reading = replace(reading, treatment=loose.span("treatment"))
    treatment_span = intake[0] if intake else reading.treatment
    treatment = intake[1] if intake else _treatment(question, reading, database)
    named_class = reading.treatment is not None and (
        loose is not None or (
            treatment is None
            and any(question[slice(*reading.treatment)].casefold() in _class_names(row)
                    for row in supported_treatment_classes())
        )
    )
    concepts, package_verified = _draft_concepts(source, database, allow_database_only=named_class)
    default_basis = "prepared_export" if package_verified else "database_capability"
    if treatment_span and (treatment or named_class):
        start, end = treatment_span
        covered.append((start, end))
        treatment_words = wording.quote(start, end)
        if treatment:
            spec["treatment"] = {
                **add("treatment", treatment_words, typed=treatment[1]),
                "concepts": treatment[0],
                "treatment_class": treatment[1],
            }
            add("treatment_capture", ", ".join(treatment[0]), default=True, typed=treatment[0])
        else:
            add("treatment", treatment_words, typed=treatment_words)
        if not treatment or (package_verified and not set(treatment[0]) <= concepts):
            missing.append("treatment_capture")
    else:
        missing.append("treatment")

    strategy_spans = {
        item.element: (item.start, item.end)
        for item in reading.elements
        if item.element in {"initiate_strategy", "defer_strategy"}
    }
    initiate, defer = evidence.get("initiate_strategy"), evidence.get("defer_strategy")
    initiation = strategy_spans.get("initiate_strategy")
    deferral = strategy_spans.get("defer_strategy")
    if loose:
        covered.append(loose.span())
        loose_defer = _DEFER_WITHOUT_CLOCK.match(question, loose.end())
        if loose_defer and loose["cue"].casefold() != "early":
            initiate, defer = wording.quote(*loose.span()), wording.quote(*loose_defer.span("defer"))
            deferral = loose_defer.span()
    if initiation and reading.treatment:
        # The strategy reader locates the treatment. Its own reader must account for the name.
        covered.extend([(initiation[0], reading.treatment[0]), (reading.treatment[1], initiation[1])])
    # The shape reader can spot "never" as causal. A lifelong ban is a different strategy.
    if initiate and defer and deferral and not question[slice(*deferral)].lower().startswith("never "):
        covered.append(deferral)
        spec["strategies"] = {
            **add("strategies", f"{initiate} / {defer}"),
            # Labels are descriptive. The executable definitions are fixed by the trial contract.
            "initiate_label": initiate[:80],
            "defer_label": defer[:80],
        }
    else:
        missing.append("strategies")
    if "strategies" in spec or loose:
        add(
            "strategy_window", "", default=True,
            typed={"window_starts_at": "time_zero", "deferral_after_window": "unrestricted"},
        )

    population = _POPULATION.match(question)
    zero_spans = time_zero_spans(question)
    zero, grace = reading.time_zero_hours, reading.grace_period_hours
    zero_words = evidence.get("time_zero")
    if (
        zero_words
        and zero is not None
        and zero.is_integer()
        and MIN_TIME_ZERO_HOURS <= zero <= MAX_TIME_ZERO_HOURS
        and len(zero_spans) == 1
    ):
        start, end = zero_spans[0]
        directive = _TIME_ZERO_DIRECTIVE.search(question[:start])
        covered.append((directive.start() if directive else start, end))
        spec["time_zero"] = {
            **add("time_zero", zero_words, typed={"hours_after_icu_admission": int(zero)}),
            "hours_after_icu_admission": int(zero),
        }
    elif concepts and not zero_spans and not _EXPLICIT_CLOCK.search(question):
        zero = MIN_TIME_ZERO_HOURS
        value = {"hours_after_icu_admission": zero}
        spec["time_zero"] = {
            **add("time_zero", f"{zero} h after ICU admission", default=True, typed=value, basis="trial_timing"),
            **value,
        }
    else:
        missing.append("time_zero")
    indication = None
    if population:
        indication = _indication_concept((population["en"] or population["zh"]).strip())
    confounders, adjustment_spans = _proposal_adjustments(study, wording)

    neighbors = [*covered, *adjustment_spans, *((item.start, item.end) for item in reading.elements)]
    if population:
        neighbors.append(population.span())
    outcome = _fixed_outcome(wording, study.get("outcome"), database, neighbors)
    endpoint = None
    if outcome:
        endpoint, primary, mentions = outcome
        for candidate, mention in mentions:
            covered.append(_outcome_span(
                question, candidate, _mortality_span(question, mention),
                neighbors,
                tuple(_mortality_span(question, item) for _, item in mentions if item != mention),
                cover_join=True,
            ))
        spec["outcome"] = {
            **add("outcome", wording.quote(*_mortality_span(question, primary)), typed={
                "endpoint": endpoint.event_concept,
                "horizon_days": endpoint.horizon_days,
                "time_origin": endpoint.time_origin,
            }),
            "endpoint": endpoint.event_concept,
        }
        add("outcome_origin", endpoint.time_origin, default=True)
    elif concepts and (fallback := _default_endpoint(question, study.get("outcome"), concepts, database)):
        endpoint, proposed, span, changes_setting = fallback
        covered.append(span)
        value = {
            "endpoint": endpoint.event_concept,
            "horizon_days": endpoint.horizon_days,
            "time_origin": endpoint.time_origin,
        }
        display = f"{proposed} (requested: {wording.quote(*span)})" if changes_setting else proposed
        spec["outcome"] = {
            **add("outcome", display, default=True, typed=value,
                  basis="changed_outcome" if changes_setting else default_basis),
            "endpoint": endpoint.event_concept,
        }
    if (
        grace is not None
        and grace.is_integer()
        and 1 <= grace <= MAX_GRACE_PERIOD_HOURS
        and initiate
    ):
        spec["grace_period"] = {
            **add("grace_period", initiate, typed={"hours": int(grace)}),
            "hours": int(grace),
        }
    elif concepts and grace is None and not any(_EXPLICIT_WINDOW.search(words) for words in wording.unread(covered)):
        value = {"hours": min(_DEFAULT_GRACE_HOURS, MAX_GRACE_PERIOD_HOURS)}
        spec["grace_period"] = {
            **add("grace_period", f"{value['hours']} h from time zero", default=True, typed=value, basis="trial_timing"),
            **value,
        }
    else:
        missing.append("grace_period")
    if endpoint is None:
        missing.append("outcome")

    criteria = []
    if population and indication:
        start, end = population.span()
        covered.append((start, end))
        population_words = wording.quote(start, end - 1).rstrip()
    if population and indication and "time_zero" in spec and (not loose or indication in concepts):
        criteria.append(
            {
                "id": "c1",
                "role": "include",
                "kind": "condition_present",
                "quote": population_words,
                "source": "question",
                "concepts_all_of": [indication],
                "window": {"start_hours": 0, "end_hours": int(zero)},
            }
        )
        spec["indication"] = {**add("eligibility", population_words, typed=criteria[0]), "criterion_ids": ["c1"]}
        adult_group = next(
            (name for name in ("en_qualifier", "en_noun", "zh_adult") if population[name]),
            None,
        )
        if adult_group:
            criteria.append(
                {
                    "id": "c2",
                    "role": "include",
                    "kind": "age_years",
                    "quote": wording.quote(*population.span(adult_group)),
                    "source": "question",
                    "min_years": ADULT_AGE_FLOOR_YEARS,
                }
            )
            add("adult_minimum_age", str(ADULT_AGE_FLOOR_YEARS), default=True)
    else:
        missing.append("eligibility")
    if criteria or concepts:
        add(
            "eligibility_at_zero", "", default=True,
            typed={"indication_before_time_zero": True, "alive_and_in_icu": True, "no_prior_recorded_start": True},
        )

    if confounders:
        covered.extend(adjustment_spans)
        names = [row["name"] for row in confounders]
        add("adjustment", ", ".join(names), typed=names)
        spec["confounders"] = confounders
    elif (
        concepts
        and not study.get("stated_adjustments")
        and not study.get("stated_variables_unread")
        and not _STATED_ADJUSTMENT.search(question)
        and (defaults := _default_confounders(concepts, database))
    ):
        names = [row["name"] for row in defaults]
        add("adjustment", ", ".join(names), default=True, typed=names, basis=default_basis)
        spec["confounders"] = defaults
    else:
        missing.append("adjustment")

    method = _TRIAL_METHOD_SENTENCE.search(question)
    if method and any(
        item.element == "causal_method"
        and (item.start, item.end) == method.span(method.lastgroup)
        for item in reading.elements
    ):
        covered.append(method.span())

    limitations = (
        _ancillary_treatment_limitations(wording, reading, database, concepts, covered)
        if package_verified and treatment and set(treatment[0]) <= concepts else []
    )
    requested: dict[str, str] = {}
    for clause in _WEIGHTING_SENTENCE.finditer(question):
        covered.append(clause.span())
        for match in PROPENSITY_REQUEST.finditer(question, *clause.span()):
            if match.lastgroup:
                requested.setdefault(match.lastgroup, wording.quote(*match.span()))
    named_methods = named_propensity_estimators(question)
    for match in PROPENSITY_REQUEST.finditer(question):
        if match.lastgroup in named_methods:
            requested.setdefault(match.lastgroup, wording.quote(*match.span()))
    drafted_values = bool(concepts and {"time_zero", "grace_period", "outcome"} & spec.keys())
    if drafted_values:
        if endpoint and "time_zero" in spec:
            add(
                "follow_up", f"From time zero until death or day {endpoint.horizon_days} after ICU admission",
                default=True, typed={"end_days_after_icu_admission": endpoint.horizon_days},
            )
        covered.extend(match.span() for match in _TRIAL_METHOD_SUFFIX.finditer(question))
        if not requested:
            design = study.get("analysis_design") or {}
            method_text = "Clone, censor and weight with inverse-probability-of-censoring weights"
            if design.get("cluster_unit") == "patient":
                method_text += " and patient-level resampling"
            add("method", method_text, default=True, typed=TARGET_TRIAL_HOST_POLICY["method"], basis="trial_method")
            add(
                "diagnostics",
                "Check covariate balance, overlap and extreme weights. Compare untruncated, truncated and unweighted estimates. "
                "Discuss confounding by indication and the exchangeability assumption.",
                default=True,
                basis="trial_method",
            )
        if _CONTROL_REQUEST.search(question):
            missing.append("controls")
        if not package_verified:
            missing.append("source_capability")

    unread_words = wording.unread(covered)
    if unread_words:
        missing.append("unread_words")

    statement = None
    if not missing:
        try:
            statement = read_target_trial_statement(
                {"spec": spec, "population_spec": {"criteria": criteria}}
            )
        except TargetTrialSetupError:
            missing.append("protocol")
    if requested:
        value = " / ".join(requested.values())
        if statement is not None or not drafted_values:
            add("method", value, typed=next(iter(requested)))
        else:
            # Partial drafts keep the trial-only estimator preview for existing
            # readers. The requested method and its action carry the active choice.
            add("requested_method", value, typed=next(iter(requested)))
            add(
                "method", f"Clone, censor and weight (trial alternative to {value})",
                default=True, typed=TARGET_TRIAL_HOST_POLICY["method"], basis="method_alternative",
            )
    treatment_choices = []
    if package_verified and {"treatment", "treatment_capture"}.intersection(missing):
        treatment_choices = _capture_classes([
            entry for entry in _capture_entries(database) if entry.concept in concepts
        ])
    return TargetTrialProposal(
        elements=elements, missing=missing, statement=statement if not requested else None,
        unread_words=unread_words, continue_in_conversation=bool(missing),
        treatment_choices=treatment_choices, limitations=limitations,
        method_choice=_method_confirmation(
            requested, has_alternative=statement is not None,
            grace_period={"strategies", "grace_period"} <= spec.keys()
            and not has_baseline_propensity_timing(question),
        ) if requested else None,
        alternative_statement=statement if requested else None,
    )
