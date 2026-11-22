"""Typed study-intent extraction for the Copilot front door.

Owner of ONE responsibility: turning a user's own sentence into a typed,
closed-set ``StudyContract`` proposal, plus an explicit list of the slots it
could **not** read.

Why this module exists
----------------------
The conversational front door used to infer intent with three regexes over the
question text and then fill every remaining slot from module-level defaults
(``exposure='lactate'``, ``outcome='In-hospital mortality'``, population pinned
to ``Sepsis-3``). A question about fluid balance and AKI therefore became a
question about lactate and mortality, and that substituted string was what got
submitted, persisted and bound to evidence.

The contract here is deliberately narrow:

* Slots come from **closed sets** or from the project's own concept catalog.
* A slot that cannot be read from the user's words stays ``None`` and is named
  in ``unread``. Nothing is ever filled from a default. A caller that wants a
  value must ask the user.
* The LLM path is optional and gated. When it is unavailable, refused, or
  returns anything that fails validation, the deterministic reader answers and
  the reason is reported. The extractor never invents to stay useful.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Any, Callable, Dict, Iterator, List, Literal, Mapping, Optional, Tuple

from easyicu.ai_optin import AIOptInError
from easyicu.outcome_availability import (
    FIXED_HORIZON_MORTALITY_ENDPOINTS,
    ICU_DEATH,
    fixed_horizon_mortality_endpoint_stated_by,
    mortality_horizon_spans,
    stated_mean_survival_mentions,
    stated_mortality_horizon_mentions,
    stated_mortality_setting_mentions,
)
from easyicu.research_agent.planning.analysis_types import COMPETING_EVENT_TERMS
from easyicu.research_agent.research_context.question_abbreviations import (
    clinical_abbreviation_patterns,
    question_abbreviation_readings,
)
from easyicu.research_agent.research_context.temporal_semantics import (
    event_anchored_spans,
)
from easyicu.webserver.causal_trial_reading import time_zero_spans
from easyicu.webserver import provider_adapter
from easyicu.webserver.provider_gate import ProviderGateError, resolve_provider_gate

__all__ = [
    "KEYWORD_PROVENANCE",
    "ANALYSIS_FAMILIES",
    "OUTCOME_TYPES",
    "StudyIntentError",
    "catalog_named_concepts",
    "concept_named_by",
    "extract_study_intent",
    "deterministic_intent",
    "explicit_outcome_concepts",
    "explicit_exposure_aggregation",
    "explicit_landmark_hours",
    "full_span_concepts",
    "stated_comparison_groupings",
    "stated_treatment_uses",
    "StatedTreatmentUse",
    "named_study_concepts",
    "stated_population_conditions",
    "stated_population_restrictions",
    "substance_forms",
    "substance_reading",
    "SLOTS",
]

# --------------------------------------------------------------------------
# Closed sets. A value outside these is rejected, never coerced.
# --------------------------------------------------------------------------
ANALYSIS_FAMILIES: Tuple[str, ...] = (
    "description",
    "association",
    "prediction",
    "survival",
    "causal",
    "trajectory",
    "cross_database",
    "data_quality",
)
OUTCOME_TYPES: Tuple[str, ...] = (
    "binary",
    "continuous",
    "time_to_event",
    "ordinal",
    "count",
)
SLOTS: Tuple[str, ...] = (
    "population",
    "exposure",
    "outcome",
    "outcome_type",
    "time_window_hours",
    "comparator",
    "analysis_family",
)

_MAX_QUESTION_CHARS = 1200
_MAX_SLOT_CHARS = 160


class StudyIntentError(ValueError):
    """Raised when the request itself is unusable (not when a slot is unread)."""

    def __init__(self, detail: Dict[str, Any]) -> None:
        super().__init__(str(detail.get("error") or "study_intent_error"))
        self.detail = detail


# --------------------------------------------------------------------------
# Vocabulary, grounded in the project's own concept catalog.
# --------------------------------------------------------------------------
def _concept_groups() -> Dict[str, List[str]]:
    try:
        from easyicu.concept.catalog import CONCEPT_GROUPS_INTERNAL

        return {str(k): [str(c) for c in v] for k, v in CONCEPT_GROUPS_INTERNAL.items()}
    except Exception:  # pragma: no cover - catalog is optional at import time
        return {}


# The closed fixed-horizon mortality concepts are read by the shared horizon
# reader: "28-day mortality", "survival to day 90", "one-year survival" and
# "随访一年" each name the one closed endpoint their horizon admits.  A horizon
# no closed endpoint admits ("30-day mortality") is left to the generic
# mortality reading.
_FIXED_HORIZON_MORTALITY = "fixed_horizon_mortality"
# Death in the ICU is read by the shared setting reader: "ICU mortality",
# "death in the ICU", 「ICU 死亡率」「ICU 内死亡」「死于 ICU」 name the native
# ICU death endpoint, never the dictionary's hospital ``death``.
_ICU_DEATH_SETTING = "icu_death_setting"

# Clinical phrasings (EN + ZH) mapped onto catalog concept ids. This is a
# reading aid, not an allowlist of what a study may be about: an unmatched
# phrase yields an unread slot, never a default.
_PHRASE_TO_CONCEPT: Tuple[Tuple[str, str], ...] = (
    # A spelled-out catalog name is read by its own name ("lactate
    # dehydrogenase" is ldh, not lactate): see ``_resolved_reading``.  These are
    # the abbreviations and name variants the catalog does not spell.
    *clinical_abbreviation_patterns(),
    (r"\bldh\b", "ldh"),
    (r"\bhba1c\b|\ba1c\b|glyc(?:ated|osylated)\s+h(?:ae|e)moglobin", "hba1c"),
    (r"\bnlr\b", "nlr"),
    (r"lactate|乳酸", "lact"),
    (r"\bsofa-?2\b|sofa2", "sofa2"),
    (r"\bsofa\b", "sofa"),
    (r"\bqsofa\b", "qsofa"),
    (r"\bsaps\s*3\b|saps3", "saps3"),
    (r"\bapache\b", "apache_iv"),
    (r"charlson|查尔森", "charlson"),
    (r"creatinine|肌酐", "crea"),
    (r"\bbun\b|尿素氮", "bun"),
    (r"bilirubin|胆红素", "bili"),
    (r"platelet|血小板", "plt"),
    (r"albumin|白蛋白", "alb"),
    (r"h(ae|e)moglobin|血红蛋白", "hgb"),
    (r"\bwbc\b|white cell|白细胞", "wbc"),
    (r"酸碱", "ph"),
    (r"base excess|碱剩余", "be"),
    (r"heart rate|心率", "hr"),
    (r"\bmap\b|mean arterial|平均动脉压", "map"),
    (r"blood pressure|血压", "sbp"),
    (r"temperature|体温|发热", "temp"),
    (r"spo2|血氧饱和度", "spo2"),
    (r"pa[o/]?2\s*/\s*fio2|p/f ratio|pafi|氧合指数", "pafi"),
    (r"fio2", "fio2"),
    (r"\bpeep\b", "peep"),
    (r"tidal volume|潮气量", "tidal_vol"),
    (r"mechanical ventilation|ventilat|机械通气|插管", "vent_ind"),
    (r"norepinephrine|noradrenaline|去甲肾上腺素", "norepi_rate"),
    (r"vasopressor|升压药|血管活性药", "norepi_equiv"),
    (r"antibiotic|抗生素|抗菌药", "abx"),
    (r"corticosteroid|steroid|激素|糖皮质", "cort"),
    (r"fluid balance|液体平衡|液体正平衡|入出量|液体复苏", "fluid_balance"),
    (r"urine output|尿量", "urine"),
    (r"\brrt\b|renal replacement|dialysis|透析|肾脏替代", "rrt"),
    # Specific before general: "KDIGO AKI stage" is aki_stage, not aki.
    (r"kdigo|aki stage|aki 分期|肾损伤分期", "aki_stage"),
    (r"\baki\b|acute kidney|急性肾损伤|肾损伤", "aki"),
    (r"\bgcs\b|glasgow|昏迷评分", "gcs"),
    (r"\brass\b|镇静评分", "rass"),
    (r"delirium|谵妄", "gcs"),
    (r"sofa-?2.{0,20}(?:sepsis|脓毒症)|(?:sepsis|脓毒症).{0,20}sofa-?2", "sep3_sofa2"),
    (r"sepsis-?3|脓毒症|sepsis", "sep3"),
    (r"suspected infection|疑似感染", "susp_inf"),
    (r"circulatory failure|循环衰竭|休克", "circ_failure"),
    (r"\bbmi\b|体重指数", "bmi"),
    (r"\bage\b|年龄", "age"),
    (r"\bsex\b|gender|性别", "sex"),
    (r"\badmission (?:type|category)\b|\btype of admission\b|入院类型|入院类别|入科类型", "adm"),
    (r"\bicu\s*(?:unit\s*)?types?\b|\btypes? of (?:icus?|intensive care units?)\b|\bunit\s*types?\b|\bunittype\b|"
     r"icu\s*(?:病房)?类型|监护(?:室|病房)类型", "icu_unit_type"),
    # 「ICU 住院死亡率」 is ICU death, read by the setting reader below.
    (r"in-?hospital mortality|hospital mortality|院内死亡|住院death|(?<!icu)(?<!icu )住院死亡", "death"),
    (_FIXED_HORIZON_MORTALITY, _FIXED_HORIZON_MORTALITY),
    (_ICU_DEATH_SETTING, _ICU_DEATH_SETTING),
    (r"mortality|death|死亡|病死", "death"),
    (r"icu\s*(?:住院)?(?:时长|时间)|重症监护(?:室)?住院(?:时长|时间)|length of stay|\blos\b|住院(?:总)?(?:时长|时间)", "los_icu"),
    (r"readmission|再入院", "icu_readmission"),
    (r"ventilator-?free|无呼吸机天数", "vent_free_days_28"),
)

# Outcome candidates in two tiers. Tier 1 is the catalog's own ``outcome``
# group: these are almost never the cohort. Tier 2 are clinical events that are
# just as often the population or the exposure ("in AKI patients", "AKI stage
# vs LoS"), so they only become the outcome when no tier-1 phrase is present.
# Sepsis-3 is deliberately in NEITHER: in this corpus it is the cohort, and
# guessing it as an outcome is exactly the substitution this module exists to
# stop.
_OUTCOME_CONCEPTS_PRIMARY = frozenset(
    {
        "death",
        "icu_death",
        "mort_28d",
        "mort_90d",
        "mort_365d",
        "los_icu",
        "los_hosp",
        "icu_free_days_28",
        "vent_free_days_28",
        "icu_readmission",
    }
)
_OUTCOME_CONCEPTS_EVENT = frozenset({"aki", "aki_stage", "rrt", "circ_failure", "vent_ind"})
_OUTCOME_CONCEPTS = _OUTCOME_CONCEPTS_PRIMARY | _OUTCOME_CONCEPTS_EVENT
# A population is only read when the sentence actually names a population.
# Without this, "ICU length of stay" would silently become "ICU patients".
# NOTE: plural "stays" only. "length of stay" is an outcome, not a cohort.
_POPULATION_NOUN = re.compile(r"patients?|adults?|\bstays\b|cohort|subjects?|患者|人群|病人", re.IGNORECASE)
_TIME_TO_EVENT_CONCEPTS = frozenset({"los_icu", "los_hosp"})
_ORDINAL_CONCEPTS = frozenset({"aki_stage"})
_COUNT_CONCEPTS = frozenset({"icu_free_days_28", "vent_free_days_28"})

# (pattern, label, concepts this cohort is defined by). The third element lets
# a disease phrase be dropped as the cohort when that same disease is already
# serving as the outcome — "AKI stage vs LoS" has an AKI outcome, not an AKI
# cohort.
_POPULATION_PATTERNS: Tuple[Tuple[str, str, frozenset], ...] = (
    (r"sepsis-?3|脓毒症|septic", "Sepsis-3 patients", frozenset({"sep3", "susp_inf"})),
    (r"\baki\b|acute kidney|急性肾损伤|kdigo", "Patients with AKI", frozenset({"aki", "aki_stage", "rrt"})),
    (r"ventilated|mechanical ventilation|机械通气", "Mechanically ventilated patients", frozenset({"vent_ind", "vent_free_days_28"})),
    (r"\bards\b", "Patients with ARDS", frozenset()),
    (r"cardiac surgery|心脏外科|心脏手术", "Cardiac surgery patients", frozenset()),
    (r"\bcovid", "COVID-19 patients", frozenset()),
    (r"adults?|成年|成人", "Adult ICU patients", frozenset()),
    (r"\bicu\b|重症|监护", "ICU patients", frozenset()),
)

_FAMILY_PATTERNS: Tuple[Tuple[str, str], ...] = (
    (r"across\s+(?:\w+\s+){0,2}(databases?|cohorts?|centres?|centers?|sites?)|cross-?database|多个数据库|跨库|external validation", "cross_database"),
    (r"missing|coverage|data quality|数据质量|缺失|覆盖率", "data_quality"),
    (r"predict|prognostic|risk score|auroc|discrimination|预测|预后模型", "prediction"),
    (r"causal|confound|treatment effect|因果|混杂|倾向性评分|propensity", "causal"),
    # 风险比 is a hazard ratio only beside HR ("风险比（HR）"); otherwise it is
    # a risk ratio, the effect measure of an association study.  A competing
    # event or risk exists only over follow-up time (the planner's own
    # vocabulary, ``COMPETING_EVENT_TERMS``); "风险"/"risk" alone names none.
    # A mean survival time (「平均存活多少天」, "RMST") is a time-to-event
    # estimand too (``outcome_availability.stated_mean_survival_mentions``,
    # read in ``deterministic_intent``).
    (
        r"survival|time-?to-?event|hazard|cox|生存"
        r"|风险比\s*[（(]\s*(?:HR|hazard)|(?<![A-Za-z])HR\s*[（(]\s*风险比"
        r"|竞争风险|\bcompeting[\s_-]+risks?\b|"
        + "|".join(
            re.escape(term).replace(r"\ ", r"[\s_-]+").replace(r"\-", r"[\s_-]+")
            for term in COMPETING_EVENT_TERMS
        ),
        "survival",
    ),
    (r"trajectory|over time|longitudinal|轨迹|随时间|纵向", "trajectory"),
    (r"associat|correlat|relationship|related to|相关|关联", "association"),
    (r"describe|distribution|prevalence|characteris|描述|分布|患病率", "description"),
)


# "I am NOT studying death, my outcome is AKI" must not read `death`. Without
# this, a user's correction becomes the very thing they corrected.
_NEGATION_CUE = (
    r"(?:\bnot\b|\bno\b|\bnever\b|\bisn't\b|\baren't\b|\bdon't\b|\bdoesn't\b|\brather than\b|\binstead of\b|不是|不要|不想|不(?:研究|分析|考虑|比较|调整|控制)|并非|而非|非|无关|(?<![\u3400-\u9fff])(?:请)?别(?:研究|分析|考虑|比较|描述|把|将|选|用))"
)
_NEGATION = re.compile(
    _NEGATION_CUE + r"[\s\S]{0,16}$",
    re.IGNORECASE,
)
_NEGATION_LOOKBACK = 26

# Wording provenance conservatively checks *discarded* clause text, without
# changing the scoped negation used by scientific slot reading above.
_NEGATION_OR_EXCLUSION = re.compile(
    _NEGATION_CUE
    + r"|不|没有|无需|(?<![分性区类个特])别|除了|排除|\b(?:without|except|exclude)\b",
    re.IGNORECASE,
)


def contains_negation_or_exclusion(text: str) -> bool:
    """Whether dropping this text could drop a negation or exclusion cue."""
    return bool(_NEGATION_OR_EXCLUSION.search(" ".join(text.split())))


def _negated(text: str, start: int) -> bool:
    """True when a negation marker governs the match.

    The window is generous enough for "I am not studying mortality" and
    "我不是要研究死亡", and stops at sentence boundaries so a negation in one
    clause does not suppress a reading in the next.
    """
    window = text[max(0, start - _NEGATION_LOOKBACK) : start]
    # A sentence break ends a negation's scope.
    for sep in (". ", "; ", "。", "；", "?", "？"):
        if sep in window:
            window = window.rsplit(sep, 1)[1]
    # An explicit affirmative contrast starts a new scope; a plain comma in
    # a list of excluded endpoints does not. "分别" is never a negation.
    window = re.split(r"[,，]\s*(?:仅|只|而是|instead\b|but\b)", window, flags=re.IGNORECASE)[-1]
    # "非 X 患者的死亡" names a negative-exposure population, not a negated
    # outcome, and so does a negative group (「X 组与非 X 组的死亡比例」).
    # Close that noun phrase's scope while retaining any subsequent explicit
    # negation such as "非 X 患者中，不研究死亡".
    window = re.sub(
        r"非[^，,。；;?？]{1,20}?(?:患者|人群|病人|(?<![两二三四五六七八九十多各分小本该此每\d])组)",
        "", window,
    )
    return bool(_NEGATION.search(window))


# A follow-up handling clause says how follow-up ends: "处理死亡、出院与删失",
# "account for death and discharge as competing events", "censored at death".
# The events it lists end follow-up; they are not endpoints the researcher asks
# to analyse, whichever concept they name.  Every check below is a bounded
# search or split, so a long question cannot make the reader backtrack.
_HANDLING_VERB = re.compile(
    r"(?:处理|考虑|handl(?:e|es|ed|ing)|account(?:s|ed|ing)?\s+for|deal(?:s|t|ing)?\s+with)"
    r"[^。；;?？]{0,24}$",
    re.IGNORECASE,
)
_CENSORING_TERM = re.compile(
    r"删失|截尾|竞争(?:风险|事件)|censor\w*|competing[\s-]+(?:risks?|events?)", re.IGNORECASE
)
_SENTENCE_END = re.compile(r"[。；;.?？!！]")
_CONJUNCTION = re.compile(r"\s*(?:、|与|和|及|或|\band\b|\bor\b)\s*", re.IGNORECASE)
_LIST_SEPARATOR = re.compile(
    r"\s*(?:,\s*(?:and|or)\b|、|,|，|与|和|及|或|\band\b|\bor\b)\s*", re.IGNORECASE
)
# "death and discharge as competing events", "death treated as a competing
# risk", "死亡作为竞争事件", "死亡时删失".
_ENDING_MARKER = re.compile(
    r"\s*(?:(?:(?:treated|considered|regarded|handled|counted|modell?ed|analy[sz]ed)\s+)?\bas\b"
    r"|作为|视为|时)\s*(?:an?\s+)?$",
    re.IGNORECASE,
)
# "以死亡为竞争风险": 以 ... 为 takes the events between them as the term.
_TAKEN_AS_OPENER = re.compile(r"以\s*$")
_TAKEN_AS_MARKER = re.compile(r"\s*为\s*$")
# "censored at death", "the competing risk of death".
_CENSORED_AT = re.compile(
    r"(?:censor(?:ed|ing)?\s+(?:at|on|by)|competing[\s-]+(?:risks?|events?)\s+(?:of|from))\s+$",
    re.IGNORECASE,
)


def _listed_events(segment: str, separator: re.Pattern, *, trailing: bool) -> bool:
    """Whether ``segment`` continues a list of short event names.

    It must start at a separator and hold only short items without "的";
    ``trailing`` requires it to end at a separator too.
    """

    pieces = separator.split(segment)
    if pieces[0].strip():
        return False
    items = pieces[1:-1] if trailing else pieces[1:]
    if trailing and len(pieces) > 1 and pieces[-1].strip():
        return False
    return all(0 < len(item.strip()) <= 16 and "的" not in item for item in items)


def _follow_up_handling(text: str, start: int, end: int) -> bool:
    """True when the match names an event that ends follow-up, not an endpoint."""

    before = text[max(0, start - 40) : start]
    if _CENSORED_AT.search(before):
        return True
    after = _SENTENCE_END.split(text[end : end + 96], maxsplit=1)[0]
    term = _CENSORING_TERM.search(after)
    if term is None:
        return False
    head = after[: term.start()]
    marker = _ENDING_MARKER.search(head)
    if marker is None and _TAKEN_AS_OPENER.search(before):
        marker = _TAKEN_AS_MARKER.search(head)
    if marker is not None and _listed_events(
        head[: marker.start()], _CONJUNCTION, trailing=False
    ):
        return True
    if not _HANDLING_VERB.search(before):
        return False
    # "考虑死亡的竞争风险": the term is the event's own.
    if head.rstrip().endswith("的"):
        return _listed_events(head.rstrip()[:-1], _LIST_SEPARATOR, trailing=False)
    # "处理死亡、出院与删失": a handled list that ends in censoring.
    return _listed_events(head, _LIST_SEPARATOR, trailing=True)


# Whom a study includes is not what it studies.  An age or a stay length stated
# with a bound ("年龄 ≥ 18 岁", "ICU 住院时长至少 24 小时", "length of stay > 48
# h") restricts the population, as the population spec's age and stay-length
# kinds do, and so does every concept named inside an inclusion or exclusion
# clause ("纳入机械通气的成人患者", "excluding patients with AKI on
# admission").  Such a mention is never read as the exposure or the outcome:
# the slot is read from another mention or stays unread.  A question that
# compares age groups ("年龄 ≥ 65 岁与 < 65 岁") therefore leaves its exposure
# unread for the plan to propose, the safe side of the same rule.
_BOUNDED_RESTRICTION_CONCEPTS = frozenset({"age", "los_icu", "los_hosp"})
_NUMBER = r"\d+(?:\.\d+)?"
_BOUND_WORD = (
    r"(?:≥|≤|⩾|⩽|>=|<=|=>|=<|>|<|＞|＜|≧|≦"
    r"|\bat\s+(?:least|most)\b|\b(?:no|not)\s+(?:less|more|fewer|older|younger)\s+than\b"
    r"|\b(?:more|less|greater|fewer|longer|shorter|older|younger)\s+than\b"
    r"|\b(?:over|under|above|below|exceeding|between)\b"
    r"|大于或等于|大于等于|小于或等于|小于等于|大于|小于|高于|低于|多于|少于|长于|短于"
    r"|不少于|不低于|不小于|不超过|不足|超过|至少|最少|最多|满|达到|介于)"
)
_BOUND_UNIT = r"(?:周岁|岁|小时|小時|天|日|周|years?(?:\s+old)?|yrs?|hours?|hrs?|h|days?|d|weeks?|wks?)"
_BOUND_TAIL = (
    r"(?:及以上|或以上|以上|及以下|或以下|以下|以内|之间"
    r"|\bor\s+(?:more|older|above|greater|longer|less|younger|fewer|over|under)\b"
    r"|\band\s+(?:over|above|older|under)\b|\+)"
)
# The bound follows the mention ("年龄 ≥ 18 岁", "年龄 18 岁以上", "年龄 18-80
# 岁", "length of stay of at least 24 h") or, less often, precedes it ("至少
# 48 小时的 ICU 住院时长").
_BOUND_AFTER = re.compile(
    rf"\s*(?:(?:of|is|was|were)\s+|为|在|是|[:：])?\s*[(（]?\s*"
    rf"(?:{_BOUND_WORD}\s*{_NUMBER}"
    rf"|{_NUMBER}\s*{_BOUND_UNIT}?\s*(?:[-–—~～至到]|\bto\b)\s*{_NUMBER}"
    rf"|{_NUMBER}\s*{_BOUND_UNIT}?\s*{_BOUND_TAIL})",
    re.IGNORECASE,
)
_BOUND_BEFORE = re.compile(
    rf"{_BOUND_WORD}\s*{_NUMBER}\s*{_BOUND_UNIT}?\s*(?:的|\bof\b)?\s*"
    r"(?:icu|hospital|院内|住院)?\s*$",
    re.IGNORECASE,
)
# An inclusion or exclusion clause runs from its opening word to the next
# clause break.  "包括" and a bare "include" are not openers: "结局包括死亡" and
# "outcomes include mortality" list endpoints, not eligibility.
_ELIGIBILITY_OPENER = re.compile(
    r"纳入|入选|排除|剔除|仅限|限于"
    r"|\b(?:inclusion|exclusion)\s+criteria\b|\beligib(?:le|ility)\b"
    r"|\bexclud(?:e|es|ed|ing)\b|\b(?:restricted|limited)\s+to\b"
    r"|\binclud(?:e|es|ed|ing)\s+(?:only\s+)?(?:all\s+)?(?:adult\s+)?(?:icu\s+)?"
    r"(?:patients|stays|admissions|subjects|adults)\b",
    re.IGNORECASE,
)
_CLAUSE_BREAK = re.compile(r"[，,。；;？?！!]")
# A condition can qualify a patient noun through setting/demographic words.
# These words do not turn the condition into a studied exposure or outcome.
_POPULATION_QUALIFIER_AFTER = re.compile(
    r"\s*(?:的\s*)?(?:(?:adult|pediatric|paediatric|icu|hospital|critically\s+ill)(?![A-Za-z0-9_])\s*"
    r"|成人|成年|重症|监护室|入科时|入院时)*"
    r"(?:patients?\b|cohort\b|患者|人群|病人)",
    re.IGNORECASE,
)
_POPULATION_SETTING_BEFORE = re.compile(
    r"\b(?:in|among|amongst)\s+[^,;.!?，。；！？]{0,80}$", re.IGNORECASE,
)


def _population_restriction(
    text: str, concept: str, start: int, end: int, *, include_patient_settings: bool = True,
) -> bool:
    """Whether the mention at ``start:end`` states whom the study includes."""

    qualifier = _POPULATION_QUALIFIER_AFTER.match(text, end)
    if include_patient_settings and qualifier and (
        re.match(r"\s*中", text[qualifier.end():])
        or _POPULATION_SETTING_BEFORE.search(text[:start])
    ):
        return True
    if concept in _BOUNDED_RESTRICTION_CONCEPTS and (
        _BOUND_AFTER.match(text, end)
        or _BOUND_BEFORE.search(text[max(0, start - 40) : start])
    ):
        return True
    for opener in _ELIGIBILITY_OPENER.finditer(text, 0, start):
        stop = _CLAUSE_BREAK.search(text, opener.end())
        if stop is None or start < stop.start():
            return True
    return False


# Concepts that name the same clinical thing at different granularity. Used to
# stop one phrase from filling two different slots.
_CONCEPT_FAMILIES: Tuple[frozenset, ...] = (
    frozenset({"aki", "aki_stage", "rrt"}),
    frozenset({"death", "icu_death", "mort_28d", "mort_90d", "mort_365d"}),
    frozenset({"los_icu", "los_hosp"}),
    frozenset({"vent_ind", "vent_free_days_28", "peep", "tidal_vol"}),
    frozenset({"sep3", "sep3_sofa2", "susp_inf"}),
    # One score and the risk it predicts: "APACHE IVa" names either.
    frozenset({"apache_iv", "apache_iv_pred_hosp_mort"}),
)


def _family_of(concept: Optional[str]) -> Optional[frozenset]:
    if not concept:
        return None
    for family in _CONCEPT_FAMILIES:
        if concept in family:
            return family
    return None


def _entry_readings(pattern: str, concept: str, text: str) -> Iterator[Tuple[str, int, int]]:
    """Each reading of one phrase-table entry in ``text``: concept, start, end."""

    if concept == _FIXED_HORIZON_MORTALITY:
        for mention in stated_mortality_horizon_mentions(text):
            endpoint = fixed_horizon_mortality_endpoint_stated_by(mention.horizon)
            if endpoint is not None:
                yield endpoint.event_concept, mention.start, mention.end
        return
    if concept == _ICU_DEATH_SETTING:
        for setting in stated_mortality_setting_mentions(text):
            if setting.endpoint == ICU_DEATH:
                yield ICU_DEATH, setting.start, setting.end
        return
    for match in re.finditer(pattern, text, re.IGNORECASE):
        yield concept, match.start(), match.end()


@lru_cache(maxsize=1)
def _catalog_name_patterns() -> Tuple[Tuple[str, "re.Pattern[str]"], ...]:
    """Every catalog concept's own names, compiled once."""

    try:
        from easyicu.concept.catalog import CONCEPT_DICTIONARY
    except Exception:  # pragma: no cover - catalog is optional at import time
        return ()
    compiled = []
    for concept_id in CONCEPT_DICTIONARY:
        pattern = _concept_name_pattern(concept_id)
        if pattern is not None:
            compiled.append((concept_id, re.compile(pattern, re.IGNORECASE)))
    return tuple(compiled)


@lru_cache(maxsize=64)
def _catalog_name_readings(text: str) -> Tuple[Tuple[str, int, int], ...]:
    """Each catalog concept ``text`` names by its own name: concept, start, end."""

    return tuple(
        (concept_id, match.start(), match.end())
        for concept_id, pattern in _catalog_name_patterns()
        for match in pattern.finditer(text)
    ) + tuple(
        (reading.clinical_concept, reading.start, reading.end)
        for reading in question_abbreviation_readings(text)
        if reading.meaning == "clinical"
    )


#: A reading joined to another analyte in a ratio ("lactate/pyruvate ratio",
#: "ratio of BUN to creatinine", "乳酸与丙酮酸比值"), or followed by a clearance,
#: names that derived measure, not the analyte.
_RATIO_WORD = r"(?:ratio\b|比值|比率|之比)"
_RATIO_JOIN = r"(?:[\s\-‐–]+to[\s\-‐–]+|\s*[/／:]\s*|与|和)"
_RATIO_TERM = r"[^\s,.;:，。；：、]{1,24}"
_DERIVED_AFTER = re.compile(
    rf"(?:[\s\-‐–]*(?:clearance\b|清除率)"
    rf"|{_RATIO_JOIN}{_RATIO_TERM}(?:[\s\-‐–]+{_RATIO_TERM}){{0,2}}?[\s\-‐–]*的?{_RATIO_WORD})",
    re.IGNORECASE,
)
_RATIO_PARTNER_BEFORE = re.compile(rf"{_RATIO_TERM}{_RATIO_JOIN}$", re.IGNORECASE)
_RATIO_AFTER = re.compile(rf"[\s\-‐–]*的?{_RATIO_WORD}", re.IGNORECASE)
_RATIO_OF_BEFORE = re.compile(
    r"\bratio\s+of\s+(?:(?:[^\s,.;:]+\s+){0,3}?|.{1,40}?\bto\s+)$", re.IGNORECASE
)


def _derived_measure_component(text: str, start: int, end: int) -> bool:
    """Whether the reading at ``start:end`` is one term of a ratio or a clearance."""

    before, after = text[:start], text[end:]
    return bool(
        _DERIVED_AFTER.match(after)
        or (_RATIO_PARTNER_BEFORE.search(before) and _RATIO_AFTER.match(after))
        or _RATIO_OF_BEFORE.search(before)
    )


def _resolved_reading(
    text: str, concept: str, start: int, end: int
) -> Optional[Tuple[str, int, int]]:
    """What one phrase-table reading names, or ``None`` when it names nothing read here.

    A reading inside another concept's longer catalog name is that concept:
    "lactate dehydrogenase" is ldh, "直接胆红素" is direct bilirubin, "hospital
    length of stay" is the hospital stay; the longest such name wins.  A term
    of a ratio or a clearance the catalog does not name is not read at all, so
    the slot stays unread rather than naming the analyte it is computed from.
    """

    if any(
        reading.clinical_concept == concept and (reading.start, reading.end) == (start, end)
        and reading.meaning != "clinical"
        for reading in question_abbreviation_readings(text)
    ):
        return None

    longest: Optional[Tuple[str, int, int]] = None
    if concept == "los_icu":
        prefix = text[max(0, start - 12):start]
        if (
            re.search(r"(?:医院|全院|总|hospital\s+)$", prefix, re.IGNORECASE)
            or re.fullmatch(r"住院(?:总)?(?:时长|时间)", text[start:end])
        ):
            return ("los_hosp", start, end)
    for other, begin, finish in _catalog_name_readings(text):
        if (
            other != concept
            and begin <= start
            and end <= finish
            and finish - begin > end - start
            and (longest is None or finish - begin > longest[2] - longest[1])
        ):
            longest = (other, begin, finish)
    if longest is not None:
        return longest
    if _derived_measure_component(text, start, end):
        return None
    return concept, start, end


#: Substances the concept catalog holds both as a level measured and as what
#: is given (a drug, a fluid or a blood product): each measured concept and
#: the concepts of the substance given.  A test checks the table against the
#: catalog.
_MEASURED_OR_GIVEN: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("alb", ("albumin_iv",)),
    ("bicar", ("bicarbonate",)),
    ("ca", ("calcium_iv",)),
    ("mg", ("magnesium_iv",)),
    ("k", ("potassium_iv",)),
    ("plt", ("platelets",)),
    ("rbc", ("packed_rbc",)),
    ("glu", ("dex", "dextrose50")),
)
_GIVEN_OF: Dict[str, Tuple[str, ...]] = dict(_MEASURED_OR_GIVEN)
#: Words that say a substance is given, or a level of it measured.
_GIVEN_WORDS = re.compile(
    r"静脉|输注|输入|输血|给予|给药|补充|使用|剂量|替代|开始|启动"
    r"|infus\w*|intravenous\w*|\biv\b|administ\w*|transfus\w*|supplement\w*"
    r"|initiat\w*|\bstart(?:s|ed|ing)?\b"
    r"|\bdoses?\b|\bdosing\b|\bgiven\b|\breplacement\b",
    re.IGNORECASE,
)
_MEASURED_WORDS = re.compile(
    r"血清|血浆|水平|浓度|计数|血症|减少|降低|升高"
    r"|\bserum\b|\bplasma\b|\blevels?\b|\bconcentrations?\b|\bcounts?\b"
    r"|hypo\w*|hyper\w*",
    re.IGNORECASE,
)
#: A value in a unit of concentration ("<70 mg/dL", "3.5 mmol/L", "50×10^9/L")
#: is a level measured.  A dose or a rate ("25 g", "20 mmol/h", "30 mL/kg") is
#: none.
_CONCENTRATION = re.compile(
    r"\d[\d.]*\s*(?:[x×*]\s*10\s*(?:\^\s*\d+|[⁰¹²³⁴⁵⁶⁷⁸⁹]+)\s*)?"
    r"(?:mg|g|mmol|[µμu]mol|meq|ng|pg|[µμu]g|iu|u)?\s*/\s*(?:dl|l|ml|[µμu]l)(?![a-z])",
    re.IGNORECASE,
)
#: Where the words that say it of one substance end: a clause break or a
#: conjunction joining another named thing.
_SUBSTANCE_CLAUSE_EDGE = re.compile(
    r"[,;:，。；：、!?！？\n]|与|和|及|或|\band\b|\bor\b|\bvs\.?|\bversus\b",
    re.IGNORECASE,
)
_SUBSTANCE_REACH = 16
#: How far a value's unit is read on each side, within the clause.
_CONCENTRATION_REACH = 40


class _Undecided(str):
    """A substance or treatment named without saying which of its forms.

    Its value is the substance's measured concept (a treatment's use
    status), so a reading of the same substance is one reading; ``denotes``
    is every concept the words can mean.  It is never a slot's value: the
    exposure it would be stays unread.
    """

    denotes: Tuple[str, ...]

    def __new__(cls, value: str, denotes: Tuple[str, ...]) -> "_Undecided":
        reading = super().__new__(cls, value)
        reading.denotes = denotes
        return reading


def _clause_around(text: str, start: int, end: int, reach: int) -> Tuple[str, str]:
    """The words of the clause within ``reach`` before and after ``start:end``."""

    before = text[max(0, start - reach) : start]
    edges = list(_SUBSTANCE_CLAUSE_EDGE.finditer(before))
    if edges:
        before = before[edges[-1].end() :]
    after = text[end : end + reach]
    edge = _SUBSTANCE_CLAUSE_EDGE.search(after)
    if edge is not None:
        after = after[: edge.start()]
    return before, after


def _measured_or_given(text: str, concept: str, start: int, end: int) -> str:
    """What a reading of a substance both measured and given names.

    The measured concept is read as itself when the nearest word of its
    clause says a level (血清、水平、浓度、level, a value in a unit of
    concentration), as what is given when it says administration (静脉、
    输注、给予、补充、infusion、IV), and as undecided when it says neither or
    both -- never as the measurement by default.  "血" joined to a substance
    of the blood's chemistry names its level (血钾、血糖、血白蛋白); in a
    blood cell's own name (血小板) it says nothing.  A substance given that
    the catalog names on its own ("静脉白蛋白") is that concept.  Any other
    concept is returned as it is.
    """

    given = _GIVEN_OF.get(concept)
    if given is None:
        return concept
    before, after = _clause_around(text, start, end, _SUBSTANCE_REACH)
    mention = text[start:end]
    nearest: Dict[str, int] = {}
    for kind, words in (("given", _GIVEN_WORDS), ("measured", _MEASURED_WORDS)):
        distances = [0] if words.search(mention) else []
        distances += [len(before) - found.end() for found in words.finditer(before)]
        distances += [found.start() for found in words.finditer(after)]
        if distances:
            nearest[kind] = min(distances)
    unit_before, unit_after = _clause_around(text, start, end, _CONCENTRATION_REACH)
    units = [
        len(unit_before) - found.end() for found in _CONCENTRATION.finditer(unit_before)
    ]
    units += [found.start() for found in _CONCENTRATION.finditer(unit_after)]
    if units:
        nearest["measured"] = min(units + [nearest.get("measured", min(units))])
    # "补钾", "补镁": the verb is joined to the substance it supplies.
    if before.endswith("补"):
        nearest["given"] = 0
    # "血钾", "血糖": blood joined to a substance of its chemistry, not a
    # blood cell's own name ("血小板").
    if before.endswith("血") or (
        mention.startswith("血")
        and concept not in _concept_groups().get("hematology", ())
    ):
        nearest["measured"] = 0
    said = sorted(nearest, key=nearest.__getitem__)
    if not said or (len(said) == 2 and nearest["given"] == nearest["measured"]):
        return _Undecided(concept, (concept, *given))
    if said[0] == "measured":
        return concept
    if len(given) == 1:
        return given[0]
    return _Undecided(concept, given)


def substance_reading(
    question: str, *, concept_id: str, start: int, end: int
) -> Tuple[str, ...]:
    """The concepts the words at ``start:end`` of ``question`` name, read as ``concept_id``.

    One concept when the question says whether a substance both measured and
    given is measured or given there (``_measured_or_given``); every concept
    it can mean when it does not.  Any other concept is ``(concept_id,)``.
    """

    reading = _measured_or_given(question, concept_id, start, end)
    if isinstance(reading, _Undecided):
        return tuple(str(item) for item in reading.denotes)
    return (str(reading),)


def substance_forms(question: str) -> Tuple[Dict[str, Any], ...]:
    """Each substance the question names as measured or as given, with its other form.

    One record per decided reading of a substance both measured and given:
    ``concepts`` it names, its ``form`` and the concepts of the ``other``
    form, and the words that name it.  A substance named without saying
    which form has no record: nothing it names can be the other form.
    """

    found: List[Dict[str, Any]] = []
    for concept, phrase in _match_concept(_clean_question(question).lower()):
        if isinstance(concept, _Undecided):
            continue
        if concept in _GIVEN_OF:
            form, other = "measured", _GIVEN_OF[concept]
        else:
            measured = [item for item, given in _MEASURED_OR_GIVEN if concept in given]
            if not measured:
                continue
            form, other = "given", tuple(measured)
        found.append(
            {
                "concepts": [str(concept)],
                "form": form,
                "other": list(other),
                "evidence": phrase,
            }
        )
    return tuple(found)


#: Treatments the readers name whose use and whose dose are different
#: concepts: each treatment's use status -- a concept its owner declares an
#: event status, given or not in a window -- and the dose or rate quantities
#: of the same treatment.  ``None`` where no concept records the treatment's
#: use, only its rate.  A test checks the table against the dictionary.
_USE_OR_DOSE: Tuple[Tuple[Optional[str], Tuple[str, ...]], ...] = (
    ("vaso_ind", ("norepi_equiv",)),
    ("insulin", ("ins",)),
    ("propofol", ("propofol_rate",)),
    ("fentanyl", ("fentanyl_rate",)),
    ("midazolam", ("midazolam_rate",)),
    (None, ("norepi_rate",)),
    (None, ("epi_rate",)),
    (None, ("dopa_rate",)),
    (None, ("dobu_rate",)),
    (None, ("adh_rate",)),
    (None, ("phn_rate",)),
)
_TREATMENT_OF: Dict[str, Tuple[Optional[str], Tuple[str, ...]]] = {
    concept: entry
    for entry in _USE_OR_DOSE
    for concept in (entry[0], *entry[1])
    if concept is not None
}
#: Words that say a treatment was used, or ask whether it was.
_USE_WORDS = re.compile(
    r"使用|应用|接受|给予|给药|用药|用了|用过|是否用|需要|治疗|开始|启动|启用|暴露"
    r"|\buse[sd]?\b|\busing\b|\busage\b|\breceiv\w*|\breceipt\b|\bgiven\b"
    r"|\btreat(?:ed|ment)\b|\btherapy\b|\bstart(?:s|ed|ing)?\b|\binitiat\w*"
    r"|\brequir\w*|\bneed(?:s|ed|ing)?\b|\badminist\w*|\bexpos(?:ure|ed)\b",
    re.IGNORECASE,
)
#: Use said by the word joined to the treatment: 「用血管活性药」, "on
#: vasopressors", "any vasopressor".  "Based on X", "depending on X" relate
#: something to X; they say no use.
_USE_JOINED_BEFORE = re.compile(
    r"(?<![㐀-鿿])用(?:了|过)?\s*$|\b(?:on|any)\s+(?:an?\s+|any\s+)?$", re.IGNORECASE,
)
_ON_RELATES_BEFORE = re.compile(
    r"\b(?:based|depend\w*|conditional|focus\w*|effects?|impacts?|influences?|rel(?:y|ies|ied|ying)"
    r"|stratif\w*|grouped|ranked|sorted|data|information)\s+on\s+(?:an?\s+|any\s+|the\s+)?$",
    re.IGNORECASE,
)
#: Words that say how much of a treatment was given.
_DOSE_WORDS = re.compile(
    r"剂量|用量|速率|速度|当量|累积|累计|总量|最大|最高|峰值|强度"
    r"|\bdos(?:e|es|ed|ing|age)\b|\brates?\b|\bequivalents?\b|\bmax(?:imum|imal)?\b"
    r"|\bpeak\b|\bhighest\b|\bcumulative\b|\btotal\b|\bintensity\b|\bamount\b"
    r"|(?:[µμu]g|mcg|mg)\s*/\s*kg|\bunits?\s*/\s*(?:h|hr|hour|min)\b",
    re.IGNORECASE,
)
#: Dose words no other quantity is said with: one in the treatment's clause
#: says its dose, whatever use word stands nearer (「血管活性药使用剂量」,
#: 「使用血管活性药的患者的最大剂量」, "the dose of vasopressor used",
#: "vasopressor therapy intensity").  "Rate", "maximum", 「最高」 also qualify
#: a mortality or a lactate, so they decide only as the nearest word.
_DOSE_ONLY_WORDS = re.compile(
    r"剂量|用量|速率|当量"
    r"|\bdos(?:e|es|ed|ing|age)\b|\bequivalents?\b"
    r"|(?:[µμu]g|mcg|mg)\s*/\s*kg|\bunits?\s*/\s*(?:h|hr|hour|min)\b",
    re.IGNORECASE,
)
#: Dose words that also count or grade other things (「患者总量」, "amount of
#: patients", "amount of time", "nurse staffing intensity"): a dose only when
#: they belong to the treatment -- joined to it (「血管活性药总量」,
#: 「血管活性药治疗强度」, "vasopressor therapy intensity") or of it ("the
#: amount of vasopressor").  Otherwise they decide only as the nearest word.
_DOSE_IF_ITS_OWN = re.compile(r"强度|总量|\bintensity\b|\bamounts?\b", re.IGNORECASE)
_JOINED_TO_TREATMENT = re.compile(
    r"^\s*的?\s*(?:(?:therapy|treatment|support|use|usage|infusion|治疗|使用|支持|用药|给药|输注)\s*)?的?\s*$",
    re.IGNORECASE,
)
_OF_TREATMENT = re.compile(r"^\s+of\s+(?:the\s+|a\s+|an\s+|any\s+)?$", re.IGNORECASE)
#: A dose the question sets aside: "use rather than dose", "regardless of
#: dose", "at any dose", 「（无论剂量）」, 「而非其剂量」, 「不考虑剂量」.  The
#: yes/no form 「是不是剂量越大…」 asks the dose; its 不是 sets nothing aside.
_DOSE_DECLINED_BEFORE = re.compile(
    r"(?:\brather\s+than|\binstead\s+of|\bnot|\bregardless\s+of|\birrespective\s+of"
    r"|\bindependent(?:ly)?\s+of|\bwithout\s+regard\s+to|\bno\s+matter|\bat\s+any|\bwhatever"
    r"|不论|无论|不管|而非|而不是|并非|(?<!是)不是|不考虑|不计|不限)"
    r"(?:\s+(?:the|its|their|a|an|any|what|which))*\s*(?:其|它的|的)?\s*$",
    re.IGNORECASE,
)
#: A use that says whom the question is about: "patients receiving
#: vasopressors", "among those on vasopressors", 「使用血管活性药的患者」.
_POPULATION_USE_BEFORE = re.compile(
    r"\b(?:patients?|stays?|those|subjects|individuals|people|admissions|cases)\s+"
    r"(?:who\s+|that\s+)?(?:(?:were|was|are|is|had|have)\s+(?:been\s+)?)?"
    r"(?:receiv\w*|given|treated\s+with|on|using|requir\w*|exposed\s+to|administered)\s+"
    r"(?:an?\s+|any\s+)?$",
    re.IGNORECASE,
)
_POPULATION_USE_AFTER = re.compile(r"^\s*(?:治疗)?\s*的?\s*(?:患者|病人|人群|病例|者|组)")
#: A treatment named as an example of another: 「血管活性药（如去甲肾上腺素）」,
#: "vasopressors (e.g., norepinephrine)", "vasopressors such as norepinephrine".
_EXAMPLE_BEFORE = re.compile(
    r"(?:[（(]\s*(?:如|例如|比如|包括|e\.?\s*g\.?,?|i\.?\s*e\.?,?|such\s+as|including)?"
    r"|如|例如|比如|包括|such\s+as|including|e\.?\s*g\.?,?)\s*$",
    re.IGNORECASE,
)


#: How far a dose-only word or a population's words are read, within the clause.
_TREATMENT_CLAUSE_REACH = 32


def _clause_treatment_form(text: str, concept: str, start: int, end: int) -> Optional[str]:
    """The form the words of one mention's own clause say: ``use``, ``dose`` or ``None``."""

    before, after = _clause_around(text, start, end, _TREATMENT_CLAUSE_REACH)
    mention = text[start:end]
    origin = start - len(before)

    def declined(at: int) -> bool:
        return _DOSE_DECLINED_BEFORE.search(text[max(0, at - 24):at]) is not None

    # A dose-only word of the clause, with no other concept between it and
    # the mention, says the dose, unless the question sets the dose aside.
    others = [
        (begin, finish) for _other, begin, finish in _outermost_readings(text)
        if (begin, finish) != (start, end) and not (begin <= start and end <= finish)
    ]
    for found in _DOSE_ONLY_WORDS.finditer(before):
        if not declined(origin + found.start()) and not any(
            origin + found.end() <= begin and finish <= start for begin, finish in others
        ):
            return "dose"
    for found in _DOSE_ONLY_WORDS.finditer(after):
        if not declined(end + found.start()) and not any(
            end <= begin and finish <= end + found.start() for begin, finish in others
        ):
            return "dose"
    if _DOSE_ONLY_WORDS.search(mention):
        return "dose"
    # A count or a grade that belongs to the treatment says its dose.
    for found in _DOSE_IF_ITS_OWN.finditer(before):
        if _OF_TREATMENT.match(before[found.end():]) and not declined(origin + found.start()):
            return "dose"
    for found in _DOSE_IF_ITS_OWN.finditer(after):
        if _JOINED_TO_TREATMENT.match(after[:found.start()]) and not declined(end + found.start()):
            return "dose"
    before, after = _clause_around(text, start, end, _SUBSTANCE_REACH)
    origin = start - len(before)
    nearest: Dict[str, int] = {}
    for kind, words in (("use", _USE_WORDS), ("dose", _DOSE_WORDS)):
        distances = [0] if words.search(mention) else []
        distances += [
            len(before) - found.end() for found in words.finditer(before)
            if kind == "use" or not declined(origin + found.start())
        ]
        distances += [
            found.start() for found in words.finditer(after)
            if kind == "use" or not declined(end + found.start())
        ]
        if distances:
            nearest[kind] = min(distances)
    if _USE_JOINED_BEFORE.search(before) and not _ON_RELATES_BEFORE.search(before):
        nearest["use"] = 0
    said = sorted(nearest, key=nearest.__getitem__)
    if not said or (len(said) == 2 and nearest["use"] == nearest["dose"]):
        return None
    return said[0]


def _treatment_form(
    text: str, concept: str, start: int, end: int
) -> Tuple[Optional[str], str]:
    """Whether a reading of a treatment names its use or its dose, and the concept it names.

    The clause decides (``_clause_treatment_form``): a dose-only word
    (剂量、用量、强度、dose、intensity) with nothing else named between says the
    dose, whatever use word stands nearer; otherwise the nearest word, as for
    a substance measured or given: a use word (使用、接受、用了、给予、
    received、administration、exposure、on) reads the treatment's use status,
    a dose word (最大、速率、maximum、rate) its dose.  A use that says whom the
    question is about ("patients receiving vasopressors", 「使用血管活性药的患
    者」) reads the dose when another mention of the treatment asks its dose:
    the users are the population of a dose question.  A treatment named with
    neither word is its use, the ordinary sense of a treatment as an exposure
    (「血管活性药与院内死亡的关系」), when a concept records its use; a tie
    leaves it undecided.  A treatment no concept records the use of keeps its
    dose concept for a use reading: the form says what the words asked, so the
    launch can stop (``question_treatment_use``) rather than answer a use with
    a dose.  Any other concept is returned with no form.
    """

    entry = _TREATMENT_OF.get(concept)
    if entry is None:
        return None, concept
    status, doses = entry
    form = _clause_treatment_form(text, concept, start, end)
    if form == "use":
        before, after = _clause_around(text, start, end, _TREATMENT_CLAUSE_REACH)
        if (_POPULATION_USE_BEFORE.search(before) or _POPULATION_USE_AFTER.match(after)) and any(
            _TREATMENT_OF.get(other) is entry and (begin, finish) != (start, end)
            and _clause_treatment_form(text, other, begin, finish) == "dose"
            for other, begin, finish in _outermost_readings(text)
        ):
            form = "dose"
    if concept == status:
        # Read by the use status's own name ("丙泊酚"); a dose word reads its dose.
        if form == "dose" and len(doses) == 1:
            return "dose", doses[0]
        return ("use" if form == "use" else None), concept
    if form == "dose":
        return "dose", concept
    if form == "use":
        return "use", status or concept
    if status is not None:
        tie = _clause_treatment_form(text, concept, start, end) is None and _tied(text, start, end)
        return None, (_Undecided(status, (status, *doses)) if tie else status)
    return None, concept


def _tied(text: str, start: int, end: int) -> bool:
    """Whether a use word and a dose word stand equally near a mention."""

    before, after = _clause_around(text, start, end, _SUBSTANCE_REACH)
    mention = text[start:end]
    return all(
        words.search(mention) or words.search(before) or words.search(after)
        for words in (_USE_WORDS, _DOSE_WORDS)
    )


def _used_or_dosed(text: str, concept: str, start: int, end: int) -> str:
    """The concept a reading of a treatment names (``_treatment_form``)."""

    return _treatment_form(text, concept, start, end)[1]


#: Words that ask when a treatment was first given: 「首次使用多在入 ICU 后几小时」,
#: 「开始使用的时间」, "how many hours after admission were vasopressors first
#: started", "time to first vasopressor".  Both a first-use word and a time
#: asked must stand in the treatment's sentence.
_FIRST_USE_WORDS = re.compile(
    r"首次|初次|第一次|最早|开始|启动|起始|启用"
    r"|\bfirst\b|\binitiat\w*|\bstart(?:s|ed|ing)?\b|\bonset\b",
    re.IGNORECASE,
)
_TIME_ASKED = re.compile(
    r"几(?:个)?小时|多少(?:个)?小时|几天|何时|什么时候|多久|多长时间|时间|时点|时刻"
    r"|\bhow\s+(?:many\s+hours|long|soon|early)\b|\bwhen\b|\btime\s+(?:to|of|until|from)\b"
    r"|\btiming\b",
    re.IGNORECASE,
)
_SENTENCE = re.compile(r"[^。；;？?！!\n]+")


@dataclass(frozen=True)
class StatedTreatmentUse:
    """A treatment the question names by its use or by its dose.

    ``concept_id`` is the concept the words read: the use status for a use,
    the dose quantity for a dose -- or, for a use of a treatment no concept
    records the use of (``status`` is ``None``), its dose concept still.
    ``first_use`` says the question asks when the treatment was first used.
    """

    concept_id: str
    form: Literal["use", "dose"]
    status: Optional[str]
    doses: Tuple[str, ...]
    first_use: bool
    evidence: str

    def record(self) -> Dict[str, Any]:
        return {
            "concept": self.concept_id,
            "form": self.form,
            "status": self.status,
            "doses": list(self.doses),
            "first_use": self.first_use,
            "evidence": self.evidence,
        }


def _named_as_example(text: str, readings: Tuple[Tuple[str, int, int], ...], start: int) -> bool:
    """Whether the treatment at ``start`` is an example of a treatment named just before.

    「使用血管活性药（如去甲肾上腺素）的患者」 asks the use of vasopressors;
    norepinephrine only illustrates the class.
    """

    head = text[max(0, start - 12):start]
    example = _EXAMPLE_BEFORE.search(head)
    if example is None:
        return False
    cue = start - len(head) + example.start()
    return any(
        concept in _TREATMENT_OF and finish <= cue and not text[finish:cue].strip(" 　)）")
        for concept, _begin, finish in readings
    )


def stated_treatment_uses(question: str) -> Tuple[StatedTreatmentUse, ...]:
    """Each treatment the question names by its use or by its dose, in text order.

    「入 ICU 第一天使用血管活性药的患者占多少」 reads vasopressor use
    (``vaso_ind``), 「血管活性药最大剂量」 its norepinephrine-equivalent dose,
    and 「用了血管活性药的患者，首次使用多在入 ICU 后几小时」 the time of its
    first use.  A treatment named without saying use or dose, or named in a
    negated phrase, has no record.  A reading aid, not a role.
    """

    text = str(question or "").strip()[:_MAX_QUESTION_CHARS]
    lowered = text.lower()
    readings = _outermost_readings(text)
    spans = [(start, end) for _concept, start, end in readings]
    found: Dict[Tuple[str, str], StatedTreatmentUse] = {}
    for concept, start, end in readings:
        entry = _TREATMENT_OF.get(concept)
        if entry is None or _negated(lowered, start):
            continue
        form, read = _treatment_form(text, concept, start, end)
        if form is None or _named_as_example(text, readings, start):
            continue
        sentence = next(
            (match for match in _SENTENCE.finditer(text) if match.start() <= start < match.end()),
            None,
        )
        first_use = form == "use" and sentence is not None and bool(
            _FIRST_USE_WORDS.search(sentence.group(0))
        ) and any(
            not any(begin < sentence.start() + asked.end() and sentence.start() + asked.start() < finish
                    for begin, finish in spans)
            for asked in _TIME_ASKED.finditer(sentence.group(0))
        )
        key = (str(read), form)
        if key in found:
            if first_use and not found[key].first_use:
                found[key] = replace(found[key], first_use=True)
            continue
        found[key] = StatedTreatmentUse(
            concept_id=str(read), form=form, status=entry[0], doses=entry[1],
            first_use=first_use, evidence=text[start:end],
        )
    return tuple(found.values())


def _match_concept(
    text: str, *, study_roles: bool = False, full_span_only: bool = False,
) -> List[Tuple[str, str]]:
    """Return concept/phrase pairs in dictionary-specificity order.

    A phrase the sentence explicitly negates is not a reading — it is skipped,
    which leaves the slot unread rather than wrong.  So is a restriction on
    whom the study includes (``_population_restriction``). Patient-setting
    qualifiers remain named concepts unless reading study roles. A phrase inside
    another concept's longer name is that concept (``_resolved_reading``).
    A substance both measured and given is read by what the sentence says of
    it (``_measured_or_given``); a later mention that says it decides one
    that did not. With ``full_span_only``, consider only readings that span
    the entire text.
    """
    found: List[Tuple[str, str]] = []
    seen = set()
    for pattern, entry in _PHRASE_TO_CONCEPT:
        for reading in _entry_readings(pattern, entry, text):
            resolved = _resolved_reading(text, *reading)
            if resolved is None:
                continue
            concept, start, end = resolved
            if (
                (full_span_only and (start != 0 or end != len(text)))
                or _negated(text, start)
                or _follow_up_handling(text, start, end)
                or _population_restriction(
                    text, concept, start, end, include_patient_settings=study_roles,
                )
            ):
                continue
            concept = _used_or_dosed(
                text, _measured_or_given(text, concept, start, end), start, end
            )
            undecided = next(
                (
                    index
                    for index, (held, _phrase) in enumerate(found)
                    if isinstance(held, _Undecided) and concept in held.denotes
                ),
                None,
            )
            if undecided is not None and not isinstance(concept, _Undecided):
                # A mention that says the form decides the one that did not.
                found[undecided] = (concept, text[start:end])
                seen.add(concept)
                continue
            if concept in seen:
                continue
            seen.add(concept)
            found.append((concept, text[start:end]))
    return found


def explicit_outcome_concepts(
    question: str, *, confirmed_mortality_scope: Optional[str] = None,
) -> tuple[str, ...]:
    """Read all explicit endpoint phrases without changing the primary slot.

    Clinical events can also name a population or exposure, so this roster
    only adds the closed, high-specificity endpoint vocabulary. A configured
    event outcome remains the caller's authority. Specific phrases reserve
    their text span: ``28-day mortality`` must not add generic ``death`` too.
    An event a follow-up handling clause lists ends follow-up, and a stay
    length that bounds the population restricts it; neither is read.
    This is intent, not evidence that the source can supply these endpoints.
    A confirmed scope specializes bare mortality mentions while preserving
    any separately stated endpoint definitions.
    """

    text = str(question or "")
    values: list[str] = []
    covered: list[tuple[int, int]] = []
    scope = confirmed_mortality_scope or ""
    typed_scope = scope in (ICU_DEATH, *FIXED_HORIZON_MORTALITY_ENDPOINTS)
    defined_mortality = (
        (*stated_mortality_setting_mentions(text), *stated_mortality_horizon_mentions(text))
        if typed_scope else ()
    )
    for pattern, entry in _PHRASE_TO_CONCEPT:
        if entry not in _OUTCOME_CONCEPTS_PRIMARY and entry not in (
            _FIXED_HORIZON_MORTALITY, _ICU_DEATH_SETTING,
        ):
            continue
        for reading in _entry_readings(pattern, entry, text):
            resolved = _resolved_reading(text, *reading)
            if resolved is None or resolved[0] not in _OUTCOME_CONCEPTS_PRIMARY:
                continue
            concept, start, end = resolved
            if (
                _negated(text, start)
                or _follow_up_handling(text, start, end)
                or _population_restriction(text, concept, start, end)
                or any(start < stop and begin < end for begin, stop in covered)
            ):
                continue
            covered.append((start, end))
            if concept == "death" and typed_scope and not any(
                start < mention.end and mention.start < end for mention in defined_mortality
            ):
                concept = scope
            if concept not in values:
                values.append(concept)
    return tuple(values)


#: Conditions a question studies, or studies a population with.  One that
#: frames where the question is asked ("mortality in sepsis", "among AKI",
#: "sepsis mortality", "脓毒症28天死亡") is the setting, not the exposure, so
#: an exposure the reader cannot name stays unread instead of becoming the
#: setting's condition.
_CONDITION_CONCEPTS = frozenset().union(
    *(family for _pattern, _label, family in _POPULATION_PATTERNS)
) | frozenset({"sep3_sofa2", "circ_failure"})
_SETTING_BEFORE = re.compile(r"\b(?:in|among|amongst)\s+$", re.IGNORECASE)
# A concept named after an adjustment cue in the same clause ("请调整年龄和性别",
# "adjusted for age and sex") is a covariate the study adjusts for, never the
# factor it studies; the clause ends at sentence or list punctuation.
_ADJUSTMENT_CLAUSE = re.compile(
    r"(?:调整|校正|矫正|控制|adjust(?:ed|ing|ment)?\s+(?:for|by)|"
    r"controll?(?:ed|ing)\s+for|accounting\s+for)[^。！？；;!?，,.]*$",
    re.IGNORECASE,
)
_SETTING_AFTER = re.compile(
    r"\s*(?:-?related\s+|的\s*)?"
    r"(?:(?:\d{1,3}|[一二三四五六七八九十百]+)\s*(?:-?days?\s+|天|日)\s*)?"
    r"(?:in-?hospital\s+|hospital\s+|icu\s+|院内|住院)?"
    r"(?:mortality|death|survival|死亡|病死|生存|存活)",
    re.IGNORECASE,
)


def _reading_spans(text: str) -> Dict[str, List[Tuple[int, int]]]:
    """Where the phrase table reads each concept in ``text``, read as ``_match_concept`` reads it.

    Keyed by the concept a reading names once resolved and its form decided
    (an undecided substance or treatment by its value), in text order.
    """

    spans: Dict[str, List[Tuple[int, int]]] = {}
    for pattern, entry in _PHRASE_TO_CONCEPT:
        for reading in _entry_readings(pattern, entry, text):
            resolved = _resolved_reading(text, *reading)
            if resolved is None:
                continue
            concept, start, end = resolved
            concept = _used_or_dosed(
                text, _measured_or_given(text, concept, start, end), start, end
            )
            # An undecided mention is a place of each concept it can name: a
            # later mention may decide which (``_match_concept``).
            for name in dict.fromkeys(
                (str(concept), *getattr(concept, "denotes", ()))
            ):
                spans.setdefault(name, []).append((start, end))
    return {concept: sorted(set(found)) for concept, found in spans.items()}


def _exposure_candidates_in_text_order(
    text: str, candidates: List[Tuple[str, str]]
) -> List[Tuple[str, str]]:
    """Read the studied marker before later definitions or method acronyms.

    Dictionary order ranks synonyms, not scientific roles. Explicit population
    phrases are not exposure assignments, nor is a condition that frames the
    question's setting (``_SETTING_BEFORE``, ``_SETTING_AFTER``). Ties retain
    dictionary specificity (for example, SOFA-2 before the overlapping
    original SOFA token).
    """

    positioned = []
    readings = _reading_spans(text)
    for rank, (concept, phrase) in enumerate(candidates):
        # Each place the reader reads the concept, never the words inside
        # another word: "age" in "average" is no reading of age.
        for start, end in readings.get(str(concept), ()):
            if _negated(text, start) or _population_restriction(text, concept, start, end):
                continue
            after = text[end:]
            before = text[max(0, start - 35):start]
            if re.match(r"\s*(?:patients?\b|cohort\b|患者|人群|病人)", after, re.IGNORECASE):
                continue
            if re.search(r"\bpatients?\s+with\s*$", before, re.IGNORECASE):
                continue
            if _ADJUSTMENT_CLAUSE.search(text[max(0, start - 60):start]):
                continue
            if concept in _CONDITION_CONCEPTS and (
                _SETTING_BEFORE.search(text[:start]) or _SETTING_AFTER.match(after)
            ):
                continue
            positioned.append((start, rank, concept, phrase))
            break
    return [(concept, phrase) for _, _, concept, phrase in sorted(positioned)]


def _clean_question(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        raise StudyIntentError({"error": "study_intent_question_required"})
    if len(text) > _MAX_QUESTION_CHARS:
        raise StudyIntentError(
            {
                "error": "study_intent_question_too_long",
                "max_chars": _MAX_QUESTION_CHARS,
            }
        )
    return text


# A slot the deterministic reader fills is EasyICU's keyword reading of the
# question, with the words it matched as evidence; the researcher has not
# confirmed it.
KEYWORD_PROVENANCE = "keyword"


def _slot(value: Any, provenance: str, evidence: Optional[str] = None) -> Dict[str, Any]:
    return {
        "value": value,
        "provenance": provenance,
        "evidence": (str(evidence)[:_MAX_SLOT_CHARS] if evidence else None),
    }


def _empty_slot() -> Dict[str, Any]:
    return {"value": None, "provenance": "unread", "evidence": None}


@dataclass(frozen=True)
class ExplicitExposureAggregation:
    """An operation attached to one named concept in the actual question.

    This is proposal input, not an execution or plan-approval receipt. Table
    summary defaults never supply this coordinate.
    """

    concept_id: str
    aggregation: Literal["max", "min", "mean", "median", "first", "last", "sum"]
    evidence: str


_MEASUREMENT_OPERATIONS = (
    ("max", r"\b(?:max|maximum|highest|peak)\b|最高(?:值)?|最大(?:值)?|峰值"),
    ("min", r"\b(?:min|minimum|lowest|nadir)\b|最低(?:值)?|最小(?:值)?"),
    ("mean", r"\b(?:mean|average)\b|平均(?:值)?"),
    ("median", r"\bmedian\b|中位数"),
    ("first", r"\b(?:first|initial)\b|首次|初次"),
    ("last", r"\b(?:last|final)\b|末次|最后一次"),
    ("sum", r"\b(?:cumulative|total|sum)\b|累计|累积|总量"),
)


_LANDMARK_HOURS = re.compile(
    r"(\d{1,3}(?:\.\d+)?)\s*-?\s*(?:h\b|hrs?\b|hours?\b|小时|小時)\s*(?:的|为|作为)?\s*landmark"
    r"|landmark\s*(?:at|of|=|:|：|为|设在|定在|于)?\s*(?:第\s*)?"
    r"(\d{1,3}(?:\.\d+)?)\s*-?\s*(?:h\b|hrs?\b|hours?\b|小时|小時)",
    re.IGNORECASE,
)


# "不采用 24 小时 landmark" refuses a design rather than naming one; the general
# negation vocabulary is about slots and does not cover design verbs.
_LANDMARK_REFUSAL = re.compile(
    r"(?:不采用|不使用|不用|不做|无需|不需要|避免|\bwithout\b|\bno\b|\bnot\b)[^，,。；;.]{0,12}$",
    re.IGNORECASE,
)


def explicit_landmark_hours(question: str) -> Optional[float]:
    """Read a landmark time the researcher stated, in hours after ICU admission.

    Only an explicit, non-negated statement of one landmark is a reading
    ("24 小时 landmark", "landmark at 24 h").  "不采用 landmark" names no time
    and is never a landmark; two different stated times are left unread for the
    plan to resolve rather than picking one.
    """

    # A reading aid, not an intake gate: an empty or over-long question simply
    # states no landmark here; ``_clean_question`` owns rejecting it.
    text = str(question or "").strip()[:_MAX_QUESTION_CHARS]
    stated = set()
    for match in _LANDMARK_HOURS.finditer(text):
        before = text[max(0, match.start() - _NEGATION_LOOKBACK):match.start()]
        if _negated(text, match.start()) or _LANDMARK_REFUSAL.search(before):
            continue
        hours = float(match.group(1) or match.group(2))
        if 0 < hours <= 720:
            stated.add(hours)
    return next(iter(stated)) if len(stated) == 1 else None


#: How a catalog name's words may be joined in a question: "platelet-to-
#: lymphocyte ratio", "platelet to lymphocyte ratio", "platelet/lymphocyte
#: ratio"; "血小板/淋巴细胞比值", "血小板与淋巴细胞比值".
_NAME_WORD_SPLIT = re.compile(r"[\s\-‐–/／]+")
_NAME_SEPARATOR = r"[\s\-‐–/／]+"
_NAME_TO_JOIN = r"(?:[\s\-‐–]+to[\s\-‐–]+|\s*[/／:]\s*)"
_NAME_CJK_SEPARATOR = r"(?:[\s\-‐–/／]+|与|和)?"
_CJK = re.compile(r"[\u3400-\u9fff]")

# Versioned score names used alongside the catalog's full display labels.
# Keep versions explicit: APACHE II/III, SAPS II and OASIS are not these
# concepts. The longest catalog name still distinguishes a score from its
# predicted risk or a component. These aliases name concepts, never roles.
_SCORE_NAME_ALIASES = {
    "apache_iv": ("APACHE IV", "APACHE IVa"),
    "apache_iv_pred_hosp_mort": (
        "APACHE IV Predicted Hospital Mortality", "APACHE IV 预测院内死亡率",
    ),
    "sofa": ("SOFA",),
    "sofa2": ("SOFA-2", "SOFA2"),
    "saps3": ("SAPS 3", "SAPS3"),
}


def _catalog_name_regex(name: str) -> str:
    """One catalog name as a phrase: its words in order, however they are joined."""

    words = [word for word in _NAME_WORD_SPLIT.split(name.strip()) if word]
    pattern = ""
    index = 0
    while index < len(words):
        word = words[index]
        if not pattern:
            pattern = re.escape(word)
        elif word.lower() == "to" and index + 1 < len(words):
            index += 1
            pattern += _NAME_TO_JOIN + re.escape(words[index])
        elif _CJK.search(words[index - 1][-1:]) or _CJK.search(word[:1]):
            pattern += _NAME_CJK_SEPARATOR + re.escape(word)
        else:
            pattern += _NAME_SEPARATOR + re.escape(word)
        index += 1
    return pattern


@lru_cache(maxsize=1024)
def _concept_name_pattern(concept_id: str) -> Optional[str]:
    """The concept's own catalog names, read as whole concept phrases.

    "Total Bilirubin" and "总胆红素" name one analyte: "total" is part of the
    name there, not a cumulative operation.
    """

    try:
        from easyicu.concept.catalog import CONCEPT_DICTIONARY
    except Exception:  # pragma: no cover - catalog is optional at import time
        return None
    entry = CONCEPT_DICTIONARY.get(concept_id)
    names = [
        str(value).strip()
        for value in (entry[:2] if isinstance(entry, tuple) else ())
        if value is not None and str(value).strip()
    ]
    if not names:
        return None
    patterns = [rf"(?<![a-z0-9]){_catalog_name_regex(name)}(?![a-z0-9])" for name in names]
    patterns.extend(
        rf"(?<![a-z0-9]){_catalog_name_regex(name)}(?![a-z0-9]|[\s\-‐–]*\d)"
        for name in _SCORE_NAME_ALIASES.get(concept_id, ())
    )
    return "|".join(patterns)


def explicit_exposure_aggregation(
    question: str, *, concept_id: str,
) -> Optional[ExplicitExposureAggregation]:
    """Read only an adjacent, unambiguous measurement operation.

    Match the concept phrase as a whole before looking outside it: the word
    "mean" in "mean arterial pressure" does not request temporal averaging,
    and "total" in "total bilirubin", the analyte's own name, requests no
    sum.  A phrase inside a longer phrase of the same concept is that
    phrase.  A remote table-summary instruction or another variable's
    operation cannot bind this exposure. Negated and conflicting operations
    remain unread for complete-plan resolution, never an internal-field
    questionnaire.
    """

    text = _clean_question(question)
    lowered = text.lower()
    matches: Dict[str, str] = {}
    operations = "|".join(f"(?:{expression})" for _, expression in _MEASUREMENT_OPERATIONS)
    join = r"\s*(?:and|or|/|和|及|或)\s*"
    patterns = [pattern for pattern, concept in _PHRASE_TO_CONCEPT if concept == concept_id]
    name_pattern = _concept_name_pattern(concept_id)
    if name_pattern is not None:
        patterns.append(name_pattern)
    spans = {
        (named.start(), named.end())
        for pattern in patterns
        for named in re.finditer(pattern, text, re.IGNORECASE)
    }
    spans = {
        span
        for span in spans
        if not any(
            other != span and other[0] <= span[0] and span[1] <= other[1] for other in spans
        )
        and _resolved_reading(text, concept_id, *span) == (concept_id, *span)
    }
    for begin, finish in sorted(spans):
        preceding: Dict[str, str] = {}
        following: Dict[str, str] = {}
        for operation, expression in _MEASUREMENT_OPERATIONS:
            before = re.search(
                rf"(?:{expression})(?:{join}(?:{operations}))*\s*(?:(?:serum|blood|plasma)\s+|血清|血浆|血)?$",
                text[:begin], re.IGNORECASE,
            )
            after = re.match(
                rf"\s*(?:(?:levels?|values?)\s+|的|值|水平)?(?:(?:{operations}){join})*(?:{expression})",
                text[finish:], re.IGNORECASE,
            )
            if before is not None:
                if not _negated(lowered, before.start()):
                    preceding[operation] = text[before.start():finish]
            elif after is not None and not _negated(lowered, begin):
                following[operation] = text[begin:finish + after.end()]
        # An operation stated before the measurement is its own reduction; a
        # statistic after it then summarizes that reduced quantity across the
        # analysis rows, as "the median of the highest lactate" does
        # (「最高乳酸的中位数」, pilot1 10-26), not a second reduction.
        matches.update(preceding or following)
    if len(matches) != 1:
        return None
    operation, evidence = next(iter(matches.items()))
    return ExplicitExposureAggregation(
        concept_id=concept_id, aggregation=operation, evidence=evidence,
    )


@dataclass(frozen=True)
class StatedComparisonGrouping:
    """A concept whose levels the question compares its patients across.

    The words name the groups, not a result reported within them.  Which role
    that is in a study is the study's design to decide; this reads words only.
    """

    concept_id: str
    evidence: str


# Words that state a comparison across a concept's presence or levels:
# 「接受与未接受 X」「有无 X」「有/无 X」「X 组与非 X 组」「非 X 与 X 患者」
# 「X 组与对照组」「按（是否）X 分组」「X 与否」「不同 X」, "with and without X",
# "who did and did not receive X", "X vs non-X", "X and those without",
# "by X", "across X groups".  "或"/"or" is left out: "with or without X" and
# 「接受或未接受 X」 usually say whom a cohort includes regardless of X.
_GROUPING_VERB = (
    r"(?:接受|使用|应用|进行|给予|需要|发生|出现|合并|伴有|患有|存在|采用|实施|伴|行|需|有)"
)
_GROUPING_NOT = r"(?:没有|未|没|无|不|非)"
_GROUPING_AND = r"\s*(?:与|和|及|对比|、|/|／|\bvs\.?|\bversus\b)\s*"
_GROUPING_MODIFIER = r"[^\s，,。；;：:？?！!、与和及或的/／]{0,6}"
# A negated half names the concept itself or a verb on it (「未接受有创 X」),
# never a modifier alone: 「无创」 is a kind of ventilation, not its absence.
_NOT_HALF = rf"{_GROUPING_NOT}\s*(?:{_GROUPING_VERB}\s*{_GROUPING_MODIFIER})?"
_GROUPING_NOUN = r"(?:组|患者|病人|人群)"
_GROUPING_OTHER = r"(?:对照|其他|其余|其它)"
_GROUPING_AND_EN = r"\s*(?:\band\b|\bvs\.?|\bversus\b|\bcompared\s+(?:to|with)\b|/)\s*"
_GROUPING_NOT_EN = r"(?:\bnon-?|\bun-?|\bno\s+|\bnot\s+|\bwithout\s+)"
_GROUPING_NOUN_EN = r"(?:patients?|groups?|cohorts?|stays?|subjects?)"
_GROUPING_MODIFIER_EN = (
    r"(?:(?!(?:of|the|to|at|in|on|for|with|by|after|before|during|and|or|vs|versus)\b)"
    r"[a-z][a-z\-]*\s+){0,2}"
)
_GROUPING_VERB_EN = (
    r"(?:receiv(?:e|ed|ing)|requir(?:e|ed|ing)|underwent|undergo(?:ing)?|need(?:ed|ing)?"
    r"|develop(?:ed|ing)?|ha(?:d|ve|ving)|got|given|treated\s+with)"
)
_GROUPING_BEFORE = re.compile(
    "(?:"
    # 「接受与未接受 X」「有与无 X」「未接受与接受 X」
    rf"{_GROUPING_VERB}{_GROUPING_AND}{_NOT_HALF}"
    rf"|{_GROUPING_NOT}\s*{_GROUPING_VERB}{_GROUPING_AND}{_GROUPING_VERB}\s*{_GROUPING_MODIFIER}"
    # 「有无 X」「有/无 X」, 「不同 X」
    rf"|有\s*[/／]?\s*无\s*{_GROUPING_MODIFIER}|不同\s*"
    ")$"
    # "with and without X", "with vs without X"
    rf"|\bwith{_GROUPING_AND_EN}without\s+{_GROUPING_MODIFIER_EN}$"
    # "who did and did not receive X", "receiving and not receiving X"
    r"|\b(?:did|were|was|had|have)\s+and\s+(?:did|were|was|had|have)\s*(?:not\b|n't)\s*"
    rf"{_GROUPING_MODIFIER_EN}$"
    rf"|\b{_GROUPING_VERB_EN}{_GROUPING_AND_EN}(?:not|never|did\s+not|didn't|were\s+not|was\s+not)"
    rf"(?:\s+{_GROUPING_VERB_EN})?\s+{_GROUPING_MODIFIER_EN}$",
    re.IGNORECASE,
)
# 「按 X 分组」「按是否接受 X 分层」「根据有无 X 分为两组」「以 X 为分组」
_GROUPING_BY_BEFORE = re.compile(
    rf"(?:按照?|根据|依据|依照|以)\s*(?:是否\s*{_GROUPING_VERB}?|有\s*[/／]?\s*无)?\s*{_GROUPING_MODIFIER}$"
)
_GROUPING_BY_AFTER = re.compile(
    r"\s*(?:的)?\s*(?:状态|情况|使用情况|与否|有无)?\s*"
    r"(?:分组|分层|分成|分为|划分|为分组|作为分组|进行分组|进行分层|区分|比较|对比)"
)
# "by X", "stratified by X", "according to X", "by the presence or absence of
# X", "by whether they received X"
_GROUPING_BY_BEFORE_EN = re.compile(
    r"(?:\b(?P<lead>[a-z][a-z\-]*)\s+)?\b(?P<by>by|according\s+to)\s+(?:the\s+)?"
    r"(?:presence\s+(?:and|or|vs\.?|versus)\s+absence\s+of\s+"
    r"|whether\s+(?:or\s+not\s+)?(?:(?:patients?|they)\s+)?"
    r"(?:received|had|underwent|required|needed|developed|were\s+on|were\s+given)\s+(?:or\s+not\s+)?)?"
    rf"{_GROUPING_MODIFIER_EN}$",
    re.IGNORECASE,
)
# Verbs that group or summarize by X; any other participle before "by"
# ("defined by", "driven by", "adjusted by") names an agent, not groups.
_GROUPING_BY_LEADS_EN = frozenset({
    "stratified", "grouped", "classified", "categorized", "categorised", "compared", "split",
    "down", "described", "summarized", "summarised", "tabulated", "reported",
})
_GROUPING_PARTICIPLE = re.compile(r"(?:ed|en|wn)$")
_GROUPING_ACROSS_BEFORE_EN = re.compile(
    rf"\b(?:across|between)\s+(?:the\s+)?{_GROUPING_MODIFIER_EN}$", re.IGNORECASE,
)
_GROUPING_ACROSS_AFTER_EN = re.compile(
    r"[a-z\-]*\s+(?:status|use|groups?|categor(?:y|ies)|levels?|strata)\b", re.IGNORECASE,
)
_GROUPING_AFTER = re.compile(
    # 「X 与否」
    r"\s*与否"
    # 「X 组与对照组」「X 患者与其他患者」
    rf"|{_GROUPING_MODIFIER}(?:的)?\s*{_GROUPING_NOUN}{_GROUPING_AND}{_GROUPING_OTHER}\s*{_GROUPING_NOUN}"
    # "X and those without", "X vs patients not receiving it"
    rf"|[a-z\-]*\s*(?:{_GROUPING_NOUN_EN}\s*)?{_GROUPING_AND_EN}(?:those|patients|others|ones)\s+"
    r"(?:without|not\s+(?:receiving|on|given|treated))\b",
    re.IGNORECASE,
)
# Between two mentions of one concept: 「X 组与非 X 组」「接受 X 与未接受 X」, "X vs non-X"
_GROUPING_PAIR = re.compile(
    rf"{_GROUPING_MODIFIER}(?:的)?\s*{_GROUPING_NOUN}?{_GROUPING_AND}{_NOT_HALF}"
    rf"|[a-z\-]*\s*(?:{_GROUPING_NOUN_EN}\s*)?{_GROUPING_AND_EN}{_GROUPING_NOT_EN}\s*{_GROUPING_MODIFIER_EN}",
    re.IGNORECASE,
)
# The same with the negative group first: 「非 X 组与 X 组」, "non-X and X"
_GROUPING_PAIR_NOT_BEFORE = re.compile(
    rf"{_NOT_HALF}$|{_GROUPING_NOT_EN}\s*{_GROUPING_MODIFIER_EN}$", re.IGNORECASE,
)
_GROUPING_PAIR_REVERSED = re.compile(
    rf"{_GROUPING_MODIFIER}(?:的)?\s*{_GROUPING_NOUN}?{_GROUPING_AND}{_GROUPING_VERB}?\s*{_GROUPING_MODIFIER}"
    rf"|[a-z\-]*\s*(?:{_GROUPING_NOUN_EN}\s*)?{_GROUPING_AND_EN}{_GROUPING_MODIFIER_EN}",
    re.IGNORECASE,
)
# A comparison with the group without it: 「与未接受机械通气的患者相比」,
# 「较未接受 X 的患者」, "compared with non-ventilated patients", "compared with
# patients not receiving X", "versus those without X".  「与」 alone joins a
# list, so with it the comparison word must follow (相比、比较、对比).
_GROUPING_VERSUS = r"(?:与|和|跟|同)"
_GROUPING_THAN = r"(?:较|相较于?|相比于?|比起)"
_GROUPING_VERSUS_NOT_BEFORE = re.compile(
    rf"(?:(?P<than>{_GROUPING_THAN})|{_GROUPING_VERSUS})\s*{_NOT_HALF}$"
    r"|\b(?:compared\s+(?:with|to)|versus|vs\.?|relative\s+to|than)\s+"
    r"(?:(?:the|those|patients|stays|subjects)\s+)?"
    rf"(?:(?:who\s+(?:did|were|was|had)\s+)?(?:not|never)\s+(?:{_GROUPING_VERB_EN}\s+)?"
    rf"|without\s+|non-?|un-?|no\s+){_GROUPING_MODIFIER_EN}$",
    re.IGNORECASE,
)
_GROUPING_VERSUS_AFTER = re.compile(
    rf"{_GROUPING_MODIFIER}(?:的)?\s*{_GROUPING_NOUN}?\s*(?:相比|比较|对比|相较)"
)
# 「与未通气的患者相比」: the negated half names the concept by the head word
# of its name (通气 of 机械通气), which another mention names in full.
_GROUPING_HEAD_SIZE = 2
# 「不按 X 分组」, "not stratified by X": a refused grouping states none.
_GROUPING_REFUSAL = re.compile(
    r"(?:不|无需|不需要|不要|别|勿|\bnot\b|\bno\b|n't|\bwithout\b)\s*$", re.IGNORECASE,
)


@lru_cache(maxsize=64)
def _outermost_readings(text: str) -> Tuple[Tuple[str, int, int], ...]:
    """Every concept reading of ``text`` with its span, outermost readings only.

    Phrase-table and catalog-name readings, each resolved to the longest
    catalog name containing it (``_resolved_reading``), in text order.
    """

    readings = set()
    for pattern, entry in _PHRASE_TO_CONCEPT:
        for reading in _entry_readings(pattern, entry, text):
            resolved = _resolved_reading(text, *reading)
            if resolved is not None:
                readings.add(resolved)
    for reading in _catalog_name_readings(text):
        resolved = _resolved_reading(text, *reading)
        if resolved is not None:
            readings.add(resolved)
    return tuple(
        (concept, start, end)
        for concept, start, end in sorted(readings, key=lambda row: (row[1], -row[2], row[0]))
        if not any(begin <= start and end <= finish and finish - begin > end - start
                   for _other, begin, finish in readings)
    )


def _concept_spans(text: str) -> List[Tuple[str, int, int]]:
    """Every concept reading of ``text`` with its span, outermost readings only.

    A substance the sentence does not say is measured or given, or a
    treatment it does not say is used or dosed, is no concept here.
    """

    spans = []
    for concept, start, end in _outermost_readings(text):
        concept = _used_or_dosed(
            text, _measured_or_given(text, concept, start, end), start, end
        )
        if not isinstance(concept, _Undecided):
            spans.append((concept, start, end))
    return spans


def stated_comparison_groupings(question: str) -> Tuple[StatedComparisonGrouping, ...]:
    """Each concept the question compares its patients across, in text order.

    「接受与未接受有创机械通气的患者」, 「有无 AKI 的患者」, 「机械通气组与非机械通气组」,
    「按是否接受 X 分组」, "patients with and without mechanical ventilation",
    "ventilated vs non-ventilated patients", "lactate by ventilation status":
    each states the groups a result is compared in.  A concept named once
    without such words ("the proportion of ventilated patients") states no
    groups, nor does a refused grouping (「不按 X 分组」).  A reading aid, not
    a role: the study's design decides whether these groups are its grouping.
    """

    text = str(question or "").strip()[:_MAX_QUESTION_CHARS]
    lowered = text.lower()
    spans = _concept_spans(text)
    found: Dict[str, Tuple[int, StatedComparisonGrouping]] = {}

    def state(concept: str, start: int, end: int) -> None:
        if _GROUPING_REFUSAL.search(text[max(0, start - 8):start]) or _negated(lowered, start):
            return
        while end < len(text) and text[end].isascii() and text[end].isalpha():
            end += 1  # the whole word: "non-ventilated", not "non-ventilat"
        if concept not in found:
            found[concept] = (start, StatedComparisonGrouping(concept, text[start:end].strip()))

    for index, (concept, start, end) in enumerate(spans):
        before, after = text[:start], text[end:]
        framed = _GROUPING_BEFORE.search(before)
        if framed is not None:
            state(concept, framed.start(), end)
        framed = _GROUPING_BY_BEFORE.search(before)
        tail = _GROUPING_BY_AFTER.match(after)
        if framed is not None and tail is not None:
            state(concept, framed.start(), end + tail.end())
        framed = _GROUPING_BY_BEFORE_EN.search(before)
        if framed is not None:
            lead = (framed.group("lead") or "").lower()
            if lead in _GROUPING_BY_LEADS_EN:
                state(concept, framed.start(), end)
            elif not _GROUPING_PARTICIPLE.search(lead):
                state(concept, framed.start("by"), end)
        framed = _GROUPING_ACROSS_BEFORE_EN.search(before)
        tail = _GROUPING_ACROSS_AFTER_EN.match(after)
        if framed is not None and tail is not None:
            state(concept, framed.start(), end + tail.end())
        tail = _GROUPING_AFTER.match(after)
        if tail is not None:
            state(concept, start, end + tail.end())
        framed = _GROUPING_VERSUS_NOT_BEFORE.search(before)
        tail = _GROUPING_VERSUS_AFTER.match(after)
        if framed is not None and (
            framed.group("than") or tail is not None or not _CJK.search(framed.group(0))
        ):
            state(concept, framed.start(), end + (tail.end() if tail is not None else 0))
        for other, begin, finish in spans[index + 1:]:
            if other != concept:
                continue
            between = text[end:begin]
            negative = _GROUPING_PAIR_NOT_BEFORE.search(before)
            if _GROUPING_PAIR.fullmatch(between):
                state(concept, start, finish)
            elif negative is not None and _GROUPING_PAIR_REVERSED.fullmatch(between):
                state(concept, negative.start(), finish)
            break
    for concept, start, end in spans:
        if concept in found:
            continue
        name = text[start:end]
        if not re.fullmatch(r"[\u3400-\u9fff]+", name):
            continue
        for size in range(len(name) - 1, _GROUPING_HEAD_SIZE - 1, -1):
            versus = re.compile(
                rf"(?:(?P<than>{_GROUPING_THAN})|{_GROUPING_VERSUS})\s*{_GROUPING_NOT}\s*"
                rf"(?:{_GROUPING_VERB}\s*)?(?P<head>{re.escape(name[-size:])})\s*(?:的)?\s*"
                rf"{_GROUPING_NOUN}(?P<tail>\s*(?:相比|比较|对比|相较))?"
            )
            for match in versus.finditer(text):
                head = match.span("head")
                if not (match.group("than") or match.group("tail")) or any(
                    begin < head[1] and head[0] < finish for _other, begin, finish in spans
                ):
                    continue
                state(concept, match.start(), match.end())
                break
            if concept in found:
                break
    return tuple(grouping for _start, grouping in sorted(found.values(), key=lambda row: row[0]))


def catalog_named_concepts(text: str) -> Tuple[str, ...]:
    """Each concept ``text`` names by its catalog name or resolved clinical abbreviation.

    The study readers name what a sentence studies from their own phrases;
    this reads the dictionary's names ("钾" for potassium, as in
    「血钾」), each as a whole phrase and not negated.  It checks a statement
    against a sentence; it reads no role.  A treatment named by its use or
    by its dose reads that concept (「使用胰岛素」 is insulin's use).
    """

    clean = _clean_question(text)
    lowered = clean.lower()
    found: List[str] = []
    for concept, start, end in sorted(_catalog_name_readings(clean), key=lambda row: row[1]):
        resolved = _resolved_reading(clean, concept, start, end)
        if resolved is None or _negated(lowered, resolved[1]):
            continue
        # 「使用胰岛素」 names insulin's use, not its rate; a treatment named
        # without saying either keeps the concept its name names.
        _form, read = _treatment_form(clean, *resolved)
        read = resolved[0] if isinstance(read, _Undecided) else str(read)
        if read not in found:
            found.append(read)
    return tuple(found)


def full_span_concepts(name: str) -> frozenset[str]:
    """Return only concept readings that account for the entire clinical name."""

    text = name.lower().replace("_", " ")
    return frozenset(
        concept for concept, start, end in _catalog_name_readings(text)
        if start == 0 and end == len(text)
    ) | frozenset(concept for concept, _ in _match_concept(text, full_span_only=True))


def concept_named_by(name: str, *, include_catalog_labels: bool = False) -> Optional[str]:
    """The one concept a bare clinical name denotes, or ``None``.

    Reads ``name`` ("lactate", "heart_rate", "gender") with the same phrase
    table as a question, so a typed reader that names a measurement in words
    binds to the concept the question's own words would. When
    ``include_catalog_labels`` is set and a catalog label spans the entire
    name, only full-span catalog and phrase-table readings are candidates.
    A name that reads as no concept, or as more than one, denotes none.
    """

    try:
        text = _clean_question(str(name or "").replace("_", " "))
    except StudyIntentError:
        return None
    catalog_readings = set()
    if include_catalog_labels:
        catalog_readings = {
            concept for concept, start, end in _catalog_name_readings(text)
            if start == 0 and end == len(text)
        }
    readings = catalog_readings | {
        concept for concept, _phrase in _match_concept(text.lower(), full_span_only=bool(catalog_readings))
    }
    concept = next(iter(readings)) if len(readings) == 1 else None
    return concept if isinstance(concept, str) else None


# --------------------------------------------------------------------------
# Deterministic reader (always available, offline, no provider)
# --------------------------------------------------------------------------
def named_study_concepts(question: str) -> Tuple[Tuple[Tuple[str, ...], str], ...]:
    """Every concept the sentence names besides its outcome, its population and its setting.

    Each comes with the concepts its name can denote (its clinical family:
    "APACHE IVa" names the score and the risk it predicts) and the words
    that name it, in the order the sentence names them.  A substance named
    without saying whether it is measured or given denotes both.  This is
    what the sentence studies or asks about; which of them is an exposure, a
    predictor or a benchmark is not read here.
    """

    text = _clean_question(question)
    _outcome, _phrase, named = _study_concept_readings(text, text.lower())
    return tuple(
        (
            tuple(str(item) for item in concept.denotes)
            if isinstance(concept, _Undecided)
            else tuple(dict.fromkeys((concept, *sorted(_family_of(concept) or ())))),
            phrase,
        )
        for concept, phrase in named
    )


# A condition a population is restricted to, and the concepts that record it.
# Only conditions the dictionary records are listed: a population restricted to
# one of these must be selected on it, or shown as not applied (leg 3, S1733:
# 「在脓毒症 ICU 患者中…」 planned every input row and said nothing).
_POPULATION_CONDITIONS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    (r"sepsis(?:-?3)?|脓毒症|septic", ("sep3", "sep3_sofa1", "sep3_sofa2")),
    (r"\baki\b|acute kidney injury|急性肾损伤", ("aki", "aki_stage")),
    (r"mechanically ventilated|mechanical ventilation|机械通气", ("vent_ind",)),
)
# 「脓毒症成人 ICU 患者」, "septic adult ICU patients": setting and age words, in any
# order and spacing, between the condition and the patient noun.
_CONDITION_QUALIFIES_PATIENTS = re.compile(
    r"(?:\s|的|成人|成年|重症|监护室|入科时|入院时"
    r"|(?:adult|pediatric|paediatric|icu|hospital|critically\s+ill)(?![a-z0-9_]))*"
    r"(?:patients?\b|cohort\b|患者|人群|病人)",
    re.IGNORECASE,
)
# "patients with sepsis", "adults who had AKI", "patients on mechanical ventilation".
_POPULATION_WITH_CONDITION = re.compile(
    r"(?:patients?|adults?|stays|cohort|subjects?)\s+"
    r"(?:who\s+(?:have|had|developed)\s+|with\s+|on\s+|receiving\s+)(?:[a-z0-9-]+\s+){0,2}$",
    re.IGNORECASE,
)


# The condition's absence named as a comparison group: a negation directly before
# the condition's own words (「未通气」「非脓毒症」「无 AKI」, "non-ventilated",
# "without sepsis", "not on mechanical ventilation").
_ABSENCE = r"(?:未(?:接受|行|发生|合并)?|非|无|没有|不伴|不伴有)\s*"
_ABSENCE_EN = r"\b(?:non-?|without\s+|not\s+(?:on\s+|receiving\s+)?|no\s+)"
_CONDITION_ABSENT_GROUP: dict = {
    ("sep3", "sep3_sofa1", "sep3_sofa2"): re.compile(
        _ABSENCE + r"(?:脓毒症|脓毒)|" + _ABSENCE_EN + r"(?:septic|sepsis)", re.IGNORECASE),
    ("aki", "aki_stage"): re.compile(
        _ABSENCE + r"(?:急性肾损伤|aki)|" + _ABSENCE_EN + r"(?:aki\b|acute\s+kidney\s+injury)", re.IGNORECASE),
    ("vent_ind",): re.compile(
        _ABSENCE + r"(?:机械通气|通气)|" + _ABSENCE_EN + r"(?:mechanical(?:ly)?\s+)?ventilat", re.IGNORECASE),
}
assert set(_CONDITION_ABSENT_GROUP) == {concepts for _pattern, concepts in _POPULATION_CONDITIONS}


def stated_population_conditions(question: str) -> Tuple[Tuple[Tuple[str, ...], str], ...]:
    """Each recorded condition the sentence restricts its population to, with its words.

    A condition counts when it qualifies the patients the study includes
    (「脓毒症 ICU 患者中」, "septic patients", "among patients with sepsis"),
    is not negated, and is not the study's outcome.  Each comes with the
    concepts that record it, for the plan to select on.
    """

    text = _clean_question(question)
    lowered = text.lower()
    outcome, _phrase, _named = _study_concept_readings(text, lowered)
    outcome_family = _family_of(outcome) or frozenset({outcome} if outcome else ())
    found: List[Tuple[Tuple[str, ...], str]] = []
    for pattern, concepts in _POPULATION_CONDITIONS:
        if outcome_family & set(concepts):
            continue
        # A question that compares the condition with its absence (「与未通气的
        # 患者相比」, "compared with non-ventilated patients") studies it as the
        # exposure; it does not restrict whom the study includes.
        if _CONDITION_ABSENT_GROUP[concepts].search(lowered):
            continue
        for match in re.finditer(pattern, lowered):
            if _negated(lowered, match.start()):
                continue
            if _CONDITION_QUALIFIES_PATIENTS.match(lowered, match.end()) or (
                _POPULATION_WITH_CONDITION.search(lowered[: match.start()])
            ):
                found.append((concepts, text[match.start() : match.end()]))
                break
    return tuple(found)


# Constructions that restrict whom a study includes (S1737): 「在…患者中」,
# 「…患者的」, "among/in patients with …", "among/in X patients".
_RESTRICTION_CONSTRUCTIONS = (
    re.compile(r"在\s*([^，,。；;？?、]{1,30}?)\s*(?:患者|病人|人群)\s*中"),
    re.compile(r"(?:^|[，,。；;：:\s])([^，,。；;？?、在\s][^，,。；;？?、在]{0,20}?)\s*(?:患者|病人)\s*的"),
    re.compile(
        r"\b(?:among|in)\s+(?:adult\s+|icu\s+|critically\s+ill\s+)*(?:patients|adults)\s+"
        r"(?:with|who\s+(?:have|had))\s+([a-z0-9][a-z0-9 \-]{1,40}?)"
        r"(?=\s*[,.;?]|\s+(?:how|is|are|was|were|what|does|do|did|and|in|during|after)\b|$)",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:among|in)\s+([a-z0-9\-]+(?:\s+[a-z0-9\-]+){0,2}?)\s+patients\b", re.IGNORECASE),
)
# Setting, age and stay words a restriction may carry; none of them is a
# condition (ages and first stays are typed population criteria of their own).
_RESTRICTION_SETTING_WORDS = re.compile(
    r"(?:\d+(?:\.\d+)?\s*(?:岁|years?(?:\s+old)?|y)|(?:≥|>=|>|大于|以上|及以上|或以上|以上的|older|or\s+older|and\s+older|aged)"
    r"|成人|成年|重症|危重|监护室|icu|adult|adults|critically\s+ill|hospitali[sz]ed|入住|入科时|入院时|首次|first|stay|stays"
    r"|所有|全部|的|入|住院|ICU|[（）()\s\-、,，])",
    re.IGNORECASE,
)


def stated_population_restrictions(question: str) -> Tuple[Tuple[str, bool], ...]:
    """Each population restriction the sentence states, and whether EasyICU reads its condition.

    The words are the restriction's head (「心衰」 in 「在心衰患者中」), without
    setting, age or stay words; a restriction that is only those words (「在
    成人 ICU 患者中」) is not listed.  ``True`` marks a head that
    :func:`stated_population_conditions` reads as a recorded condition.
    """

    text = _clean_question(question)
    found: Dict[str, bool] = {}
    for pattern in _RESTRICTION_CONSTRUCTIONS:
        for match in pattern.finditer(text):
            words = match.group(1).strip()
            if not _RESTRICTION_SETTING_WORDS.sub("", words).strip() or _negated(text.lower(), match.start(1)):
                continue
            head = words.strip(" 的")
            supported = any(
                re.search(condition, head.lower()) for condition, _concepts in _POPULATION_CONDITIONS
            )
            found.setdefault(head, supported)
    return tuple(found.items())


def _study_concept_readings(
    text: str, lowered: str
) -> Tuple[Optional[str], Optional[str], List[Tuple[str, str]]]:
    """The outcome reading, and every other concept the sentence studies, in text order."""

    concepts = _match_concept(lowered, study_roles=True)
    primary = [(c, p) for c, p in concepts if c in _OUTCOME_CONCEPTS_PRIMARY]
    events = [(c, p) for c, p in concepts if c in _OUTCOME_CONCEPTS_EVENT]

    outcome_concept: Optional[str] = None
    outcome_phrase: Optional[str] = None
    if primary:
        outcome_concept, outcome_phrase = primary[0]
    elif events:
        outcome_concept, outcome_phrase = events[0]

    # Everything else the sentence names is an exposure candidate — including a
    # tier-2 event concept that did not win the outcome slot. A concept from the
    # SAME clinical family as the outcome is not an exposure though: "my outcome
    # is AKI (KDIGO stage)" names one thing twice, not an exposure and an
    # outcome. Leaving it unread is what makes the card ask.  Nor is any other
    # concept the question names as an endpoint: "compare mortality, ICU length
    # of stay and readmission across the groups" lists three outcomes, so the
    # groups it compares are the exposure, not the second outcome.  When an
    # endpoint is the factor studied ("is ICU length of stay associated with
    # 1-year mortality?"), the slot stays unread for the plan to propose,
    # rather than guessing which is which.
    outcome_family = _family_of(outcome_concept)
    listed_outcomes = set(explicit_outcome_concepts(text))
    exposures = [
        (c, p)
        for c, p in concepts
        if c != outcome_concept
        and c not in listed_outcomes
        and not (outcome_family and _family_of(c) == outcome_family)
    ]
    return (
        outcome_concept,
        outcome_phrase,
        _exposure_candidates_in_text_order(text, exposures),
    )


def deterministic_intent(question: str) -> Dict[str, Any]:
    """Read what the sentence actually says. Leave the rest unread."""
    text = _clean_question(question)
    lowered = text.lower()
    slots: Dict[str, Dict[str, Any]] = {name: _empty_slot() for name in SLOTS}

    outcome_concept, outcome_phrase, exposures = _study_concept_readings(text, lowered)
    if outcome_concept:
        slots["outcome"] = _slot(outcome_concept, KEYWORD_PROVENANCE, outcome_phrase)
        if outcome_concept in _TIME_TO_EVENT_CONCEPTS:
            kind = "time_to_event"
        elif outcome_concept in _ORDINAL_CONCEPTS:
            kind = "ordinal"
        elif outcome_concept in _COUNT_CONCEPTS:
            kind = "count"
        else:
            kind = "binary"
        slots["outcome_type"] = _slot(kind, KEYWORD_PROVENANCE, outcome_phrase)

    # A substance named without saying measured or given leaves the exposure
    # unread rather than taking the next concept named.
    if exposures and not isinstance(exposures[0][0], _Undecided):
        concept, phrase = exposures[0]
        slots["exposure"] = _slot(concept, KEYWORD_PROVENANCE, phrase)

    if _POPULATION_NOUN.search(text):
        for pattern, label, family in _POPULATION_PATTERNS:
            match = re.search(pattern, lowered, re.IGNORECASE)
            if not match or _negated(lowered, match.start()):
                continue
            # A disease already serving as the outcome is not also the cohort
            # ("...与急性肾损伤的风险相关" is an outcome, not a population).
            if outcome_concept and outcome_concept in family:
                continue
            slots["population"] = _slot(label, KEYWORD_PROVENANCE, match.group(0))
            break

    # The hours of "48-hour mortality" or "excluding deaths within 24 hours"
    # time an endpoint or an exclusion, not the window.  Those of "the first 24
    # hours after suspected infection onset" count from that event, not from
    # ICU admission, whether or not the event is the study's time zero, so
    # they are not the study's ICU window either.
    # Nor are those of "以入 ICU 后第 6 小时为时间零点": a time zero is no window.
    elsewhere = [
        *mortality_horizon_spans(lowered),
        *event_anchored_spans(lowered),
        *time_zero_spans(lowered),
    ]
    window = next(
        (
            match
            for match in re.finditer(r"(?:first\s*)?(\d{1,3})\s*(?:h\b|hr|hour|小时)", lowered)
            if not any(start <= match.start(1) < end for start, end in elsewhere)
        ),
        None,
    )
    first_day = next(
        (
            match
            for match in re.finditer(r"首日|第一天|first[\s-]+(?:icu[\s-]+)?day", lowered)
            if not any(start <= match.start() < end for start, end in elsewhere)
        ),
        None,
    )
    if window:
        slots["time_window_hours"] = _slot(
            int(window.group(1)), KEYWORD_PROVENANCE, window.group(0)
        )
    elif first_day:
        slots["time_window_hours"] = _slot(24, KEYWORD_PROVENANCE, "first day")

    for pattern, family in _FAMILY_PATTERNS:
        said = [(match.start(), match.group(0)) for match in re.finditer(pattern, lowered, re.IGNORECASE)]
        if family == "survival":
            said = sorted(said + [
                (mention.start, mention.evidence) for mention in stated_mean_survival_mentions(lowered)
            ])
        for start, words in said:
            # "Not a prediction study; is PEEP associated with ..." is an
            # association study. The same negation rule applies here.
            if _negated(lowered, start):
                continue
            slots["analysis_family"] = _slot(family, KEYWORD_PROVENANCE, words)
            break
        if slots["analysis_family"]["value"]:
            break

    return _finalize(question=text, slots=slots, source="deterministic", notes=[])


def _finalize(
    *,
    question: str,
    slots: Dict[str, Dict[str, Any]],
    source: str,
    notes: List[str],
) -> Dict[str, Any]:
    unread = [name for name in SLOTS if slots[name]["value"] in (None, "")]
    return {
        "ok": True,
        "question": question,
        "slots": {name: slots[name] for name in SLOTS},
        "unread": unread,
        "read_count": len(SLOTS) - len(unread),
        "slot_count": len(SLOTS),
        "source": source,
        "notes": notes,
        # A contract is only runnable once the user has supplied or confirmed
        # everything. This flag exists so no caller can mistake a partial read
        # for a ready study.
        "complete": not unread,
    }


# --------------------------------------------------------------------------
# LLM reader (optional, gated, validated)
# --------------------------------------------------------------------------
_LLM_SYSTEM = (
    "You extract a structured study contract from one ICU research question. "
    "Return STRICT JSON only, no prose. Every field must be present. Use null "
    "for anything the question does not state — never guess, never substitute a "
    "more common study. Do not add fields."
)


def _llm_user_prompt(question: str) -> str:
    return (
        "Question:\n"
        f"{question}\n\n"
        "Return JSON with exactly these keys:\n"
        '{"population": string|null, "exposure": string|null, '
        '"outcome": string|null, "outcome_type": one of '
        f"{list(OUTCOME_TYPES)}|null, "
        '"time_window_hours": integer|null, "comparator": string|null, '
        f'"analysis_family": one of {list(ANALYSIS_FAMILIES)}|null'
        "}\n"
        "Rules: population/exposure/outcome are short clinical phrases taken "
        "from the question. If the question names no comparator, return null - "
        "do not invent one. If it does not state a time window, return null."
    )


def _validate_llm_slots(payload: Any) -> Dict[str, Dict[str, Any]]:
    if not isinstance(payload, dict):
        raise StudyIntentError({"error": "study_intent_llm_payload_not_object"})
    unknown = sorted(set(payload) - set(SLOTS))
    if unknown:
        raise StudyIntentError(
            {"error": "study_intent_llm_unknown_fields", "fields": unknown}
        )
    slots: Dict[str, Dict[str, Any]] = {name: _empty_slot() for name in SLOTS}
    for name in SLOTS:
        raw = payload.get(name)
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            continue
        if name == "analysis_family":
            text = str(raw).strip().lower()
            if text not in ANALYSIS_FAMILIES:
                raise StudyIntentError(
                    {"error": "study_intent_llm_bad_family", "value": text}
                )
            slots[name] = _slot(text, "llm")
        elif name == "outcome_type":
            text = str(raw).strip().lower()
            if text not in OUTCOME_TYPES:
                raise StudyIntentError(
                    {"error": "study_intent_llm_bad_outcome_type", "value": text}
                )
            slots[name] = _slot(text, "llm")
        elif name == "time_window_hours":
            try:
                hours = int(raw)
            except (TypeError, ValueError) as exc:
                raise StudyIntentError(
                    {"error": "study_intent_llm_bad_window", "value": str(raw)[:40]}
                ) from exc
            if not 1 <= hours <= 24 * 365:
                raise StudyIntentError(
                    {"error": "study_intent_llm_window_out_of_range", "value": hours}
                )
            slots[name] = _slot(hours, "llm")
        else:
            text = str(raw).strip()[:_MAX_SLOT_CHARS]
            if text:
                slots[name] = _slot(text, "llm")
    return slots


def _llm_intent(
    question: str,
    *,
    provider_meta: Dict[str, Any],
    transport: Optional[Callable[[Dict[str, Any], Dict[str, str]], Dict[str, Any]]],
    environ: Optional[Mapping[str, str]],
) -> Dict[str, Dict[str, Any]]:
    credentials = provider_adapter._load_external_credentials(  # noqa: SLF001
        str(provider_meta.get("provider") or ""), environ=environ
    )
    request = {
        "model": credentials["model"],
        "temperature": 0,
        "max_tokens": 400,
        "messages": [
            {"role": "system", "content": _LLM_SYSTEM},
            {"role": "user", "content": _llm_user_prompt(question)},
        ],
    }
    headers = {
        "Authorization": f"Bearer {credentials['api_key']}",
        "Content-Type": "application/json",
    }
    if transport is None:
        response = provider_adapter._post_chat_completion(  # noqa: SLF001
            url=credentials["base_url"],
            request=request,
            headers=headers,
            timeout=30,
        )
    else:
        response = transport(request, headers)
    try:
        content = response["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise StudyIntentError({"error": "study_intent_llm_response_malformed"}) from exc
    text = str(content).strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", text).strip()
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise StudyIntentError({"error": "study_intent_llm_not_json"}) from exc
    return _validate_llm_slots(payload)


# --------------------------------------------------------------------------
# Public entry point
# --------------------------------------------------------------------------
def extract_study_intent(
    question: Any,
    *,
    llm_provider: str = "offline",
    external_llm_opt_in: bool = False,
    ai_enabled: bool = False,
    language: str = "en",
    transport: Optional[Callable[[Dict[str, Any], Dict[str, str]], Dict[str, Any]]] = None,
    environ: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    """Return a typed study-contract proposal for the user's own question.

    The deterministic reader always runs. An external provider is consulted
    only when the canonical AI opt-in gate allows it, and only its *validated*
    output is used; any refusal or malformed answer falls back to the
    deterministic result with the reason recorded in ``notes``.
    """
    text = _clean_question(question)
    baseline = deterministic_intent(text)

    provider_text = str(llm_provider or "offline").strip().lower() or "offline"
    if provider_text in {"offline", "mock", "none", ""}:
        baseline["notes"].append("llm_not_requested")
        return baseline

    try:
        provider_meta = resolve_provider_gate(
            # Intent extraction really does leave the machine, so it is gated
            # as a full external call rather than as a local preflight.
            run_type="full",
            llm_provider=provider_text,
            external_llm_opt_in=external_llm_opt_in,
            ai_enabled=ai_enabled,
            language=language,
        )
    except (ProviderGateError, AIOptInError) as exc:
        baseline["notes"].append("llm_blocked_by_opt_in_gate")
        detail = getattr(exc, "detail", None)
        baseline["provider_block"] = (
            {k: v for k, v in detail.items() if k != "message"}
            if isinstance(detail, dict)
            else {"error": "external_llm_opt_in_required"}
        )
        return baseline

    try:
        slots = _llm_intent(
            text,
            provider_meta=provider_meta,
            transport=transport,
            environ=environ,
        )
    except (StudyIntentError, provider_adapter.ProviderAdapterError) as exc:
        detail = getattr(exc, "detail", {}) or {}
        baseline["notes"].append(
            f"llm_rejected:{detail.get('error') or 'study_intent_llm_failed'}"
        )
        return baseline

    # A deterministic read is grounded directly in the user's own wording.
    # The optional model may fill only unread slots; it may not reinterpret or
    # overwrite a slot that the deterministic reader has already established.
    for name in SLOTS:
        if baseline["slots"][name]["value"] not in (None, ""):
            slots[name] = baseline["slots"][name]

    result = _finalize(question=text, slots=slots, source="llm", notes=[])
    result["provider"] = {
        "provider": provider_meta.get("provider"),
        "external": provider_meta.get("external"),
        "provider_gate": provider_meta.get("provider_gate"),
    }
    return result
