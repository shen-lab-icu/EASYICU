"""Host-owned authority inferred only from the current user turn."""

from __future__ import annotations

import re
import unicodedata

__all__ = [
    "database_named_in",
    "explicitly_confirms_easyicu_registered_source",
    "infer_explicit_turn_actions",
    "infer_idea_mining_followup_intent",
    "infer_research_entry_intent",
]


_DENIAL_MARKERS = (
    "不授权",
    "未授权",
    "不确认",
    "不同意",
    "拒绝",
    "取消授权",
    "不要执行",
    "停止执行",
    "do not authorize",
    "don't authorize",
    "not authorize",
    "do not approve",
    "don't approve",
    "not approved",
    "do not extract",
    "decline",
    "reject",
    "cancel authorization",
)

_CONFIRMATION_MARKERS = (
    "确认并授权",
    "确认授权",
    "确认，授权",
    "确认,授权",
    "我确认",
    "我授权",
    "授权 easyicu",
    "授权打开",
    "授权下载",
    "继续打开",
    "同意执行",
    "批准执行",
    "i confirm",
    "i authorize",
    "authorize easyicu",
    "authorize opening",
    "i approve",
    "continue opening",
    "confirmed and authorized",
)

_EXTRACTION_SCOPE_MARKERS = (
    "数据提取",
    "本地数据选择",
    "本地数据扫描",
    "数据选择与扫描",
    "提取和质量审阅",
    "准备并注册",
    "准备与注册",
    "准备和注册",
    "下载并准备",
    "数据准备",
    "生成数据包",
    "data extraction",
    "extract the data",
    "extract data",
    "prepare and register",
    "preparing and registering",
    "build the data package",
)

_DIRECT_EXTRACTION_AUTHORIZATION_MARKERS = (
    "一次性 extraction 授权",
    "one-time extraction authorization",
)

# The direct marker phrase is a grant only when the clause that carries it is
# an affirmative statement. Questions, hypotheticals, and denials in the same
# clause keep the grant ungranted; a clause boundary (comma, sentence end)
# ends the guard so "不要问了，我确认一次性 extraction 授权" still grants.
_EXTRACTION_MARKER = (
    r"(?:一次性\s*extraction\s*授权|one-time extraction authorization|"
    + "|".join(re.escape(marker) for marker in _CONFIRMATION_MARKERS)
    + r")"
)
_NON_ACTION_EXTRACTION_PATTERNS = (
    r"(?:什么是|什么叫|何谓|请?解释|说明|如何|怎样|怎么|是否|能否|如果|假如|若|万一)"
    r"[^。.!！?？;；,，]{0,48}" + _EXTRACTION_MARKER,
    r"(?:不要|不想|不愿|不必|不能|不需要|无需|不用|暂不|先别|禁止|拒绝|不给|不授予|不同意|不批准|别)"
    r"[^。.!！?？;；,，]{0,24}" + _EXTRACTION_MARKER,
    _EXTRACTION_MARKER + r"[^。.!！?？;；,，]{0,20}(?:是什么|如何|怎么|是否|能否|吗|么)",
    _EXTRACTION_MARKER + r"[^。.!！?？;；]{0,40}[?？]",
    r"\b(?:what is|what does|explain|describe|how|whether|should i|if i|what if|do not|don't|never|won't|will not|refuse to|not)\b"
    r"[^.!?;,]{0,80}" + _EXTRACTION_MARKER,
)

_PREPARED_SOURCE_DENIAL = re.compile(
    r"(?:先别|不要|不用|不使用|不需要|不想|别|暂不|无需|不必|"
    r"do\s+not|don't|never|without|no\s+longer)"
    r"(?:[^。.!！?？;；,，]{0,32}?(?:使用|复用|采用|use|reuse|using|reusing))?"
    r"[^。.!！?？;；,，]{0,48}?(?:easyicu|本地|local|已准备|已注册|完整|prepared|registered|complete)",
    flags=re.IGNORECASE,
)

# A plan noun followed by advice *about* editing it is not a request to spend a
# Planner turn: "对计划的样本量调整给出建议" and "对年龄的调整方式做敏感性分析"
# both contain a revision verb as a noun. These tails keep the explicit-edit
# patterns from treating that advisory framing as authorization.  D-P1-2: the
# tail must guard every Chinese generation/revision pattern (not just the
# 对/将 pattern) and cover bare 给/提 plus 的/请 framing ("生成计划的建议",
# "重新生成计划请给建议") as well as English advice/suggestion/recommendation.
_ADVISORY_PLAN_TAIL = (
    r"(?![\s\S]{0,24}(?:"
    r"(?:给出|提供|提出|给|提|写|出)[\s\S]{0,4}(?:建议|意见|看法|评估|评价|解释|说明|分析|问题)"
    r"|(?:方式|方法)[\s\S]{0,6}(?:建议|意见|评估|评价|讨论|分析)"
    r"|(?:做|进行)[\s\S]{0,6}(?:敏感性|亚组|分层|稳健性|探索性)[\s\S]{0,4}(?:分析|评估)"
    r"|(?:的|请|就)[\s\S]{0,4}(?:建议|意见|看法|评估|评价|解释|说明|分析|问题)"
    r"|\b(?:advice|suggestion|suggestions|recommendation|recommendations)\b"
    r"))"
)

_PROVIDER_REPLAN_PATTERNS = (
    r"(?:重新)?生成(?:(?:新的?|全新的?|干净的?|当前|这份|整份|完整|候选|修订|的)|\s)*(?:research agent\s*)?(?:研究|分析)(?:计划|方案)"
    + _ADVISORY_PLAN_TAIL,
    r"(?:重新)?生成(?:完整)?修订(?:计划|方案)" + _ADVISORY_PLAN_TAIL,
    r"(?:重新)?生成[^。.!！?？;；]{0,12}?(?:计划|方案)(?!的(?:建议|意见|看法|评估|评价|解释|说明|问题))"
    + _ADVISORY_PLAN_TAIL,
    r"(?:请|现在|授权)?(?:重新规划|重做(?:研究|分析)(?:计划|方案))"
    + _ADVISORY_PLAN_TAIL,
    r"(?:一次性\s*)?provider_run\s*授权",
    r"(?:authorize|please|now)?[\s_-]*(?:regenerate|replan|generate)[\s_-]+(?:a[\s_-]+)?(?:the[\s_-]+)?(?:new[\s_-]+)?(?:research[\s_-]+agent[\s_-]+)?analysis[\s_-]+plan"
    + _ADVISORY_PLAN_TAIL,
    r"(?:修订|修正|修改|调整|完善)(?:(?:当前|这份|整份|完整|候选|研究|分析|的)|\s)*(?:计划|方案)"
    + _ADVISORY_PLAN_TAIL,
    r"(?:请|现在)(?:对|将)[^。.!！?？;；]{0,48}(?:计划|方案)[^。.!！?？;；]{0,20}(?:修订|修正|修改|调整|完善)"
    + _ADVISORY_PLAN_TAIL,
    r"\b(?:revise|amend|update|modify)\s+(?:(?:a|the|current|complete|candidate|research|analysis)\s+)*plan\b"
    + _ADVISORY_PLAN_TAIL,
)

# A planning verb in a denial or a question about editing is not a request to
# spend a Planner turn. Keep these checks local to the planning action so a
# request to revise a plan may still forbid changes to its question or source.
# D-P1-2: English advisory framing ("advice/suggestion/recommendation about
# the plan") is also not authorization, in either order.
_NON_ACTION_PLAN_PATTERNS = (
    r"(?:生成|重做|修订|修正|修改|调整|完善)[^。.!！?？;；,，]{0,24}(?:计划|方案)[^。.!！?？;；,，]{0,16}(?:需要多久|要多久|多长时间|有什么风险|有哪些风险|有什么影响)",
    r"\b(?:how long|what risks|what are the risks)\b[^.!?;,]{0,80}\b(?:generate|regenerate|revise|replan)\b",
    r"(?:不要|不必|无需|暂不|先别|禁止|如何|怎样|怎么|是否|能否)[^。.!！?？;；]{0,24}(?:生成|重做|修订|修正|修改|调整|完善)[^。.!！?？;；]{0,16}(?:计划|方案)",
    r"(?:讨论|探讨|解释|说明|介绍)(?:一下)?\s*(?:如何|怎样|怎么)?\s*(?:重新)?(?:生成|重做|修订|修正|修改|调整|完善)[^。.!！?？;；]{0,16}(?:计划|方案)",
    r"(?:生成|重做|修订|修正|修改|调整|完善)[^。.!！?？;；]{0,16}(?:计划|方案)\s*(?:是否|能否|可以吗|好吗|吗)",
    r"(?:不要|不必|无需|暂不|先别|禁止|如何|怎样|怎么|是否|能否)[^。.!！?？;；]{0,16}重新规划",
    r"(?:不要|不必|无需|暂不|先别|禁止|如何|怎样|怎么|是否|能否)[^。.!！?？;；]{0,48}(?:计划|方案)[^。.!！?？;；]{0,20}(?:修订|修正|修改|调整|完善)",
    r"(?:计划|方案)[^。.!！?？;；]{0,16}(?:不要|不必|无需|暂不|先别|禁止)[^。.!！?？;；]{0,16}(?:修订|修正|修改|调整|完善)",
    r"(?:给出|提供|提出|给)[^。.!！?？;；]{0,12}(?:建议|意见|看法|分析)[^。.!！?？;；]{0,24}(?:计划|方案)",
    r"\b(?:do not|don't|never|how|whether|should i)[^.!?;]{0,60}\b(?:regenerate|replan|generate|revise|amend|update|modify)\b[^.!?;]{0,60}\bplan\b",
    r"\b(?:advice|suggestion|suggestions|recommendation|recommendations)\b[^.!?;]{0,60}\b(?:regenerate|replan|generate|revise|amend|update|modify)\b[^.!?;]{0,60}\bplan\b",
    r"\b(?:regenerate|replan|generate|revise|amend|update|modify)\b[^.!?;]{0,60}\bplan\b[^.!?;]{0,60}\b(?:advice|suggestion|suggestions|recommendation|recommendations)\b",
    r"\b(?:give|provides?|providing|offer|offers|offering)\b[^.!?;]{0,20}\b(?:advice|suggestion|suggestions|recommendation|recommendations)\b[^.!?;]{0,60}\bplan\b",
)


def _normalize(message: str) -> str:
    text = unicodedata.normalize("NFKC", str(message or "")).casefold()
    return re.sub(r"\s+", " ", text).strip()


def explicitly_confirms_easyicu_registered_source(message: str) -> bool:
    """Return whether the user chose an EasyICU-registered prepared source.

    This authority is intentionally narrower than merely mentioning a database.
    It requires an action verb and wording that identifies either an
    EasyICU-owned prepared source or an already prepared local source.  The
    service still confirms that the bound path exactly matches a validated
    registry row before granting access, so raw local-folder choices remain
    behind the separate host-owned selection workflow.
    """

    text = _normalize(message)
    if (
        not text
        or any(marker in text for marker in _DENIAL_MARKERS)
        or _PREPARED_SOURCE_DENIAL.search(text)
    ):
        return False
    action = bool(
        re.search(
            r"(?:确认使用|选择使用|使用|复用|采用|"
            r"confirm(?: and)? use|confirm|choose|select|use|reuse)",
            text,
        )
    )
    prepared = bool(
        re.search(
            r"(?:已准备|已注册|已验证|可用|完整|"
            r"prepared|registered|validated|available|complete)",
            text,
        )
    )
    prepared_owner = "easyicu" in text or bool(
        re.search(r"(?:本地|local)", text)
    )
    return action and prepared and prepared_owner


def infer_explicit_turn_actions(message: str) -> frozenset[str]:
    """Return narrowly authorized one-use actions from current user text.

    The model cannot supply this text.  Extraction requires both an explicit
    confirmation and an explicit extraction/data-preparation scope in the same
    user turn; denial language wins and ambiguous requests remain ungranted.
    """

    text = _normalize(message)
    if not text or any(marker in text for marker in _DENIAL_MARKERS):
        return frozenset()
    report_action = r"(?:修订|修复|修正|修改|更新|重新生成)(?:当前|这份|现有|的|版本|研究|报告|\s){0,12}(?:报告|稿件|论文|pdf)|\b(?:repair|revise|update|regenerate)\s+(?:(?:the|current|existing|research)\s+)*(?:report|manuscript|pdf)\b"
    report_non_action = r"(?:不要|暂不|先别|无需|不必|如何|怎么|是否|能否)[^。.!！?？;；]{0,32}(?:修订|修复|修正|修改|更新|重新生成)[^。.!！?？;；]{0,24}(?:报告|稿件|论文|pdf)|\b(?:do not|don't|never|how|whether|should i)[^.!?;]{0,60}\b(?:repair|revise|update|regenerate)\b[^.!?;]{0,40}\b(?:report|manuscript|pdf)\b"
    report_question = r"(?:修订|修复|修正|修改|更新|重新生成)[^。.!！?？;；,，]{0,24}(?:报告|稿件|论文|pdf)[^。.!！?？;；,，]{0,16}(?:需要多久|要多久|多长时间|有什么风险|有哪些风险|有什么影响)|\b(?:how long|what risks|what are the risks)\b[^.!?;,]{0,80}\b(?:repair|revise|update|regenerate)\b"
    if (
        re.search(report_action, text)
        and not re.search(report_non_action, text)
        and not re.search(report_question, text)
    ):
        # Report-only authority cannot start a Planner or analysis run.
        return frozenset({"report_revision"})
    if (
        any(re.search(pattern, text) for pattern in _PROVIDER_REPLAN_PATTERNS)
        and not any(re.search(pattern, text) for pattern in _NON_ACTION_PLAN_PATTERNS)
    ):
        return frozenset({"provider_run"})
    if (
        any(marker in text for marker in _DIRECT_EXTRACTION_AUTHORIZATION_MARKERS)
        and not any(
            re.search(pattern, text)
            for pattern in _NON_ACTION_EXTRACTION_PATTERNS
        )
    ):
        return frozenset({"extract"})
    confirmed = any(marker in text for marker in _CONFIRMATION_MARKERS)
    extraction_scoped = any(
        marker in text for marker in _EXTRACTION_SCOPE_MARKERS
    )
    extraction_non_action = any(
        re.search(pattern, text) for pattern in _NON_ACTION_EXTRACTION_PATTERNS
    )
    return (
        frozenset({"extract"})
        if confirmed and extraction_scoped and not extraction_non_action
        else frozenset()
    )


def database_named_in(message: str) -> str | None:
    """The database key the researcher's words name, else ``None``."""

    databases, _ = source_names_in(message)
    return next(iter(databases), None)


_DATABASE_NAME_PATTERNS = {
    "eicu_demo": r"eicu[\s_-]+demo",
    "mimic_demo": r"mimic[\s_-]*(?:iii|3)[\s_-]+demo",
    "miiv_demo": r"mimic[\s_-]*(?:iv|4)[\s_-]+demo",
    "miiv": r"mimic[\s_-]*(?:iv|4)",
    "mimic": r"mimic[\s_-]*(?:iii|3)",
    "eicu": r"eicu",
    "aumc": r"amsterdamumcdb|aumc",
    "hirid": r"hirid",
    "sic": r"sicdb|sic",
}


def source_names_in(
    message: str, registered_labels: tuple[str, ...] = (),
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Recognize literal export names and database aliases in the same text."""

    labels = {}
    for label in registered_labels:
        name = _normalize(label)
        if name and not any(re.fullmatch(alias, name) for alias in _DATABASE_NAME_PATTERNS.values()):
            labels.setdefault(name, []).append(label)
    names = sorted(labels, key=len, reverse=True)
    patterns = [*(re.escape(name) for name in names), *_DATABASE_NAME_PATTERNS.values()]
    # A specific export or Demo name consumes its contained database alias.
    # Every distinct name elsewhere in the question is retained.
    pattern = r"(?<![a-z0-9_])(?:" + "|".join(
        f"(?P<name_{index}>{name})" for index, name in enumerate(patterns)
    ) + r")(?![a-z0-9_])"
    matches = {int(match.lastgroup.removeprefix("name_")) for match in re.finditer(pattern, _normalize(message))}
    return (
        tuple(key for index, key in enumerate(_DATABASE_NAME_PATTERNS, start=len(names)) if index in matches),
        tuple(label for index, name in enumerate(names) if index in matches for label in labels[name]),
    )


def declines_registered_source(message: str) -> bool:
    text = _normalize(message)
    return bool(_PREPARED_SOURCE_DENIAL.search(text))


def _names_what_it_studies(message: str) -> bool:
    """Whether the words name a population, an exposure or an outcome."""

    from easyicu.webserver.study_intent import deterministic_intent

    slots = deterministic_intent(message).get("slots")
    return isinstance(slots, dict) and any(
        isinstance(slots.get(name), dict) and slots[name].get("value")
        for name in ("population", "exposure", "outcome")
    )


def infer_research_entry_intent(message: str) -> str:
    """Classify only an unscoped first turn in a blank research project.

    Explicit starter wording wins.  A natural scientific question that already
    names a relationship, comparison, effect, or prediction is sufficient
    implementation intent; the researcher must not have to add workflow
    instructions merely to reach the planning owner, and neither must a
    request that states its design.  A topic fragment without an
    estimand-shaped relation or a stated design remains ambiguous.
    """

    text = _normalize(message)
    if re.search(
        r"(?:研究问题|科学问题).{0,12}(?:已经|已|很)?(?:明确|确定|定稿)|"
        r"(?:直接|进入).{0,12}(?:研究方案|数据准备|实现)|"
        r"(?:不要|无需|跳过).{0,8}(?:idea mining|想法发掘)|"
        r"(?:生成|制定|形成|准备).{0,16}(?:研究|分析)?计划|"
        r"(?:generate|draft|prepare|create)(?:\s+\w+){0,6}\s+(?:research\s+|analysis\s+)?plan",
        text,
    ):
        return "implement_scientific_question"
    if re.search(
        r"(?:从|基于).{0,8}(?:icu )?数据(?:开始|出发)|"
        r"(?:提取|分析).{0,8}(?:icu )?数据|构建队列",
        text,
    ):
        return "data_first_entry"
    if re.search(
        r"(?:我|目前|现在)?(?:还)?没有.{0,8}(?:具体)?(?:研究)?(?:方向|想法|选题)|"
        r"不知道.{0,10}(?:做什么研究|研究什么|选什么题|从哪里开始)",
        text,
    ):
        return "idea_discovery_entry"
    if re.search(
        r"idea mining|(?:发掘|探索|评估|比较).{0,12}(?:想法|方向|idea)|"
        r"(?:想法|idea).{0,12}(?:发掘|探索|评估|比较)",
        text,
    ):
        return "idea_mining_entry"
    if re.search(
        r"(?:与|和|对).{1,80}(?:关系|相关|关联|影响|效应|差异|风险|预测)|"
        r"(?:比较|对比).{1,80}(?:与|和|及|之间)|"
        r"(?:描述|估计|研究|了解|看看|看一下).{1,80}(?:患病率|发生率|有多常见)|"
        r"(?:是否|会不会|能否|有没有).{0,80}(?:影响|相关|关联|预测|增加|降低|不同)|"
        r"\bcompar(?:e|ing|ison)\b.{1,100}\b(?:and|between|versus|vs)\b|"
        r"(?:relationship|association|effect|impact|difference|risk|predict)",
        text,
    ):
        return "implement_scientific_question"
    # A whole question asks for an answer, whatever words name its relation
    # ("男性和女性的院内死亡率分别是多少？", "…与 ICU 死亡有关吗？" were asked
    # whether they wanted to explore a direction).  Only a fragment, or a
    # question that asks for directions itself, is still unclear.
    if (
        len(text) >= 10
        and re.search(
            r"[？?]\s*$|多少|吗|如何|怎样|怎么样|是否|哪些|有多|有没有|能不能|会不会|"
            r"\b(?:what|how|whether|which|does|do|is|are)\b",
            text,
        )
        and not re.search(r"方向|选题|想法|题目|课题|idea|topic", text)
    ):
        return "implement_scientific_question"
    # A request that states its design -- a survival curve, a clustering into
    # subtypes, a prediction model -- is a study to implement however it is
    # phrased (「…画出 Kaplan-Meier 生存曲线并比较。」 and 「…聚类成不同亚型。」
    # were asked whether they wanted to explore a direction).  The planner's
    # own family routing reads the design, so the two cannot disagree.
    from easyicu.webserver.study_family_reading import planner_stated_family

    if planner_stated_family(message):
        return "implement_scientific_question"
    # So is a request about a named database's data that names what it
    # studies (「请描述 eICU 不同 ICU 类型患者入 ICU 首日最高乳酸的分布。」);
    # one naming only the database (「我想用 eICU 做点研究」) or asking for
    # directions is still unclear.
    if (
        database_named_in(text)
        and not re.search(r"方向|选题|想法|题目|课题|idea|topic", text)
        and _names_what_it_studies(message)
    ):
        return "implement_scientific_question"
    return "clarify_research_entry"


def infer_idea_mining_followup_intent(message: str) -> str | None:
    """Recognize only a host-rendered Idea Mining candidate selection."""

    text = _normalize(message)
    if re.match(
        r"^(?:(?:我\s*)?(?:选择|继续)方向\s*\d+\s*[：:]|"
        r"我\s*更想研究方向\s*\d+\s*[：:]|"
        r"(?:select|continue)\s+direction\s*\d+\s*:)",
        text,
    ):
        return "idea_mining_candidate_selection"
    return None
