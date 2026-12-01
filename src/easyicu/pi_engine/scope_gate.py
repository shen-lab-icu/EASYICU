"""Deterministic scope decisions for pi research and workspace turns."""

import re
from typing import Literal, NamedTuple
from unicodedata import normalize

_REFUSAL = "Request refused: enter an ICU research question in plain text.\n请求已拒绝：请输入重症医学研究文本问题。"
_P = {
    "bad": r"(?i)[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ud800-\udfff\ufffd]|data:[a-z]+/[a-z0-9.+-]+;base64,|(?<![A-Za-z0-9_-])[A-Za-z0-9+/_-]{80,}={0,2}",
    "code": r"^\s*(?:`{3}(?:python|sql)\b|(?:def|class)\s+\w+\s*[:(]|from\s+\w+\s+import\s|(?i:select\s+\*))",
    "report_edit": r"(?ai)\b(?:edit|revise|update)\b[^.!?\n]{0,48}\b(?:study|research|analysis)\s+report\b|(?:修改|修订|更新)[^。！？\n]{0,24}报告[^。！？\n]{0,24}(?:结论|结果|讨论|方法)",
    "hard": r"(?ai)\b(?:haiku|poem|poetry|sonnet|joke|riddle|recipe|bake|sourdough|horoscope|astrology|homework|algebra|calculus|geometry|trigonometry|fizzbuzz|leetcode)\b|俳句|写一首诗|作诗|讲个?笑话|菜谱|食谱|家庭作业|数学作业|作业题|数学题|几何题|微积分|写一篇.*作文|星座运势",
    "icu": r"(?ai)\b(?:(?<!non[ -])icu|micu|sicu|ccu|picu|nicu|cicu|cvicu|tsicu|intensive\s+care|critical\s+care|critically\s+ill|easyicu|mimic[-\s]?(?:iii|iv|[34]|demo|data\w*)|(?-i:MIMIC)|miiv|e-?icu|hirid|aumc(?:db)?|sicdb|physionet|sepsis|septic|sofa(?:-?2)?|qsofa|apache|saps|oasis|aki|kdigo|acute\s+kidney\s+injury|creatinine|urine\s+output|rrt|crrt|dialysis|ventilat\w*|intubat\w*|extubat\w*|ards|peep|fio2|pao2|spo2|ecmo|hfnc|niv|vasopressor\w*|norepinephrine|epinephrine|vasopressin|dopamine|dobutamine|phenylephrine|mean\s+arterial|fluid\s+balance|lactate|bilirubin|platelet\w*|hemoglobin|bicarbonate|procalcitonin|troponin|gcs|delirium)\b|重症|监护室|危重|脓毒症|败血症|休克|乳酸|急性肾损伤|肾脏替代|肌酐|尿量|透析|机械通气|呼吸机|插管|拔管|氧合|血管活性药|去甲肾上腺素|升压药|液体平衡|胆红素|血小板|血红蛋白|谵妄",
    "study": r"(?ai)\b(?:mortality|survival|cohort|length\s+of\s+stay|los|readmission|survivor\w*|hazard\s+ratio|odds\s+ratio|risk\s+ratio|kaplan-meier|cox|propensity|iptw|psm|target\s+trial|competing\s+risk\w*|fine-gray|landmark|trajector\w*|phenotyp\w*|table\s+1|strobe|tripod|auroc|pe_[a-z0-9_]+)\b|死亡率|病死率|院内死亡|生存分析|生存结局|队列|倾向性评分|目标试验|竞争风险|轨迹|亚型|随访|住院时长|再入院",
    "non": r"(?ai)\b(?:dermatolog\w*|acne|eczema|psoriasis|skincare|cosmetic\w*|botox|dental|dentist|orthodontic\w*|ophthalmolog\w*|optometr\w*|outpatient\s+clinic|veterinar\w*|pet\s+clinic|real\s+estate|mortgage|forex|basketball|football|soccer|nba|movie|song|lyrics|vacation|hotel|flight|essay|non[- ]icu|general\s+ward|primary\s+care|stock\s+prices?|stock\s+market|nasdaq|bitcoin|crypto(?:currency)?|weather\s+forecast|video\s+game|travel\s+itinerary)\b|皮肤科|痤疮|湿疹|护肤|美容|牙科|口腔科|眼科|配镜|门诊|兽医|宠物|房价|汇率|篮球|足球|电影|歌曲|股价|股票|美股|大盘|比特币|加密货币|天气预报|旅游攻略",
    "ask": r"(?ai)\b(?:analy[sz]\w*|data(?:sets?|bases?)?|statistic\w*|stud(?:y|ies)|research\w*|patients?|clinical|hospital\w*|admissions?|outcomes?|compar\w*|aggregate|regression|manuscript|methods?)\b|分析|数据|研究|统计|患者|病人|临床|医院|住院|结局|比较|论文|方法",
}


class ScopeDecision(NamedTuple):
    decision: Literal["in_scope", "refuse", "clarify"]
    reason_code: str


def classify_scope(
    text: object, *, mode: object = "research", followup: bool = False
) -> ScopeDecision:
    """Allow workspace chat; refuse standalone research turns with no ICU or research signal."""
    mode = mode.strip().lower() if isinstance(mode, str) else ""
    if mode not in {"research", "workspace"}:
        return ScopeDecision("refuse", "invalid_mode")
    if not isinstance(text, str):
        return ScopeDecision("refuse", "malformed_input")
    prompt = normalize("NFKC", text)
    if not prompt.strip():
        return ScopeDecision("refuse", "empty_input")
    if re.search(_P["bad"], prompt):
        return ScopeDecision("refuse", "malformed_input")
    if mode == "workspace":
        return ScopeDecision("in_scope", "workspace_mode")
    if not any(map(str.isalpha, prompt)) or re.search(_P["code"], prompt):
        return ScopeDecision("refuse", "malformed_input")
    icu = re.search(_P["icu"], prompt)
    if re.search(_P["hard"], prompt) or (re.search(_P["non"], prompt) and not icu):
        return ScopeDecision("refuse", "non_icu_out_of_scope")
    if icu or re.search(_P["study"], prompt):
        return ScopeDecision("in_scope", "icu_research_in_scope")
    if followup or re.search(_P["ask"], prompt) or re.search(_P["report_edit"], prompt):
        return ScopeDecision("clarify", "ambiguous_scope")
    return ScopeDecision("refuse", "non_icu_out_of_scope")


def scope_refusal(text, mode="research", followup=False):
    decision = classify_scope(text, mode=mode, followup=followup)
    if decision.decision == "refuse":
        return dict(decision._asdict(), message=_REFUSAL)
    return None


def hosted_scope(text, mode, state, receipt, emit):
    prior = state.get("transcript") or []
    followup = any(isinstance(m, dict) and m.get("role") == "user" for m in prior)
    if (refusal := scope_refusal(text, mode, followup)) is None:
        return None
    receipt.record_scope_refusal(refusal)
    emit(dict(type="text_delta", delta=_REFUSAL))
    code = refusal["reason_code"]
    emit(dict(type="message_end", code="pi_scope_refused", error_code=code))
    reply = dict(role="assistant", content=[dict(type="text", text=_REFUSAL)])
    return dict(state, transcript=[*(state.get("transcript") or []), reply])
