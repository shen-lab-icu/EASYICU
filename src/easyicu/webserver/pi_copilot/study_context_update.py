"""Governed conversational updates to one StudyContext.

This module owns user-turn authority, bounded patch transformation, source and
concept validation, persistence, and the path-free update receipt.  The Pi tool
registry is only an adapter to this interface.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    FrozenSet,
    Iterable,
    Mapping,
    Optional,
    Sequence,
    Set,
)

from easyicu.webserver import agent_pipeline_runs, dataio, primary_cohort, sources, study_contexts

from .contracts import (
    AuthorityBinding,
    PiCopilotError,
    PiToolResult,
    ToolExecutionContext,
)
from .projections import (
    bounded_json_projection,
    ensure_safe_projection,
    project_study_context,
    reject_sensitive_message,
)
from . import plan_decisions
from easyicu.webserver.study_question_wording import resolve_question_wording
from .turn_authority import database_named_in
from .source_recommendation import source_reader_label
from .workflow import build_project_workflow_projection


def _result(
    context: ToolExecutionContext,
    *,
    status: str,
    code: str,
    summary: str,
    owner: str,
    details: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    payload = PiToolResult(
        status=status,
        code=code,
        summary=summary[:2000],
        owner=owner,
        details=bounded_json_projection(details or {}),
        authority=context.session.binding.model_dump(mode="json"),
    ).model_dump(mode="json")
    return ensure_safe_projection(payload)


def _consume_action(
    context: ToolExecutionContext, action: str
) -> Optional[Dict[str, Any]]:
    from .service import PRIVILEGED_ONE_SHOT_TURN_ACTIONS

    details = {
        "required_action": action,
        "grantable_by_turn": action not in PRIVILEGED_ONE_SHOT_TURN_ACTIONS,
    }
    outcome = context.grant.consume_once(action)
    if outcome == "granted":
        return None
    if outcome == "consumed":
        return _result(
            context,
            status="blocked",
            code="pi_action_grant_consumed",
            summary=f"The one-use {action} grant for this message was already consumed.",
            owner="easyicu.webserver.pi_copilot",
            details=details,
        )
    return _result(
        context,
        status="blocked",
        code="pi_action_authorization_required",
        summary=f"This action requires a one-use {action} grant for the current message.",
        owner="easyicu.webserver.pi_copilot",
        details=details,
    )


def _require_args(
    params: Mapping[str, Any],
    *,
    allowed: Iterable[str],
    required: Iterable[str] = (),
) -> None:
    allowed_set = set(allowed)
    unknown = sorted(set(params) - allowed_set)
    if unknown:
        raise PiCopilotError(
            "pi_tool_unknown_arguments",
            "The EasyICU tool received unknown arguments.",
            details={"fields": unknown},
        )
    missing = sorted(
        key
        for key in required
        if key not in params or not str(params.get(key) or "").strip()
    )
    if missing:
        raise PiCopilotError(
            "pi_tool_arguments_required",
            "The EasyICU tool is missing required arguments.",
            details={"fields": missing},
        )


def _bound_context(binding: AuthorityBinding) -> Optional[Dict[str, Any]]:
    if binding.study_context_id:
        try:
            return study_contexts.get_context(binding.study_context_id)
        except study_contexts.StudyContextError as exc:
            raise PiCopilotError(
                str(exc.detail.get("error") or "study_context_invalid"),
                "The bound StudyContext could not be loaded.",
                details=exc.detail,
            ) from exc
    return study_contexts.get_active_context()


def _workflow_snapshot(
    context: ToolExecutionContext,
    *,
    study_override: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    projection = build_project_workflow_projection(
        study_context_id=context.session.binding.study_context_id,
        study_override=study_override,
    )
    return projection.workflow.model_dump(mode="json")


_STUDY_SETUP_FIELDS = frozenset(
    {
        "title",
        "question",
        "purpose",
        "cohort",
        "modules",
        "outcome",
        "primary_exposure",
        "covariates",
        "covariate_selection",
        "covariate_rationales",
        "covariate_temporal_roles",
        "covariate_operationalizations",
        "execution_concepts",
        "analysis_design",
        "trajectory_design",
        "sensitivity_specs",
        "time_window",
        "comparator",
        "export_format",
        "analysis_goal",
        "confirmations",
        "bind_active_export",
        "bind_source_id",
    }
)

#: The one design the launch gate judges at setup (see update_study_context).
_DESIGN_PAIR = frozenset({"analysis_design", "trajectory_design"})

_NESTED_STUDY_PATCH_FIELDS = frozenset(
    {
        "cohort",
        "time_window",
        "confirmations",
        "execution_concepts",
        "analysis_design",
        "trajectory_design",
        "covariate_rationales",
        "covariate_temporal_roles",
        "covariate_operationalizations",
    }
)

_COVARIATE_MODELING_ROLE_TOKENS = frozenset(
    {
        "binary",
        "categorical",
        "continuous",
        "linear",
        "nonlinear",
        "nonlinear_continuous",
        "ordinal",
    }
)


def message_explicitly_selects_first_stay(message: str) -> bool:
    """Return whether this user turn explicitly chooses one first ICU stay."""

    normalized = str(message or "").casefold()
    return any(
        re.search(pattern, normalized)
        for pattern in (
            r"首次\s*(?:入住|进入|转入|入)?\s*(?:icu|重症监护)",
            r"首个\s*(?:icu|重症监护)",
            r"第一(?:次|个)\s*(?:入住|进入|转入|入)?\s*(?:icu|重症监护)",
            r"\bfirst[\s_-]+(?:icu|intensive care)(?:[\s_-]+stay|[\s_-]+admission)?\b",
            r"\bindex[\s_-]+(?:icu|intensive care)(?:[\s_-]+stay|[\s_-]+admission)?\b",
            r"\bone[\s_-]+(?:icu[\s_-]+)?stay[\s_-]+per[\s_-]+patient\b",
            r"排除\s*(?:再次|重复|再入|重返).*?(?:icu|重症监护)",
            r"\bexclude[\s_-]+(?:icu[\s_-]+)?readmissions?\b",
        )
    )


def message_explicitly_selects_all_stays(message: str) -> bool:
    """Return whether this user turn explicitly retains eligible ICU stays."""

    normalized = str(message or "").casefold()
    return any(
        re.search(pattern, normalized)
        for pattern in (
            r"所有符合条件.*?(?:icu|重症监护).*?(?:stay|入住|住院)",
            r"(?:包括|保留|纳入).*?(?:重复|再次|再入).*?(?:icu|重症监护)",
            r"不(?:限制|限于|只纳入).*?(?:首次|首个|第一).*?(?:icu|重症监护)",
            # Removing the restriction in so many words keeps every stay
            # (UX rc_150 age leg: 提出修改 asking to drop it changed nothing).
            r"(?:去掉|去除|取消|删除|删掉|移除|不要|撤销|撤掉).{0,8}(?:首次|首个|第一(?:次|个)?).{0,8}(?:icu|重症监护)",
            r"\b(?:remove|drop|lift|undo)[\s_-]+(?:the[\s_-]+)?first[\s_-]+(?:icu|intensive[\s_-]+care)\b",
            r"\ball[\s_-]+eligible[\s_-]+(?:adult[\s_-]+)?icu[\s_-]+stays?\b",
            r"\b(?:include|retain)[\s_-]+(?:repeated|repeat|readmission)[\s_-]+(?:icu[\s_-]+)?stays?\b",
            r"\bnot[\s_-]+(?:restricted[\s_-]+to[\s_-]+)?(?:the[\s_-]+)?first[\s_-]+icu[\s_-]+stay\b",
            # The canonical wording of the eligibility option that means this.
            # Copilot now puts the choice to the user as a named option
            # (cohort_eligibility.adults_all_admissions); picking it by its own
            # label is an explicit selection, and refusing it here would make
            # the offered answer unusable.
            r"(?:全部|所有).{0,4}(?:icu|重症监护).{0,4}(?:入住|住院)",
            r"\b(?:every|all)[\s_-]+icu[\s_-]+admissions?\b",
        )
    )


def _message_directly_names_label(message: str, proposed: Any) -> bool:
    """Return whether the user's own wording contains one proposed display label.

    These are reader-facing StudyContext labels, not executable concept ids.
    Keeping an exact label stated in the research question gives Planner the
    user's actual intent while the later digest-bound plan review still owns
    executable semantics and approval.
    """

    raw_message = str(message or "").casefold()
    raw_proposed = str(proposed or "").casefold()
    if re.search(r"[\u4e00-\u9fff]", raw_proposed):
        normalized_message = re.sub(
            r"[^a-z0-9\u4e00-\u9fff]+", "", raw_message
        )
        normalized_proposed = re.sub(
            r"[^a-z0-9\u4e00-\u9fff]+", "", raw_proposed
        )
        return (
            len(normalized_proposed) >= 2
            and normalized_proposed in normalized_message
        )
    normalized_message = re.sub(r"[^a-z0-9]+", " ", raw_message).strip()
    normalized_proposed = re.sub(r"[^a-z0-9]+", " ", raw_proposed).strip()
    return (
        len(normalized_proposed) >= 3
        and f" {normalized_proposed} " in f" {normalized_message} "
    )


def _literal_outcome_choice(message: str) -> str:
    """Return one designated display label, preserving compound outcomes.

    StudyContext keeps the user's label; Planner defines executable endpoints.
    Conjunctions within that label are not alternative choices or permission
    to select just one component. Multiple designations still need a choice.
    """
    choices: list[str] = []
    for clause in re.split(r"[。；;\n]", str(message or "")):
        if not clause.strip() or re.search(r"[?？]|(?:不要|不选择|不采用|不用|先别|暂不|拒绝|不同意|不确认|是否|能否|如果|假如|\bor\b|\b(?:do\s+not|don't|never|not|should|whether|if)\b|或者|还是|或是)", clause, re.I):
            continue
        pattern = (r"(?:(?:明确)?(?:选择|采用|使用|确认|设定|设置|指定)\s*(?:候选|主要)?(?:结局|终点)"
                   r"\s*(?:为|是|[:：])|(?:主要|候选)(?:结局|终点)\s*(?:为|是|[:：]|采用|使用|改为|设为|定义为))"
                   r"\s*([^，,。；;？?]+)")
        matches = list(re.finditer(pattern, clause, flags=re.I))
        for match in matches:
            value = match.group(1).strip()
            if value and not re.search(r"(?:或者|还是|或是|\bor\b|待定|未定|不确定)", value, re.I):
                choices.append(value)
        english = re.search(r"\bprimary\s+(?:outcome|endpoint)\s*(?:is|will\s+be|:)\s*([^,;?]+)", clause, re.I)
        if english:
            value = english.group(1).strip().rstrip(".")
            if value and not re.search(r"\b(?:or|unknown|undecided|tbd)\b", value, re.I):
                choices.append(value)
        english_use = re.search(r"\b(?:choose|select|use)\s+(.+?)\s+as\s+(?:the\s+)?primary\s+(?:outcome|endpoint)\b", clause, re.I)
        if english_use:
            value = english_use.group(1).strip()
            if value and not re.search(r"\b(?:or|unknown|undecided|tbd)\b", value, re.I):
                choices.append(value)
    return choices[0] if len(choices) == 1 else ""


def _message_explicitly_selects_primary_outcome(
    message: str, proposed: Any = ""
) -> bool:
    """Return whether this turn chooses a candidate outcome label."""

    literal = _literal_outcome_choice(message)
    if literal:
        return str(proposed or "").strip() == literal
    if re.search(r"(?:(?:选择|采用|使用|确认|设定|指定)\s*(?:候选|主要)?(?:结局|终点)|(?:主要|候选)(?:结局|终点)\s*(?:为|是|[:：]|采用|使用))", str(message or ""), re.I):
        return False
    # Refuse denials, open questions and alternatives even if the proposed
    # label appears verbatim; text mentioning a label is not consent to it.
    if re.search(r"[?？]|(?:不要|不选择|不采用|不用|先别|暂不|拒绝|不同意|不确认|是否|能否|或者|还是|或是|\bor\b|\b(?:do\s+not|don't|never|not|should|whether|if)\b)", str(message or ""), re.I):
        return False

    if _message_directly_names_label(message, proposed):
        text = str(message or "").strip()
        return text == str(proposed or "").strip() or bool(re.search(
            r"(?:我想看|选择|选用|采用|使用|设为|定义为|改为|作为|主要结局|主要终点|"
            r"\b(?:choose|select|use|primary\s+(?:outcome|endpoint))\b)", text, re.I,
        ))

    return False


def save_primary_outcome_confirmation(
    study: Mapping[str, Any], *, option_id: str = "", outcome_text: str = "",
) -> Dict[str, Any]:
    """Save one explicit answer and clear its pending label in the same write."""
    if outcome_text:
        reject_sensitive_message(outcome_text)
        outcome_text = re.sub(
            r"^\s*(?:primary\s+(?:outcome|endpoint)|主要(?:结局|终点))\s*[:：]\s*",
            "", outcome_text, flags=re.I,
        ).strip()
    patch = plan_decisions.compile_primary_outcome_confirmation(
        study, option_id=option_id, outcome_text=outcome_text,
    )
    authority = {}
    if "confirmed_outcome_scope" in patch and study.get("demo_planning_authority_ref"):
        from easyicu.research_agent.authority.filesystem import AuthorityFilesystemError
        from .demo_planning_authority import follow_outcome_confirmation

        try:
            patch["demo_planning_authority_ref"] = follow_outcome_confirmation(study, patch)
        except (ValueError, OSError, KeyError, TypeError, AuthorityFilesystemError) as exc:
            raise plan_decisions.PlanDecisionError(
                "demo_planning_source_reconfirm_required", "The selected Demo changed. Confirm the data source again.",
            ) from exc
        authority["_server_demo_planning_authority_write"] = True
    return study_contexts.upsert_context(
        {"id": study["id"], **patch},
        expected_revision=int(study["revision"]),
        require_revision=True,
        lifecycle_write=False,
        _server_question_wording_write=True,
        **authority,
    )


def _message_explicitly_selects_primary_exposure(
    message: str, proposed: Any = ""
) -> bool:
    """Return whether this turn chooses a candidate exposure label."""

    if _message_directly_names_label(message, proposed):
        return True

    normalized = str(message or "").casefold()
    proposed_label = re.sub(
        r"[^a-z0-9\u4e00-\u9fff]+", "", str(proposed or "").casefold()
    )
    modeling_assignment = re.search(
        r"(?:把|将)\s*(?P<label>[a-z0-9\u4e00-\u9fff_-]{2,80}?)\s*"
        r"(?:作为|设为|定义为|按)\s*(?:一?个?)?"
        r"(?:有序|二元|连续|分类).{0,8}变量",
        normalized,
    )
    if modeling_assignment is not None:
        selected_label = re.sub(
            r"[^a-z0-9\u4e00-\u9fff]+",
            "",
            modeling_assignment.group("label"),
        )
        if selected_label and selected_label in proposed_label:
            return True
    return any(
        re.search(pattern, normalized)
        for pattern in (
            r"主要暴露.*?(?:使用|采用|设为|定义为)",
            r"(?:确认|同意).*?主要暴露.*?(?:为|是|采用|使用)",
            # Rendered decision buttons commonly put the chosen concept before
            # the role: "确认将乳酸水平作为本研究的主要暴露".  That is the
            # same explicit authority as "主要暴露采用乳酸水平" and must not
            # loop back to another confirmation prompt.
            r"(?:确认|同意).*?(?:作为|设为|定义为).*?(?:本研究的)?主要暴露",
            r"(?:使用|采用|设为).*?(?:sepsis|脓毒症).*?(?:定义|作为.*?暴露)",
            r"(?:sepsis|脓毒症).*?(?:定义|版本).*?(?:使用|采用)",
            r"不要使用.*?(?:sofa|sepsis|脓毒症)",
            r"^(?:是|确认)[，,\s]*(?:采用|使用|确认)?(?:该|此|上述)?(?:定义|主要暴露定义)[。.]?$",
            r"\bprimary[\s_-]+exposure[\s_-]+(?:is|uses?|will[\s_-]+be)\b",
            r"\b(?:use|adopt)[\s_-]+.+?[\s_-]+(?:as[\s_-]+the[\s_-]+)?primary[\s_-]+exposure\b",
            r"\bdo[\s_-]+not[\s_-]+use[\s_-]+.+?(?:sofa|sepsis)\b",
        )
    )


def _message_explicitly_selects_clustered_inference(message: str) -> bool:
    """Return whether this turn explicitly chooses patient-clustered inference."""

    normalized = str(message or "").casefold()
    return any(
        re.search(pattern, normalized)
        for pattern in (
            r"(?:按|以).*?患者.*?(?:聚类|相关性|相关)",
            r"患者.*?(?:聚类稳健|聚类处理|cluster)",
            r"(?:聚类坐标|cluster.*coordinate).*?(?:患者|patient)",
            r"\bcluster(?:ed|ing)?[\s_-]+(?:robust[\s_-]+)?(?:by[\s_-]+)?patient\b",
            r"\bpatient[\s_-]+cluster(?:ed|ing|[\s_-]+robust)?\b",
            # A bootstrap that resamples patients, each with all their stays.
            r"(?:按|以).*?患者.*?(?:重抽样|重采样|bootstrap|自助)",
            r"\bbootstrap(?:ped|ping)?[\s_-]+(?:resampling[\s_-]+)?(?:by[\s_-]+)?patients?\b",
            r"\bpatient[\s_-]+(?:level[\s_-]+)?bootstrap\b",
        )
    )


def _message_explicitly_changes_variance_estimator(message: str) -> bool:
    """Return whether this turn directly selects an inference variance policy."""

    normalized = str(message or "").casefold()
    return _message_explicitly_selects_clustered_inference(message) or any(
        re.search(pattern, normalized)
        for pattern in (
            r"(?:普通|异方差|heteroskedastic).*?稳健标准误",
            r"(?:模型|model)[\s_-]*(?:标准误|based)",
            r"(?:不进行|不做|仅报告).*?(?:关联推断|统计推断|患病率)",
            r"\b(?:model[\s_-]*based|heteroskedastic[\s_-]*robust|counts[\s_-]*only)\b",
            r"\bbootstrap\b",
            r"自助法",
            r"(?:重抽样|重采样).*?(?:区间|方差|标准误)",
            r"(?:区间|方差|标准误).*?(?:重抽样|重采样)",
        )
    )


def _turn_chooses_repeated_stay_handling(
    patch: Mapping[str, Any], message: str
) -> bool:
    """Whether this turn saves a repeated-stay handling the researcher named.

    The first stay, or a variance policy (patient clustering among them),
    named in the user's own words and kept in the saved setup, is the
    researcher's choice and no longer the system's default.
    """

    cohort = patch.get("cohort")
    design = patch.get("analysis_design")
    for clause in re.split(r"(?<=[。.!！?？;；,，])", str(message or "")):
        # A mention in a question, explanation request, or denial is not the
        # researcher's selection. Keep this local to the clause so an unrelated
        # "don't ask again" cannot hide the affirmative choice that follows.
        if re.search(
            r"[?？]|什么|为何|如何|怎么|怎样|是否|能否|如果|假如|吗|"
            r"解释|说明|不要|不采用|不选择|不用|先别|暂不|拒绝|"
            r"\b(?:what|why|how|whether|if|explain|describe|should|"
            r"do not|don't|never|not use|not choose)\b",
            clause, re.IGNORECASE,
        ):
            continue
        if (
            isinstance(cohort, Mapping)
            and cohort.get("exclude_readmissions") is True
            and message_explicitly_selects_first_stay(clause)
        ) or (
            isinstance(design, Mapping)
            and bool(str(design.get("variance_estimator") or "").strip())
            and _message_explicitly_changes_variance_estimator(clause)
        ):
            return True
    return False


def _repairs_contradictory_prediction_ceiling(
    current: Mapping[str, Any], proposed: Mapping[str, Any], message: str,
) -> bool:
    """Accept a proposed legal setting for the same explicit prediction goal.

    This exception repairs an impossible legacy envelope, not a valid prior
    counts-only decision. The existing update/launch owners still validate the
    complete proposal, including repeated stays and source grouping. Saving
    changes the scientific digest and requires a newly reviewed complete plan.
    """
    if not (
        current.get("analysis_family") == "prediction_model"
        and current.get("variance_estimator") == "none_counts_only"
        and not current.get("cluster_unit")
        and proposed.get("analysis_family") == current.get("analysis_family")
        and proposed.get("analysis_unit") == current.get("analysis_unit")
        and proposed.get("variance_estimator") == "model_based"
        and not proposed.get("cluster_unit")
        and str(message or "").strip()
    ):
        return False
    from easyicu.webserver.study_intent import deterministic_intent

    intent = deterministic_intent(message)
    return intent["slots"]["analysis_family"]["value"] == "prediction"


def _message_explicitly_selects_analysis_goal(
    message: str, proposed: Any = ""
) -> bool:
    """Return whether this turn directly chooses the scientific analysis goal."""

    normalized = str(message or "").casefold()
    return any(
        re.search(pattern, normalized)
        for pattern in (
            r"(?:分析目标|研究目标).*?(?:患病率|关联|因果|预测|描述)",
            r"(?:分析目标|研究目标).*?(?:同步|替换|改为|更新).*?(?:死亡|mortality|患病率|关联)",
            r"(?:计划|输出|结果).{0,24}(?:应|需|需要|必须|要).{0,160}(?:包含|包括|纳入|展示|报告).{0,160}(?:table\s*1|图|figure|趋势|审计)",
            r"(?:估计|报告|计算).*?(?:患病率|比例|分布).*?(?:并|以及|同时).*?(?:描述|比较|展示).*?(?:关系|关联|死亡|结局)",
            r"先报告.*?患病率.*?(?:关联|关系)",
            r"(?:观察性关联|非因果|不要写成因果|不作因果解释|不.*?因果效应)",
            r"^(?:描述|报告).*?患病率.*?(?:未调整|协变量调整|调整后).*?关联(?:分析)?(?:\s*[（(]推荐[）)])?$",
            r"^仅(?:描述|报告).*?患病率.*?(?:不分析|不评估).*?(?:死亡)?关联$",
            r"\b(?:analysis|study)[\s_-]+goal\b",
            r"\b(?:plan|outputs?|results?).{0,48}\b(?:must|should|need(?:s)?\s+to).{0,96}\b(?:include|contain|report|show)\b",
            r"\b(?:observational[\s_-]+association|non[\s_-]*causal)\b",
            r"\bfirst[\s_-]+report[\s_-]+.+?prevalence\b",
        )
    )


def _message_requests_descriptive_plan_default(message: str) -> bool:
    """Return whether a descriptive plan follows from the question.

    This deliberately recognizes only a narrow prevalence-plus-description
    construction and rejects wording that requests an inferential, predictive,
    or causal estimate. The result is still a candidate plan setting: the user
    reviews the final digest-bound plan before any analysis starts.
    """

    normalized = str(message or "").casefold()
    if re.search(
        r"(?:调整后|校正后|回归|风险比|优势比|因果|效应|预测|"
        r"adjusted|regression|hazard|odds|causal|effect|predict)",
        normalized,
    ):
        return False
    return any(
        re.search(pattern, normalized)
        for pattern in (
            r"(?:估计|报告|计算).*?(?:患病率|比例|分布).*?(?:并|以及|同时).*?(?:描述|比较|展示).*?(?:关系|死亡|结局|分布)",
            r"\b(?:estimate|report|calculate).+?(?:prevalence|proportion|distribution).+?(?:and|then).+?(?:describe|summari[sz]e|compare).+?(?:relationship|mortality|outcome|distribution)\b",
        )
    )


def _message_explicitly_selects_export_format(message: str) -> bool:
    """Return whether this turn directly chooses a package format."""

    normalized = str(message or "").casefold()
    return bool(
        re.search(
            r"(?:导出|数据包|格式|export).*?(?:parquet|csv|excel|xlsx)|"
            r"(?:parquet|csv|excel|xlsx).*?(?:导出|数据包|格式|export)|"
            r"^(?:parquet|csv|excel|xlsx)(?:\s*[（(].*?[）)])?$",
            normalized,
        )
    )


def _message_explicitly_requests_source_rebind(message: str) -> bool:
    """Return whether this turn explicitly asks to replace the bound source."""

    normalized = str(message or "").casefold()
    return any(
        re.search(pattern, normalized)
        for pattern in (
            r"(?:更换|切换|重新选择|改用|换成).{0,24}(?:数据源|数据库|数据目录|文件夹)",
            r"(?:数据源|数据库|数据目录|文件夹).{0,24}(?:更换|切换|重新选择|改用|换成)",
            r"\b(?:switch|change|replace|rebind|use a different).{0,32}(?:data source|database|data folder)\b",
        )
    )


def _immutable_baseline_demographic(value: Any) -> str:
    """Return the owner-known baseline demographic family for one label."""

    normalized = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", str(value or "").casefold())
    if normalized in {"age", "年龄", "入院年龄"}:
        return "age"
    if normalized in {"sex", "gender", "性别", "生理性别"}:
        return "sex"
    return ""


def _message_explicitly_selects_demographic_adjustment(
    message: str, covariates: Sequence[Any]
) -> bool:
    """Return whether the user directly selected an immutable baseline roster."""

    normalized = str(message or "").casefold()
    families = [_immutable_baseline_demographic(value) for value in covariates]
    if not families or not all(families):
        return False
    if not re.search(r"(?:主要)?调整|协变量|adjust(?:ed|ing)?\s+for|covariates?", normalized):
        return False
    return all(
        (family == "age" and ("年龄" in normalized or re.search(r"\bage\b", normalized)))
        or (
            family == "sex"
            and (
                "性别" in normalized
                or re.search(r"\b(?:sex|gender)\b", normalized)
            )
        )
        for family in families
    )


def _message_explicitly_clears_covariate_adjustment(message: str) -> bool:
    """Return whether the user directly removes the adjustment roster.

    Empty model arguments are not authority to erase a prior scientific
    decision.  This helper recognizes only turns that explicitly choose an
    unadjusted or no-covariate analysis, so StudyContext can clear the roster
    and its owner metadata atomically without weakening the ordinary
    fail-closed merge behavior.
    """

    normalized = str(message or "").casefold()
    return any(
        re.search(pattern, normalized)
        for pattern in (
            r"(?:清除|移除|删除|取消).{0,24}(?:协变量|调整(?:登记|配置|变量)?)",
            r"(?:协变量|调整(?:登记|配置|变量)?).{0,24}(?:清除|移除|删除|取消)",
            r"(?:无|不使用|不登记|不保留|不进行|不执行|不做).{0,16}(?:调整协变量|协变量调整|协变量|调整)",
            r"(?:仅|只).{0,16}(?:描述|描述性).{0,16}(?:不调整|无调整|不含协变量)",
            r"\b(?:clear|remove|drop|delete).{0,32}(?:adjustment|covariates?)\b",
            r"\b(?:no|without).{0,16}(?:adjustment|adjustment covariates?|covariates?)\b",
            r"\b(?:unadjusted|descriptive-only|descriptive only)\b",
            r"\bdo not adjust\b",
        )
    )


def _merge_nested_study_patch(
    current: Mapping[str, Any], patch: Dict[str, Any]
) -> Dict[str, Any]:
    """Merge bounded conversational object patches without erasing siblings.

    Pi tool arguments naturally contain only the slot the user just changed.
    StudyContext persists complete nested value objects.  Replacing the whole
    object would let ``cohort.exclude_readmissions=true`` silently erase age,
    comparator, and cohort-review authority.  Lists and scalar leaves still
    replace exactly; only mappings merge recursively.
    """

    def merge(existing: Mapping[str, Any], proposed: Mapping[str, Any]) -> Dict[str, Any]:
        combined = dict(existing)
        for key, value in proposed.items():
            prior = combined.get(key)
            if isinstance(prior, Mapping) and isinstance(value, Mapping):
                combined[key] = merge(prior, value)
            else:
                combined[key] = value
        return combined

    merged = dict(patch)
    for field in _NESTED_STUDY_PATCH_FIELDS:
        if field not in merged:
            continue
        existing = current.get(field)
        proposed = merged.get(field)
        if isinstance(existing, Mapping) and isinstance(proposed, Mapping):
            merged[field] = merge(existing, proposed)
            if field == "cohort":
                merged[field] = primary_cohort.replace_first_stay_scope(merged[field], proposed)
    return merged


#: How the model offers each substitute for a per-patient first ICU stay
#: (raw_source_authority.patient_first_icu_stay_substitutes).
_FIRST_STAY_SUBSTITUTE_WORDING = {
    "first_icu_stay_per_hospitalization": (
        "the first ICU stay within each hospitalization (cohort."
        "first_icu_stay_per_hospitalization=true; one patient can contribute "
        "several hospitalizations, so uncertainty is clustered by patient)"
    ),
    "all_icu_stays": (
        "every eligible ICU stay (cohort.exclude_readmissions=false), with "
        "uncertainty clustered by patient where the source links stays"
    ),
}

_GATED_SLOT_OMISSION_CODES = {
    "cohort": "study_cohort_preset_confirmation_required",
    "outcome": "study_primary_outcome_confirmation_required",
    "primary_exposure": "study_primary_exposure_confirmation_required",
    "analysis_goal": "study_analysis_goal_confirmation_required",
}
#: Why a field was not saved, as the summary states it to the model.
_OMISSION_REASONS = {
    "study_cohort_population_requires_plan": (
        "a population restricted by a condition is proposed in the candidate "
        "plan, with the words written to name it"
    ),
    "study_cohort_all_stays_confirmation_required": (
        "the researcher has not chosen between all eligible ICU stays and one "
        "stay per patient"
    ),
    "study_cohort_first_stay_confirmation_required": (
        "a first-ICU-stay restriction changes the analysis unit and needs the "
        "researcher's explicit choice"
    ),
    "study_primary_outcome_confirmation_required": "the turn names it only as candidate intent",
    "study_primary_exposure_confirmation_required": "the turn names it only as candidate intent",
    "study_analysis_goal_confirmation_required": "the turn names it only as candidate intent",
}
#: The cohort's own words for its population, withheld with the preset they
#: name: a saved label would otherwise name a population the preset does not
#: select (the study card, the data package review).
_COHORT_PRESET_WORDING = ("label", "review")


def _unconfirmed_gated_slots(
    params: Mapping[str, Any],
    current: Mapping[str, Any],
    user_message: str,
) -> FrozenSet[str]:
    """Gated slots this turn proposes but does not explicitly select.

    Each confirmation guard below keeps a genuinely confirmed change in the
    same call and drops only its own unconfirmed slot.  That test must not
    read a *sibling* candidate slot as the user's confirmation: one research
    question mentioning Sepsis-3 and ICU mortality proposes outcome,
    primary_exposure and analysis_goal together, and letting each one vouch
    for the others made all three take the silent-drop branch, so none could
    ever be saved and none could ever reach its typed
    ``*_confirmation_required`` receipt.
    """

    message = str(user_message or "").strip()
    if not message:
        return frozenset()
    current = current or {}
    unconfirmed: set[str] = set()

    proposed_cohort = params.get("cohort")
    if isinstance(proposed_cohort, Mapping) and "preset" in proposed_cohort:
        proposed_preset = str(proposed_cohort.get("preset") or "").strip().lower()
        current_preset = str((current.get("cohort") or {}).get("preset") or "").strip()
        if (
            proposed_preset
            and proposed_preset != current_preset
            and not message_explicitly_selects_all_stays(message)
            and not message_explicitly_selects_first_stay(message)
        ):
            unconfirmed.add("cohort")

    for slot, selects_explicitly in (
        ("outcome", _message_explicitly_selects_primary_outcome),
        ("primary_exposure", _message_explicitly_selects_primary_exposure),
        ("analysis_goal", _message_explicitly_selects_analysis_goal),
    ):
        proposed = str(params.get(slot) or "").strip()
        if not proposed or proposed == str(current.get(slot) or "").strip():
            continue
        if not selects_explicitly(message, proposed):
            unconfirmed.add(slot)

    return frozenset(unconfirmed)


def _has_other_confirmed_change(
    params: Mapping[str, Any],
    *,
    slot_machinery: Set[str],
    unconfirmed_gated: FrozenSet[str],
    cohort_kept: bool,
) -> bool:
    """Whether this call also carries a change the user actually confirmed.

    ``cohort_kept`` says the proposed cohort changes a field saved whether or
    not its preset is (``_cohort_kept_without_preset``).
    """

    return cohort_kept or any(
        key in params
        for key in _STUDY_SETUP_FIELDS - slot_machinery - unconfirmed_gated
    )


def _cohort_kept_without_preset(
    params: Mapping[str, Any], current: Mapping[str, Any]
) -> bool:
    """Whether the proposed cohort changes a field kept when its preset is withheld.

    The preset and the words written for it (``_COHORT_PRESET_WORDING``)
    stand or fall together.  A typed restriction such as ``age_min`` or
    ``min_icu_los_hours`` does not depend on the preset and is saved either way.
    """

    proposed = params.get("cohort")
    if not isinstance(proposed, Mapping):
        return False
    prior = current.get("cohort")
    prior = prior if isinstance(prior, Mapping) else {}
    return any(
        key not in {"preset", *_COHORT_PRESET_WORDING} and value != prior.get(key)
        for key, value in proposed.items()
    )


def _withhold_cohort_preset(
    patch: Dict[str, Any], current: Mapping[str, Any], proposed: Mapping[str, Any]
) -> list[str]:
    """Withhold the proposed preset and the words written for it; keep the rest.

    Returns the cohort fields this turn proposed and does not save.
    """

    prior = current.get("cohort")
    prior = prior if isinstance(prior, Mapping) else {}
    cohort = dict(patch.get("cohort") or {})
    withheld: list[str] = []
    for key in ("preset", *_COHORT_PRESET_WORDING):
        if key not in proposed:
            continue
        proposed_value = cohort.get(key)
        if key in prior:
            cohort[key] = prior[key]
        else:
            cohort.pop(key, None)
        if cohort.get(key) != proposed_value:
            withheld.append(f"cohort.{key}")
    if cohort:
        patch["cohort"] = cohort
    else:
        patch.pop("cohort", None)
    return withheld


def _restore_unconfirmed_study_slot(
    patch: Dict[str, Any],
    current: Mapping[str, Any],
    *,
    slot: str,
) -> list[str]:
    """Discard one unconfirmed proposal while retaining confirmed changes.

    Returns the fields besides ``slot`` that the proposal changed and this
    discards with it: the slot's execution concept, and the feature modules
    proposed in the same call, which go back to the saved list as a whole.
    """

    dropped: list[str] = []
    prior = current.get(slot)
    if prior:
        patch[slot] = prior
    else:
        patch.pop(slot, None)

    if slot in {"outcome", "primary_exposure"}:
        proposed_execution = patch.get("execution_concepts")
        prior_execution = current.get("execution_concepts")
        if isinstance(proposed_execution, Mapping):
            restored_execution = dict(proposed_execution)
            prior_value = (
                prior_execution.get(slot)
                if isinstance(prior_execution, Mapping)
                else None
            )
            if prior_value:
                restored_execution[slot] = prior_value
            else:
                restored_execution.pop(slot, None)
            if restored_execution.get(slot) != proposed_execution.get(slot):
                dropped.append(f"execution_concepts.{slot}")
            if restored_execution:
                patch["execution_concepts"] = restored_execution
            else:
                patch.pop("execution_concepts", None)
        if "modules" in patch:
            prior_modules = list(current.get("modules") or [])
            if sorted(map(str, patch["modules"] or [])) != sorted(map(str, prior_modules)):
                dropped.append("modules")
            if prior_modules:
                patch["modules"] = prior_modules
            else:
                patch.pop("modules", None)
    return dropped


def _omission_reasons_text(omissions: Sequence[Mapping[str, str]]) -> str:
    """Each withheld field with its code and reason, grouped by reason."""

    grouped: Dict[str, list[str]] = {}
    for item in omissions:
        grouped.setdefault(item["code"], []).append(item["field"])
    return "; ".join(
        f"{', '.join(fields)} ({code}: "
        f"{_OMISSION_REASONS.get(code, 'it needs an explicit choice')})"
        for code, fields in grouped.items()
    )


def _question_causal_design(
    params: Mapping[str, Any],
    patch: Dict[str, Any],
    current: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Record the causal design a study's question states, when it records none.

    The host reads the question (``causal_trial_design``), as it reads the
    descriptive default above: a design the turn proposes, or one the study
    already records, is never replaced.  The design follows the bound
    source's patient grouping, so it is decided here, after the binding.  A
    trial v1 cannot emulate (its database or its treatment) records nothing
    and is stated as a capability gap.  Returns the receipt fields.
    """

    from easyicu.webserver.causal_trial_design import (
        CAUSAL_TRIAL_GAP_FIELD,
        CAUSAL_TRIAL_READING_FIELD,
        question_causal_design,
    )

    design = patch["analysis_design"] if "analysis_design" in patch else (
        (current or {}).get("analysis_design")
    )
    if "analysis_design" in params or (
        isinstance(design, Mapping) and str(design.get("analysis_family") or "").strip()
    ):
        return {}
    study = {**dict(current or {}), **patch}
    decision = question_causal_design(study.get("question"), study)
    if decision is None:
        return {}
    if decision.gap is not None:
        return {CAUSAL_TRIAL_GAP_FIELD: decision.gap}
    patch["analysis_design"] = dict(decision.design or {})
    patch[CAUSAL_TRIAL_READING_FIELD] = decision.reading.record()
    return {CAUSAL_TRIAL_READING_FIELD: decision.reading.record()}


def _question_family_design(
    params: Mapping[str, Any],
    patch: Dict[str, Any],
    current: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Record the analysis family a study's question states, beside a causal one.

    The host reads the question (``study_family_design``) when it states no
    causal design (:func:`_question_causal_design`): a study with no design
    gets the family's design and the words it rests on.  A design the turn
    proposes, or the study already records, is kept; when the question reads
    another family, the reading is recorded with that conflict for the study
    card, once.  Returns the receipt fields.
    """

    from easyicu.webserver.study_family_design import (
        STUDY_FAMILY_READING_FIELD,
        checked_family_design,
        family_reading_conflict,
        question_family_design,
    )

    design = patch["analysis_design"] if "analysis_design" in patch else (
        (current or {}).get("analysis_design")
    )
    study = {**dict(current or {}), **patch}
    checked = checked_family_design(study, study.get("question"))
    if checked.disagreement:
        # The researcher chooses between the two readings before any design.
        return {}
    if "analysis_design" in params or (
        isinstance(design, Mapping) and str(design.get("analysis_family") or "").strip()
    ):
        conflict = family_reading_conflict(study.get("question"), design)
        if conflict is None:
            return {}
        if (current or {}).get(STUDY_FAMILY_READING_FIELD) != conflict:
            patch[STUDY_FAMILY_READING_FIELD] = conflict
        return {STUDY_FAMILY_READING_FIELD: conflict}
    if checked.family is not None:
        # The conversation's checked reading decides where the host's words
        # read no family, or the researcher chose another one.
        if checked.design is not None:
            patch["analysis_design"] = dict(checked.design)
        return {}
    decision = question_family_design(study.get("question"), study)
    if decision is None:
        return {}
    patch["analysis_design"] = dict(decision.design)
    patch[STUDY_FAMILY_READING_FIELD] = decision.reading.record()
    return {STUDY_FAMILY_READING_FIELD: decision.reading.record()}


def _question_family_check(
    params: Mapping[str, Any],
    patch: Dict[str, Any],
    current: Optional[Mapping[str, Any]],
    user_message: str,
) -> Dict[str, Any]:
    """Check the family the conversation states for the question, or record a choice.

    A researcher who sends one of the two readings the host offered chooses
    it, whatever the turn states.  Otherwise a statement the turn makes
    (``question_family``) is checked against the host's own reading of the
    question (``question_family_check``); one that does not rest on the
    question's words is not recorded, and the receipt says so.  Returns the
    receipt fields.
    """

    from easyicu.webserver.question_family_check import (
        QUESTION_FAMILY_CHECK_FIELD,
        check_question_family,
        researcher_choice,
    )

    question = patch.get("question", (current or {}).get("question"))
    chosen = researcher_choice(
        (current or {}).get(QUESTION_FAMILY_CHECK_FIELD), question, user_message
    )
    if chosen is not None:
        patch[QUESTION_FAMILY_CHECK_FIELD] = chosen
        return {QUESTION_FAMILY_CHECK_FIELD: chosen}
    if "question_family" not in params:
        return {}
    try:
        record = check_question_family(params.get("question_family"), question)
    except ValueError as exc:
        return {"question_family_unread": str(exc)}
    if (current or {}).get(QUESTION_FAMILY_CHECK_FIELD) != record:
        patch[QUESTION_FAMILY_CHECK_FIELD] = record
    return {QUESTION_FAMILY_CHECK_FIELD: record}


def _question_design_variance(
    patch: Dict[str, Any],
    current: Optional[Mapping[str, Any]],
    message: Any,
) -> Dict[str, Any]:
    """Record why a descriptive design reports counts only, or does not.

    Counts only the turn proposes on no request in the researcher's words are
    replaced by the source's variance before the study is saved; counts only
    the study already records stay, with the conflict on the study card
    (``study_family_design.descriptive_variance``).  Returns the receipt
    fields.
    """

    from easyicu.webserver.design_variance_basis import DESIGN_VARIANCE_BASIS_FIELD
    from easyicu.webserver.study_family_design import descriptive_variance

    saved = (current or {}).get("analysis_design")
    design = patch["analysis_design"] if "analysis_design" in patch else saved
    decision = descriptive_variance(
        {**dict(current or {}), **patch}, design=design, saved=saved, message=message
    )
    if decision is None:
        return {}
    if "analysis_design" in patch and decision.design != dict(design):
        patch["analysis_design"] = dict(decision.design)
    if (current or {}).get(DESIGN_VARIANCE_BASIS_FIELD) != decision.basis:
        patch[DESIGN_VARIANCE_BASIS_FIELD] = decision.basis
    return {DESIGN_VARIANCE_BASIS_FIELD: decision.basis}


def _variance_receipt_text(receipt: Mapping[str, Any]) -> str:
    record = receipt.get("design_variance_basis")
    if not record:
        return ""
    if record.get("conflict"):
        return (
            " The study's descriptive design reports counts only, with no "
            "interval, and the researcher's words have not asked for that; the "
            "design is kept and the study card shows it. Tell the researcher in "
            "one line."
        )
    if record.get("replaced"):
        return (
            " Saved the descriptive design with "
            f"{record['variance_estimator']} variance, chosen by the source's "
            "patient grouping, instead of counts only: the researcher has not asked "
            "for counts only, and proportions carry their intervals. Do not propose "
            "counts only unless the researcher asks for it."
        )
    return (
        f" Saved counts only, as the researcher asked (\"{record['evidence']}\")."
    )


_FAMILY_NAMES = {
    "association_study": "an association study",
    "descriptive_epidemiology": "a descriptive study",
}


def _family_receipt_text(receipt: Mapping[str, Any]) -> str:
    reading = receipt.get("study_family_reading")
    if not reading:
        return ""
    family = _FAMILY_NAMES.get(reading["family"], reading["family"])
    words = "; ".join(f"\"{item['evidence']}\"" for item in reading["elements"])
    conflict = reading.get("conflict")
    if conflict:
        return (
            f" The question's words read as {family} ({words}), but the study's "
            f"design states {conflict['design_family']}; the design is kept and the "
            "study card shows the difference. Tell the researcher in one line."
        )
    return (
        f" Saved the analysis family the question states: {family} ({words}). "
        "Plan it as this family; do not ask the researcher to choose an analysis "
        "family."
    )


def _causal_receipt_text(receipt: Mapping[str, Any]) -> str:
    from easyicu.webserver.target_trial_setup import TARGET_TRIAL_DATABASE_OUT_OF_SCOPE

    gap = receipt.get("causal_trial_gap") or {}
    if gap.get("code") == TARGET_TRIAL_DATABASE_OUT_OF_SCOPE:
        return (
            " The question has a target trial's shape, but this version emulates "
            f"target trials in {', '.join(gap['supported_databases'])} only, not in "
            f"{gap['database']}, so no causal design was saved and the study is not "
            "planned as an association instead."
        )
    if gap:
        treatments = ", ".join(item["label_en"] for item in gap["treatment_concepts"])
        classes = "; ".join(
            f"{item['label_en']}: " + ", ".join(agent["label_en"] for agent in item["agents"])
            for item in gap["supported_classes"]
        )
        return (
            " The question has a target trial's shape, but the treatment it starts "
            f"({treatments}) is not one the v1 target trial emulation registers, so "
            "no causal design was saved and the study is not planned as an "
            f"association instead. Registered treatments: {classes}."
        )
    if "causal_trial_reading" in receipt:
        return (
            " Saved the causal design the question states (a target trial "
            "emulation); the next step is to state the trial "
            "(easyicu_state_target_trial). Do not ask the researcher to choose an "
            "analysis family or plan it as an association."
        )
    return ""


def _execution_binds_columns(execution: Any) -> bool:
    """Whether an update names concepts to bind; clearing them reads no catalog."""

    return isinstance(execution, Mapping) and any(
        value for key, value in execution.items() if key in ("outcome", "primary_exposure", "covariates")
    )


def _execution_catalog(
    current: Optional[Mapping[str, Any]], patch: Mapping[str, Any], source: Mapping[str, Any],
) -> Any:
    """The package catalog that binds exact columns, or None without a package.

    The bound path is read through its owner (a raw Demo study's signed choice
    reads its registered export, S1506). A folder with no package marker binds
    the columns later, as an unconfirmed source does; any other package
    failure still refuses.
    """

    from easyicu.research_agent.acquisition.catalog import build_available_catalog
    from easyicu.research_agent.intake.export_package import ExportPackageError
    from easyicu.webserver.research_launch_scientific import bound_source_authority_path

    path = str(source.get("path") or "").strip()
    if not path:
        return None
    owner = bound_source_authority_path(path, {**(current or {}), **patch, "data_source": dict(source)})
    try:
        return build_available_catalog(Path(owner).expanduser())
    except ExportPackageError as exc:
        if exc.code == "manifest_marker_missing":
            return None
        raise


def update_study_context(
    context: ToolExecutionContext,
    params: Mapping[str, Any],
    *,
    load_context: Callable[[AuthorityBinding], Optional[Dict[str, Any]]] = _bound_context,
    project_workflow: Callable[..., Dict[str, Any]] = _workflow_snapshot,
    source_registry: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Persist conversational setup through the existing typed owner."""

    # Argument names are the catalog's to declare; execute_tool has already
    # enforced them for this tool. _STUDY_SETUP_FIELDS below stays as the
    # *patch* vocabulary, which is a different question from what the
    # model may send.
    binding = context.session.binding
    current = load_context(binding)
    if binding.study_context_id and current is None:
        return _result(
            context,
            status="not_found",
            code="study_context_not_found",
            summary="The bound StudyContext no longer exists; no replacement context was created.",
            owner="easyicu.webserver.study_contexts",
        )
    if current is None and isinstance(params.get("cohort"), Mapping):
        return _result(
            context,
            status="blocked",
            code="cohort_eligibility_study_context_required",
            summary=(
                "The host must allocate and bind a StudyContext before a cohort "
                "proposal can be saved or confirmed."
            ),
            owner="easyicu.webserver.study_contexts",
        )
    if current and current.get("active_job_id"):
        return _result(
            context,
            status="blocked",
            code="study_context_active_job_conflict",
            summary="Study setup cannot change while its authoritative EasyICU job is active.",
            owner="easyicu.webserver.study_contexts",
        )

    selected_outcome = _literal_outcome_choice(context.user_message)
    pending_outcome = str((current or {}).get("unconfirmed_outcome") or "")
    outcome_card = (
        plan_decisions.primary_outcome_confirmation(current)
        if current and pending_outcome and (
            plan_decisions.is_mortality_scope_answer(selected_outcome)
            or _message_explicitly_selects_primary_outcome(context.user_message, pending_outcome)
        ) else None
    )
    if current and outcome_card and outcome_card.code == plan_decisions.PRIMARY_OUTCOME_SCOPE:
        grant_block = _consume_action(context, "configure")
        if grant_block is not None:
            return grant_block
        try:
            updated = save_primary_outcome_confirmation(current, outcome_text=context.user_message)
        except plan_decisions.PlanDecisionError as exc:
            return _result(
                context, status="blocked", code=exc.code, summary=str(exc),
                owner="easyicu.webserver.study_contexts", details=exc.details,
            )
        except study_contexts.StudyContextError as exc:
            return _result(
                context, status="blocked", code=str(exc.detail["error"]),
                summary="Reload the study before saving the primary outcome.",
                owner="easyicu.webserver.study_contexts", details={"field": "outcome"},
            )
        result = _result(
            context, status="ok", code="study_context_updated",
            summary="Saved the researcher's primary outcome definition.",
            owner="easyicu.webserver.study_contexts",
            details={
                "study": project_study_context(updated),
                "workflow": project_workflow(context, study_override=updated),
                "rebind_required": True,
                "host_rebind_after_turn": True,
            },
        )
        context.invalidate_authority("study_context_updated")
        return result

    # The very first turn may contain the complete research question, while the
    # model attempts to save a paraphrase. Preserve that host-captured turn
    # without weakening the normal exact-wording check or accepting any of the
    # model's other setup fields. Later turns and choices are not initial text.
    if (
        current is not None
        and not str(current.get("question") or "").strip()
        and context.session.agent_mode == "research"
        and isinstance(params.get("question"), str)
        and len(context.user_turns) == 1
        and context.user_turns[0].get("message_origin") == "typed"
        and not context.user_turns[0].get("superseded")
        and str(context.user_turns[0].get("text") or "").strip() == str(context.user_message or "").strip()
        and "configure" in context.allowed_actions
        and resolve_question_wording(
            str(params["question"]), user_turns=context.user_turns,
            previous_reply=context.previous_reply,
        ) is None
    ):
        from .turn_authority import _names_what_it_studies, infer_research_entry_intent

        wording = str(context.user_message).strip()
        meta_question = re.search(
            r"^(?:请问\s*)?(?:能否|是否支持|可以(?:使用|做|研究)|如何使用|怎么使用|如何生成|怎么生成)|"
            r"^(?:can|could|does|how\s+(?:do|can|to))\b",
            wording, re.IGNORECASE,
        )
        if (not meta_question and infer_research_entry_intent(wording) == "implement_scientific_question"
                and _names_what_it_studies(wording)):
            from easyicu.webserver.study_question_wording import question_sha256

            patch = {
                "id": current["id"],
                "question": wording,
                "question_wording": {"source": "user_message", "question_sha256": question_sha256(wording)},
            }
            try:
                patch = study_contexts.validate_context_update(
                    patch, current_context=current, lifecycle_write=False,
                    _server_question_wording_write=True,
                )
            except study_contexts.StudyContextError as exc:
                return _result(
                    context, status="blocked", code=str(exc.detail.get("error") or "study_context_update_blocked"),
                    summary="The typed StudyContext owner rejected the original question.",
                    owner="easyicu.webserver.study_contexts", details={"field": exc.detail.get("field")},
                )
            grant_block = _consume_action(context, "configure")
            if grant_block is not None:
                return grant_block
            try:
                updated = study_contexts.upsert_context(
                    patch, active=True, expected_revision=int(current.get("revision") or 0),
                    require_revision=True, lifecycle_write=False, _server_question_wording_write=True,
                )
            except study_contexts.StudyContextError as exc:
                return _result(
                    context, status="blocked", code=str(exc.detail.get("error") or "study_context_update_blocked"),
                    summary="The original question could not be saved.",
                    owner="easyicu.webserver.study_contexts", details={"field": exc.detail.get("field")},
                )
            workflow = project_workflow(context, study_override=updated)
            result = _result(
                context, status="ok", code="study_context_updated",
                summary="Saved the researcher's complete original question; other suggested setup fields were not saved.",
                owner="easyicu.webserver.study_contexts",
                details={"study": project_study_context(updated), "workflow": workflow,
                         "rebind_required": True, "host_rebind_after_turn": True,
                         "question_wording": updated.get("question_wording")},
            )
            context.invalidate_authority("study_context_updated")
            return result

    params = dict(params)
    if selected_outcome and params.get("outcome"):
        # Do not allow the model to add a horizon, scope, or interpretation to
        # the researcher's explicitly selected human-readable label.
        params["outcome"] = selected_outcome
    patch = {
        key: params[key]
        for key in _STUDY_SETUP_FIELDS - {"bind_active_export", "bind_source_id"}
        if key in params
    }
    if isinstance(patch.get("confirmations"), Mapping):
        from easyicu.concept.selection_policy import (
            is_concept_selection_authority_key,
        )

        # Host-owned keys: a model cannot write who chose the repeated-stay
        # handling (plan_decisions.REPEATED_STAYS_SYSTEM_DEFAULT).
        patch["confirmations"] = {
            key: value
            for key, value in patch["confirmations"].items()
            if not is_concept_selection_authority_key(key)
            and key != plan_decisions.REPEATED_STAYS_SYSTEM_DEFAULT
        }
    if isinstance(patch.get("sensitivity_specs"), list):
        patch["sensitivity_specs"] = [
            {key: value for key, value in spec.items() if value is not None}
            if isinstance(spec, Mapping)
            else spec
            for spec in patch["sensitivity_specs"]
        ]
    omitted_unconfirmed_fields: list[str] = []
    deferred_until_source: list[str] = []
    analysis_design_recovery: Optional[Dict[str, Any]] = None
    unconfirmed_omissions: list[Dict[str, str]] = []
    unconfirmed_gated = _unconfirmed_gated_slots(
        params, current or {}, context.user_message
    )
    cohort_kept = _cohort_kept_without_preset(params, current or {})

    def _record_unconfirmed_omission(
        slot: str, field: str, *, code: Optional[str] = None,
    ) -> None:
        """Make one silently dropped slot visible in the typed receipt."""

        if field in omitted_unconfirmed_fields:
            return
        omitted_unconfirmed_fields.append(field)
        unconfirmed_omissions.append(
            {"field": field, "code": code or _GATED_SLOT_OMISSION_CODES[slot]}
        )

    if current:
        patch = _merge_nested_study_patch(current, patch)
    if current and current.get("id"):
        patch["id"] = current["id"]
    proposed_modules = {
        str(value or "").strip().lower() for value in (params.get("modules") or [])
    }
    if "sepsis3_sofa2" in proposed_modules:
        from easyicu.concept.selection_policy import (
            concept_selection_authority_key,
            concept_selection_confirmation_key,
            evaluate_concept_selection,
        )

        concept_id = "sep3_sofa2"
        confirmation_key = concept_selection_confirmation_key(concept_id)
        authority_key = concept_selection_authority_key(concept_id)
        previously_confirmed = bool(
            ((current or {}).get("confirmations") or {}).get(authority_key)
        )
        decision = evaluate_concept_selection(
            concept_id,
            user_intent=context.user_message,
            owner_confirmed=previously_confirmed,
        )
        if not decision.allowed:
            return _result(
                context,
                status="blocked",
                code=decision.reason_code,
                summary=(
                    "The proposed feature module contains an explicit-only "
                    "clinical variant that the user did not request."
                ),
                owner="easyicu.concept.selection_policy",
                details={
                    **decision.to_dict(),
                    "field": "modules",
                    "proposed_module": "sepsis3_sofa2",
                    "canonical_alternative_module": "sepsis3_sofa1",
                },
            )
        confirmations = dict(((current or {}).get("confirmations") or {}))
        confirmations.update(dict(patch.get("confirmations") or {}))
        confirmations[confirmation_key] = True
        confirmations[authority_key] = True
        patch["confirmations"] = confirmations
    proposed_cohort = params.get("cohort")
    if isinstance(proposed_cohort, Mapping) and "preset" in proposed_cohort:
        try:
            normalized_preset = dataio.normalize_export_cohort_preset(
                proposed_cohort.get("preset")
            )
        except dataio.ExportCohortError as exc:
            return _result(
                context,
                status="blocked",
                code=exc.error,
                summary=(
                    "Use one canonical Data Extraction cohort preset and keep "
                    "the user's natural-language cohort wording in label or review."
                ),
                owner="easyicu.webserver.dataio",
                details={
                    "field": "cohort.preset",
                    "allowed": list(exc.detail.get("supported") or []),
                },
            )
        normalized_cohort = dict(patch.get("cohort") or {})
        normalized_cohort["preset"] = normalized_preset
        patch["cohort"] = normalized_cohort
        current_preset = str(((current or {}).get("cohort") or {}).get("preset") or "")
        if (
            normalized_preset in primary_cohort.CONCEPT_DERIVED_PRESETS
            and normalized_preset != current_preset
        ):
            # A disease/exposure mentioned in a question is not authority to
            # remove its negative comparison group. Population restrictions
            # belong to the Planner's reviewed typed cohort, not a conversational
            # legacy preset. Keep the question and any previously bound cohort.
            code = "study_cohort_population_requires_plan"
            if _has_other_confirmed_change(
                params,
                slot_machinery={"cohort", "execution_concepts", "modules", "confirmations"},
                unconfirmed_gated=unconfirmed_gated,
                cohort_kept=cohort_kept,
            ):
                for field in _withhold_cohort_preset(patch, current or {}, proposed_cohort):
                    _record_unconfirmed_omission("cohort", field, code=code)
            else:
                return _result(
                    context,
                    status="blocked",
                    code=code,
                    summary=(
                        "A phenotype-restricted population must be proposed in "
                        "the complete candidate plan for review. Preserve the "
                        "research question and current cohort; continue candidate "
                        "planning without a pre-plan confirmation questionnaire."
                    ),
                    owner="easyicu.webserver.study_contexts",
                    details={"field": "cohort.preset", "proposed": normalized_preset},
                )
        if (
            normalized_preset == "adult_all"
            and current_preset != "adult_all"
            and str(context.user_message or "").strip()
            and not message_explicitly_selects_all_stays(context.user_message)
        ):
            other_confirmed_change = _has_other_confirmed_change(
                params,
                slot_machinery={
                    "cohort",
                    "execution_concepts",
                    "modules",
                    "confirmations",
                },
                unconfirmed_gated=unconfirmed_gated,
                cohort_kept=cohort_kept,
            )
            if other_confirmed_change:
                for field in _withhold_cohort_preset(patch, current or {}, proposed_cohort):
                    _record_unconfirmed_omission(
                        "cohort", field, code="study_cohort_all_stays_confirmation_required"
                    )
            else:
                return _result(
                    context,
                    status="blocked",
                    code="study_cohort_all_stays_confirmation_required",
                    summary=(
                        "An adult ICU population does not by itself choose between "
                        "all eligible stays and one stay per patient."
                    ),
                    owner="easyicu.webserver.study_contexts",
                    details={
                        "field": "cohort.preset",
                        "proposed": "adult_all",
                        "safe_alternatives": ["adult_all", "adult_first"],
                    },
                )
        if (
            normalized_preset == "adult_first"
            and current_preset != "adult_first"
            and not message_explicitly_selects_first_stay(context.user_message)
        ):
            other_confirmed_change = _has_other_confirmed_change(
                params,
                slot_machinery={
                    "cohort",
                    "execution_concepts",
                    "modules",
                    "confirmations",
                },
                unconfirmed_gated=unconfirmed_gated,
                cohort_kept=cohort_kept,
            )
            if other_confirmed_change:
                for field in _withhold_cohort_preset(patch, current or {}, proposed_cohort):
                    _record_unconfirmed_omission(
                        "cohort", field, code="study_cohort_first_stay_confirmation_required"
                    )
            else:
                return _result(
                    context,
                    status="blocked",
                    code="study_cohort_first_stay_confirmation_required",
                    summary=(
                        "A first-ICU-stay restriction changes the analysis unit and "
                        "requires the user's explicit selection."
                    ),
                    owner="easyicu.webserver.study_contexts",
                    details={
                        "field": "cohort.preset",
                        "proposed": "adult_first",
                        "safe_alternatives": ["adult_all", "all_icu"],
                    },
                )
    # An incomplete ICD filter is not an executable population. Reject the
    # entire proposed update before spending the grant or changing any existing
    # diagnosis fields; the natural-language question remains in the turn.
    if isinstance(proposed_cohort, Mapping) and isinstance(patch.get("cohort"), Mapping):
        merged_cohort = patch["cohort"]
        # Inspect only the ICD axis here: legacy non-executable preset names
        # must remain editable, but may never make an enabled empty ICD axis
        # look like a valid population. Execution still validates the preset.
        requires_icd = primary_cohort.icd_source_proof_required(merged_cohort)
        include = primary_cohort.normalize_diagnosis_tokens(
            merged_cohort.get("icd_include") or merged_cohort.get("include_diagnoses")
            or merged_cohort.get("include") or ""
        ) if requires_icd else ()
        exclude = primary_cohort.normalize_diagnosis_tokens(
            merged_cohort.get("icd_exclude") or merged_cohort.get("exclude_diagnoses")
            or merged_cohort.get("exclude") or ""
        ) if requires_icd else ()
        empty_icd = requires_icd and not include and not exclude
        unsupported_preset = False
        refusal: Optional[primary_cohort.PrimaryCohortContractError] = None
        try:
            primary_cohort.normalize_execution_cohort(merged_cohort)
        except primary_cohort.PrimaryCohortContractError as exc:
            if exc.code == "empty_icd_filter":
                empty_icd = True
            elif exc.code == "unsupported_cohort_preset":
                unsupported_preset = True
                # A legacy label cannot bypass validation of the independent
                # axes. Substitute only for validation; preserve the stored
                # preset and keep execution's unsupported-preset refusal.
                try:
                    primary_cohort.normalize_execution_cohort({**merged_cohort, "preset": "all_icu"})
                except primary_cohort.PrimaryCohortContractError as axis_exc:
                    refusal = axis_exc
            else:
                refusal = exc
        newly_first_per_patient = (
            refusal is None
            and primary_cohort.first_icu_stay_only(merged_cohort)
            and not primary_cohort.first_icu_stay_only((current or {}).get("cohort"))
        )
        if newly_first_per_patient:
            # A source that cannot order one patient's ICU stays cannot select
            # each patient's first; say so before saving rather than after a
            # plan, an export and an extraction each refuse it.
            bound = patch.get("data_source") if isinstance(patch.get("data_source"), Mapping) \
                else (current or {}).get("data_source")
            database = str(bound.get("database") or "") if isinstance(bound, Mapping) else ""
            from easyicu.webserver.raw_source_authority import patient_first_icu_stay_substitutes

            substitutes = patient_first_icu_stay_substitutes(database)
            if substitutes:
                return _result(
                    context,
                    status="blocked",
                    code="study_first_icu_stay_per_patient_unavailable",
                    summary=(
                        f"{database} cannot establish each patient's first ICU stay: it does not "
                        "order one patient's ICU stays across separate hospitalizations. Nothing "
                        "was saved. Tell the researcher this and offer exactly these "
                        "populations instead, without choosing one: "
                        + "; ".join(_FIRST_STAY_SUBSTITUTE_WORDING[name] for name in substitutes)
                        + "."
                    ),
                    owner="easyicu.webserver.raw_source_authority",
                    details={"field": "cohort", "database": database, "substitutes": list(substitutes)},
                )
        if refusal is not None:
            # Any other refusal is the cohort owner's answer about this
            # population; return it, not an untyped host-tool failure.
            return _result(
                context,
                status="blocked",
                code="study_cohort_contract_invalid",
                summary=(
                    "The proposed cohort is not an executable population "
                    f"({refusal.code}); nothing was saved. Restate the population, "
                    "changing one admission rule at a time."
                ),
                owner="easyicu.webserver.primary_cohort",
                details={"field": "cohort", "reason": refusal.code},
            )
        if empty_icd:
            return _result(
                context,
                status="blocked",
                code="study_cohort_icd_codes_required",
                summary=(
                    "An ICD cohort needs diagnosis codes. Supply the requested codes, "
                    "or remove the ICD preset if it was added by mistake, then save "
                    "the original research question again."
                ),
                owner="easyicu.webserver.study_contexts",
                details={"field": "cohort", "reason": "empty_icd_filter"},
            )
        if unsupported_preset:
            previous_cohort = (current or {}).get("cohort")
            previous_cohort = previous_cohort if isinstance(previous_cohort, Mapping) else {}
            # A legacy label may be corrected without changing its meaning.
            # Any other change requires an executable preset first; in
            # particular never add, remove, or replace disease predicates.
            if ({k: v for k, v in previous_cohort.items() if k != "label"}
                    != {k: v for k, v in merged_cohort.items() if k != "label"}):
                return _result(
                    context,
                    status="blocked",
                    code="unsupported_cohort_preset",
                    summary=("This saved cohort preset cannot be executed. Select a supported "
                             "population definition before changing its conditions."),
                    owner="easyicu.webserver.study_contexts",
                    details={"field": "cohort.preset"},
                )
    outcome_changed = False
    if (
        params.get("outcome")
        and str(context.user_message or "").strip()
        and str(params.get("outcome") or "").strip()
        != str((current or {}).get("outcome") or "").strip()
        and not _message_explicitly_selects_primary_outcome(
            context.user_message, params.get("outcome")
        )
    ):
        other_confirmed_change = _has_other_confirmed_change(
            params,
            slot_machinery={
                "outcome",
                "execution_concepts",
                "modules",
                "confirmations",
            },
            unconfirmed_gated=unconfirmed_gated,
            cohort_kept=cohort_kept,
        )
        if other_confirmed_change:
            dropped = _restore_unconfirmed_study_slot(
                patch, current or {}, slot="outcome"
            )
            patch["unconfirmed_outcome"] = str(params.get("outcome") or "").strip()
            for field in ("outcome", *dropped):
                _record_unconfirmed_omission("outcome", field)
        else:
            return _result(
                context,
                status="blocked",
                code="study_primary_outcome_confirmation_required",
                summary=(
                    "Mentioning an outcome in the research question records candidate "
                    "intent but does not confirm the primary outcome definition. "
                    "This message selects it only by containing the exact label "
                    "saved, by designating the primary outcome or endpoint "
                    "(主要结局/主要终点：X, use X as the primary outcome), or by "
                    "affirming the one proposal just shown. Save the user's own "
                    "label, or offer that exact label as a choice."
                ),
                owner="easyicu.webserver.study_contexts",
                details={"field": "outcome"},
            )
    elif params.get("outcome") and _message_explicitly_selects_primary_outcome(
        context.user_message, params.get("outcome")
    ):
        if (current or {}).get("unconfirmed_outcome"):
            patch["unconfirmed_outcome"] = ""
        if str(params["outcome"]).strip() != str((current or {}).get("outcome") or "").strip():
            outcome_changed = True
            # A previous machine concept is not proof for a newly selected
            # human outcome; require a fresh, source-bound mapping.
            existing_execution = (current or {}).get("execution_concepts") or {}
            if existing_execution or "execution_concepts" in patch:
                execution = dict(existing_execution)
                execution.update(dict(patch.get("execution_concepts") or {}))
                execution.pop("outcome", None)
                patch["execution_concepts"] = execution
    if (
        params.get("primary_exposure")
        and str(context.user_message or "").strip()
        and str(params.get("primary_exposure") or "").strip()
        != str((current or {}).get("primary_exposure") or "").strip()
        and not _message_explicitly_selects_primary_exposure(
            context.user_message, params.get("primary_exposure")
        )
    ):
        other_confirmed_change = _has_other_confirmed_change(
            params,
            slot_machinery={
                "primary_exposure",
                "execution_concepts",
                "modules",
                "confirmations",
            },
            unconfirmed_gated=unconfirmed_gated,
            cohort_kept=cohort_kept,
        )
        if other_confirmed_change:
            dropped = _restore_unconfirmed_study_slot(
                patch, current or {}, slot="primary_exposure"
            )
            for field in ("primary_exposure", *dropped):
                _record_unconfirmed_omission("primary_exposure", field)
        else:
            return _result(
                context,
                status="blocked",
                code="study_primary_exposure_confirmation_required",
                summary=(
                    "Mentioning an exposure in the research question records candidate "
                    "intent but does not confirm its primary executable definition."
                ),
                owner="easyicu.webserver.study_contexts",
                details={"field": "primary_exposure"},
            )
    if (
        params.get("analysis_goal")
        and str(context.user_message or "").strip()
        and str(params.get("analysis_goal") or "").strip()
        != str((current or {}).get("analysis_goal") or "").strip()
        and not _message_explicitly_selects_analysis_goal(context.user_message)
    ):
        other_confirmed_change = _has_other_confirmed_change(
            params,
            slot_machinery={"analysis_goal"},
            unconfirmed_gated=unconfirmed_gated,
            cohort_kept=cohort_kept,
        )
        if other_confirmed_change:
            dropped = _restore_unconfirmed_study_slot(
                patch, current or {}, slot="analysis_goal"
            )
            for field in ("analysis_goal", *dropped):
                _record_unconfirmed_omission("analysis_goal", field)
        else:
            return _result(
                context,
                status="blocked",
                code="study_analysis_goal_confirmation_required",
                summary=(
                    "The research question suggests candidate objectives but does "
                    "not confirm the analysis goal or causal interpretation."
                ),
                owner="easyicu.webserver.study_contexts",
                details={"field": "analysis_goal"},
            )
    current_design = (current or {}).get("analysis_design")
    if (
        "analysis_design" not in params
        and (not isinstance(current_design, Mapping) or not current_design)
        and _message_requests_descriptive_plan_default(context.user_message)
    ):
        # A question that explicitly asks for prevalence plus description has
        # chosen a descriptive study. Persist that owner-interpreted default
        # in the candidate setup so Planner does not manufacture an
        # association study and then ask the user to undo it.  It proposes
        # counts only; the variance rule (``_question_design_variance``) keeps
        # them only when the researcher's words ask for them.
        patch["analysis_design"] = {
            "analysis_family": "descriptive_epidemiology",
            "analysis_unit": "icu_stay",
            "variance_estimator": "none_counts_only",
        }
        confirmations = dict(((current or {}).get("confirmations") or {}))
        confirmations.update(dict(patch.get("confirmations") or {}))
        confirmations.update(
            {
                "plan_timing_landmark_24h": False,
                "plan_timing_descriptive_only": True,
                "plan_timing_time_varying": False,
            }
        )
        patch["confirmations"] = confirmations
    if "sensitivity_specs" not in params:
        # Same principle for timing: a question that states "24 小时 landmark"
        # has chosen its timing design.  Persist it in the host's executable
        # shape so the first candidate is planned on it, instead of being
        # reviewed as post-baseline and replanned after the host compiles the
        # same landmark from that plan.
        from .plan_decisions import question_landmark_configuration

        stated = question_landmark_configuration(
            study={**dict(current or {}), **patch},
            user_message=context.user_message,
        )
        if stated is not None:
            patch["sensitivity_specs"] = stated["sensitivity_specs"]
            confirmations = dict(((current or {}).get("confirmations") or {}))
            confirmations.update(dict(patch.get("confirmations") or {}))
            confirmations.update(
                {
                    key: value
                    for key, value in stated["confirmations"].items()
                    if key.startswith("plan_timing_")
                }
            )
            patch["confirmations"] = confirmations
    proposed_covariates = list(params.get("covariates") or [])
    explicitly_clears_covariates = (
        "covariates" in params
        and not proposed_covariates
        and _message_explicitly_clears_covariate_adjustment(context.user_message)
    )
    if explicitly_clears_covariates:
        # Recursive StudyContext merging intentionally preserves omitted
        # nested siblings.  An explicit empty roster is different: the roster,
        # its rationales/temporal roles, and executable bindings form one owner
        # contract and must be cleared together.  The user-message gate above
        # prevents a model-authored empty list from silently erasing a prior
        # scientific decision.
        patch["covariates"] = []
        patch["covariate_selection"] = "exact"
        patch["covariate_authority"] = "user"
        patch["covariate_rationales"] = {}
        patch["covariate_temporal_roles"] = {}
        patch["covariate_operationalizations"] = {}
        prior_execution = (current or {}).get("execution_concepts")
        proposed_execution = patch.get("execution_concepts")
        if isinstance(proposed_execution, Mapping) or isinstance(
            prior_execution, Mapping
        ):
            synchronized_execution = dict(
                proposed_execution
                if isinstance(proposed_execution, Mapping)
                else prior_execution
            )
            synchronized_execution["covariates"] = []
            patch["execution_concepts"] = synchronized_execution
    elif _message_explicitly_selects_demographic_adjustment(
        context.user_message, proposed_covariates
    ):
        # Age and sex are immutable baseline demographics. Once the user
        # explicitly chooses them for adjustment, their temporal role is an
        # EasyICU-owned semantic fact rather than another user decision.
        patch["covariate_selection"] = "exact"
        patch["covariate_authority"] = "user"
        rationales = dict(patch.get("covariate_rationales") or {})
        temporal_roles = dict(patch.get("covariate_temporal_roles") or {})
        for covariate in proposed_covariates:
            key = str(covariate)
            family = _immutable_baseline_demographic(covariate)
            rationales[key] = (
                f"Pre-specified {family} baseline demographic confounder selected by the user."
            )
            temporal_roles[key] = "baseline_static"
        patch["covariate_rationales"] = rationales
        patch["covariate_temporal_roles"] = temporal_roles
        # If this study already has executable concept coordinates, keep the
        # exact user-approved demographic roster synchronized with them. Age
        # and sex are owner-known catalog identifiers, so leaving a stale
        # ``execution_concepts.covariates=[]`` would make the visible study
        # configuration disagree with the ResearchContext and fail only after
        # a background run starts.
        prior_execution = (current or {}).get("execution_concepts")
        proposed_execution = patch.get("execution_concepts")
        if isinstance(proposed_execution, Mapping) or isinstance(
            prior_execution, Mapping
        ):
            synchronized_execution = dict(
                proposed_execution
                if isinstance(proposed_execution, Mapping)
                else prior_execution
            )
            synchronized_execution["covariates"] = list(proposed_covariates)
            patch["execution_concepts"] = synchronized_execution
    if params.get("export_format") and _message_explicitly_selects_export_format(
        context.user_message
    ):
        # An export-format turn authorizes exactly one new confirmation. Do not
        # let a model-authored partial confirmations object erase prior owner
        # receipts such as the already-confirmed feature window.
        confirmations = dict(((current or {}).get("confirmations") or {}))
        confirmations["export_format"] = True
        patch["confirmations"] = confirmations
    for field in (
        "title",
        "question",
        "purpose",
        "outcome",
        "primary_exposure",
        "comparator",
        "analysis_goal",
    ):
        if patch.get(field):
            reject_sensitive_message(str(patch[field]))
    for covariate in patch.get("covariates") or []:
        reject_sensitive_message(str(covariate))
    for rationale in (patch.get("covariate_rationales") or {}).values():
        reject_sensitive_message(str(rationale))
    operationalizations = patch.get("covariate_operationalizations") or {}
    invalid_operationalizations = sorted(
        str(key)
        for key, value in operationalizations.items()
        if str(value or "").strip().casefold() in _COVARIATE_MODELING_ROLE_TOKENS
    )
    if invalid_operationalizations:
        return _result(
            context,
            status="blocked",
            code="study_covariate_operationalization_requires_column",
            summary=(
                "A covariate operationalization must be an exact materialized "
                "analysis column, not a modeling role."
            ),
            owner="easyicu.webserver.study_contexts",
            details={
                "field": "covariate_operationalizations",
                "covariates": invalid_operationalizations,
                "reason": "modeling_role_is_not_a_materialized_column",
            },
        )
    for operational in operationalizations.values():
        reject_sensitive_message(str(operational))
    for spec in patch.get("sensitivity_specs") or []:
        if isinstance(spec, Mapping):
            for variable in spec.get("execution_variables") or []:
                reject_sensitive_message(str(variable))

    bind_source_id = str(params.get("bind_source_id") or "").strip()
    if params.get("bind_active_export") or bind_source_id:
        registry = sources.load_registry() if source_registry is None else source_registry
        if bind_source_id:
            source = next(
                (
                    row
                    for row in (registry.get("sources") or [])
                    if isinstance(row, Mapping)
                    and row.get("ok")
                    and str(row.get("id") or "") == bind_source_id
                ),
                None,
            )
            if source is None:
                return _result(
                    context,
                    status="blocked",
                    code="pi_data_source_not_registered",
                    summary=(
                        "The selected source id is not a validated registered "
                        "EasyICU export. List sources again before binding."
                    ),
                    owner="easyicu.webserver.sources",
                )
            selected_path = str(source.get("path") or "").strip()
        else:
            selected_path = str(registry.get("active_path") or "").strip()
            source = next(
                (
                    row
                    for row in (registry.get("sources") or [])
                    if isinstance(row, Mapping)
                    and row.get("ok")
                    and str(row.get("path") or "") == selected_path
                ),
                None,
            )
        if not selected_path or source is None:
            return _result(
                context,
                status="blocked",
                code="no_active_export",
                summary="No validated active EasyICU export is available to bind.",
                owner="easyicu.webserver.sources",
            )
        database = str(source.get("database") or "").strip()
        if not database:
            return _result(
                context,
                status="blocked",
                code="pi_data_source_database_unavailable",
                summary=(
                    "The selected registered export has no validated database "
                    "identity and cannot be bound for extraction."
                ),
                owner="easyicu.webserver.sources",
            )
        current_source = (current or {}).get("data_source")
        current_source = (
            current_source if isinstance(current_source, Mapping) else {}
        )
        current_path = str(current_source.get("path") or "").strip()
        source_rebind_blocked = bool(
            context.session.data_source_authorization.status == "confirmed"
            and current_path
            and current_path != selected_path
            and not _message_explicitly_requests_source_rebind(context.user_message)
        )
        if source_rebind_blocked:
            has_other_setup_change = any(
                key in params
                for key in _STUDY_SETUP_FIELDS
                - {"bind_active_export", "bind_source_id"}
            )
            if not has_other_setup_change:
                return _result(
                    context,
                    status="blocked",
                    code="study_data_source_rebind_confirmation_required",
                    summary=(
                        "This conversation already has a confirmed data source. "
                        "Changing it requires an explicit user request."
                    ),
                    owner="easyicu.webserver.study_contexts",
                    details={"field": "data_source"},
                )
        else:
            is_demo = sources.is_demo_source(source)
            patch["data_source"] = {
                "path": selected_path,
                "label": (source_reader_label(source) if is_demo
                          else source.get("label")) or "active EasyICU export",
                "database": database,
            }
            summary = source.get("summary")
            summary = summary if isinstance(summary, Mapping) else {}
            if is_demo and type(summary.get("stays")) is int and summary["stays"] >= 0:
                patch["data_source"]["stays"] = summary["stays"]
            confirmations = dict(((current or {}).get("confirmations") or {}))
            confirmations.update(dict(patch.get("confirmations") or {}))
            # A validated registry row is the Data Extraction owner's receipt
            # for an already prepared EasyICU export. Reusing it must not send
            # the user back to the raw-database folder workflow.
            confirmations["extraction_completed"] = True
            patch["confirmations"] = confirmations
    effective_source = patch.get("data_source") or (current or {}).get("data_source")
    effective_source = effective_source if isinstance(effective_source, Mapping) else {}
    effective_modules = patch.get("modules")
    if effective_modules is None:
        effective_modules = (current or {}).get("modules") or []
    execution = patch.get("execution_concepts")
    # Exact columns read a package catalog (_execution_catalog, S1506).
    binds_columns = _execution_binds_columns(execution)
    execution_catalog = _execution_catalog(current, patch, effective_source) if binds_columns else None
    if execution is not None and (
        not str(effective_source.get("path") or "").strip() or (binds_columns and execution_catalog is None)
    ):
        # Exact columns are bound against a source's catalog. Before one is
        # confirmed, the rest of the setup is still the researcher's stated
        # study: save it and leave the columns to the planner, which reads
        # them from the saved question once a source is bound. Refusing the
        # whole update lost the question with them (hosted pilot: "请调整性别"
        # synchronized ``sex`` into these columns on a new project, nothing
        # was saved, and no plan could be generated after the source was).
        # Not a choice the researcher is asked for: the receipt names the
        # deferral, and no reply lists it as an unsaved setting.
        patch.pop("execution_concepts", None)
        deferred_until_source.append("execution_concepts")
        execution = None
        if outcome_changed:
            retained = dict((current or {}).get("execution_concepts") or {})
            retained.pop("outcome", None)
            patch["execution_concepts"] = retained
    if execution is not None:
        try:
            normalized_execution = study_contexts.normalize_execution_concepts(
                execution
            )
        except study_contexts.StudyContextError as exc:
            return _result(
                context,
                status="blocked",
                code=str(exc.detail.get("error") or "study_execution_concepts_invalid"),
                summary="The StudyContext owner rejected the executable concept binding.",
                owner="easyicu.webserver.study_contexts",
                details={
                    key: exc.detail.get(key)
                    for key in ("field", "fields", "max_items")
                    if exc.detail.get(key) is not None
                },
            )
        allowed_modules = {
            str(value).strip().lower()
            for value in effective_modules
            if str(value).strip()
        }
        bound_ids = [
            value
            for value in (
                normalized_execution.get("outcome"),
                normalized_execution.get("primary_exposure"),
                *(normalized_execution.get("covariates") or []),
            )
            if value
        ]
        concept_modules = {}
        if bound_ids:
            concept_modules = {
                concept.concept_id: Path(concept.file_name).stem.lower()
                for concept in execution_catalog.concepts
            }
        absent_from_source = sorted(set(bound_ids) - set(concept_modules))
        if absent_from_source:
            return _result(
                context,
                status="blocked",
                code="study_execution_concepts_unavailable",
                summary="One or more executable concepts are absent from the selected source.",
                owner="easyicu.research_agent.acquisition.catalog",
                details={"unavailable_concepts": absent_from_source},
            )
        required_modules = {concept_modules[value] for value in bound_ids}
        if required_modules - allowed_modules:
            # Module selection for already-authorized exact concepts is an
            # EasyICU implementation detail, not another scientific choice.
            # Add only the catalog-proven owning modules; never invent a module
            # name or broaden to unrelated features.
            patch["modules"] = sorted(allowed_modules | required_modules)
            effective_modules = patch["modules"]
            allowed_modules = set(effective_modules)
        primary_concept = normalized_execution.get("primary_exposure")
        if primary_concept:
            from easyicu.concept.selection_policy import (
                concept_selection_confirmation_key,
                evaluate_concept_selection,
            )

            # The model must not self-authorize an experimental concept by
            # putting its name in a generated exposure label or analysis goal.
            # The persisted scientific question is the user-intent authority.
            # The current user message is the strongest authority.  Do not
            # combine it with a model-authored replacement question: phrases
            # such as "do not filter the cohort by Sepsis" can otherwise be
            # misread as negating the separately explicit SOFA-2 selection.
            # For older already-persisted contexts, the prior scientific
            # question remains a compatibility fallback.
            authority_intent = str(
                context.user_message or (current or {}).get("question") or ""
            )
            confirmation_key = concept_selection_confirmation_key(primary_concept)
            from easyicu.concept.selection_policy import concept_selection_authority_key

            authority_key = concept_selection_authority_key(primary_concept)
            confirmations = dict(((current or {}).get("confirmations") or {}))
            confirmations.update(dict(patch.get("confirmations") or {}))
            previously_confirmed = bool(
                ((current or {}).get("confirmations") or {}).get(authority_key)
            )
            decision = evaluate_concept_selection(
                primary_concept,
                user_intent=authority_intent,
                owner_confirmed=previously_confirmed,
            )
            if not decision.allowed:
                return _result(
                    context,
                    status="blocked",
                    code=decision.reason_code,
                    summary=(
                        "The selected primary concept is an explicit-only "
                        "variant that the user's research intent did not request."
                    ),
                    owner="easyicu.concept.selection_policy",
                    details=decision.to_dict(),
                )
            # Persist only the host-verified decision.  A model-proposed
            # confirmation cannot authorize itself because it is ignored
            # above; the current user turn or a prior owner receipt must pass.
            confirmations[confirmation_key] = True
            confirmations[authority_key] = True
            patch["confirmations"] = confirmations
        patch["execution_concepts"] = normalized_execution
    if "analysis_design" in patch:
        proposed_design = patch.get("analysis_design")
        proposed_design = (
            proposed_design if isinstance(proposed_design, Mapping) else {}
        )
        requested_design = params.get("analysis_design")
        requested_design = (
            requested_design if isinstance(requested_design, Mapping) else {}
        )
        current_design = (current or {}).get("analysis_design")
        current_design = (
            current_design if isinstance(current_design, Mapping) else {}
        )
        if (
            requested_design.get("variance_estimator") == "none_counts_only"
            and _message_explicitly_changes_variance_estimator(
                context.user_message
            )
        ):
            # ``cluster_unit`` is meaningful only for clustered inference.
            # The nested merge may retain the previous patient coordinate, so
            # remove it when the user explicitly switches to counts-only
            # description instead of forcing a second technical decision.
            proposed_design = dict(proposed_design)
            proposed_design.pop("cluster_unit", None)
            patch["analysis_design"] = proposed_design
        if (
            current_design
            and str(context.user_message or "").strip()
            and not _message_explicitly_changes_variance_estimator(
                context.user_message
            )
            and not _repairs_contradictory_prediction_ceiling(
                current_design, proposed_design, context.user_message,
            )
        ):
            proposed_design = dict(proposed_design)
            for field in ("variance_estimator", "cluster_unit"):
                prior_value = current_design.get(field)
                if prior_value:
                    proposed_design[field] = prior_value
                else:
                    proposed_design.pop(field, None)
            patch["analysis_design"] = proposed_design
        if _repairs_contradictory_prediction_ceiling(
            current_design, proposed_design, context.user_message,
        ):
            analysis_design_recovery = {
                "previous_design": dict(current_design),
                "proposed_design": dict(proposed_design),
                "requires_full_plan_review": True,
                "execution_authorized": False,
            }
        proposes_patient_clustering = (
            str(proposed_design.get("variance_estimator") or "").strip()
            == "cluster_robust"
            or str(proposed_design.get("cluster_unit") or "").strip() == "patient"
        )
        current_patient_clustering = (
            str(current_design.get("variance_estimator") or "").strip()
            == "cluster_robust"
            or str(current_design.get("cluster_unit") or "").strip() == "patient"
        )
        if (
            proposes_patient_clustering
            and not current_patient_clustering
            and str(context.user_message or "").strip()
            and not _message_explicitly_selects_clustered_inference(
                context.user_message
            )
        ):
            return _result(
                context,
                status="blocked",
                code="study_patient_clustering_confirmation_required",
                summary=(
                    "Retaining repeated ICU stays does not by itself authorize "
                    "patient-clustered inference."
                ),
                owner="easyicu.webserver.study_contexts",
                details={"field": "analysis_design.variance_estimator"},
            )
        try:
            patch["analysis_design"] = study_contexts.normalize_analysis_design(
                patch.get("analysis_design")
            )
        except study_contexts.StudyContextError as exc:
            return _result(
                context,
                status="blocked",
                code=str(exc.detail.get("error") or "study_analysis_design_invalid"),
                summary="The StudyContext owner rejected the proposed analysis design.",
                owner="easyicu.webserver.study_contexts",
                details={
                    key: exc.detail.get(key)
                    for key in ("field", "fields", "allowed")
                    if exc.detail.get(key) is not None
                },
            )
    if "trajectory_design" in patch:
        try:
            patch["trajectory_design"] = study_contexts.normalize_trajectory_design(
                patch.get("trajectory_design")
            )
        except study_contexts.StudyContextError as exc:
            return _result(
                context,
                status="blocked",
                code=str(exc.detail.get("error") or "study_trajectory_design_invalid"),
                summary=(
                    "The StudyContext owner rejected the proposed trajectory design."
                ),
                owner="easyicu.webserver.study_contexts",
                details={
                    key: exc.detail.get(key)
                    for key in ("field", "detail", "fields", "allowed")
                    if exc.detail.get(key) is not None
                },
            )
    if "covariate_selection" in patch:
        selection = str(patch.get("covariate_selection") or "").strip()
        if selection not in {"planner_selectable", "exact"}:
            return _result(
                context,
                status="blocked",
                code="study_covariate_selection_invalid",
                summary="The adjustment-set authority must be planner_selectable or exact.",
                owner="easyicu.webserver.study_contexts",
                details={
                    "field": "covariate_selection",
                    "allowed": ["exact", "planner_selectable"],
                },
            )
        patch["covariate_selection"] = selection
    wording_receipt: Dict[str, Any] = {}
    if "question" in patch and str(patch["question"]).strip() != str((current or {}).get("question") or "").strip():
        if "configure" not in context.allowed_actions:
            return _consume_action(context, "configure")
        resolved = resolve_question_wording(
            str(patch["question"]), user_turns=context.user_turns,
            previous_reply=context.previous_reply,
        )
        if resolved is None:
            return _result(
                context, status="blocked", code="study_question_not_in_the_researchers_words",
                summary=(
                    "No setup was saved. Copy the research question verbatim from the "
                    "researcher's messages. If reformulation is needed, show its wording "
                    "in a reply and obtain explicit wording confirmation first."
                ),
                owner="easyicu.webserver.study_question_wording",
            )
        patch["question"], wording_receipt = resolved
        patch["question_wording"] = wording_receipt
    check_receipt = _question_family_check(
        params, patch, current, str(context.user_message or "")
    )
    from easyicu.research_agent.planning.adjustment_authority import STATED_VARIABLE_FIELDS

    exposure_unread = None
    if "primary_exposure_concept" in params:
        from easyicu.webserver.research_launch_scientific import checked_exposure_concept

        question = str(patch.get("question", (current or {}).get("question")) or "")
        exposure = patch.get("primary_exposure", (current or {}).get("primary_exposure"))
        try:
            if params.get("primary_exposure") and exposure != params["primary_exposure"]:
                raise ValueError("暴露原文尚未保存，不能核验它的概念；请使用问题中的原文。")
            patch["primary_exposure_concept"] = checked_exposure_concept(
                exposure, params["primary_exposure_concept"], question=question,
                source=effective_source,
                database=str(effective_source.get("database") or "").strip() or database_named_in(question),
            )
        except (KeyError, OSError, ValueError) as exc:
            exposure_unread = str(exc)

    stated_unread: dict[str, list[dict[str, str]]] = {}
    for field in STATED_VARIABLE_FIELDS:
        unread: list[dict[str, str]] = []
        stated_unread[field] = unread
        if field in params or (current or {}).get(field):
            from easyicu.webserver.research_launch_scientific import (
                _stated_reading,
                checked_stated_variables,
            )

            question = str(patch.get("question", (current or {}).get("question")) or "")
            # A later plan compile or an empty model response cannot remove a
            # requirement whose words the study still retains. A new question can.
            retained = [
                _stated_reading(item)
                for item in (current or {}).get(field) or ()
                if item["words"] in question
            ]
            proposed = params.get(field, [])
            if not isinstance(proposed, list):
                proposed = []
                unread.append(
                    {"variable": "", "reason": f"{field} must be a list"}
                )
            # Before a source is bound, the database the question names checks a
            # looked-up identifier, while the conversation can still correct it.
            database = str(effective_source.get("database") or "").strip() or database_named_in(question)
            try:
                # A new reading that fails is not recorded and the conversation is
                # told why; the rest of the setup, the question included, is saved.
                # A saved reading is rechecked as a launch rechecks it: a source
                # bound since keeps it as an unavailable requirement, never drops
                # it where no one reads the receipt.
                kept = checked_stated_variables(
                    retained, question=question, source=effective_source,
                    rejected=unread, recheck=True, database=database,
                )
                added = checked_stated_variables(
                    proposed, question=question, source=effective_source,
                    rejected=unread, database=database,
                )
                # Invalid new readings cannot erase a previously verified one.
                by_words = {(item["variable"], item["words"]): item for item in (*kept, *added)}
                from easyicu.research_agent.planning.adjustment_authority import normalize_stated_variables

                patch[field] = normalize_stated_variables(list(by_words.values()))
            except (ValueError, OSError) as exc:
                unread.append({"variable": "", "reason": str(exc)})
                patch.pop(field, None)
    # The exposure's own levels are never recorded as its subgroup
    # (``exposure_subgroup_variables``); other stated subgroups stay.
    exposure_subgroups: tuple[str, ...] = ()
    if patch.get("stated_subgroups"):
        from easyicu.webserver.research_launch_scientific import (
            exposure_subgroup_variables,
            without_exposure_subgroups,
        )

        study = {**dict(current or {}), **patch}
        exposure_subgroups = exposure_subgroup_variables(study)
        patch["stated_subgroups"] = without_exposure_subgroups(study)["stated_subgroups"]
    from easyicu.webserver.unread_stated_variables import (
        UNREAD_STATED_VARIABLES_FIELD, pending_unread, unread_records,
    )

    # A reading that is not recorded does not vanish: a variable the question
    # names stays owed, and a plan or run stops, until a later save records it
    # or the question stops naming it.
    previously_owed = list((current or {}).get(UNREAD_STATED_VARIABLES_FIELD) or ())
    owed = pending_unread({**dict(current or {}), **patch}, [*previously_owed, *(
        record for field, unread in stated_unread.items()
        for record in unread_records(unread, field=field)
    )])
    if owed != previously_owed:
        patch[UNREAD_STATED_VARIABLES_FIELD] = owed
    causal_receipt = _question_causal_design(params, patch, current)
    family_receipt = (
        {} if causal_receipt else _question_family_design(params, patch, current)
    )
    variance_receipt = (
        {}
        if causal_receipt
        else _question_design_variance(patch, current, context.user_message)
    )
    if not patch:
        raise PiCopilotError(
            "pi_tool_arguments_required",
            "At least one typed study-setup field is required.",
        )

    # Validate the complete proposed StudyContext before spending the one-use
    # Configure grant.  A rejected typed proposal is not a mutation; consuming
    # the grant here used to prevent Pi from correcting a mechanical schema
    # error in the same turn.
    try:
        patch = study_contexts.validate_context_update(
            patch,
            current_context=current,
            lifecycle_write=False,
            _server_concept_selection_authority_write=True,
            _server_causal_trial_reading_write=True,
            _server_study_family_reading_write=True,
            _server_question_wording_write=True,
            _server_design_variance_basis_write=True,
        )
    except study_contexts.StudyContextError as exc:
        return _result(
            context,
            status="blocked",
            code=str(exc.detail.get("error") or "study_context_update_blocked"),
            summary="The typed StudyContext owner rejected the proposed setup update.",
            owner="easyicu.webserver.study_contexts",
            details={
                key: exc.detail.get(key)
                for key in (
                    "error",
                    "field",
                    "fields",
                    "reason",
                    "allowed",
                    "required_design",
                    "alternative",
                )
                if exc.detail.get(key) is not None
            },
        )

    unsaved_design: Optional[Dict[str, Any]] = None
    if "analysis_design" in params or "trajectory_design" in params:
        # The two halves are one design: changing either can make the pair
        # unexecutable, and the launch gate owns that judgement.
        proposed = {**dict(current or {}), **patch}
        try:
            agent_pipeline_runs.validate_analysis_design_for_execution(proposed)
        except agent_pipeline_runs.ResearchPipelineRunError as exc:
            # The gate judges the design pair alone; the rest of the setup
            # passed its own owner above. Withhold the pair and save the
            # rest: a trajectory family arrives before its design, which the
            # plan decision declares from the reviewed plan, and must not
            # cost the population the researcher stated.
            rest = {key: value for key, value in patch.items() if key not in _DESIGN_PAIR}
            # Only a change besides the design is saved. A confirmation may
            # confirm the withheld design, and a slot that already holds the
            # proposed value (the study id among them) changes nothing; such a
            # save would spend the turn's one-use configure grant, which a
            # corrected design still needs.
            unchanged = {"confirmations"} | {
                key for key, value in rest.items() if (current or {}).get(key) == value
            }
            if not set(rest) - unchanged:
                return _result(
                    context,
                    status="blocked",
                    code=exc.code,
                    summary=str(exc),
                    owner="easyicu.webserver.agent_pipeline_runs.analysis_design",
                    details=exc.details,
                )
            try:
                patch = study_contexts.validate_context_update(
                    rest,
                    current_context=current,
                    lifecycle_write=False,
                    _server_concept_selection_authority_write=True,
                    _server_causal_trial_reading_write=True,
                    _server_study_family_reading_write=True,
                    _server_question_wording_write=True,
                    _server_design_variance_basis_write=True,
                )
            except study_contexts.StudyContextError as rest_exc:
                return _result(
                    context,
                    status="blocked",
                    code=str(rest_exc.detail.get("error") or "study_context_update_blocked"),
                    summary="The typed StudyContext owner rejected the setup without its design.",
                    owner="easyicu.webserver.study_contexts",
                    details={"withheld_design_code": exc.code},
                )
            unsaved_design = {
                "fields": sorted(_DESIGN_PAIR.intersection(params)),
                "code": exc.code,
                "summary": str(exc),
                "details": dict(exc.details or {}),
            }
            analysis_design_recovery = None

    if _turn_chooses_repeated_stay_handling(patch, context.user_message):
        confirmations = dict(((current or {}).get("confirmations") or {}))
        confirmations.update(dict(patch.get("confirmations") or {}))
        confirmations[plan_decisions.REPEATED_STAYS_SYSTEM_DEFAULT] = False
        patch["confirmations"] = confirmations

    grant_block = _consume_action(context, "configure")
    if grant_block is not None:
        return grant_block

    try:
        updated = study_contexts.upsert_context(
            patch,
            active=True,
            expected_revision=(int(current.get("revision") or 0) if current else None),
            require_revision=bool(current),
            lifecycle_write=False,
            _server_concept_selection_authority_write=True,
            _server_causal_trial_reading_write=True,
            _server_study_family_reading_write=True,
            _server_question_wording_write=True,
            _server_design_variance_basis_write=True,
        )
    except study_contexts.StudyContextError as exc:
        return _result(
            context,
            status="blocked",
            code=str(exc.detail.get("error") or "study_context_update_blocked"),
            summary="The typed StudyContext owner rejected the proposed setup update.",
            owner="easyicu.webserver.study_contexts",
            details={
                key: exc.detail.get(key)
                for key in (
                    "error",
                    "field",
                    "fields",
                    "reason",
                    "allowed",
                    "required_design",
                    "alternative",
                    "expected_revision",
                    "current_revision",
                )
                if exc.detail.get(key) is not None
            },
        )
    workflow = project_workflow(context, study_override=updated)
    summary = (
        f"Saved typed StudyContext revision {int(updated.get('revision') or 0)} "
        "and projected the post-update workflow for the next scientific decision."
    )
    if analysis_design_recovery is not None:
        summary += (
            " Repaired the contradictory counts-only setting for the unchanged "
            "prediction goal using the proposed model-based design. Generate "
            "and review the complete revised plan before analysis; no old plan "
            "approval or execution authority transfers to this configuration."
        )
    if unsaved_design is not None:
        summary += (
            f" NOT saved this turn: {', '.join(unsaved_design['fields'])} "
            f"({unsaved_design['code']}): {unsaved_design['summary']} The rest of "
            "the setup is saved. Tell the researcher which design was not saved "
            "and why; the candidate plan proposes it for their review."
        )
    if "question_family_unread" in check_receipt:
        summary += (
            " question_family was not recorded: "
            + check_receipt["question_family_unread"]
            + ". State it again with words copied exactly from the saved question."
        )
    if exposure_unread:
        summary += f" primary_exposure_concept not recorded: {exposure_unread}"
    for field, unread in stated_unread.items():
        if unread:
            summary += (
                f" {field} not recorded: "
                + "; ".join(
                    f"{item['variable'] or 'the list'} ({item['reason']})"
                    for item in unread
                )
                + ". State each again with variable copied exactly from the saved "
                "question, words quoting the question's whole clause that names it, "
                "unchanged even when that clause names other variables too (X and Y "
                "of 「调整X和Y」 or 'adjusted for X and Y' each take that whole clause "
                "as their words; never rewrite the clause for one variable), "
                "and concept set to the identifier easyicu_list_source_concepts returns for it."
            )
    still_owed = updated.get(UNREAD_STATED_VARIABLES_FIELD) or []
    if still_owed:
        from easyicu.webserver.unread_stated_variables import blocking_unread

        blocking = blocking_unread(updated)
        summary += (
            " Not yet recorded: "
            + "; ".join(f"{item['variable']} ({item['field']})" for item in still_owed)
            + (
                ". A plan or run stops (study_stated_variable_unrecorded) until each is saved."
                if blocking else
                ". The study's exact adjustment roster binds it meanwhile; save it from the "
                "question's own words."
            )
        )
    # A reading saved without a concept stays a requirement no one can check
    # (``unresolved`` once a source is bound); the conversation can name it.
    for field in STATED_VARIABLE_FIELDS:
        unnamed = [item["variable"] for item in patch.get(field) or () if not item.get("concept")]
        if unnamed:
            summary += (
                f" {field} saved without a source concept: " + "; ".join(unnamed)
                + ". Once a data source is bound, look each up with "
                "easyicu_list_source_concepts and save it again with concept."
            )
    if exposure_subgroups:
        summary += (
            " stated_subgroups not recorded: " + "; ".join(exposure_subgroups)
            + " is the study's exposure; its levels are the groups the study compares."
        )
    summary += _causal_receipt_text(causal_receipt)
    summary += _family_receipt_text(family_receipt)
    summary += _variance_receipt_text(variance_receipt)
    if omitted_unconfirmed_fields:
        # Preserve the omission and reason, but let the workflow decide when
        # a choice is needed. Execution requirements must not become an
        # opening questionnaire ahead of the candidate Planner.
        summary += (
            " NOT saved this turn: "
            + _omission_reasons_text(unconfirmed_omissions)
            + ". The rest of the setup is saved. Tell the researcher, one line "
            "each, which of these were not saved and why. Do not ask them to "
            "choose now: follow the returned workflow next action; unresolved "
            "design belongs in the candidate plan for review, not a pre-plan "
            "confirmation questionnaire."
        )
    result = _result(
        context,
        status="ok",
        code="study_context_updated",
        summary=summary,
        owner="easyicu.webserver.study_contexts",
        details={
            "study": project_study_context(updated),
            "workflow": workflow,
            "rebind_required": True,
            "host_rebind_after_turn": True,
            "omitted_unconfirmed_fields": omitted_unconfirmed_fields,
            "unconfirmed_omissions": unconfirmed_omissions,
            **({"deferred_until_source": deferred_until_source} if deferred_until_source else {}),
            **({"analysis_design_recovery": analysis_design_recovery}
               if analysis_design_recovery is not None else {}),
            **({"unsaved_design": unsaved_design} if unsaved_design is not None else {}),
            **check_receipt,
            **({"primary_exposure_concept_unread": exposure_unread} if exposure_unread else {}),
            **{f"{field}_unread": unread for field, unread in stated_unread.items() if unread},
            **({UNREAD_STATED_VARIABLES_FIELD: still_owed} if still_owed else {}),
            **causal_receipt,
            **family_receipt,
            **variance_receipt,
            **({"question_wording": updated["question_wording"]} if updated.get("question_wording") else {}),
        },
    )
    context.invalidate_authority("study_context_updated")
    return result

__all__ = ["update_study_context"]
