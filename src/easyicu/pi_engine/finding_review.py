"""Compile guarded Pi findings into amendments to the exact paused draft."""

import re
from math import inf

_FIELD = re.compile(
    r"(covariates|endpoints)\[(\d+)\]\.(?:key|outcome\.key|method_tool): .+"
)
_VALIDATORS = {
    "pe_validators_trajectory": (
        "trajectory",
        {
            "trajectory_future_imputation",
            "trajectory_zero_imputation",
            "cluster_stability_missing",
        },
    ),
    "pe_validators_typed_requirement": (
        "capability_gap",
        {
            "typed_requirement_capability_gap",
            "typed_requirement_not_covered",
            "typed_requirement_unknown",
        },
    ),
    "pe_validators_question_requirements": (
        "capability_gap",
        {"question_requirement_unanswered"},
    ),
}
_LABELS = {
    "stop_and_review": "Stop and review the study design",
    "align_minimum_stay": "Align minimum stay with the landmark",
    "keep_remaining_endpoints": "Omit the unsupported secondary endpoint",
    "omit_unavailable_covariate": "Omit the unavailable adjustment covariate",
}


def choices(tool, args, result):
    """Return the finding family and its permissible draft replacements."""
    if result.get("guard") not in {"passed", "redacted"}:
        return None, {}
    code, data = result.get("error_code"), result.get("data") or {}
    if tool in _VALIDATORS:
        family, codes = _VALIDATORS[tool]
        if any(row.get("code") in codes for row in data.get("findings", ())):
            return family, {}
    if tool == "pe_data_build_table":
        if code == "pe_landmark_los" and args.get("outcomes"):
            hours = args.get("landmark_hours")
            if type(hours) in (int, float) and 0 < hours < inf:
                population = args["population"] | {"los_min_hours": hours}
                return "survival", {"align_minimum_stay": {"population": population}}
            return "survival", {}
        if code in {"pe_landmark_horizon", "pe_landmark_window", "pe_landmark_source"}:
            return "survival", {}
    if tool != "pe_spec_freeze":
        return None, {}
    if (
        code == "pe_column_unavailable"
        and data.get("availability_reason") == "unmapped"
    ):
        return _covariate(args, data.get("column"))
    fields = data.get("invalid_fields", ())
    if code != "invalid_discovery_spec" or len(fields) != 1:
        return None, {}
    if match := _FIELD.fullmatch(fields[0]):
        area, number = match.groups()
        index = int(number)
        if area == "covariates":
            return _covariate(args, _key(args[area][index]))
        endpoints = args[area]
        kept = endpoints[:index] + endpoints[index + 1 :]
        if (
            not args.get("requirements")
            and endpoints[index]["priority"] == "secondary"
            and any(e["priority"] == "primary" for e in kept)
        ):
            return "roster", {"keep_remaining_endpoints": {"endpoints": kept}}
        return "roster", {}
    if fields[0].startswith(("outcome.key:", "exposure.key:", "method.tool:")):
        return "capability_gap", {}
    return None, {}


def _key(column):
    return column.get("key") if isinstance(column, dict) else column


def _covariate(args, column):
    covariates = args.get("covariates", ())
    kept = [entry for entry in covariates if _key(entry) != column]
    if not column or len(kept) != len(covariates) - 1:
        return "capability_gap", {}
    method = args["method"]
    arguments = method["arguments"]
    model = arguments["model"]
    predictors = model.get("covariates", ())
    if (
        method["tool"] not in {"pe_methods_logistic", "pe_methods_linear"}
        or any(args.get(k) for k in ("requirements", "target_trial", "endpoints"))
        or column in {_key(args.get("exposure")), _key(args.get("outcome"))}
        or column
        in {model.get(k) for k in ("rcs", "marginal_exposure", "patient_cluster")}
        or column not in predictors
        or len(predictors) < 2
    ):
        return "covariate", {}
    revised = model | {"covariates": [name for name in predictors if name != column]}
    patch = {
        "covariates": kept,
        "method": method | {"arguments": arguments | {"model": revised}},
    }
    return "covariate", {"omit_unavailable_covariate": patch}


def offer(ctx, tool, args, result, state):
    from . import review_checkpoint as review

    family, amendments = choices(tool, args, result)
    if family:
        options = [
            {"option_id": key, "label": _LABELS[key]}
            for key in (*amendments, "stop_and_review")
        ]
        display = {"finding": family, "options": options}
        required = review.offer(ctx, "finding", tool, args, display, display)
        state["pending"]["amendments"] = amendments
        return dict(required.model_dump(), guard="passed")


def stop_selected(decision):
    return (
        isinstance(decision, dict)
        and decision.keys() == {"action", "digest", "changes"}
        and decision["action"] in ("edit", "cancel")
        and decision["changes"] == {"option_id": "stop_and_review"}
    )


def amend(item, decision):
    if set(decision) != {"action", "digest", "changes"} or decision["action"] != "edit":
        raise ValueError
    changes = decision["changes"]
    if not isinstance(changes, dict) or changes.keys() != {"option_id"}:
        raise ValueError
    return item["amendments"][changes["option_id"]]
