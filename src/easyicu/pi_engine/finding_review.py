"""Compile guarded Pi findings into amendments to the exact paused draft."""

import re
from copy import deepcopy

_STOP = "stop_and_review"
_FIELD = re.compile(
    r"(covariates|endpoints)\[(\d+)\]\.(key|outcome\.key|method_tool): .+"
)
_TRAJECTORY = {
    "trajectory_future_imputation",
    "trajectory_zero_imputation",
    "cluster_stability_missing",
    "cluster_outcome_missing",
}
_CAPABILITY = {
    "typed_requirement_capability_gap",
    "typed_requirement_not_covered",
    "typed_requirement_unknown",
    "question_requirement_unanswered",
}


def choices(tool, args, result):
    """Return the finding family and the explicitly permissible draft replacements."""
    if result.get("guard") not in {"passed", "redacted"}:
        return None, {}
    data = result.get("data") or {}
    codes = (
        {row.get("code") for row in data.get("findings", ()) if isinstance(row, dict)}
        if tool
        in {
            "pe_validators_trajectory",
            "pe_validators_typed_requirement",
            "pe_validators_question_requirements",
        }
        else set()
    )
    if tool == "pe_validators_trajectory" and codes & _TRAJECTORY:
        return "trajectory", {}
    if (
        tool
        in {"pe_validators_typed_requirement", "pe_validators_question_requirements"}
        and codes & _CAPABILITY
    ):
        return "capability_gap", {}
    code = result.get("error_code")
    if (
        tool == "pe_data_build_table"
        and code == "pe_landmark_los"
        and args.get("outcomes")
    ):
        patch = {
            "population": args["population"] | {"los_min_hours": args["landmark_hours"]}
        }
        return "survival", {
            "align_minimum_stay": ("Align minimum stay with the landmark", patch)
        }
    if tool not in {"pe_spec_freeze", "pe_data_build_table"}:
        return None, {}
    if code in {"pe_landmark_horizon", "pe_landmark_window", "pe_landmark_source"}:
        return "survival", {}
    if tool != "pe_spec_freeze":
        return None, {}
    fields = data.get("invalid_fields", ())
    if (
        code == "invalid_discovery_spec"
        and len(fields) == 1
        and (match := _FIELD.fullmatch(fields[0]))
    ):
        area, index, field = match.groups()
        if area == "endpoints":
            endpoints = args["endpoints"]
            index = int(index)
            if (
                not args.get("requirements")
                and endpoints[index]["priority"] == "secondary"
                and any(row["priority"] == "primary" for row in endpoints)
            ):
                kept = endpoints[:index] + endpoints[index + 1 :]
                return "roster", {
                    "keep_remaining_endpoints": (
                        "Omit the unsupported secondary endpoint",
                        {"endpoints": kept},
                    )
                }
            return "roster", {}
        if field == "key":
            column = args["covariates"][int(index)]
            return _covariate(args, _key(column))
    if (
        code == "pe_column_unavailable"
        and data.get("availability_reason") == "unmapped"
    ):
        return _covariate(args, data.get("column"))
    if code == "invalid_discovery_spec" and any(
        field.startswith(("outcome.key:", "exposure.key:", "method.tool:"))
        for field in fields
    ):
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
    model = method["arguments"]["model"]
    if (
        method["tool"] not in {"pe_methods_logistic", "pe_methods_linear"}
        or args.get("requirements")
        or args.get("target_trial")
        or args.get("endpoints")
        or column in {_key(args.get("exposure")), _key(args.get("outcome"))}
        or column not in model.get("covariates", ())
        or len(model["covariates"]) < 2
    ):
        return "covariate", {}
    revised = deepcopy(method)
    revised["arguments"]["model"]["covariates"].remove(column)
    return "covariate", {
        "omit_unavailable_covariate": (
            "Omit the unavailable adjustment covariate",
            {"covariates": kept, "method": revised},
        )
    }


def offer(ctx, tool, args, result, state):
    from . import review_checkpoint as review

    family, issued = choices(tool, args, result)
    if not family:
        return None
    display = {
        "finding": family,
        "options": [
            {"option_id": key, "label": label} for key, (label, _) in issued.items()
        ]
        + [{"option_id": _STOP, "label": "Stop and review the study design"}],
    }
    required = review.offer(ctx, "finding", tool, args, display, display)
    state["pending"]["amendments"] = {key: patch for key, (_, patch) in issued.items()}
    return dict(required.model_dump(), guard="passed")


def amend(item, decision):
    if set(decision) != {"action", "digest", "changes"} or decision["action"] != "edit":
        raise ValueError
    changes = decision["changes"]
    if not isinstance(changes, dict) or changes.keys() != {"option_id"}:
        raise ValueError
    return item["amendments"][changes["option_id"]]
