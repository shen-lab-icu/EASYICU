"""Model-facing projection of the host's admitted turn references."""

import json
import re

from easyicu.extensions.skill_attachments import attachment_payload
from easyicu.pi_engine.guard import scan_text_lines

from .contracts import PiCopilotError
from .projections import reject_sensitive_message


def _encode(context):
    return json.dumps(context, ensure_ascii=False, separators=(",", ":"))


def project_pi_turn_context(refs, skills, mentions):
    for skill in skills:
        prose = skill["instructions"]
        reject_sensitive_message(prose)
        # Advisory prose carries no validated patient aggregates.
        if re.search(r"(?<!\w)\d|[/\\|\t]", prose) or scan_text_lines(
            prose.splitlines()
        ):
            raise PiCopilotError(
                "skill_attachment_context_unsafe",
                "The attached Skill must use advisory prose without data or paths.",
            )
    rows, definitions = [], {}
    for item in mentions:
        obj = item["object"]
        ref = item["reference"]
        row = {"reference": ref}
        if obj["kind"] == "file":
            row["content_status"] = "unvalidated_artifact"
        elif obj["kind"] == "database":
            row["database"] = obj["database"]
        elif obj["kind"] == "concept":
            definitions[ref["digest"]] = obj["definition"]
        rows.append(row)
    context = {"attachments": attachment_payload(refs), "mentions": rows}
    full = _encode({**context, "advisories": skills, "definitions": definitions})
    if len(full.encode()) <= 12_000:
        return full
    return _encode({**context, "notice": {"code": "turn_context_truncated"}})
