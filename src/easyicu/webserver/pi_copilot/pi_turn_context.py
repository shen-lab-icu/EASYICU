"""Model-facing projection of the host's admitted turn references.

Only product-authored text and structured object metadata reach the provider.
User or workspace prose (user Skills, file contents, file names) has no
enforceable privacy guarantee, so it is replaced by a typed notice.
"""

import hashlib
import json

from easyicu.extensions.skill_attachments import attachment_payload
from easyicu.extensions.skill_copy import _builtin_package

NOT_FORWARDED = "attachment not forwarded (no safe representation)"
LIMIT = 12_000


def _encode(context):
    return json.dumps(context, ensure_ascii=False, separators=(",", ":"))


def _product_skill(ref):
    # Packaged method Skill text; admission already verified the registry digest.
    files = {f["path"]: f["content"] for f in _builtin_package(ref.id)["files"]}
    text = files["SKILL.md"]
    return dict(
        skill=ref.id,
        digest=ref.digest,
        authority="product_skill",
        content_sha256=hashlib.sha256(text.encode()).hexdigest(),
        instructions=text,
    )


def _model_facing(attachment):
    # A user Skill id is the name the user typed; the provider sees a digest handle.
    if attachment.get("source") != "user":
        return attachment
    return {**attachment, "id": "user-skill-" + attachment["digest"][:16]}


def _mention(item):
    ref, obj = item["reference"], item["object"]
    if ref.get("kind") == "skill":
        ref = {**ref, "attachment": _model_facing(ref["attachment"])}
    row = {"kind": ref["kind"], "reference": ref}
    if obj["kind"] == "database":
        row.update(database=obj["database"], label=obj["label"])
    elif obj["kind"] == "concept":
        row.update(concept_id=obj["concept_id"], definition=obj["definition"])
    elif obj["kind"] == "file":
        row.update(
            media_type=obj["media_type"], sha256=obj["sha256"], notice=NOT_FORWARDED
        )
    else:
        row["notice"] = NOT_FORWARDED
    return row


def _slim(rows, key):
    return [{k: v for k, v in r.items() if k != key} for r in rows]


def project_pi_turn_context(refs, mentions):
    skills = [
        _product_skill(ref)
        if ref.source == "builtin"
        else dict(
            skill=_model_facing(dict(source="user", digest=ref.digest))["id"],
            digest=ref.digest,
            authority="user_advisory_only",
            notice=NOT_FORWARDED,
        )
        for ref in refs
    ]
    context = {
        "attachments": [_model_facing(a) for a in attachment_payload(refs)],
        "mentions": [_mention(m) for m in mentions],
    }
    full = _encode({**context, "skills": skills})
    if len(full.encode()) <= LIMIT:
        return full
    context["mentions"] = _slim(context["mentions"], "definition")
    notice = {"code": "turn_context_truncated"}
    return _encode(
        {**context, "skills": _slim(skills, "instructions"), "notice": notice}
    )
