"""Host-owned authority for manuscript administrative statements.

Scientific evidence cannot establish author conflicts, funding, ethics approval,
or what files will actually be released with a submission.  This small contract
keeps those facts outside the Writer model and makes the unverified state
explicit rather than filling it with plausible-sounding boilerplate.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Literal, Mapping, Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field, model_validator


ADMINISTRATIVE_AUTHORITY_SCHEMA_VERSION = (
    "easyicu.manuscript_administrative_authority/1"
)

_METHODS_HEADING = re.compile(r"^##[ \t]+(?:Methods|方法)[ \t]*$", re.M | re.I)
_MODEL_ID = r"`[A-Za-z0-9][A-Za-z0-9._:/-]{0,255}`"
_LEGACY_MODEL_DISCLOSURE = re.compile(
    rf"\n\n(?:The language model identities recorded for this EasyICU run were "
    rf"(?P<en>{_MODEL_ID}(?:, {_MODEL_ID})*)\."
    rf"|本次运行记录的语言模型为 (?P<zh>{_MODEL_ID}(?:, {_MODEL_ID})*)。)(?=\n[ \t]*\n|\n?\Z)"
)
_AI_HEADING_EN = "Use of AI tools"
_AI_HEADING_ZH = "人工智能工具使用声明"
_AI_DISCLOSURE_MARKER = "<!-- easyicu:executed-model-disclosure -->"
_DISPLAY_NAME = re.compile(r"[^\W_][\w .:/()+-]{0,255}")
_DISPLAY_ROSTER = rf"{_DISPLAY_NAME.pattern}(?:, {_DISPLAY_NAME.pattern})*"
_AI_DISCLOSURE = re.compile(
    rf"(?m)^## (?:{_AI_HEADING_EN}|{_AI_HEADING_ZH})[ \t]*\n\n"
    rf"{re.escape(_AI_DISCLOSURE_MARKER)}\n"
    rf"(?:Language models used in this EasyICU run: {_DISPLAY_ROSTER}\."
    rf"|本次 EasyICU 运行使用的语言模型：{_DISPLAY_ROSTER}。)"
    r"(?=\n[ \t]*\n|\n?\Z)"
)
_DECLARATION_BOUNDARY = re.compile(
    r"^## (?:Supplementary artifact release|Items for the researcher to complete|"
    r"References|Audit|Numeric provenance|Provenance|参考文献|审计|数值溯源)[ \t]*$|^\[\^",
    re.M | re.I,
)


def _legacy_model_disclosure(manuscript: str):
    methods = _METHODS_HEADING.search(manuscript)
    return _LEGACY_MODEL_DISCLOSURE.match(manuscript, methods.end()) if methods else None


def place_executed_model_disclosure(
    manuscript: str, models: Sequence[str] | Mapping[str, str], *, language: str = "en",
) -> str:
    """Bind the host-recorded execution roster to its own declaration."""
    if not models or not _METHODS_HEADING.search(manuscript):
        return manuscript
    displays = models if isinstance(models, Mapping) else dict.fromkeys(models, "")
    names = (display if _DISPLAY_NAME.fullmatch(display) else model for model, display in displays.items())
    roster = ", ".join(dict.fromkeys(names))
    heading, text = (
        (_AI_HEADING_ZH, f"本次 EasyICU 运行使用的语言模型：{roster}。") if language == "zh"
        else (_AI_HEADING_EN, f"Language models used in this EasyICU run: {roster}.")
    )
    manuscript = without_executed_model_disclosure(manuscript)
    # A Writer heading cannot override the host declaration.
    manuscript = re.sub(
        rf"(?ms)^## (?:{_AI_HEADING_EN}|{_AI_HEADING_ZH})[ \t]*\n.*?(?=^#{1,2}[ \t]|^\[\^|\Z)",
        "", manuscript,
    )
    boundary = _DECLARATION_BOUNDARY.search(manuscript)
    start = boundary.start() if boundary else len(manuscript)
    statement = f"## {heading}\n\n{_AI_DISCLOSURE_MARKER}\n{text}"
    return "\n\n".join(part for part in (manuscript[:start].rstrip(), statement, manuscript[start:].lstrip()) if part).rstrip() + "\n"


def without_executed_model_disclosure(manuscript: str) -> str:
    """Exclude the exact post-binding declaration from scientific numeric replay."""
    if legacy := _legacy_model_disclosure(manuscript):
        return manuscript[:legacy.start()] + manuscript[legacy.end():]
    return _AI_DISCLOSURE.sub("", manuscript, count=1)


def project_legacy_model_disclosure(manuscript: str) -> str:
    """Read older bound manuscripts with the current declaration placement."""
    if legacy := _legacy_model_disclosure(manuscript):
        language = legacy.lastgroup
        models = re.findall(r"`([^`]+)`", legacy[language])
        return place_executed_model_disclosure(manuscript, models, language=language)
    return manuscript


def _payload_sha256(payload: dict[str, object]) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class ManuscriptAdministrativeAuthority(BaseModel):
    """Exact author/repository statements approved outside the LLM pipeline."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[ADMINISTRATIVE_AUTHORITY_SCHEMA_VERSION] = (
        ADMINISTRATIVE_AUTHORITY_SCHEMA_VERSION
    )
    authority_id: str = Field(min_length=1, max_length=160)
    verified_by: str = Field(min_length=1, max_length=240)
    verified_at: str = Field(min_length=1, max_length=80)
    data_and_code_availability: str = Field(min_length=1, max_length=4000)
    funding: str = Field(min_length=1, max_length=2000)
    ethics: str = Field(min_length=1, max_length=2000)
    conflicts_of_interest: str = Field(min_length=1, max_length=2000)
    artifact_release: str = Field(min_length=1, max_length=3000)
    authority_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @classmethod
    def issue(
        cls,
        *,
        authority_id: str,
        verified_by: str,
        verified_at: str,
        data_and_code_availability: str,
        funding: str,
        ethics: str,
        conflicts_of_interest: str,
        artifact_release: str,
    ) -> "ManuscriptAdministrativeAuthority":
        payload: dict[str, object] = {
            "schema_version": ADMINISTRATIVE_AUTHORITY_SCHEMA_VERSION,
            "authority_id": authority_id,
            "verified_by": verified_by,
            "verified_at": verified_at,
            "data_and_code_availability": data_and_code_availability,
            "funding": funding,
            "ethics": ethics,
            "conflicts_of_interest": conflicts_of_interest,
            "artifact_release": artifact_release,
        }
        return cls(**payload, authority_sha256=_payload_sha256(payload))

    @model_validator(mode="after")
    def _verify_digest(self) -> "ManuscriptAdministrativeAuthority":
        payload = self.model_dump(exclude={"authority_sha256"}, mode="json")
        if _payload_sha256(payload) != self.authority_sha256:
            raise ValueError("manuscript administrative authority digest mismatch")
        return self


def load_manuscript_administrative_authority(
    run_dir: Path,
) -> Optional[ManuscriptAdministrativeAuthority]:
    """Load the optional host-issued run authority; malformed data fails closed."""

    path = run_dir / "authorities" / "manuscript_administrative_authority.json"
    if not path.is_file() or path.is_symlink():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return ManuscriptAdministrativeAuthority.model_validate(payload)
    except Exception:
        return None


def render_manuscript_administrative_sections(
    authority: Optional[ManuscriptAdministrativeAuthority],
) -> str:
    """Render exact host statements or explicit author-action placeholders."""

    if authority is None:
        return "\n\n".join(
            (
                "## Data and code availability\n"
                "Data and code availability require verification against the "
                "source-data licence and the final release inventory before submission.",
                "## Funding\n"
                "Funding information requires author verification before submission.",
                "## Ethics approval\n"
                "Ethics and data-access statements require author verification before "
                "submission.",
                "## Conflicts of interest\n"
                "Conflict-of-interest information requires author verification before "
                "submission.",
                "## Supplementary artifact release\n"
                "The supplementary artifact release inventory requires repository-owner "
                "verification before submission.",
            )
        )
    return "\n\n".join(
        (
            "## Data and code availability\n" + authority.data_and_code_availability,
            "## Funding\n" + authority.funding,
            "## Ethics approval\n" + authority.ethics,
            "## Conflicts of interest\n" + authority.conflicts_of_interest,
            "## Supplementary artifact release\n" + authority.artifact_release,
        )
    )


__all__ = [
    "ADMINISTRATIVE_AUTHORITY_SCHEMA_VERSION",
    "ManuscriptAdministrativeAuthority",
    "load_manuscript_administrative_authority",
    "render_manuscript_administrative_sections",
]
