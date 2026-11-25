"""Audit explicit Results and Supplement replication claims against typed artifacts."""

from collections.abc import Iterator
import re

from easyicu.databases.profiles import iter_database_profiles

from .contracts import ToolContext, ToolResult, ToolSpec
from .replication_artifacts import ReplicationReport, replication_artifacts
from .validators import _Finding, _NoParams, _feedback, _finding, _manuscript_sources, _read

_CLAIM = re.compile(
    r"\b(?:replicated|replication (?:confirmed|succeeded)|reproduced|independently confirmed|"
    r"externally validated|external validation in|consistent (?:across|between) (?:the )?(?:\w+ )?databases|"
    r"concordan(?:t|ce) (?:across|between)|agreement across (?:the )?databases)\b"
    r"|复现|重现|重复验证|外部验证|(?:各|跨|不同)数据库(?:间|之间|中)?(?:结果)?一致|数据库间(?:结果)?一致",
    re.I,
)
_QUALIFIED = re.compile(
    r"\b(?:not|never|no|whether|could|will|planned to|failed to|attempted to)\b(?:\s+\w+){0,3}\s*$"
    r"|(?:未能?|没有|无法|尝试|拟|计划|是否)[^，。；]{0,12}$", re.I,
)
_CONSISTENCY = re.compile(r"\b(?:consistent|concordant|agreement)\b|一致", re.I)
_SAME = re.compile(r"\b(?:same|matching) direction\b|同向|方向一致", re.I)
_OPPOSITE = re.compile(r"\b(?:opposite|reverse[d]?) direction\b|方向相反|反向", re.I)
_DISCORDANCE = re.compile(r"\b(?:discordant|inconsistent)\b|不一致", re.I)
_HIGH = re.compile(r"\b(?:positive association|(?:higher|increased|greater) (?:odds|hazard|risk|effect))\b|正相关|正向关联|风险升高", re.I)
_LOW = re.compile(r"\b(?:negative association|(?:lower|decreased|reduced) (?:odds|hazard|risk|effect))\b|负相关|负向关联|风险降低", re.I)
_SECTION = re.compile(r"^\s*(?P<level>#{1,6}\s+)?(?:Results|Supplement\w*(?:\s+(?:Results|Material\w*))?"
                      r"|结果|补充材料|附录)(?:\s*[:：]\s*)?$", re.I)
_SECTION_END = re.compile(r"^\s*(?:Methods|Abstract|Introduction|Discussion|Conclusions?|References|"
                          r"Limitations|Acknowledg\w+|方法|摘要|引言|讨论|结论|参考文献)\s*$", re.I)
_MARKDOWN_HEADER = re.compile(r"^\s*(#{1,6})\s+")
_CLAUSE = re.compile(r"\.(?=\s|$)|[!?。！？;；]|\b(?:but|whereas|however)\b|然而|但是", re.I)


def _sections(text: str) -> Iterator[str]:
    level = 0
    paragraph = []
    for line in text.splitlines():
        header = _MARKDOWN_HEADER.match(line)
        section = _SECTION.match(line)
        if header or _SECTION_END.match(line) or section:
            if section:
                if paragraph:
                    yield " ".join(paragraph)
                    paragraph.clear()
                level = len((section["level"] or "#").strip())
            elif level and (header is None or len(header[1]) <= level):
                if paragraph:
                    yield " ".join(paragraph)
                paragraph.clear()
                level = 0
        elif level:
            if line.strip():
                paragraph.append(line)
            elif paragraph:
                yield " ".join(paragraph)
                paragraph.clear()
    if paragraph:
        yield " ".join(paragraph)


def _report(ctx: ToolContext) -> ReplicationReport | None:
    paths = replication_artifacts(ctx.workspace)
    for path in sorted(paths, key=lambda item: (item.stat().st_mtime_ns, item.name), reverse=True):
        try:
            return ReplicationReport.model_validate_json(_read(ctx.workspace, path.relative_to(ctx.workspace).as_posix()))
        except (OSError, ValueError):
            continue
    return None


def _named_databases(clause: str, report: ReplicationReport) -> set[str]:
    aliases = {key: key for key in report.databases | {report.primary_database: None}}
    for profile in iter_database_profiles():
        aliases.update({name.casefold(): profile.key for name in (profile.display_name, profile.key, *profile.aliases)})
    names = re.compile(r"(?<![a-zA-Z0-9_])(?:" + "|".join(map(re.escape, sorted(aliases, key=len, reverse=True)))
                       + r")(?![a-zA-Z0-9_])", re.I)
    return {aliases[match[0].casefold()] for match in names.finditer(clause)} - {report.primary_database}


def _review(ctx: ToolContext) -> Iterator[_Finding]:
    report = _report(ctx)
    for path, prose in _manuscript_sources(ctx):
        for section in _sections(prose or ""):
            for clause in _CLAUSE.split(section):
                if not any(not _QUALIFIED.search(clause[:match.start()]) for match in _CLAIM.finditer(clause)):
                    continue
                if report is None:
                    yield _finding("replication_evidence_missing", "A replication claim has no typed replication result.",
                                   "Run replication or describe the evidence available.", path)
                    continue
                dbs = _named_databases(clause, report)
                if any(db not in report.databases or report.databases[db].status != "replicated_estimate" for db in dbs):
                    yield _finding("replication_database_unavailable", "A claimed replication source has no supported estimate.",
                                   "Disclose the database coverage or estimation gap.", path)
                    continue
                rows = [report.databases[db] for db in dbs] if dbs else [
                    row for row in report.databases.values() if row.status == "replicated_estimate"
                ]
                expected = 1 if _HIGH.search(clause) else -1 if _LOW.search(clause) else None
                discordant = bool(_DISCORDANCE.search(clause))
                opposite = bool(_OPPOSITE.search(clause))
                same_direction = bool(_SAME.search(clause))
                consistent = bool(_CONSISTENCY.search(clause)) and not (discordant or same_direction)
                contradicts = (
                    not rows
                    or (consistent and (
                        any(row.direction_agreement is not True or row.ci_overlap is not True for row in rows)
                        if dbs else report.concordance.verdict != "concordant"
                    ))
                    or (discordant and (
                        all(row.direction_agreement is not False and row.ci_overlap is not False for row in rows)
                        if dbs else report.concordance.verdict != "discordant"
                    ))
                    or (expected is not None and any(row.direction != expected for row in rows))
                    or (opposite and any(row.direction_agreement is not False for row in rows))
                    or (same_direction and any(row.direction_agreement is not True for row in rows))
                    or (not (opposite or consistent or discordant or same_direction)
                        and expected is None and any(row.direction_agreement is False for row in rows))
                )
                if contradicts:
                    yield _finding("replication_contradicted", "The replication result does not support the claimed direction or concordance.",
                                   "Report the observed direction, confidence interval overlap and coverage gaps.", path)


def _run(_params: _NoParams, ctx: ToolContext) -> ToolResult:
    return _feedback(_review(ctx))


TOOL = ToolSpec("pe_validators_replication", "validators",
                "Check Results and Supplement replication claims against saved cross-database estimates.",
                _NoParams, _run)
