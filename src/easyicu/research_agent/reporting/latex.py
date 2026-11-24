"""LaTeX export for the manuscript scaffold.

This module emits a ready-to-compile LaTeX paper scaffold. The
Discussion section is
deliberately left as a TODO so the human author cannot accidentally
publish LLM-generated clinical claims.

Usage::

    from easyicu.research_agent.reporting.latex import scaffold_to_latex
    tex = scaffold_to_latex(
        markdown=manuscript_scaffold_bound_text,
        title="Admission SOFA-2 and ICU mortality",
        authors=["A. Researcher", "B. Clinician"],
    )
    Path("manuscript_scaffold.tex").write_text(tex)
"""

from __future__ import annotations

import re
from pathlib import PurePosixPath
import textwrap
from typing import List, Optional, Sequence, Tuple
from urllib.parse import urlsplit

from .bibtex import (
    render_thebibliography_block,
    sanitise_bibtex_key,
)
from .manuscript_figures import ManuscriptFigure
from .manuscript_labels import has_cjk, normalize_paper_language
from .manuscript_surface import (
    EDITORIAL_APPENDIX_TITLE,
    clean_editorial_markers,
    is_audit_section_title,
    integrate_bare_figure_callouts, omit_repeated_abstract_conclusions, omit_repeated_introduction_background,
    strip_audit_and_provenance_for_reader,
    strip_hash_notes,
)
from ..literature import (
    CitationRecord,
    LiteratureBundle,
    manuscript_citable_keys,
)
from .manuscript_tables import ManuscriptTable


# Map common Markdown constructs → LaTeX. Intentionally small; this is
# a scaffold converter, not a full Markdown→LaTeX engine.

_HEADING_PATTERN = re.compile(r"^(?P<hashes>#+)\s+(?P<text>.+)$", re.MULTILINE)
_BOLD_PATTERN = re.compile(r"\*\*(?P<text>.+?)\*\*")
_INLINE_CODE_PATTERN = re.compile(r"`(?P<text>[^`]+)`")
_BULLET_PATTERN = re.compile(r"^\s*-\s+(?P<text>.+)$", re.MULTILINE)
# Markdown links: ``[label](url "title")``. Evidence links may point to
# relative paths and include a sha256 title; we render them as LaTeX
# footnotes so the PDF carries a readable provenance marker instead of a
# dead relative hyperlink.
_MD_LINK_PATTERN = re.compile(
    r"\[(?P<label>[^\]]+)\]\((?P<url>[^)\s]+)(?:\s+\"[^\"]*\")?\)"
)
_NUMERIC_FOOTNOTE_MARKER_PATTERN = re.compile(r"\[\^(?P<id>[A-Za-z0-9_-]+)\]")
_BOUND_NUMERIC_MARKER_PATTERN = re.compile(
    r"(?P<value>[-+]?(?:\d[\d,]*(?:\.\d+)?|\.\d+)%?)"
    r"\[\^(?P<id>[A-Za-z0-9_-]+)\]"
)
_NUMERIC_FOOTNOTE_DEFINITION_PATTERN = re.compile(
    r"^\[\^(?P<id>[A-Za-z0-9_-]+)\]:\s*(?P<text>.+)$"
)
_LITERATURE_CITATION_PATTERN = re.compile(
    r"\[(?P<keys>@[A-Za-z0-9_.:-]+"
    r"(?:\s*;\s*@[A-Za-z0-9_.:-]+)*)\]"
)
_UNICODE_SCIENTIFIC_NOTATION_PATTERN = re.compile(
    r"(?P<coefficient>\d+(?:\.\d+)?)\s*[×x]\s*10(?P<exponent>[⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻]+)"
)
_ASCII_SCIENTIFIC_NOTATION_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_])(?P<coefficient>\d+(?:\.\d+)?)[eE]"
    r"(?P<exponent>[+-]?\d+)(?![A-Za-z0-9_])"
)
_ASCII_SCIENTIFIC_NUMERIC_FOOTNOTE_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_])(?P<coefficient>\d+(?:\.\d+)?)[eE]"
    r"(?P<exponent>[+-]?\d+)\[\^(?P<id>[A-Za-z0-9_-]+)\]"
)
_SUPERSCRIPT_TRANSLATION = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻", "0123456789+-")
_STANDARD_SECTION_HEADINGS = frozenset(
    {
        "abstract",
        "introduction",
        "methods",
        "results",
        "discussion",
        "limitations",
        "conclusion",
        "conclusions",
        "data availability",
        "data and code availability",
        "funding",
        "conflict of interest",
        "conflicts of interest",
        "references",
    }
)
# HTML comments — ``<!-- ... -->`` — produced by the binder when
# evidence ids are unresolved. They must be stripped, otherwise
# pdflatex tries to render ``<!`` as text.
_HTML_COMMENT_PATTERN = re.compile(r"<!--.*?-->", re.S)
_LATEX_SPECIAL = {
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
    "\\": r"\textbackslash{}",
    "<": r"\textless{}",
    ">": r"\textgreater{}",
    "≥": r"\ensuremath{\geq}",
    "≤": r"\ensuremath{\leq}",
    "−": r"\ensuremath{-}",
    "≠": r"\ensuremath{\neq}",
}


def _escape_latex(text: str) -> str:
    out = []
    for ch in text:
        out.append(_LATEX_SPECIAL.get(ch, ch))
    return "".join(out)


def _escape_url(url: str) -> str:
    """Escape a URL for use inside ``\\href{...}``.

    hyperref tolerates most ASCII; the only characters we must
    backslash-escape are ``%`` and ``#`` (which break LaTeX's
    tokenizer) and ``\\`` itself. Spaces are encoded as ``%20`` so the
    URL doesn't break across LaTeX line wraps.
    """
    return (
        url.replace("\\", r"\textbackslash{}")
        .replace("%", r"\%")
        .replace("#", r"\#")
        .replace(" ", r"%20")
    )


def _validated_claim_base_url(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    candidate = value.strip().rstrip("/")
    parsed = urlsplit(candidate)
    local_http = parsed.scheme == "http" and parsed.hostname in {
        "127.0.0.1",
        "localhost",
        "::1",
    }
    if (parsed.scheme != "https" and not local_http) or not parsed.netloc:
        raise ValueError("claim_base_url must be HTTPS or an HTTP localhost URL")
    if parsed.username or parsed.password:
        raise ValueError("claim_base_url must not contain credentials")
    return candidate


def _claim_link(claim_id: str, claim_base_url: Optional[str]) -> str:
    if claim_base_url:
        return _escape_url(f"{claim_base_url}#claim-{claim_id}")
    return "claim-" + re.sub(r"[^A-Za-z0-9.-]+", "-", claim_id).strip("-")


def _md_inline_to_latex(
    line: str,
    *,
    claim_base_url: Optional[str] = None,
    defined_footnotes: Optional[frozenset[str]] = None,
    strip_footnotes: bool = False,
) -> str:
    """Convert markdown inline syntax to LaTeX.

    The function expects raw markdown — do NOT pre-escape special
    characters. We extract markdown links / inline code / bold *first*
    (while their syntactic markers ``[]``, ``()``, `` ` `` are still
    intact), stash the rendered LaTeX in placeholders, escape the
    remaining plain text, then put the rendered LaTeX back.
    """
    placeholders: list = []
    # Strip any raw evidence/claim placeholders defensively so internal tokens
    # never leak into reader LaTeX or PDFs.
    line = re.sub(r"\{(?:evidence|claim):[^}\n]+\}", "", line)

    def _keep_footnote_link(claim_id: str) -> bool:
        if strip_footnotes:
            return False
        if claim_base_url:
            return True
        if defined_footnotes is None:
            return True
        return claim_id in defined_footnotes

    def _link(match: "re.Match[str]") -> str:
        url = _escape_url(match.group("url"))
        label = _escape_latex(match.group("label"))
        # Evidence links (relative paths to evidence/ directory) are
        # rendered as superscript footnote-style markers rather than
        # clickable \href — reviewers reading a PDF can't click a
        # relative path anyway. External URLs (http/https) keep \href.
        raw_url = match.group("url")
        if raw_url.startswith(("http://", "https://")):
            rendered = r"\href{" + url + "}{" + label + "}"
        else:
            # Internal evidence links are manuscript audit metadata, not
            # literature citations.  The interactive number links and the
            # provenance appendix carry their audit identity; repeating long
            # machine ids after every sentence makes the reader PDF unusable.
            rendered = ""
        placeholders.append(rendered)
        return f"\x00{len(placeholders) - 1}\x00"

    def _bold(match: "re.Match[str]") -> str:
        placeholders.append(r"\textbf{" + _escape_latex(match.group("text")) + "}")
        return f"\x00{len(placeholders) - 1}\x00"

    def _code(match: "re.Match[str]") -> str:
        placeholders.append(r"\texttt{" + _escape_latex(match.group("text")) + "}")
        return f"\x00{len(placeholders) - 1}\x00"

    def _numeric_marker(match: "re.Match[str]") -> str:
        claim_id = match.group("id")
        if not _keep_footnote_link(claim_id):
            placeholders.append("")
            return f"\x00{len(placeholders) - 1}\x00"
        target = _claim_link(claim_id, claim_base_url)
        command = r"\href" if claim_base_url else r"\hyperlink"
        placeholders.append(
            r"\textsuperscript{"
            + command
            + "{"
            + target
            + r"}{\texttt{"
            + _escape_latex(claim_id)
            + "}}}"
        )
        return f"\x00{len(placeholders) - 1}\x00"

    def _bound_numeric_marker(match: "re.Match[str]") -> str:
        claim_id = match.group("id")
        value = _escape_latex(match.group("value"))
        if not _keep_footnote_link(claim_id):
            placeholders.append(value)
            return f"\x00{len(placeholders) - 1}\x00"
        target = _claim_link(claim_id, claim_base_url)
        command = r"\href" if claim_base_url else r"\hyperlink"
        placeholders.append(command + "{" + target + "}{" + value + "}")
        return f"\x00{len(placeholders) - 1}\x00"

    def _literature_citation(match: "re.Match[str]") -> str:
        keys = [
            sanitise_bibtex_key(part.strip().lstrip("@"))
            for part in match.group("keys").split(";")
        ]
        placeholders.append(r"\cite{" + ",".join(keys) + "}")
        return f"\x00{len(placeholders) - 1}\x00"

    def _scientific_notation(match: "re.Match[str]") -> str:
        exponent = str(
            int(match.group("exponent").translate(_SUPERSCRIPT_TRANSLATION))
        )
        placeholders.append(
            "$"
            + _escape_latex(match.group("coefficient"))
            + r"\times 10^{"
            + _escape_latex(exponent)
            + "}$"
        )
        return f"\x00{len(placeholders) - 1}\x00"

    def _scientific_numeric_marker(match: "re.Match[str]") -> str:
        claim_id = match.group("id")
        value = (
            "$"
            + _escape_latex(match.group("coefficient"))
            + r"\times 10^{"
            + _escape_latex(str(int(match.group("exponent"))))
            + "}$"
        )
        if not _keep_footnote_link(claim_id):
            placeholders.append(value)
            return f"\x00{len(placeholders) - 1}\x00"
        target = _claim_link(claim_id, claim_base_url)
        command = r"\href" if claim_base_url else r"\hyperlink"
        placeholders.append(command + "{" + target + "}{" + value + "}")
        return f"\x00{len(placeholders) - 1}\x00"

    line = _LITERATURE_CITATION_PATTERN.sub(_literature_citation, line)
    line = _ASCII_SCIENTIFIC_NUMERIC_FOOTNOTE_PATTERN.sub(
        _scientific_numeric_marker, line
    )
    line = _UNICODE_SCIENTIFIC_NOTATION_PATTERN.sub(_scientific_notation, line)
    line = _ASCII_SCIENTIFIC_NOTATION_PATTERN.sub(_scientific_notation, line)
    line = _BOUND_NUMERIC_MARKER_PATTERN.sub(_bound_numeric_marker, line)
    line = _NUMERIC_FOOTNOTE_MARKER_PATTERN.sub(_numeric_marker, line)
    line = _MD_LINK_PATTERN.sub(_link, line)
    line = _BOLD_PATTERN.sub(_bold, line)
    line = _INLINE_CODE_PATTERN.sub(_code, line)
    # Now escape the remaining plain text *between* placeholders.
    line = _escape_latex(line)

    def _restore(match: "re.Match[str]") -> str:
        return placeholders[int(match.group(1))]

    # Restore placeholders from the literal NUL markers inserted above.
    line = re.sub("\x00(\\d+)\x00", _restore, line)
    # Internal evidence links deliberately render as empty strings in the PDF.
    # Remove the space they leave before punctuation instead of producing
    # visible ``word .`` artefacts throughout the manuscript.
    line = re.sub(r"[ \t]+([,.;:!?])", r"\1", line)
    return line


def scaffold_to_latex(
    *,
    markdown: str,
    title: str = "EasyICU research-agent scaffold",
    authors: Optional[Sequence[str]] = None,
    bibliography: Optional[LiteratureBundle] = None,
    bibliography_basename: str = "manuscript_scaffold",
    bibliography_style: str = "plain",
    inline_bibliography: bool = False,
    venue_template: str = "article",
    figure_paths: Optional[Sequence[Tuple[str, str]]] = None,
    supplementary_figure_paths: Optional[Sequence[Tuple[str, str]]] = None,
    figures: Sequence[ManuscriptFigure] = (),
    tables: Sequence[ManuscriptTable] = (),
    figure_context: Sequence[str] = (),
    draft_watermark: bool = False,
    claim_base_url: Optional[str] = None,
    language: str = "en",
    source_database: Optional[str] = None,
    reader_hygiene: bool = False,
) -> str:
    """Convert the markdown manuscript scaffold into a LaTeX document.

    T3.4 — when ``bibliography`` is provided, citations are now
    emitted as ``\\cite{key}`` and the document closes with
    ``\\bibliography{<bibliography_basename>}`` so a sibling
    ``<bibliography_basename>.bib`` (produced by
    :func:`render_bibtex`) can resolve them. Set
    ``inline_bibliography=True`` to fall back to a single-file
    ``thebibliography`` block — useful for quick previews where you
    don't want a separate biber/bibtex run.
    """
    authors = list(authors or ["EasyICU research-agent"])
    if figures and (figure_paths or supplementary_figure_paths):
        raise ValueError("Use either bound figures or legacy figure paths, not both")
    captions = {figure.relative_path: figure.caption for figure in figures}
    if len(captions) != len(figures):
        raise ValueError("A bound figure path must occur exactly once in the reader")
    if figures:
        if any(figure.placement not in {"main", "supplementary"} for figure in figures):
            raise ValueError("Reader figure placement must be main or supplementary")
        figure_paths = [(figure.evidence_id, figure.relative_path) for figure in figures
                        if figure.placement == "main"]
        supplementary_figure_paths = [
            (figure.evidence_id, figure.relative_path) for figure in figures
            if figure.placement == "supplementary"
        ]
    claim_base_url = _validated_claim_base_url(claim_base_url)

    # Strip HTML comments (``<!-- ... -->``) — produced by the binder
    # when evidence ids are unresolved. pdflatex would otherwise emit
    # raw ``<!`` text into the rendered PDF.
    markdown = _HTML_COMMENT_PATTERN.sub("", markdown)
    if reader_hygiene:
        markdown, _ = strip_audit_and_provenance_for_reader(markdown)
        markdown = integrate_bare_figure_callouts(
            omit_repeated_introduction_background(omit_repeated_abstract_conclusions(markdown))
        )
    else:
        markdown = clean_editorial_markers(markdown)
    # A strict evidence filter can remove an unsupported generated title while
    # preserving the Markdown H1 marker. Treat a bare leading H1 as absent
    # metadata; the caller-supplied host title remains authoritative.
    markdown = re.sub(r"\A\s*#\s*(?:\n|\Z)", "", markdown, count=1)
    defined_footnotes = frozenset(
        m.group("id")
        for line in markdown.splitlines()
        if (m := _NUMERIC_FOOTNOTE_DEFINITION_PATTERN.match(line.strip())) is not None
    )

    if bibliography is not None:
        allowed_citation_keys = set(manuscript_citable_keys(bibliography))
        requested_citation_keys = list(dict.fromkeys(
            part.strip().lstrip("@")
            for match in _LITERATURE_CITATION_PATTERN.finditer(markdown)
            for part in match.group("keys").split(";")
        ))
        unknown_citation_keys = sorted(set(requested_citation_keys) - allowed_citation_keys)
        if unknown_citation_keys:
            raise ValueError(
                "manuscript cites keys absent from the run-bound bibliography: "
                + ", ".join(unknown_citation_keys)
            )

    # Split into headed sections so we can rebuild them as LaTeX sections.
    sections: List[tuple] = []  # (level, title, body)
    current_level = 0
    current_title = "Body"
    current_body: List[str] = []

    for line in markdown.splitlines():
        m = _HEADING_PATTERN.match(line)
        if m:
            if current_body or sections:
                sections.append(
                    (current_level, current_title, "\n".join(current_body).strip())
                )
            current_level = len(m.group("hashes"))
            current_title = m.group("text").strip()
            current_body = []
        else:
            current_body.append(line)
    sections.append((current_level, current_title, "\n".join(current_body).strip()))

    # Writer output uses the first H1 as the article title and commonly places
    # the keyword line in that H1 body.  The old converter skipped the entire
    # first section unconditionally, which silently discarded both pieces and
    # rendered a generic API fallback title instead.  Only consume a leading H1
    # as document metadata; all other first sections remain ordinary content.
    leading_title_body = ""
    body_sections = list(sections)
    if body_sections and body_sections[0][0] == 1:
        heading_title = str(body_sections[0][1]).strip()
        heading_key = heading_title.casefold()
        if heading_title and heading_key not in {
            "body",
            *_STANDARD_SECTION_HEADINGS,
        }:
            if heading_key != "title":
                title = heading_title
            leading_title_body = str(body_sections[0][2] or "").strip()
            body_sections = body_sections[1:]

    # Rebuild as LaTeX
    paper_language = normalize_paper_language(language)
    clean_source_database = " ".join(str(source_database or "").split()) or None
    parts: List[str] = []
    parts.append(latex_template_preamble(venue_template))
    exhibit_text = " ".join([
        *(table.caption for table in tables),
        *(str(col) for table in tables for col in table.columns),
        *(str(cell) for table in tables for row in table.rows for cell in row),
        *(note for table in tables for note in table.notes),
        *(captions.get(path, label) for label, path in (figure_paths or ())),
        *(captions.get(path, label) for label, path in (supplementary_figure_paths or ())),
        *figure_context,
    ])
    if paper_language == "en" and has_cjk(exhibit_text):
        raise ValueError("English manuscript exhibits contain unresolved CJK text")
    display_text = " ".join([
        markdown,
        title,
        *authors,
        exhibit_text,
        str(clean_source_database or ""),
    ])
    if paper_language == "zh":
        parts.append(r"\usepackage[fontset=fandol]{ctex}")
    elif has_cjk(display_text):
        # English paper with an incidental CJK glyph (e.g. an external author
        # name): use ctex plain scheme and pin English headings/captions so
        # References, Table, and Figure never switch to Chinese.
        parts.append(r"\usepackage[scheme=plain,fontset=fandol]{ctex}")
        parts.append(r"\renewcommand{\refname}{References}")
        parts.append(r"\renewcommand{\figurename}{Figure}")
        parts.append(r"\renewcommand{\tablename}{Table}")
    parts.append("")
    parts.append(r"\title{" + _escape_latex(title) + "}")
    parts.append(r"\author{" + r" \and ".join(_escape_latex(a) for a in authors) + "}")
    parts.append(r"\date{\today}")
    parts.append("")
    parts.append(r"\begin{document}")
    parts.append(r"\sloppy")
    parts.append(r"\maketitle")
    parts.append("")
    if draft_watermark:
        watermark_text = (
            r"草稿 --- 请勿直接投稿\\需人工科学审核与作者确认。"
            if paper_language == "zh"
            else r"DRAFT -- NOT FOR SUBMISSION\\Human scientific and authorship review required."
        )
        parts.extend(
            [
                r"\begin{center}",
                r"\fcolorbox{red}{red!5}{\parbox{0.92\linewidth}{\centering\bfseries\color{red}"
                + watermark_text
                + r"}}",
                r"\end{center}",
                "",
            ]
        )

    section_cmd = {
        1: r"\section",
        2: r"\section",
        3: r"\subsection",
        4: r"\subsubsection",
    }

    if clean_source_database and clean_source_database not in leading_title_body:
        label_tex = (
            r"\noindent\textbf{数据来源：}"
            if paper_language == "zh"
            else r"\noindent\textbf{Data source:} "
        )
        parts.append(label_tex + _escape_latex(clean_source_database) + r"\par")
        parts.append("")

    if leading_title_body:
        parts.append(
            _render_body(
                leading_title_body,
                claim_base_url=claim_base_url,
                language=paper_language,
                defined_footnotes=defined_footnotes,
                strip_footnotes=reader_hygiene,
            )
        )
        parts.append("")

    for level, title_text, body in body_sections:
        if level == 0 and title_text.strip().casefold() == "body":
            if body:
                parts.append(
                    _render_body(
                        body,
                        claim_base_url=claim_base_url,
                        language=paper_language,
                        defined_footnotes=defined_footnotes,
                        strip_footnotes=reader_hygiene,
                    )
                )
                parts.append("")
            continue
        cmd = section_cmd.get(level, r"\paragraph")
        if title_text.strip() == EDITORIAL_APPENDIX_TITLE:
            cmd = r"\section*"
        if title_text.strip().lower() in {"title"}:
            continue  # already in \maketitle
        if is_audit_section_title(title_text):
            continue  # audit/provenance sections live in manuscript_audit_appendix.md
        if title_text.strip().lower() == "discussion":
            parts.append(r"\section{Discussion}")
            parts.append("")
            if body:
                parts.append(
                    _render_body(
                        body,
                        claim_base_url=claim_base_url,
                        language=paper_language,
                        defined_footnotes=defined_footnotes,
                        strip_footnotes=reader_hygiene,
                    )
                )
                parts.append("")
            continue
        parts.append(cmd + "{" + _escape_latex(title_text) + "}")
        parts.append("")
        if body:
            parts.append(
                _render_body(
                    body,
                    claim_base_url=claim_base_url,
                    language=paper_language,
                    defined_footnotes=defined_footnotes,
                    strip_footnotes=reader_hygiene,
                )
            )
            parts.append("")

    if manuscript_citable_keys(bibliography):
        if inline_bibliography:
            block = render_thebibliography_block(bibliography, cited_keys=requested_citation_keys)
            if block:
                parts.append(block)
                parts.append("")
        else:
            parts.append(r"\bibliographystyle{" + bibliography_style + "}")
            parts.append(r"\bibliography{" + bibliography_basename + "}")
            parts.append("")

    if figure_context:
        parts.append(
            r"\section*{队列核对说明}"
            if paper_language == "zh"
            else r"\section*{Cohort accounting}"
        )
        parts.extend(_escape_latex(note) + "\n" for note in figure_context)

    if tables:
        tables_heading = r"\section*{附表}" if paper_language == "zh" else r"\section*{Tables}"
        parts.extend([r"\clearpage", tables_heading, ""])
        for table in tables:
            if not table.columns or any(len(row) != len(table.columns) for row in table.rows):
                raise ValueError("reader table rows must match the declared columns")
            count = len(table.columns)
            weights = [1.0] * count
            if table.columns[0] in {"Characteristic", "特征"}:
                weights = [1.5, *(0.55 if column in {"SMD", "P value", "P 值"} else 1.1
                                  for column in table.columns[1:])]
            layout = "@{}" + "".join(
                r">{\raggedright\arraybackslash}p{\dimexpr"
                + f"{weight / sum(weights):.5f}" + r"\linewidth-2\tabcolsep\relax}"
                for weight in weights
            ) + "@{}"
            header = " & ".join(_escape_latex(cell) for cell in table.columns) + r" \\"
            parts.extend([
                r"\begingroup\footnotesize", r"\begin{longtable}{" + layout + "}",
                r"\caption{" + _escape_latex(table.caption) + r"}\\",
                r"\toprule", header, r"\midrule\endfirsthead",
                r"\toprule", header, r"\midrule\endhead",
            ])
            for row in table.rows:
                cells = [
                    _escape_latex(cell).replace(r"\_", r"\_\allowbreak{}") for cell in row
                ]
                if row[0].startswith("  "):
                    cells[0] = r"\hspace*{1em}" + cells[0].lstrip()
                parts.append(" & ".join(cells) + r" \\")
            parts.extend([r"\bottomrule", r"\end{longtable}"])
            clean_notes, _relocated_hash_notes = strip_hash_notes(table.notes)
            for note in clean_notes:
                parts.append(r"\par\noindent " + _escape_latex(note))
            parts.extend([r"\endgroup", ""])

    # Keep main and supplementary displays visibly separate. This prevents a
    # routine quality-control plot from being mistaken for a main result and
    # makes it obvious when a reader contains only one composite main figure.
    if figure_paths:
        parts.append(r"\clearpage")
        parts.append(
            r"\section*{主图}" if paper_language == "zh" else r"\section*{Main figures}"
        )
        parts.append("")
        for idx, (fig_id, fig_rel_path) in enumerate(figure_paths, start=1):
            normalized_figure_path = str(fig_rel_path).replace("\\", "/")
            figure_parts = PurePosixPath(normalized_figure_path).parts
            if (
                not normalized_figure_path
                or normalized_figure_path.startswith("/")
                or ".." in figure_parts
                or figure_parts[:2] == ("evidence", "evidence")
            ):
                raise ValueError(
                    "figure_paths must contain one safe run-relative evidence path"
                )
            parts.append(r"\begin{figure}[htbp]")
            parts.append(r"\centering")
            parts.append(
                r"\includegraphics[width=\textwidth,height=0.70\textheight,keepaspectratio]{"
                + _escape_latex(normalized_figure_path)
                + "}"
            )
            parts.append(
                r"\caption{" + _escape_latex(
                    captions.get(fig_rel_path, fig_id.replace("_", " ").strip())
                ) + "}"
            )
            label_key = re.sub(r"[^A-Za-z0-9:._-]+", "-", fig_id).strip("-")
            parts.append(r"\label{fig:" + label_key + "}")
            parts.append(r"\end{figure}")
            parts.append("")

    if supplementary_figure_paths:
        parts.append(r"\clearpage")
        parts.append(
            r"\section*{补充图}"
            if paper_language == "zh"
            else r"\section*{Supplementary figures}"
        )
        parts.append(r"\setcounter{figure}{0}\renewcommand{\thefigure}{S\arabic{figure}}")
        parts.append("")
        for fig_id, fig_rel_path in supplementary_figure_paths:
            normalized_figure_path = str(fig_rel_path).replace("\\", "/")
            figure_parts = PurePosixPath(normalized_figure_path).parts
            if (
                not normalized_figure_path
                or normalized_figure_path.startswith("/")
                or ".." in figure_parts
                or figure_parts[:2] == ("evidence", "evidence")
            ):
                raise ValueError(
                    "supplementary_figure_paths must contain one safe run-relative evidence path"
                )
            parts.append(r"\begin{figure}[htbp]")
            parts.append(r"\centering")
            parts.append(
                r"\includegraphics[width=\textwidth,height=0.58\textheight,keepaspectratio]{"
                + _escape_latex(normalized_figure_path)
                + "}"
            )
            parts.append(
                r"\caption{" + _escape_latex(
                    captions.get(fig_rel_path, fig_id.replace("_", " ").strip())
                ) + "}"
            )
            label_key = re.sub(r"[^A-Za-z0-9:._-]+", "-", fig_id).strip("-")
            parts.append(r"\label{fig:supp-" + label_key + "}")
            parts.append(r"\end{figure}")
            parts.append("")

    parts.append(r"\end{document}")
    parts.append("")
    return "\n".join(parts)


def latex_template_preamble(venue_template: str = "article") -> str:
    """Return a venue-specific LaTeX preamble.

    ``article`` is the dependency-light default. ``nature``, ``npj``
    and ``lancet`` emit journal-style class scaffolds for authors who
    have the matching class files installed locally.
    """
    key = (venue_template or "article").strip().lower()
    common = r"""
        \usepackage{graphicx}
        \usepackage[colorlinks=true,linkcolor=blue!55!black,citecolor=teal!55!black,urlcolor=blue!55!black]{hyperref}
        \usepackage{booktabs}
        \usepackage{longtable}
        \usepackage{array}
        \usepackage{xcolor}
        \usepackage[hang,small,bf]{caption}
        \setlength{\emergencystretch}{4em}
    """
    if key == "nature":
        head = r"\documentclass{nature}"
    elif key == "npj":
        head = r"\documentclass[pdflatex,sn-basic]{sn-jnl}"
    elif key == "lancet":
        head = r"\documentclass[review]{elsarticle}"
    else:
        head = (
            r"\documentclass[11pt]{article}"
            + "\n"
            + r"\usepackage[a4paper,margin=1in]{geometry}"
        )
    return (head + "\n" + textwrap.dedent(common).strip()).strip()


def _render_body(
    body: str,
    *,
    claim_base_url: Optional[str] = None,
    language: str = "en",
    defined_footnotes: Optional[frozenset[str]] = None,
    strip_footnotes: bool = False,
) -> str:
    """Render a section body: bullets become itemize, paragraphs stay as-is."""
    paper_language = normalize_paper_language(language)
    lines = body.splitlines()
    out: List[str] = []
    bullet_buffer: List[str] = []
    provenance_started = False

    def flush_bullets() -> None:
        if not bullet_buffer:
            return
        out.append(r"\begin{itemize}")
        for b in bullet_buffer:
            out.append(
                "  \\item "
                + _md_inline_to_latex(
                    b,
                    claim_base_url=claim_base_url,
                    defined_footnotes=defined_footnotes,
                    strip_footnotes=strip_footnotes,
                )
            )
        out.append(r"\end{itemize}")
        bullet_buffer.clear()

    for line in lines:
        definition = _NUMERIC_FOOTNOTE_DEFINITION_PATTERN.match(line.strip())
        if definition:
            if strip_footnotes:
                continue
            flush_bullets()
            if not provenance_started:
                out.extend([
                    r"\section*{数值溯源}" if paper_language == "zh" else r"\section*{Numeric provenance}",
                    "",
                ])
                provenance_started = True
            definition_text = _escape_latex(definition.group("text"))
            definition_text = (
                definition_text.replace(r"\_", r"\_\allowbreak{}")
                .replace(";", r";\allowbreak{}")
                .replace(".", r".\allowbreak{}")
            )
            out.append(
                r"\begin{sloppypar}\par\noindent\footnotesize\hypertarget{claim-"
                + re.sub(r"[^A-Za-z0-9.-]+", "-", definition.group("id")).strip("-")
                + r"}{}\textsuperscript{\texttt{"
                + _escape_latex(definition.group("id"))
                + r"}}\texttt{"
                + definition_text
                + r"}\end{sloppypar}"
            )
            continue
        m = _BULLET_PATTERN.match(line)
        if m:
            bullet_buffer.append(m.group("text").strip())
        else:
            flush_bullets()
            stripped = line.strip()
            if stripped == "":
                out.append("")
            else:
                out.append(
                    _md_inline_to_latex(
                        stripped,
                        claim_base_url=claim_base_url,
                        defined_footnotes=defined_footnotes,
                        strip_footnotes=strip_footnotes,
                    )
                )
    flush_bullets()
    return "\n".join(out)


def _format_citation_inline(c: CitationRecord) -> str:
    parts = [c.title.rstrip(".") + "."]
    if c.venue:
        parts.append(c.venue + ".")
    parts.append(c.year + ".")
    if c.doi:
        parts.append(r"DOI: \href{https://doi.org/" + c.doi + "}{" + c.doi + "}.")
    elif c.url:
        parts.append(r"\href{" + c.url + "}{" + c.url + "}.")
    elif c.pmid:
        parts.append("PMID: " + c.pmid + ".")
    return _escape_latex(" ".join(parts))


__all__ = ["scaffold_to_latex", "latex_template_preamble"]
