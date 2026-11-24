"""Prepare and register the literature bundle used before planning."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from typing import Any, Optional, Sequence

from ..authority.runtime_artifacts import verified_run_evidence_path
from ..canonical_json import canonical_sha256
from ..literature import LiteratureBundle, build_preplan_literature_bundle
from ..schema import ResearchContext


_RepairCache = dict[str, tuple[Path, Any]]
_REPAIR_CACHE: ContextVar[_RepairCache | None] = ContextVar("preplan_literature_repair_cache", default=None)


@contextmanager
def preplan_literature_repair_scope() -> Iterator[None]:
    """Keep registered literature available to fresh drafts of one repair job."""
    token = _REPAIR_CACHE.set({})
    try:
        yield
    finally:
        _REPAIR_CACHE.reset(token)


def _load_bundle(
    context: ResearchContext, run_dir: Path, record: Any, *, expected_digest: str | None = None,
) -> LiteratureBundle:
    verified = verified_run_evidence_path(run_dir, record) if record is not None else None
    if verified is None:
        raise ValueError("exact literature resume requires registered digest-verified evidence")
    raw = verified.read_bytes()
    if expected_digest is not None and sha256(raw).hexdigest() != expected_digest:
        raise ValueError("exact literature resume requires registered digest-verified evidence")
    bundle = LiteratureBundle.model_validate_json(raw)
    if bundle.research_question.strip() != context.research_question.strip():
        raise ValueError("exact literature resume requires question-matched evidence")
    return bundle


def load_registered_preplan_literature(
    *, context: ResearchContext, run_dir: Path, evidence: Any,
) -> LiteratureBundle:
    """Read an approved run's exact bundle without retrieval or regeneration."""
    return _load_bundle(context, run_dir, evidence.get("preplan_literature_bundle"))


def _literature_input_digest(context: ResearchContext, settings: dict[str, Any]) -> str:
    # Literature search/screening uses metadata. These are the draft creation
    # timestamp and local cohort copies, which the literature owner never opens.
    inputs = context.model_dump(mode="json", exclude={"created_at", "cohort_parquet"})
    inputs["cohort"]["provenance"].pop("cohort_path", None)
    seed = settings["bound_seed"]
    return canonical_sha256({
        "context": inputs,
        "settings": {**settings, "bound_seed": seed.model_dump(mode="json") if seed is not None else None},
        "review_year": datetime.now(timezone.utc).year,
    })


def prepare_preplan_literature(
    *,
    context: ResearchContext,
    run_dir: Path,
    evidence: Any,
    enable_pubmed: bool,
    pubmed_email: Optional[str],
    pubmed_api_key: Optional[str],
    enable_tavily: bool,
    tavily_api_key: Optional[str],
    tavily_retmax: int,
    tavily_include_domains: Sequence[str],
    bound_seed: Optional[LiteratureBundle] = None,
    reuse_bound_seed_exact: bool = False,
    reuse_registered_exact: bool = False,
) -> LiteratureBundle:
    """Retrieve, persist, and register the pre-plan literature authority."""
    cache = _REPAIR_CACHE.get()
    cache_key = None
    if reuse_registered_exact:
        bundle = load_registered_preplan_literature(context=context, run_dir=run_dir, evidence=evidence)
    elif reuse_bound_seed_exact:
        if bound_seed is None or (
            bound_seed.research_question.strip()
            != context.research_question.strip()
        ):
            raise ValueError(
                "exact literature replay requires a question-matched bound seed"
            )
        bundle = bound_seed
    else:
        settings = {
            "enable_pubmed": enable_pubmed,
            "pubmed_email": pubmed_email,
            "pubmed_api_key": pubmed_api_key,
            "enable_tavily": enable_tavily,
            "tavily_api_key": tavily_api_key or (os.environ.get("TAVILY_API_KEY") if enable_tavily else None),
            "tavily_retmax": tavily_retmax,
            "tavily_include_domains": tuple(tavily_include_domains),
            "bound_seed": bound_seed,
        }
        if cache is not None:
            cache_key = _literature_input_digest(context, settings)
        if cache is not None and cache_key in cache:
            source_dir, source_record = cache[cache_key]
            bundle = _load_bundle(context, source_dir, source_record, expected_digest=source_record.sha256)
        else:
            bundle = build_preplan_literature_bundle(context, **settings)
    bundle_path = run_dir / "preplan_literature_bundle.json"
    bundle_path.write_text(bundle.model_dump_json(indent=2), encoding="utf-8")
    if evidence.get("preplan_literature_bundle") is None:
        record = evidence.register_file(
            kind="log",
            description=(
                "Pre-plan LiteratureBundle used to shape the hypothesis "
                "blueprint before planner execution."
            ),
            source_path=bundle_path,
            evidence_id="preplan_literature_bundle",
            producer="hypothesis_blueprint",
            generation_mode="deterministic_skill",
        )
        provenance = bundle.search_provenance
        if cache is not None and cache_key is not None and not (
            provenance and (provenance.sources_failing or provenance.term_refusals)
        ):
            cache.setdefault(cache_key, (run_dir, record.model_copy()))
    return bundle


__all__ = ["load_registered_preplan_literature", "prepare_preplan_literature"]
