"""PubMed-only transport installed by the host PI tool gateway."""

import re
from time import sleep

import requests

from easyicu.concept.catalog import registered_concept_short_label
from easyicu.research_agent.literature import (
    _PUBMED_BASE,
    PubMedLiteratureClient,
    _pace_pubmed_request,
)

from .guard import safe_text


def authorized_query(requested: str, question: str) -> str | None:
    """Resolve the requested selector against host question text or the catalog."""
    question = question.strip()
    if requested.strip() == question and any(map(str.isalpha, question)):
        if safe_text(question) and all(c.isalpha() or c in " ,.?-'’" for c in question):
            return question
        return None
    keys = [key.strip().lower() for key in requested.split(",")]
    if len(set(keys)) == len(keys) and all(keys):
        labels = [registered_concept_short_label(key) for key in keys]
        if all(labels):
            return " AND ".join(f'"{label}"' for label in labels)
    return None


class PubMedGatewayClient(PubMedLiteratureClient):
    def _http_get(self, path: str, params: dict[str, str]) -> bytes | None:
        if self.base_url != _PUBMED_BASE or path not in {
            "esearch.fcgi",
            "esummary.fcgi",
            "efetch.fcgi",
        }:
            return None
        if path != "esearch.fcgi" and not re.fullmatch(
            r"[0-9]{1,9}(?:,[0-9]{1,9}){0,19}", params.get("id", "")
        ):
            self.transport_failures.append(path)
            return None
        for attempt in range(2):
            try:
                _pace_pubmed_request()
                with requests.get(
                    f"{_PUBMED_BASE}/{path}",
                    params=params,
                    timeout=self.timeout,
                    allow_redirects=False,
                    auth=lambda request: request,  # Disable implicit netrc authentication.
                ) as response:
                    code = response.status_code
                    if code == 200:
                        return response.content
            except requests.RequestException:
                break
            if attempt or (code != 429 and not 500 <= code < 600):
                break
            sleep(1)
        self.transport_failures.append(path)
        return None


def search(query: str, limit: int, email: str) -> dict | None:
    client = PubMedGatewayClient(tool="easyicu", email=email.strip(), timeout=5)
    try:
        records = client.search(query, retmax=limit)
    except (ValueError, TypeError, AttributeError, RecursionError):
        return None
    if client.transport_failures:
        return None
    fields = {"title", "year", "authors", "venue", "doi", "pmid", "url"}
    citations = {}
    for record in records[:limit]:
        if not re.fullmatch(r"[0-9]{1,9}", record.pmid or ""):
            return None
        item = record.model_dump(include=fields, exclude_none=True)
        item["pmid"] = int(item["pmid"])
        if str(item["year"]).isdecimal():
            item["year"] = int(item["year"])
        excerpt = (record.relevance or "").removeprefix("Study-design excerpt: ")[:600]
        if excerpt and safe_text(excerpt):
            item["abstract"] = excerpt
        citations[record.key] = item
    return citations
