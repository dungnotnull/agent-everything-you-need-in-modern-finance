"""
MEYNIMF Citation Binding & Verification System.
Ensures every LLM-generated statement is bound to an exact source URL, DOI, or database record.
"""

import re
from typing import Any

from pydantic import BaseModel


class Citation(BaseModel):
    """A verified citation linked to a source."""
    citation_id: str
    source_type: str  # "doi", "url", "database_record", "arxiv", "ssrn"
    source_ref: str
    title: str
    authors: list[str] = []
    year: int | None = None
    excerpt: str = ""
    verified: bool = False


class CitedStatement(BaseModel):
    """An LLM-generated statement bound to citations."""
    statement: str
    citations: list[Citation]
    confidence: float
    is_fully_cited: bool


class CitationVerificationResult(BaseModel):
    """Result of verifying citations in a generated response."""
    total_statements: int
    fully_cited: int
    partially_cited: int
    uncited: int
    citation_rate: float
    flagged_statements: list[str]
    all_citations: list[Citation]


CITATION_MARKER_PATTERNS = [
    re.compile(r"\[(REF-\d+)\]"),
    re.compile(r"\[DOI:\s*([^\]]+)\]"),
    re.compile(r"\[arXiv:\s*([^\]]+)\]"),
    re.compile(r"\[SSRN:\s*([^\]]+)\]"),
]


class CitationBinder:
    """Binds LLM-generated statements to verified source citations."""

    def __init__(self, min_citation_rate: float = 0.90):
        self.min_citation_rate = min_citation_rate
        self._registry: dict[str, Citation] = {}

    def register_citation(self, citation: Citation) -> None:
        """Registers a verified citation in the local registry."""
        citation.verified = True
        self._registry[citation.citation_id] = citation

    def get_citation(self, citation_id: str) -> Citation | None:
        """Retrieves a registered citation by ID."""
        return self._registry.get(citation_id)

    def bind_statement(self, statement: str, citation_ids: list[str]) -> CitedStatement:
        """Binds a statement to its supporting citations."""
        citations = [self._registry[cid] for cid in citation_ids if cid in self._registry]
        is_fully_cited = len(citations) >= 1
        confidence = min(1.0, len(citations) * 0.3 + 0.1) if citations else 0.0
        return CitedStatement(
            statement=statement,
            citations=citations,
            confidence=confidence,
            is_fully_cited=is_fully_cited,
        )

    def verify_response(self, statements: list[CitedStatement]) -> CitationVerificationResult:
        """Verifies citation coverage across an entire LLM response."""
        total = len(statements)
        if total == 0:
            return CitationVerificationResult(
                total_statements=0, fully_cited=0, partially_cited=0,
                uncited=0, citation_rate=1.0, flagged_statements=[], all_citations=[],
            )

        fully_cited = sum(1 for s in statements if s.is_fully_cited and len(s.citations) >= 2)
        partially_cited = sum(1 for s in statements if s.is_fully_cited and len(s.citations) < 2)
        uncited = sum(1 for s in statements if not s.is_fully_cited)
        citation_rate = (fully_cited + partially_cited) / total

        flagged = [s.statement for s in statements if not s.is_fully_cited]

        all_cits: list[Citation] = []
        seen: set[str] = set()
        for s in statements:
            for c in s.citations:
                if c.citation_id not in seen:
                    seen.add(c.citation_id)
                    all_cits.append(c)

        return CitationVerificationResult(
            total_statements=total, fully_cited=fully_cited,
            partially_cited=partially_cited, uncited=uncited,
            citation_rate=citation_rate, flagged_statements=flagged,
            all_citations=all_cits,
        )

    @staticmethod
    def extract_citation_markers(text: str) -> list[str]:
        """Extracts citation markers from LLM output text."""
        markers: list[str] = []
        for pattern in CITATION_MARKER_PATTERNS:
            markers.extend(re.findall(pattern, text))
        return markers


class CitationEnforcer:
    """Enforces mandatory citation requirements on LLM-generated content."""

    def __init__(self, binder: CitationBinder):
        self.binder = binder

    def enforce_citations(
        self,
        generated_text: str,
        statements: list[CitedStatement],
    ) -> dict[str, Any]:
        """Validates that generated text meets citation requirements."""
        result = self.binder.verify_response(statements)
        passed = result.citation_rate >= self.binder.min_citation_rate

        return {
            "passed": passed,
            "citation_rate": result.citation_rate,
            "min_required": self.binder.min_citation_rate,
            "total_statements": result.total_statements,
            "flagged_count": len(result.flagged_statements),
            "flagged_statements": result.flagged_statements,
            "message": (
                "Citation check passed."
                if passed
                else f"Citation rate {result.citation_rate:.1%} below required {self.binder.min_citation_rate:.1%}."
            ),
        }
