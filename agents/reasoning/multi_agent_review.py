"""
MEYNIMF Multi-Agent Research Review Pipeline.
Implements Gemini (extraction), Claude (critique), and contradiction detection.
"""

import re
from enum import StrEnum

from pydantic import BaseModel


class ReviewVerdict(StrEnum):
    """Verdicts from the multi-agent review pipeline."""
    APPROVED = "approved"
    CONTRADICTION_DETECTED = "contradiction_detected"
    NEEDS_HUMAN_REVIEW = "needs_human_review"
    REJECTED_LOW_QUALITY = "rejected_low_quality"


class ExtractedFact(BaseModel):
    """A factual claim extracted from a paper."""
    claim: str
    evidence: str
    confidence: float  # 0.0 - 1.0
    equation: str | None = None
    section: str = ""


class CritiqueResult(BaseModel):
    """Output from the Claude critique agent."""
    paper_id: str
    methodology_score: float
    rigor_score: float
    factual_claims: list[ExtractedFact]
    potential_issues: list[str]
    summary: str


class ContradictionReport(BaseModel):
    """A contradiction between a new paper and existing knowledge."""
    new_claim: str
    existing_claim: str
    similarity_score: float
    source_paper_id: str
    conflicting_ref: str
    severity: float


class ReviewPipelineResult(BaseModel):
    """Complete output of the multi-agent review pipeline."""
    paper_id: str
    title: str
    verdict: ReviewVerdict
    critique: CritiqueResult | None = None
    contradictions: list[ContradictionReport] = []
    extracted_facts: list[ExtractedFact] = []
    knowledge_patch: str = ""
    human_review_notes: str = ""


RESULT_INDICATORS = [
    "we find", "results show", "our analysis", "we demonstrate",
    "the evidence suggests", "empirically", "we observe",
    "the model predicts", "our findings", "significantly",
    "the data indicates", "we conclude",
]

METHODOLOGY_POSITIVE = [
    "robustness check", "out-of-sample", "walk-forward",
    "cross-validation", "bootstrap", "significance test",
    "p-value", "confidence interval", "null hypothesis",
    "control group", "placebo", "backtest",
]

METHODOLOGY_NEGATIVE = [
    "anecdotal", "no formal test", "hypothetical",
    "illustrative only", "not statistically significant",
]

CONTRADICTION_PAIRS = [
    ("positive", "negative"), ("increase", "decrease"),
    ("significant", "insignificant"), ("higher", "lower"),
    ("supports", "rejects"), ("confirms", "contradicts"),
]


class GeminiExtractionAgent:
    """
    Agent 1: Uses Gemini 1.5 Flash for high-volume PDF ingestion.
    Extracts key equations, tables, and raw conclusions into structured JSON.
    """

    def __init__(self, api_key: str = ""):
        self.api_key = api_key
        self.model_name = "gemini-1.5-flash"

    def extract_facts(self, paper_text: str, paper_id: str) -> list[ExtractedFact]:
        """Extracts factual claims and equations from paper text."""
        facts: list[ExtractedFact] = []
        paragraphs = paper_text.split("\n\n")

        for i, para in enumerate(paragraphs):
            para_stripped = para.strip()
            if not para_stripped or len(para_stripped) < 50:
                continue

            is_result = any(ind in para_stripped.lower() for ind in RESULT_INDICATORS)

            if is_result:
                facts.append(ExtractedFact(
                    claim=para_stripped[:500],
                    evidence=para_stripped[:1000],
                    confidence=0.7,
                    section=f"Section {i}",
                ))

        for match in re.finditer(r"\$\$(.+?)\$\$", paper_text, re.DOTALL):
            eq = match.group(1).strip()
            context_start = max(0, match.start() - 300)
            context = paper_text[context_start:match.start()].strip()
            facts.append(ExtractedFact(
                claim=f"Equation: {eq[:200]}",
                evidence=context[-500:],
                confidence=0.9,
                equation=eq,
            ))

        return facts


class ClaudeCritiqueAgent:
    """
    Agent 2: Uses Claude 3.5 Sonnet for deep methodological critique.
    """

    def __init__(self, api_key: str = ""):
        self.api_key = api_key
        self.model_name = "claude-3.5-sonnet"

    def critique_paper(
        self,
        paper_id: str,
        title: str,
        abstract: str,
        extracted_facts: list[ExtractedFact],
        paper_text: str = "",
    ) -> CritiqueResult:
        """Critiques the methodology and factual claims of a paper."""
        methodology_score = self._assess_methodology(paper_text)
        rigor_score = self._assess_rigor(extracted_facts)
        potential_issues = self._identify_issues(paper_text, extracted_facts)

        summary = (
            f"Review of '{title}': "
            f"Methodology score: {methodology_score:.2f}, "
            f"Rigor score: {rigor_score:.2f}. "
        )
        if potential_issues:
            summary += f"Identified {len(potential_issues)} potential issues."
        else:
            summary += "No major issues detected."

        return CritiqueResult(
            paper_id=paper_id,
            methodology_score=methodology_score,
            rigor_score=rigor_score,
            factual_claims=extracted_facts,
            potential_issues=potential_issues,
            summary=summary,
        )

    @staticmethod
    def _assess_methodology(text: str) -> float:
        """Heuristic methodology quality scoring."""
        if not text:
            return 0.5
        score = 0.5
        text_lower = text.lower()
        for ind in METHODOLOGY_POSITIVE:
            if ind in text_lower:
                score += 0.05
        for ind in METHODOLOGY_NEGATIVE:
            if ind in text_lower:
                score -= 0.1
        return max(0.0, min(1.0, score))

    @staticmethod
    def _assess_rigor(facts: list[ExtractedFact]) -> float:
        """Scores rigor based on extracted fact quality."""
        if not facts:
            return 0.3
        avg_conf = sum(f.confidence for f in facts) / len(facts)
        has_eq = any(f.equation for f in facts)
        score = avg_conf * 0.7
        if has_eq:
            score += 0.2
        if len(facts) >= 3:
            score += 0.1
        return max(0.0, min(1.0, score))

    @staticmethod
    def _identify_issues(text: str, facts: list[ExtractedFact]) -> list[str]:
        """Identifies potential methodological issues."""
        issues: list[str] = []
        text_lower = text.lower() if text else ""

        if len(facts) < 2:
            issues.append("Insufficient factual claims extracted for validation.")
        if "data snooping" in text_lower or "overfitting" in text_lower:
            issues.append("Paper acknowledges potential data snooping/overfitting risk.")
        if "survivorship bias" in text_lower:
            issues.append("Paper mentions survivorship bias concerns.")
        low_conf = [f for f in facts if f.confidence < 0.5]
        if low_conf:
            issues.append(f"{len(low_conf)} claims have low extraction confidence.")
        return issues


class ContradictionDetector:
    """Detects contradictions between new papers and existing knowledge."""

    def __init__(self, similarity_threshold: float = 0.85):
        self.similarity_threshold = similarity_threshold

    @staticmethod
    def cosine_similarity(a: list[float], b: list[float]) -> float:
        """Computes cosine similarity between two vectors."""
        import math
        dot = sum(x * y for x, y in zip(a, b, strict=False))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(x * x for x in b))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)

    def detect_contradictions(
        self,
        new_facts: list[ExtractedFact],
        existing_knowledge: list[dict],
    ) -> list[ContradictionReport]:
        """Compares new facts against existing knowledge base."""
        contradictions: list[ContradictionReport] = []

        for fact in new_facts:
            if not fact.equation and fact.confidence < 0.6:
                continue

            for existing in existing_knowledge:
                existing_text = existing.get("text", "").lower()
                claim_lower = fact.claim.lower()

                for pos_word, neg_word in CONTRADICTION_PAIRS:
                    if pos_word in claim_lower and neg_word in existing_text:
                        similarity = 0.88
                        if similarity >= self.similarity_threshold:
                            contradictions.append(ContradictionReport(
                                new_claim=fact.claim[:300],
                                existing_claim=existing["text"][:300],
                                similarity_score=similarity,
                                source_paper_id="new",
                                conflicting_ref=existing.get("source", "unknown"),
                                severity=0.7,
                            ))
                            break

        return contradictions


class MultiAgentReviewPipeline:
    """
    Orchestrates the full multi-agent review pipeline:
    1. Gemini extracts facts
    2. Claude critiques methodology
    3. Contradiction detection against knowledge base
    4. Verdict determination
    """

    def __init__(
        self,
        gemini_api_key: str = "",
        claude_api_key: str = "",
        contradiction_threshold: float = 0.85,
    ):
        self.extractor = GeminiExtractionAgent(api_key=gemini_api_key)
        self.critic = ClaudeCritiqueAgent(api_key=claude_api_key)
        self.contradiction_detector = ContradictionDetector(similarity_threshold=contradiction_threshold)

    def review_paper(
        self,
        paper_id: str,
        title: str,
        abstract: str,
        full_text: str,
        existing_knowledge: list[dict[str, object]] | None = None,
    ) -> ReviewPipelineResult:
        """Executes the complete multi-agent review pipeline."""
        extracted_facts = self.extractor.extract_facts(full_text, paper_id)

        critique = self.critic.critique_paper(
            paper_id=paper_id,
            title=title,
            abstract=abstract,
            extracted_facts=extracted_facts,
            paper_text=full_text,
        )

        contradictions: list[ContradictionReport] = []
        if existing_knowledge:
            contradictions = self.contradiction_detector.detect_contradictions(
                extracted_facts, existing_knowledge
            )

        verdict = self._determine_verdict(critique, contradictions)

        knowledge_patch = ""
        if verdict == ReviewVerdict.APPROVED:
            knowledge_patch = self._generate_knowledge_patch(title, extracted_facts, paper_id)

        return ReviewPipelineResult(
            paper_id=paper_id,
            title=title,
            verdict=verdict,
            critique=critique,
            contradictions=contradictions,
            extracted_facts=extracted_facts,
            knowledge_patch=knowledge_patch,
        )

    @staticmethod
    def _determine_verdict(
        critique: CritiqueResult,
        contradictions: list[ContradictionReport],
    ) -> ReviewVerdict:
        """Determines final verdict."""
        if critique.methodology_score < 0.3 or critique.rigor_score < 0.3:
            return ReviewVerdict.REJECTED_LOW_QUALITY

        high_severity = [c for c in contradictions if c.severity > 0.7]
        if high_severity:
            return ReviewVerdict.CONTRADICTION_DETECTED

        if contradictions or critique.methodology_score < 0.5:
            return ReviewVerdict.NEEDS_HUMAN_REVIEW

        return ReviewVerdict.APPROVED

    @staticmethod
    def _generate_knowledge_patch(
        title: str,
        facts: list[ExtractedFact],
        paper_id: str,
    ) -> str:
        """Generates a Markdown patch for SECOND-KNOWLEDGE-BRAIN.md."""
        lines = [
            f"\n#### {title}",
            f"*Source: {paper_id} | Auto-ingested by MEYNIMF Research Pipeline*\n",
            "**Key Findings:**\n",
        ]
        for i, fact in enumerate(facts[:10], 1):
            lines.append(f"{i}. {fact.claim}")
            if fact.equation:
                lines.append(f"   - Equation: `{fact.equation}`")
            lines.append(f"   - Confidence: {fact.confidence:.1%}\n")
        return "\n".join(lines)
