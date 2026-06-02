"""
MEYNIMF PDF Parser & Structural Text Extractor.
Downloads academic PDFs and extracts text, sections, and mathematical equations.
"""

import re

from pydantic import BaseModel


class ParsedSection(BaseModel):
    """A structural section extracted from an academic paper."""
    heading: str
    level: int  # 1 for main sections, 2 for subsections
    content: str


class ExtractedEquation(BaseModel):
    """A mathematical equation extracted from a paper."""
    equation_id: str
    raw_latex: str
    context: str  # surrounding text for context
    section: str  # which section it belongs to


class ParsedPaper(BaseModel):
    """Complete parsed output from an academic paper."""
    paper_id: str
    title: str
    abstract: str
    sections: list[ParsedSection]
    equations: list[ExtractedEquation]
    full_text: str
    page_count: int


# Common LaTeX equation delimiters
LATEX_PATTERNS = [
    re.compile(r"\$\$(.+?)\$\$", re.DOTALL),
    re.compile(r"\\\[(.+?)\\\]", re.DOTALL),
    re.compile(r"\\begin\{equation\}(.+?)\\end\{equation\}", re.DOTALL),
    re.compile(r"\\begin\{align\}(.+?)\\end\{align\}", re.DOTALL),
    re.compile(r"\\begin\{eqnarray\}(.+?)\\end\{eqnarray\}", re.DOTALL),
]

# Section heading patterns
HEADING_PATTERNS = [
    re.compile(r"^(#{1,3})\s+(.+)$", re.MULTILINE),
    re.compile(r"^(\d+\.?\d*\.?\d*)\s+([A-Z].+)$", re.MULTILINE),
    re.compile(r"^(Abstract|Introduction|Conclusion|References|Appendix)\s*$", re.MULTILINE | re.IGNORECASE),
]


class PDFDownloader:
    """Downloads PDF files from academic paper URLs."""

    def __init__(self, download_dir: str = "data/papers"):
        self.download_dir = download_dir

    def download(self, url: str) -> str | None:
        """Downloads a PDF and returns text content. Returns None on failure."""
        try:
            import httpx
        except ImportError:
            return None

        try:
            resp = httpx.get(url, timeout=60, follow_redirects=True)
            if resp.status_code == 200 and len(resp.content) > 1000:
                return resp.content.decode("utf-8", errors="ignore")
        except Exception:
            pass
        return None

    def download_batch(self, urls: list[str]) -> dict[str, str | None]:
        """Downloads multiple PDFs and returns {url: content_or_none}."""
        return {url: self.download(url) for url in urls}


class PDFTextExtractor:
    """Extracts structured text from PDF content."""

    def extract_text(self, raw_content: str) -> str:
        """Extracts clean text from raw PDF content."""
        cleaned = re.sub(r"[^\x20-\x7E\n\r\t]", " ", raw_content)
        cleaned = re.sub(r"[ \t]+", " ", cleaned)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        return cleaned.strip()

    def extract_abstract(self, text: str) -> str:
        """Extracts the abstract section from paper text."""
        abstract_match = re.search(
            r"(?:^|\n)\s*(?:Abstract|ABSTRACT)[:.\s]*\n?(.*?)(?=\n\s*(?:\d+\.?\s|Introduction|INTRODUCTION|Keywords|KEYWORDS))",
            text,
            re.DOTALL | re.IGNORECASE,
        )
        if abstract_match:
            return abstract_match.group(1).strip()

        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        if len(paragraphs) >= 2:
            return paragraphs[1][:2000]
        return ""


class EquationParser:
    """Extracts mathematical equations from paper text."""

    def extract_equations(self, text: str, paper_id: str = "unknown") -> list[ExtractedEquation]:
        """Parses LaTeX equations from paper text using pattern matching."""
        equations: list[ExtractedEquation] = []
        eq_counter = 0

        for pattern in LATEX_PATTERNS:
            for match in pattern.finditer(text):
                eq_counter += 1
                raw_latex = match.group(1).strip()
                start = max(0, match.start() - 200)
                end = min(len(text), match.end() + 200)
                context = text[start:end].strip()
                section = self._find_section(text, match.start())

                equations.append(ExtractedEquation(
                    equation_id=f"{paper_id}_eq_{eq_counter}",
                    raw_latex=raw_latex,
                    context=context,
                    section=section,
                ))

        return equations

    @staticmethod
    def _find_section(text: str, position: int) -> str:
        """Determines which section a position belongs to."""
        preceding = text[:position]
        for pattern in HEADING_PATTERNS:
            matches = list(pattern.finditer(preceding))
            if matches:
                return matches[-1].group(0).strip()
        return "Unknown Section"


class PaperParser:
    """Main entry point for parsing academic papers."""

    def __init__(self) -> None:
        self.downloader = PDFDownloader()
        self.text_extractor = PDFTextExtractor()
        self.equation_parser = EquationParser()

    def parse_from_text(self, paper_id: str, raw_text: str) -> ParsedPaper:
        """Parses a paper from raw text content."""
        full_text = self.text_extractor.extract_text(raw_text)
        abstract = self.text_extractor.extract_abstract(full_text)
        sections = self._extract_sections(full_text)
        equations = self.equation_parser.extract_equations(full_text, paper_id)
        page_count = max(1, len(full_text) // 3000)

        return ParsedPaper(
            paper_id=paper_id,
            title=self._extract_title(full_text),
            abstract=abstract,
            sections=sections,
            equations=equations,
            full_text=full_text,
            page_count=page_count,
        )

    @staticmethod
    def _extract_title(text: str) -> str:
        """Extracts paper title (first non-empty line)."""
        for line in text.split("\n"):
            stripped = line.strip()
            if len(stripped) > 10 and not stripped.startswith("#"):
                return stripped
        return "Untitled"

    @staticmethod
    def _extract_sections(text: str) -> list[ParsedSection]:
        """Extracts structural sections from paper text."""
        sections: list[ParsedSection] = []

        for pattern in HEADING_PATTERNS:
            matches = list(pattern.finditer(text))
            if len(matches) >= 2:
                for i, match in enumerate(matches):
                    heading = match.group(0).strip()
                    level = 1 if match.lastindex and match.group(1).count(".") == 0 else 2
                    start = match.end()
                    end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
                    content = text[start:end].strip()[:5000]
                    sections.append(ParsedSection(heading=heading, level=level, content=content))
                break

        if not sections:
            paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
            for i, para in enumerate(paragraphs[:20]):
                sections.append(ParsedSection(
                    heading=f"Paragraph {i + 1}",
                    level=1,
                    content=para[:2000],
                ))

        return sections
