"""
MEYNIMF Autonomous Research Crawler.
Fetches academic papers from arXiv (q-fin), SSRN, BIS, and Federal Reserve.
"""

import hashlib
from datetime import datetime, timedelta

from pydantic import BaseModel


class PaperMetadata(BaseModel):
    """Standard metadata schema for ingested academic papers."""
    source: str  # "arxiv", "ssrn", "bis", "fed"
    paper_id: str
    title: str
    authors: list[str]
    abstract: str
    url: str
    pdf_url: str
    published_date: datetime
    categories: list[str]
    doi: str | None = None


class PaperRelevance(BaseModel):
    """Scored paper with relevance for filtering."""
    paper: PaperMetadata
    relevance_score: float  # 0.0 - 1.0


# Finance-related keywords for relevance scoring
FINANCE_KEYWORDS = [
    "asset pricing", "portfolio optimization", "risk management",
    "volatility", "factor model", "option pricing", "market microstructure",
    "quantitative finance", "machine learning", "deep learning",
    "time series", "forecasting", "macroeconomic", "monetary policy",
    "credit risk", "value at risk", "expected shortfall", "copula",
    "garch", "stochastic", "bayesian", "neural network", "reinforcement learning",
    "cryptocurrency", "bitcoin", "defi", "blockchain", "on-chain",
    "earnings", "sentiment", "natural language processing", "text analysis",
    "conformal prediction", "calibration", "drift detection",
]


class ArxivCrawler:
    """Crawls arXiv quantitative finance (q-fin) category."""

    BASE_URL = "http://export.arxiv.org/api/query"
    CATEGORY = "q-fin"

    def search(
        self,
        query: str = "cat:q-fin.*",
        max_results: int = 50,
        days_back: int = 7,
    ) -> list[PaperMetadata]:
        """Searches arXiv for recent finance papers."""
        try:
            import arxiv
        except ImportError:
            return []

        papers: list[PaperMetadata] = []
        client = arxiv.Client()
        search = arxiv.Search(
            query=query,
            max_results=max_results,
            sort_by=arxiv.SortCriterion.SubmittedDate,
            sort_order=arxiv.SortOrder.Descending,
        )

        cutoff = datetime.now() - timedelta(days=days_back)

        for result in client.results(search):
            published = result.published.replace(tzinfo=None) if result.published else datetime.now()
            if published < cutoff:
                continue

            paper = PaperMetadata(
                source="arxiv",
                paper_id=result.entry_id.split("/")[-1],
                title=result.title.strip().replace("\n", " "),
                authors=[str(a) for a in result.authors],
                abstract=result.summary.strip().replace("\n", " "),
                url=result.entry_id,
                pdf_url=result.pdf_url or "",
                published_date=published,
                categories=list(result.categories or []),
                doi=result.doi,
            )
            papers.append(paper)

        return papers


class SSRNCrawler:
    """Crawls SSRN for finance working papers."""

    SEARCH_URL = "https://papers.ssrn.com/sol3/results.cfm"

    def search(self, query: str = "machine learning finance", max_results: int = 20) -> list[PaperMetadata]:
        """Searches SSRN for finance working papers."""
        try:
            import httpx
            from bs4 import BeautifulSoup
        except ImportError:
            return []

        papers: list[PaperMetadata] = []
        params: dict[str, str | int] = {
            "txtKey_Words": query,
            "npage": 1,
            "lim": max_results,
        }

        try:
            resp = httpx.get(self.SEARCH_URL, params=params, timeout=30, follow_redirects=True)
            if resp.status_code != 200:
                return papers

            soup = BeautifulSoup(resp.text, "html.parser")
            entries = soup.select(".title-link")

            for entry in entries[:max_results]:
                title = entry.get_text(strip=True)
                href = entry.get("href", "")
                paper_url = f"https://papers.ssrn.com{href}" if href.startswith("/") else href

                paper = PaperMetadata(
                    source="ssrn",
                    paper_id=href.split("abstract_id=")[-1] if "abstract_id=" in href else href,
                    title=title,
                    authors=[],
                    abstract="",
                    url=paper_url,
                    pdf_url=paper_url.replace("abstract", "delivery") if "abstract" in paper_url else "",
                    published_date=datetime.now(),
                    categories=["finance"],
                )
                papers.append(paper)
        except Exception:
            pass

        return papers


class BISCrawler:
    """Crawls Bank for International Settlements working papers."""

    BASE_URL = "https://www.bis.org/doclist/wppubls.htm"

    def search(self, max_results: int = 20) -> list[PaperMetadata]:
        """Fetches recent BIS working papers."""
        try:
            import httpx
            from bs4 import BeautifulSoup
        except ImportError:
            return []

        papers: list[PaperMetadata] = []
        try:
            resp = httpx.get(self.BASE_URL, timeout=30, follow_redirects=True)
            if resp.status_code != 200:
                return papers

            soup = BeautifulSoup(resp.text, "html.parser")
            entries = soup.select("a.title") or soup.select(".doclist-title a")

            for entry in entries[:max_results]:
                title = entry.get_text(strip=True)
                href = str(entry.get("href", "") or "")
                url = f"https://www.bis.org{href}" if href.startswith("/") else href

                paper = PaperMetadata(
                    source="bis",
                    paper_id=href.split("/")[-1].replace(".htm", ""),
                    title=title,
                    authors=[],
                    abstract="",
                    url=url,
                    pdf_url=url.replace(".htm", ".pdf") if url.endswith(".htm") else url,
                    published_date=datetime.now(),
                    categories=["macro", "monetary_policy"],
                )
                papers.append(paper)
        except Exception:
            pass

        return papers


class FedReserveCrawler:
    """Crawls Federal Reserve (FEDS) working papers."""

    BASE_URL = "https://www.federalreserve.gov/econres/feds/index.htm"

    def search(self, max_results: int = 20) -> list[PaperMetadata]:
        """Fetches recent Federal Reserve working papers."""
        try:
            import httpx
            from bs4 import BeautifulSoup
        except ImportError:
            return []

        papers: list[PaperMetadata] = []
        try:
            resp = httpx.get(self.BASE_URL, timeout=30, follow_redirects=True)
            if resp.status_code != 200:
                return papers

            soup = BeautifulSoup(resp.text, "html.parser")
            entries = soup.select("a[href*='/econres/feds/']")

            for entry in entries[:max_results]:
                title = entry.get_text(strip=True)
                href = entry.get("href", "")
                url = f"https://www.federalreserve.gov{href}" if href.startswith("/") else href

                paper = PaperMetadata(
                    source="fed",
                    paper_id=href.split("/")[-1].replace(".htm", ""),
                    title=title,
                    authors=[],
                    abstract="",
                    url=url,
                    pdf_url=url,
                    published_date=datetime.now(),
                    categories=["macro", "monetary_policy", "banking"],
                )
                papers.append(paper)
        except Exception:
            pass

        return papers


class ResearchCrawlerAggregator:
    """Aggregates papers from all sources, deduplicates, and filters by relevance."""

    def __init__(self, relevance_threshold: float = 0.75):
        self.relevance_threshold = relevance_threshold
        self.arxiv = ArxivCrawler()
        self.ssrn = SSRNCrawler()
        self.bis = BISCrawler()
        self.fed = FedReserveCrawler()

    @staticmethod
    def compute_relevance(title: str, abstract: str) -> float:
        """Scores paper relevance based on finance keyword density."""
        text = (title + " " + abstract).lower()
        if not text.strip():
            return 0.0

        matched = sum(1 for kw in FINANCE_KEYWORDS if kw in text)
        return min(matched / 8.0, 1.0)

    @staticmethod
    def paper_hash(paper: PaperMetadata) -> str:
        """Generates deduplication hash from title and first author."""
        key = f"{paper.title.lower().strip()}|{paper.authors[0] if paper.authors else ''}"
        return hashlib.md5(key.encode()).hexdigest()

    def filter_papers(self, papers: list[PaperMetadata]) -> list[PaperRelevance]:
        """Deduplicates and filters papers by relevance threshold."""
        seen_hashes: set[str] = set()
        unique: list[PaperMetadata] = []
        for paper in papers:
            h = self.paper_hash(paper)
            if h not in seen_hashes:
                seen_hashes.add(h)
                unique.append(paper)

        scored: list[PaperRelevance] = []
        for paper in unique:
            score = self.compute_relevance(paper.title, paper.abstract)
            if score >= self.relevance_threshold:
                scored.append(PaperRelevance(paper=paper, relevance_score=score))

        scored.sort(key=lambda x: x.relevance_score, reverse=True)
        return scored

    def crawl_all(
        self,
        arxiv_query: str = "cat:q-fin.*",
        ssrn_query: str = "machine learning finance",
        max_per_source: int = 30,
        days_back: int = 7,
    ) -> list[PaperRelevance]:
        """Runs all crawlers, deduplicates, scores relevance, and filters."""
        raw_papers: list[PaperMetadata] = []
        raw_papers.extend(self.arxiv.search(query=arxiv_query, max_results=max_per_source, days_back=days_back))
        raw_papers.extend(self.ssrn.search(query=ssrn_query, max_results=max_per_source))
        raw_papers.extend(self.bis.search(max_results=max_per_source))
        raw_papers.extend(self.fed.search(max_results=max_per_source))
        return self.filter_papers(raw_papers)
