from datetime import datetime

from knowledge.ingestion.crawler import (
    ArxivCrawler,
    BISCrawler,
    FedReserveCrawler,
    PaperMetadata,
    ResearchCrawlerAggregator,
    SSRNCrawler,
)


def _make_paper(title: str, abstract: str = "", source: str = "arxiv") -> PaperMetadata:
    return PaperMetadata(
        source=source,
        paper_id="test123",
        title=title,
        authors=["Author A"],
        abstract=abstract,
        url="https://example.com/paper",
        pdf_url="https://example.com/paper.pdf",
        published_date=datetime.now(),
        categories=["q-fin"],
    )


def test_relevance_scoring_high() -> None:
    paper = _make_paper(
        "Machine Learning for Asset Pricing and Portfolio Optimization",
        "We apply deep learning to volatility forecasting using factor models and copula tail risk.",
    )
    score = ResearchCrawlerAggregator.compute_relevance(paper.title, paper.abstract)
    assert score > 0.5


def test_relevance_scoring_low() -> None:
    paper = _make_paper(
        "A Study of Ancient Roman Architecture",
        "This paper examines the construction techniques of Roman aqueducts.",
    )
    score = ResearchCrawlerAggregator.compute_relevance(paper.title, paper.abstract)
    assert score < 0.3


def test_relevance_empty_text() -> None:
    assert ResearchCrawlerAggregator.compute_relevance("", "") == 0.0


def test_deduplication() -> None:
    aggregator = ResearchCrawlerAggregator(relevance_threshold=0.0)
    p1 = _make_paper("Machine Learning for Finance", "volatility forecasting")
    p2 = _make_paper("Machine Learning for Finance", "different abstract")  # same title
    p3 = _make_paper("Deep Learning for Trading", "reinforcement learning")

    result = aggregator.filter_papers([p1, p2, p3])
    titles = [r.paper.title for r in result]
    assert titles.count("Machine Learning for Finance") == 1


def test_filter_by_relevance_threshold() -> None:
    aggregator = ResearchCrawlerAggregator(relevance_threshold=0.5)
    high = _make_paper(
        "Quantitative Finance Machine Learning Portfolio",
        "volatility factor model risk management cryptocurrency",
    )
    low = _make_paper("Cooking Recipes", "pasta pizza")

    result = aggregator.filter_papers([high, low])
    assert len(result) >= 1
    assert all(r.relevance_score >= 0.5 for r in result)


def test_paper_hash_deterministic() -> None:
    paper = _make_paper("Test Paper", source="arxiv")
    h1 = ResearchCrawlerAggregator.paper_hash(paper)
    h2 = ResearchCrawlerAggregator.paper_hash(paper)
    assert h1 == h2


def test_paper_metadata_schema() -> None:
    paper = _make_paper("Quantitative Risk Management", "copula GARCH")
    assert paper.source == "arxiv"
    assert paper.paper_id == "test123"
    assert len(paper.title) > 0


def test_crawlers_instantiation() -> None:
    """All crawlers should instantiate without errors."""
    a = ArxivCrawler()
    s = SSRNCrawler()
    b = BISCrawler()
    f = FedReserveCrawler()
    assert a.CATEGORY == "q-fin"
    assert s.SEARCH_URL.startswith("https://")
    assert b.BASE_URL.startswith("https://")
    assert f.BASE_URL.startswith("https://")
