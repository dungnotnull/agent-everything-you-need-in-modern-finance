from knowledge.ingestion.pdf_parser import (
    EquationParser,
    PaperParser,
    PDFDownloader,
    PDFTextExtractor,
)

SAMPLE_PAPER = """
Machine Learning for Asset Pricing

Abstract
This paper demonstrates that deep learning models can significantly improve
asset pricing predictions. We find that neural networks outperform traditional
factor models in out-of-sample tests.

1. Introduction
Machine learning has become increasingly important in quantitative finance.
Our findings suggest that volatility forecasting benefits from non-linear models.

2. Methodology
We employ a five-layer neural network with the following loss function:
$$L(\\theta) = -\\sum_{i} y_i \\log \\hat{y}_i + (1 - y_i) \\log(1 - \\hat{y}_i)$$

The model is trained using walk-forward cross-validation.

3. Results
We demonstrate that the model achieves an R-squared of 0.45 on out-of-sample data.
The evidence suggests that momentum factors are the most significant predictors.
We conclude that ML-based pricing models should supplement traditional approaches.

4. Conclusion
Our analysis confirms the superiority of deep learning for asset pricing.
"""


def test_text_extraction() -> None:
    extractor = PDFTextExtractor()
    text = extractor.extract_text(SAMPLE_PAPER)
    assert len(text) > 100
    assert "Machine Learning" in text


def test_abstract_extraction() -> None:
    extractor = PDFTextExtractor()
    abstract = extractor.extract_abstract(SAMPLE_PAPER)
    assert "deep learning" in abstract.lower()
    assert "asset pricing" in abstract.lower()


def test_equation_extraction() -> None:
    parser = EquationParser()
    equations = parser.extract_equations(SAMPLE_PAPER, paper_id="test")
    assert len(equations) >= 1
    assert equations[0].raw_latex is not None
    assert "log" in equations[0].raw_latex or "sum" in equations[0].raw_latex


def test_section_extraction() -> None:
    parser = PaperParser()
    result = parser.parse_from_text("test_paper", SAMPLE_PAPER)
    assert len(result.sections) >= 2


def test_full_parse() -> None:
    parser = PaperParser()
    result = parser.parse_from_text("ml_pricing_001", SAMPLE_PAPER)

    assert result.paper_id == "ml_pricing_001"
    assert len(result.title) > 0
    assert len(result.abstract) > 0
    assert result.page_count >= 1
    assert len(result.equations) >= 1
    assert len(result.full_text) > 0


def test_empty_text_parse() -> None:
    parser = PaperParser()
    result = parser.parse_from_text("empty", "")
    assert result.title == "Untitled"
    assert result.abstract == ""
    assert len(result.equations) == 0


def test_section_heading_detection() -> None:
    parser = PaperParser()
    result = parser.parse_from_text("test", SAMPLE_PAPER)
    headings = [s.heading for s in result.sections]
    assert any("Introduction" in h or "Methodology" in h for h in headings)


def test_equation_context_preserved() -> None:
    parser = EquationParser()
    equations = parser.extract_equations(SAMPLE_PAPER, "ctx_test")
    if equations:
        assert len(equations[0].context) > 0


def test_pdf_downloader_init() -> None:
    dl = PDFDownloader()
    assert dl.download_dir == "data/papers"
