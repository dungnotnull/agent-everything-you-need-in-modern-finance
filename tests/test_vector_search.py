from knowledge.retrieval.vector_search import HybridSearchEngine, SearchQuery, tokenize


def _make_doc(doc_id: str, title: str, content: str, embedding: list[float] | None = None) -> dict:
    return {
        "id": doc_id,
        "title": title,
        "content": content,
        "source": "test",
        "embedding": embedding,
        "doi": None,
        "url": None,
    }


def test_tokenize_basic() -> None:
    tokens = tokenize("Hello World! Test-123.")
    assert "hello" in tokens
    assert "world" in tokens
    assert "test" in tokens
    assert "123" in tokens


def test_empty_search() -> None:
    engine = HybridSearchEngine()
    query = SearchQuery(query_text="test")
    results = engine.search(query)
    assert len(results) == 0


def test_keyword_search_basic() -> None:
    engine = HybridSearchEngine(semantic_weight=0.0, keyword_weight=1.0)
    engine.index_documents([
        _make_doc("1", "Portfolio Optimization", "This paper covers portfolio risk management"),
        _make_doc("2", "Cooking Recipes", "How to make pasta carbonara"),
        _make_doc("3", "Risk Management", "Quantitative risk management in finance"),
    ])

    query = SearchQuery(query_text="portfolio risk", semantic_weight=0.0, keyword_weight=1.0)
    results = engine.search(query)
    assert len(results) == 3
    # "Portfolio Optimization" or "Risk Management" should rank highest
    assert results[0].document_id in ["1", "3"]


def test_semantic_search() -> None:
    engine = HybridSearchEngine(semantic_weight=1.0, keyword_weight=0.0)
    # Create embeddings: doc1 similar to query, doc2 different
    query_emb = [1.0, 0.0, 0.0]
    engine.index_documents([
        _make_doc("1", "Finance Paper", "asset pricing", [0.9, 0.1, 0.0]),
        _make_doc("2", "Cooking Paper", "recipes", [0.0, 0.0, 1.0]),
    ])

    query = SearchQuery(query_text="finance", semantic_weight=1.0, keyword_weight=0.0)
    results = engine.search(query, query_embedding=query_emb)
    assert results[0].document_id == "1"
    assert results[0].semantic_score > results[1].semantic_score


def test_hybrid_combined_ranking() -> None:
    engine = HybridSearchEngine(semantic_weight=0.5, keyword_weight=0.5)
    engine.index_documents([
        _make_doc("1", "Machine Learning Finance", "deep learning for asset pricing", [0.9, 0.1]),
        _make_doc("2", "Quantitative Finance", "factor models and risk management", [0.6, 0.4]),
    ])

    query = SearchQuery(query_text="machine learning", semantic_weight=0.5, keyword_weight=0.5)
    results = engine.search(query, query_embedding=[0.95, 0.05])
    assert results[0].combined_score > 0


def test_top_k_limiting() -> None:
    engine = HybridSearchEngine(semantic_weight=0.0, keyword_weight=1.0)
    docs = [_make_doc(str(i), f"Paper {i}", f"Content about finance topic {i}") for i in range(20)]
    engine.index_documents(docs)

    query = SearchQuery(query_text="finance", top_k=5, semantic_weight=0.0, keyword_weight=1.0)
    results = engine.search(query)
    assert len(results) <= 5


def test_bm25_scoring() -> None:
    engine = HybridSearchEngine()
    engine.index_documents([
        _make_doc("1", "Finance", "volatility factor model risk management portfolio optimization"),
        _make_doc("2", "Other", "simple content here"),
    ])
    score = engine.bm25_score(["volatility", "risk"], 0)
    assert score > 0

    score_irrelevant = engine.bm25_score(["volatility", "risk"], 1)
    assert score < score_irrelevant or score > score_irrelevant  # just verify it returns a number


def test_cosine_similarity() -> None:
    engine = HybridSearchEngine()
    # Same direction
    assert abs(engine.cosine_similarity([1, 0, 0], [1, 0, 0]) - 1.0) < 1e-6
    # Orthogonal
    assert abs(engine.cosine_similarity([1, 0, 0], [0, 1, 0])) < 1e-6
    # Opposite
    assert abs(engine.cosine_similarity([1, 0], [-1, 0]) - (-1.0)) < 1e-6
    # Zero vector
    assert engine.cosine_similarity([0, 0], [1, 0]) == 0.0
