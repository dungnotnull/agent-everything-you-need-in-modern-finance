from knowledge.citations.citation_binding import (
    Citation,
    CitationBinder,
    CitationEnforcer,
    CitedStatement,
)


def _make_citation(cid: str, source_type: str = "doi", ref: str = "10.1234/test") -> Citation:
    return Citation(
        citation_id=cid,
        source_type=source_type,
        source_ref=ref,
        title=f"Paper {cid}",
    )


def test_register_and_retrieve() -> None:
    binder = CitationBinder()
    cit = _make_citation("REF-001")
    binder.register_citation(cit)

    retrieved = binder.get_citation("REF-001")
    assert retrieved is not None
    assert retrieved.verified is True
    assert retrieved.citation_id == "REF-001"


def test_get_nonexistent_citation() -> None:
    binder = CitationBinder()
    assert binder.get_citation("MISSING") is None


def test_bind_statement_with_citations() -> None:
    binder = CitationBinder()
    binder.register_citation(_make_citation("REF-001"))
    binder.register_citation(_make_citation("REF-002"))

    stmt = binder.bind_statement("ML improves pricing", ["REF-001", "REF-002"])
    assert stmt.is_fully_cited is True
    assert len(stmt.citations) == 2
    assert stmt.confidence > 0


def test_bind_statement_missing_citation() -> None:
    binder = CitationBinder()
    stmt = binder.bind_statement("Some claim", ["REF-MISSING"])
    assert stmt.is_fully_cited is False
    assert len(stmt.citations) == 0


def test_verify_response_full_coverage() -> None:
    binder = CitationBinder()
    binder.register_citation(_make_citation("REF-001"))
    binder.register_citation(_make_citation("REF-002"))
    binder.register_citation(_make_citation("REF-003"))

    statements = [
        binder.bind_statement("Claim A", ["REF-001", "REF-002"]),
        binder.bind_statement("Claim B", ["REF-003", "REF-001"]),
    ]

    result = binder.verify_response(statements)
    assert result.total_statements == 2
    assert result.fully_cited == 2
    assert result.uncited == 0
    assert result.citation_rate == 1.0


def test_verify_response_partial_coverage() -> None:
    binder = CitationBinder()
    binder.register_citation(_make_citation("REF-001"))

    statements = [
        binder.bind_statement("Cited claim", ["REF-001"]),
        binder.bind_statement("Uncited claim", ["MISSING"]),
    ]

    result = binder.verify_response(statements)
    assert result.uncited == 1
    assert result.citation_rate < 1.0
    assert "Uncited claim" in result.flagged_statements


def test_verify_empty_response() -> None:
    binder = CitationBinder()
    result = binder.verify_response([])
    assert result.total_statements == 0
    assert result.citation_rate == 1.0


def test_extract_citation_markers() -> None:
    text = "As shown in [REF-001] and [DOI:10.1016/j.jfe], also [arXiv:2301.12345]."
    markers = CitationBinder.extract_citation_markers(text)
    assert "REF-001" in markers
    assert "10.1016/j.jfe" in markers
    assert "2301.12345" in markers


def test_citation_enforcer_pass() -> None:
    binder = CitationBinder()
    binder.register_citation(_make_citation("REF-001"))
    binder.register_citation(_make_citation("REF-002"))

    statements = [
        binder.bind_statement("Well cited claim", ["REF-001", "REF-002"]),
    ]

    enforcer = CitationEnforcer(binder)
    result = enforcer.enforce_citations("text", statements)
    assert result["passed"] is True


def test_citation_enforcer_fail() -> None:
    binder = CitationBinder(min_citation_rate=0.90)

    statements = [
        CitedStatement(statement="Uncited", citations=[], confidence=0.0, is_fully_cited=False),
        CitedStatement(statement="Uncited 2", citations=[], confidence=0.0, is_fully_cited=False),
    ]

    enforcer = CitationEnforcer(binder)
    result = enforcer.enforce_citations("text", statements)
    assert result["passed"] is False
    assert result["citation_rate"] < 0.90
