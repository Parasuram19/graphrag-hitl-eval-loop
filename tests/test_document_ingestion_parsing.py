import io
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException

from app.api.routes.ingestion import ingest_file
from app.config import Settings
from app.services.chunking_service import ChunkingService
from app.services.document_parser_service import (
    DocumentParserService,
    html_table_to_markdown,
)
from app.services.embedding_service import EmbeddingService
from app.services.graph_extraction_service import GraphExtractionService
from app.services.ingestion_service import IngestionService


def test_html_table_to_markdown_converts_cleanly():
    html = (
        "<table>"
        "<tr><th>Role</th><th>SLA</th></tr>"
        "<tr><td>SEV1</td><td>5 minutes</td></tr>"
        "<tr><td>SEV2</td><td>15 minutes</td></tr>"
        "</table>"
    )
    md = html_table_to_markdown(html)
    assert "| Role | SLA |" in md
    assert "| --- | --- |" in md
    assert "| SEV1 | 5 minutes |" in md
    assert "| SEV2 | 15 minutes |" in md


def test_document_parser_uses_docling_and_extracts_structure(mocker):
    fake_doc = MagicMock()
    fake_doc.export_to_markdown.return_value = (
        "# Security Policy\n\n"
        "## Retention Schedule\n\n"
        "| Tier | Days |\n| --- | --- |\n| Internal | 365 |\n"
    )
    fake_doc.tables = [MagicMock()]
    fake_doc.pages = {1: MagicMock()}

    mock_converter = MagicMock()
    mock_converter.convert.return_value = SimpleNamespace(document=fake_doc)
    mocker.patch("docling.document_converter.DocumentConverter", return_value=mock_converter)

    parser = DocumentParserService()
    parsed = parser.parse_bytes(b"%PDF-1.4 fake", "policy.pdf", parser_preference="docling")

    assert parsed.parser_used == "docling"
    assert parsed.tables_count == 1
    assert parsed.sections == ["Security Policy", "Retention Schedule"]
    assert "| Internal | 365 |" in parsed.markdown


def test_document_parser_unstructured_converts_elements_to_markdown(mocker):
    title_el = SimpleNamespace(
        category="Title",
        text="API Rate Limits",
        metadata=SimpleNamespace(category_depth=1, text_as_html=None),
    )
    table_el = SimpleNamespace(
        category="Table",
        text="Public 100 rpm",
        metadata=SimpleNamespace(
            category_depth=None,
            text_as_html="<table><tr><th>Tier</th><th>Limit</th></tr><tr><td>Public</td><td>100</td></tr></table>",
        ),
    )
    mocker.patch("unstructured.partition.auto.partition", return_value=[title_el, table_el])

    parser = DocumentParserService()
    parsed = parser.parse_bytes(b"%PDF-1.4 fake", "limits.pdf", parser_preference="unstructured")

    assert parsed.parser_used == "unstructured"
    assert parsed.tables_count == 1
    assert "## API Rate Limits" in parsed.markdown
    assert "| Tier | Limit |" in parsed.markdown
    assert "| Public | 100 |" in parsed.markdown


def test_structure_aware_chunking_preserves_hierarchy_and_tables():
    settings = Settings(chunk_size=180, chunk_overlap=20)
    chunker = ChunkingService(settings)

    md = (
        "# Incident Policy\n\n"
        "## Severity Matrix\n\n"
        "| Level | Response | Escalation |\n"
        "| --- | --- | --- |\n"
        "| SEV1 | 5 min | Security Lead |\n"
        "| SEV2 | 15 min | On-Call |\n\n"
        "## Post-Mortem\n\n"
        "Every SEV1 requires a report within 48 hours."
    )
    chunks = chunker.split_structured_markdown(md)

    assert len(chunks) >= 2
    assert any(c["contains_table"] and "[Section: Incident Policy > Severity Matrix]" in c["content"] for c in chunks)
    assert any("| SEV1 | 5 min | Security Lead |" in c["content"] for c in chunks)
    assert any("[Section: Incident Policy > Post-Mortem]" in c["content"] for c in chunks)


def test_ingest_file_extracts_entities_relationships_and_insights_via_openrouter(mocker):
    settings = Settings(openrouter_api_key="sk-test-openrouter")
    mock_repo = MagicMock()

    mocker.patch(
        "app.services.graph_extraction_service.call_llm",
        return_value={
            "entities": [
                {"name": "SLA Policy", "kind": "Policy"},
                {"name": "SRE Team", "kind": "Team"},
            ],
            "relationships": [
                {"source": "SLA Policy", "target": "SRE Team", "type": "OWNED_BY"}
            ],
            "insights": {
                "summary": "Defines SLA targets owned by SRE Team.",
                "key_themes": ["SLA", "Reliability"],
                "table_and_structure_highlights": ["SEV1 response is 5 minutes."],
                "recommended_questions": ["Who owns the SLA Policy?"],
            },
        },
    )

    service = IngestionService(
        repository=mock_repo,
        chunking_service=ChunkingService(settings),
        embedding_service=EmbeddingService(settings),
        graph_extraction_service=GraphExtractionService(),
        settings=settings,
    )

    md_bytes = b"# SLA Policy\n\n| Level | Target |\n| --- | --- |\n| SEV1 | 5m |\n"
    res = service.ingest_file(
        file_bytes=md_bytes,
        filename="sla.md",
        allowed_roles=["Engineering"],
        auto_extract=True,
    )

    assert res.status == "ingested"
    assert res.entities_created == 2
    assert res.relationships_created == 1
    assert res.tables_detected == 1
    assert res.insights["summary"] == "Defines SLA targets owned by SRE Team."
    mock_repo.save_document.assert_called_once()


def test_ingest_file_endpoint_handles_multipart_upload():
    mock_controller = MagicMock()
    mock_controller.ingest_file.return_value = {
        "document_id": "doc-123",
        "status": "ingested",
        "chunks_created": 2,
        "entities_created": 3,
        "relationships_created": 2,
        "vector_index": "test_index",
        "parser_used": "docling",
        "tables_detected": 1,
        "sections_detected": ["Overview"],
        "insights": {"summary": "Test summary"},
        "markdown_preview": "# Overview",
    }

    upload = MagicMock()
    upload.filename = "report.pdf"
    upload.read = AsyncMock(return_value=b"%PDF-1.4 content")

    coro = ingest_file(
        file=upload,
        title="Quarterly Report",
        document_id=None,
        allowed_roles="Engineering, Security",
        parser_preference="auto",
        auto_extract=True,
        controller=mock_controller,
    )
    try:
        coro.send(None)
        pytest.fail("Expected StopIteration with endpoint response")
    except StopIteration as stop:
        body = stop.value

    assert body["parser_used"] == "docling"
    assert body["tables_detected"] == 1
    assert body["insights"]["summary"] == "Test summary"
    assert mock_controller.ingest_file.call_args.kwargs["allowed_roles"] == ["Engineering", "Security"]


def test_ingest_file_endpoint_rejects_empty_file():
    mock_controller = MagicMock()
    upload = MagicMock()
    upload.filename = "empty.pdf"
    upload.read = AsyncMock(return_value=b"")

    coro = ingest_file(
        file=upload,
        title=None,
        document_id=None,
        allowed_roles="",
        parser_preference="auto",
        auto_extract=True,
        controller=mock_controller,
    )
    with pytest.raises(HTTPException) as exc:
        coro.send(None)
    assert exc.value.status_code == 400
