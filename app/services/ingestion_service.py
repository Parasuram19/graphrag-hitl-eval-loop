import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4

from app.config import Settings
from app.schemas.ingestion import IngestDocumentRequest, IngestDocumentResponse
from app.services.chunking_service import ChunkingService
from app.services.document_parser_service import DocumentParserService
from app.services.embedding_service import EmbeddingService
from app.services.graph_extraction_service import GraphExtractionService


class IngestionService:
    def __init__(
        self,
        repository,
        chunking_service: ChunkingService,
        embedding_service: EmbeddingService,
        graph_extraction_service: GraphExtractionService,
        settings: Settings,
        cache_service=None,
        document_parser_service: Optional[DocumentParserService] = None,
    ):
        self.repository = repository
        self.chunking_service = chunking_service
        self.embedding_service = embedding_service
        self.graph_extraction_service = graph_extraction_service
        self.settings = settings
        self.cache_service = cache_service
        self.document_parser_service = document_parser_service or DocumentParserService()

    def ingest_file(
        self,
        *,
        file_bytes: bytes,
        filename: str,
        title: Optional[str] = None,
        document_id: Optional[str] = None,
        allowed_roles: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        parser_preference: str = "auto",
        auto_extract: bool = True,
    ) -> IngestDocumentResponse:
        parsed = self.document_parser_service.parse_bytes(
            file_bytes=file_bytes,
            filename=filename,
            parser_preference=parser_preference,
        )

        doc_title = (title or "").strip() or Path(filename).stem or "Untitled Document"
        merged_metadata = {
            **(metadata or {}),
            "source_filename": filename,
            "parser_used": parsed.parser_used,
            "tables_detected": parsed.tables_count,
            "sections": parsed.sections,
            **(parsed.metadata or {}),
        }

        request = IngestDocumentRequest(
            id=document_id,
            title=doc_title,
            content=parsed.markdown,
            metadata=merged_metadata,
            allowed_roles=allowed_roles or [],
            auto_extract=auto_extract,
            structure_aware=True,
        )

        response = self.ingest_document(request)
        response.parser_used = parsed.parser_used
        response.tables_detected = parsed.tables_count
        response.sections_detected = parsed.sections
        response.markdown_preview = parsed.markdown[:1000]
        return response

    def ingest_document(self, payload: IngestDocumentRequest) -> IngestDocumentResponse:
        document_id = payload.id or str(uuid4())

        # Use structure-aware Markdown chunking if headings or Markdown tables are present
        if payload.structure_aware and self._looks_like_structured_markdown(payload.content):
            structured_chunks = self.chunking_service.split_structured_markdown(payload.content)
            chunk_texts = [c["content"] for c in structured_chunks]
        else:
            chunk_texts = self.chunking_service.split_text(payload.content)

        chunks = []
        for index, text in enumerate(chunk_texts):
            chunks.append(
                {
                    "id": f"{document_id}:chunk:{index}",
                    "content": text,
                    "index": index,
                    "embedding": self.embedding_service.embed_text(text),
                }
            )

        supplied_entities = list(payload.entities)
        supplied_relationships = list(payload.relationships)
        insights: Dict[str, Any] = {}

        if payload.auto_extract and not supplied_entities and not supplied_relationships:
            llm_entities, llm_rels, insights = self.graph_extraction_service.extract_with_llm(
                title=payload.title,
                content=payload.content,
            )
            if llm_entities:
                supplied_entities = llm_entities
            if llm_rels:
                supplied_relationships = llm_rels

        entities = self.graph_extraction_service.extract_entities_for_chunks(
            chunks=chunks,
            supplied_entities=supplied_entities,
        )

        relationships = self._normalize_relationships(supplied_relationships)
        self._ensure_relationship_entities(entities, relationships)

        metadata_payload = dict(payload.metadata or {})
        if insights:
            metadata_payload["insights"] = insights
        metadata_json = json.dumps(metadata_payload)

        self.repository.save_document(
            document_id=document_id,
            title=payload.title,
            metadata_json=metadata_json,
            allowed_roles=payload.allowed_roles,
            chunks=chunks,
            entities=entities,
            relationships=relationships,
        )

        if self.cache_service is not None:
            self.cache_service.invalidate()

        return IngestDocumentResponse(
            document_id=document_id,
            status="ingested",
            chunks_created=len(chunks),
            entities_created=len(entities),
            relationships_created=len(relationships),
            vector_index=self.settings.vector_index_name,
            insights=insights,
        )

    @staticmethod
    def _looks_like_structured_markdown(text: str) -> bool:
        if not text:
            return False
        has_heading = bool(re.search(r"(?m)^#{1,6}\s+", text))
        has_table = bool(re.search(r"(?m)^\|.+\|\s*$", text))
        return has_heading or has_table

    def _normalize_relationships(self, relationships):
        normalized = []

        for relationship in relationships or []:
            source = self.graph_extraction_service.normalize_entity_name(
                relationship.source
            )
            target = self.graph_extraction_service.normalize_entity_name(
                relationship.target
            )
            rel_type = self._normalize_relationship_type(relationship.type)

            if source and target and rel_type:
                normalized.append(
                    {
                        "source": source,
                        "target": target,
                        "type": rel_type,
                    }
                )

        return normalized

    def _normalize_relationship_type(self, value: str) -> str | None:
        value = re.sub(
            r"[^A-Za-z0-9_]+",
            "_",
            (value or "").strip().upper(),
        )
        value = re.sub(r"_+", "_", value).strip("_")

        if not value or not re.fullmatch(r"[A-Z][A-Z0-9_]*", value):
            return None

        return value

    def _ensure_relationship_entities(self, entities, relationships):
        existing_names = {entity["name"] for entity in entities}

        for relationship in relationships:
            for name in (relationship["source"], relationship["target"]):
                if name not in existing_names:
                    entities.append(
                        {
                            "name": name,
                            "kind": None,
                            "chunk_ids": [],
                        }
                    )
                    existing_names.add(name)
