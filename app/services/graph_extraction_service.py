import re
from typing import Any, Dict, List, Optional, Tuple

from app.config import settings
from app.llm_client import call_llm
from app.schemas.ingestion import EntityIn, RelationshipIn


STOPWORDS = {
    "the", "and", "for", "with", "this", "that", "from", "into", "are",
    "was", "were", "will", "your", "you", "our", "policy", "policies",
    "team", "teams", "document", "documents", "section", "version",
    "data", "retention", "security"
}

GRAPH_INSIGHTS_SYSTEM_PROMPT = """You are an enterprise Knowledge Graph & Document Insights extraction expert.
Given a structured Markdown document (which may include hierarchical headings and Markdown tables), extract:
1. Key entities (Policies, Teams, Systems, Technologies, Metrics/SLAs, Roles, Processes, Products, Organizations, Regulations).
2. Explicit relationships between those entities (in UPPER_SNAKE_CASE, e.g., OWNED_BY, ENFORCED_BY, REQUIRES, CONTAINS_METRIC, APPLIES_TO, REPORTS_TO).
3. High-value document insights summarizing the hierarchy, tables, and key facts.

Return ONLY valid JSON with this exact schema:
{
  "entities": [
    {"name": "Entity Name", "kind": "EntityType"}
  ],
  "relationships": [
    {"source": "Source Entity Name", "target": "Target Entity Name", "type": "RELATIONSHIP_TYPE"}
  ],
  "insights": {
    "summary": "Concise 2-3 sentence summary of the document.",
    "key_themes": ["theme 1", "theme 2"],
    "table_and_structure_highlights": [
      "Key fact or rule extracted from tables or hierarchical sections"
    ],
    "recommended_questions": [
      "Sample question a user could ask about this document?"
    ]
  }
}"""


class GraphExtractionService:
    capitalized_phrase = re.compile(
        r"\b[A-Z][A-Za-z0-9&\-']+(?:\s+[A-Z][A-Za-z0-9&\-']+)+\b"
    )
    capitalized_single = re.compile(
        r"\b[A-Z][A-Za-z0-9&\-']{2,}\b"
    )

    def normalize_entity_name(self, name: str) -> str:
        return " ".join((name or "").split()).strip()

    def extract_with_llm(
        self,
        *,
        title: str,
        content: str,
        max_chars: int = 12000,
    ) -> Tuple[List[EntityIn], List[RelationshipIn], Dict[str, Any]]:
        """
        Use the configured OpenRouter LLM (via app.llm_client.call_llm) to extract
        entities, relationships, and structured insights from Markdown/text content.
        """
        if not settings.openrouter_api_key:
            return [], [], {}

        truncated = (content or "")[:max_chars]
        user_prompt = (
            f"Document Title: {title}\n\n"
            f"Structured Document Content (Markdown):\n{truncated}\n\n"
            "Extract entities, relationships, and document insights as JSON."
        )

        try:
            raw = call_llm(GRAPH_INSIGHTS_SYSTEM_PROMPT, user_prompt)
        except Exception:
            return [], [], {}

        entities: List[EntityIn] = []
        seen_entities = set()
        for item in raw.get("entities") or []:
            if not isinstance(item, dict):
                continue
            name = self.normalize_entity_name(item.get("name", ""))
            kind = item.get("kind")
            if name and name.lower() not in seen_entities:
                entities.append(EntityIn(name=name, kind=kind))
                seen_entities.add(name.lower())

        relationships: List[RelationshipIn] = []
        for rel in raw.get("relationships") or []:
            if not isinstance(rel, dict):
                continue
            src = self.normalize_entity_name(rel.get("source", ""))
            tgt = self.normalize_entity_name(rel.get("target", ""))
            rtype = (rel.get("type") or "").strip()
            if src and tgt and rtype:
                relationships.append(RelationshipIn(source=src, target=tgt, type=rtype))

        insights = raw.get("insights") if isinstance(raw.get("insights"), dict) else {}
        return entities, relationships, insights

    def extract_entities_for_chunks(
        self,
        chunks: List[dict],
        supplied_entities: List[EntityIn],
    ) -> List[dict]:
        entity_map = {}

        if supplied_entities:
            for entity in supplied_entities:
                name = self.normalize_entity_name(entity.name)
                if not name:
                    continue

                entity_map.setdefault(
                    name,
                    {
                        "name": name,
                        "kind": entity.kind,
                        "chunk_ids": [],
                    },
                )

            for chunk in chunks:
                content_lower = chunk.get("content", "").lower()
                chunk_id = chunk.get("id")

                for name, entity in entity_map.items():
                    if name.lower() in content_lower and chunk_id not in entity["chunk_ids"]:
                        entity["chunk_ids"].append(chunk_id)

            # Workability fallback:
            # If a supplied entity is not found in text, attach it to all chunks.
            # This keeps explicit graph entities searchable.
            for entity in entity_map.values():
                if not entity["chunk_ids"]:
                    entity["chunk_ids"] = [
                        chunk.get("id")
                        for chunk in chunks
                        if chunk.get("id")
                    ]

            return list(entity_map.values())

        for chunk in chunks:
            content = chunk.get("content", "")
            chunk_id = chunk.get("id")

            for name in self._extract_from_text(content):
                entity = entity_map.setdefault(
                    name,
                    {
                        "name": name,
                        "kind": None,
                        "chunk_ids": [],
                    },
                )

                if chunk_id not in entity["chunk_ids"]:
                    entity["chunk_ids"].append(chunk_id)

        return list(entity_map.values())

    def _extract_from_text(self, text: str) -> List[str]:
        names = []

        for match in self.capitalized_phrase.findall(text or ""):
            name = self._clean(match)
            if name:
                names.append(name)

        for match in self.capitalized_single.findall(text or ""):
            name = self._clean(match)
            if name and name.lower() not in STOPWORDS:
                names.append(name)

        return list(dict.fromkeys(names))

    def _clean(self, name: str) -> Optional[str]:
        name = self.normalize_entity_name(name)
        if not name:
            return None

        if name.lower() in STOPWORDS:
            return None

        return name
