import math
import time
from typing import Any, Dict, List, Optional, Tuple

from app.config import Settings
from app.services.embedding_service import EmbeddingService


class SemanticCacheService:
    """
    ACL-safe semantic query cache.
    Cache entries are strictly partitioned by sorted user_roles and style signature
    so an answer cached for one role set is never served to unauthorized roles.
    """

    def __init__(self, embedding_service: EmbeddingService, settings: Settings):
        self.embedding_service = embedding_service
        self.settings = settings
        self._entries: List[Dict[str, Any]] = []

    @staticmethod
    def _roles_key(user_roles: Optional[List[str]]) -> Tuple[str, ...]:
        return tuple(sorted({r.strip() for r in (user_roles or []) if r and r.strip()}))

    @staticmethod
    def _style_key(user_preferences: Optional[Dict[str, Any]]) -> Tuple[str, ...]:
        if not user_preferences:
            return ()
        return (
            str(user_preferences.get("response_style") or ""),
            str(user_preferences.get("tone") or ""),
            str(user_preferences.get("preferred_format") or ""),
            str(user_preferences.get("custom_instructions") or ""),
        )

    @staticmethod
    def _cosine_similarity(a: List[float], b: List[float]) -> float:
        if not a or not b or len(a) != len(b):
            return 0.0
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(y * y for y in b))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return dot / (norm_a * norm_b)

    def _prune_expired(self) -> None:
        now = time.time()
        ttl = self.settings.semantic_cache_ttl_seconds
        self._entries = [e for e in self._entries if now - e["created_at"] <= ttl]

    def get(
        self,
        query: str,
        user_roles: Optional[List[str]] = None,
        user_preferences: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        if not self.settings.semantic_cache_enabled:
            return None

        self._prune_expired()
        roles_key = self._roles_key(user_roles)
        style_key = self._style_key(user_preferences)
        query_vec = self.embedding_service.embed_query(query)

        best_entry = None
        best_sim = -1.0

        for entry in self._entries:
            if entry["roles_key"] != roles_key or entry["style_key"] != style_key:
                continue
            sim = self._cosine_similarity(query_vec, entry["embedding"])
            if sim >= self.settings.semantic_cache_threshold and sim > best_sim:
                best_sim = sim
                best_entry = entry

        if best_entry is None:
            return None

        cached_response = dict(best_entry["response"])
        cached_response["cached"] = True
        cached_response["cache_similarity"] = round(best_sim, 4)
        return cached_response

    def set(
        self,
        query: str,
        response: Dict[str, Any],
        user_roles: Optional[List[str]] = None,
        user_preferences: Optional[Dict[str, Any]] = None,
    ) -> None:
        if not self.settings.semantic_cache_enabled:
            return
        if response.get("error"):
            return

        self._prune_expired()
        if len(self._entries) >= self.settings.semantic_cache_max_entries:
            self._entries.pop(0)

        self._entries.append(
            {
                "query": query,
                "embedding": self.embedding_service.embed_query(query),
                "roles_key": self._roles_key(user_roles),
                "style_key": self._style_key(user_preferences),
                "response": dict(response),
                "created_at": time.time(),
            }
        )

    def invalidate(self) -> int:
        count = len(self._entries)
        self._entries.clear()
        return count
