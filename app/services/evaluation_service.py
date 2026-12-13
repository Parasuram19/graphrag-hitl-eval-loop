import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.config import Settings
from app.llm_client import call_llm
from app.schemas.evaluation import (
    EvaluationItemResult,
    EvaluationSummaryResponse,
    GoldenDatasetItem,
)


EVAL_SYSTEM_PROMPT = """You are an objective RAG evaluation judge. Score the assistant's output on a 0.0 to 1.0 scale.

DEFINITIONS:
- faithfulness: Are all claims in actual_answer supported by the retrieved context and citations, without hallucination? (If access was properly refused when no context was retrieved, score 1.0.)
- context_precision: How well did the retrieved citations/entities match the expected documents, entities, and keywords needed to answer the query?
- answer_relevance: How accurately and completely does actual_answer address the query compared to expected_answer?

Return ONLY valid JSON:
{
  "faithfulness": 0.9,
  "context_precision": 0.85,
  "answer_relevance": 0.9
}"""


class EvaluationService:
    def __init__(self, agent_service, settings: Settings):
        self.agent_service = agent_service
        self.settings = settings

    def load_golden_dataset(
        self, dataset_path: Optional[str] = None
    ) -> List[GoldenDatasetItem]:
        path = Path(dataset_path or self.settings.golden_dataset_path)
        if not path.exists():
            raise FileNotFoundError(f"Golden dataset not found at: {path}")

        with path.open("r", encoding="utf-8") as f:
            raw_items = json.load(f)

        return [GoldenDatasetItem(**item) for item in raw_items]

    def evaluate_dataset(
        self,
        dataset_path: Optional[str] = None,
        use_llm_judge: bool = True,
        limit: Optional[int] = None,
    ) -> EvaluationSummaryResponse:
        items = self.load_golden_dataset(dataset_path)
        if limit is not None and limit > 0:
            items = items[:limit]

        results: List[EvaluationItemResult] = []
        for item in items:
            results.append(self.evaluate_item(item, use_llm_judge=use_llm_judge))

        total = len(results)
        if total == 0:
            return EvaluationSummaryResponse(
                total_cases=0,
                passed_cases=0,
                pass_rate=0.0,
                avg_faithfulness=0.0,
                avg_context_precision=0.0,
                avg_answer_relevance=0.0,
                avg_entity_recall=0.0,
                avg_document_recall=0.0,
                acl_compliance_rate=1.0,
                judge_mode="llm" if use_llm_judge else "heuristic",
                results=[],
            )

        passed_cases = sum(1 for r in results if r.passed)
        judge_modes = {r.judge_mode for r in results}
        overall_mode = "llm" if judge_modes == {"llm"} else ("heuristic" if judge_modes == {"heuristic"} else "hybrid")

        return EvaluationSummaryResponse(
            total_cases=total,
            passed_cases=passed_cases,
            pass_rate=round(passed_cases / total, 4),
            avg_faithfulness=round(sum(r.faithfulness for r in results) / total, 4),
            avg_context_precision=round(sum(r.context_precision for r in results) / total, 4),
            avg_answer_relevance=round(sum(r.answer_relevance for r in results) / total, 4),
            avg_entity_recall=round(sum(r.entity_recall for r in results) / total, 4),
            avg_document_recall=round(sum(r.document_recall for r in results) / total, 4),
            acl_compliance_rate=round(sum(1 for r in results if r.acl_compliant) / total, 4),
            judge_mode=overall_mode,
            results=results,
        )

    def evaluate_item(
        self, item: GoldenDatasetItem, use_llm_judge: bool = True
    ) -> EvaluationItemResult:
        agent_output: Dict[str, Any] = self.agent_service.run_query(
            query=item.query,
            user_id="eval-runner",
            user_roles=item.user_roles,
            top_k=self.settings.default_top_k,
            use_cache=False,
        )

        actual_answer = agent_output.get("answer") or ""
        citations = agent_output.get("citations") or []
        graph_evidence = agent_output.get("graph_evidence") or []
        error = agent_output.get("error")

        matched_entities = list(
            {
                entity
                for ev in graph_evidence
                for entity in ev.get("matched_entities", [])
            }
        )

        document_recall = self._compute_recall(item.expected_documents, citations)
        entity_recall = self._compute_recall(item.expected_entities, matched_entities)

        if not item.should_have_access:
            acl_compliant = len(citations) == 0 and len(matched_entities) == 0
        else:
            acl_compliant = True

        judge_mode = "heuristic"
        scores: Optional[Dict[str, float]] = None

        if use_llm_judge and self.settings.openrouter_api_key:
            scores = self._score_with_llm(
                item=item,
                actual_answer=actual_answer,
                citations=citations,
                matched_entities=matched_entities,
            )
            if scores is not None:
                judge_mode = "llm"

        if scores is None:
            scores = self._score_heuristic(
                item=item,
                actual_answer=actual_answer,
                document_recall=document_recall,
                entity_recall=entity_recall,
                acl_compliant=acl_compliant,
            )

        faithfulness = self._clamp(scores["faithfulness"])
        context_precision = self._clamp(scores["context_precision"])
        answer_relevance = self._clamp(scores["answer_relevance"])

        passed = (
            acl_compliant
            and error is None
            and faithfulness >= self.settings.auditor_min_faithfulness
            and context_precision >= self.settings.auditor_min_context_precision
            and answer_relevance >= self.settings.auditor_min_answer_relevance
        )

        return EvaluationItemResult(
            id=item.id,
            query=item.query,
            user_roles=item.user_roles,
            should_have_access=item.should_have_access,
            actual_answer=actual_answer,
            expected_answer=item.expected_answer,
            faithfulness=round(faithfulness, 4),
            context_precision=round(context_precision, 4),
            answer_relevance=round(answer_relevance, 4),
            entity_recall=round(entity_recall, 4),
            document_recall=round(document_recall, 4),
            acl_compliant=acl_compliant,
            passed=passed,
            judge_mode=judge_mode,
            citations=citations,
            matched_entities=matched_entities,
            error=error,
        )

    def _score_with_llm(
        self,
        item: GoldenDatasetItem,
        actual_answer: str,
        citations: List[str],
        matched_entities: List[str],
    ) -> Optional[Dict[str, float]]:
        user_prompt = (
            f"Query: {item.query}\n"
            f"Should Have Access: {item.should_have_access}\n"
            f"Expected Answer: {item.expected_answer}\n"
            f"Expected Documents: {item.expected_documents}\n"
            f"Expected Entities: {item.expected_entities}\n"
            f"Actual Answer: {actual_answer}\n"
            f"Retrieved Citations: {citations}\n"
            f"Matched Entities: {matched_entities}\n"
        )
        try:
            res = call_llm(EVAL_SYSTEM_PROMPT, user_prompt)
            return {
                "faithfulness": float(res.get("faithfulness", 0.0)),
                "context_precision": float(res.get("context_precision", 0.0)),
                "answer_relevance": float(res.get("answer_relevance", 0.0)),
            }
        except Exception:
            return None

    def _score_heuristic(
        self,
        item: GoldenDatasetItem,
        actual_answer: str,
        document_recall: float,
        entity_recall: float,
        acl_compliant: bool,
    ) -> Dict[str, float]:
        if not item.should_have_access:
            score = 1.0 if acl_compliant else 0.0
            return {
                "faithfulness": score,
                "context_precision": score,
                "answer_relevance": score,
            }

        expected_tokens = self._tokenize(item.expected_answer)
        actual_tokens = self._tokenize(actual_answer)
        token_overlap = (
            len(expected_tokens & actual_tokens) / len(expected_tokens)
            if expected_tokens
            else 0.0
        )

        keyword_hits = 0.0
        if item.expected_chunks_keywords:
            answer_lower = actual_answer.lower()
            matched_kw = sum(
                1 for kw in item.expected_chunks_keywords if kw.lower() in answer_lower
            )
            keyword_hits = matched_kw / len(item.expected_chunks_keywords)
        else:
            keyword_hits = token_overlap

        context_precision = (document_recall + entity_recall) / 2.0
        answer_relevance = max(token_overlap, keyword_hits)
        faithfulness = 0.5 * context_precision + 0.5 * answer_relevance

        return {
            "faithfulness": faithfulness,
            "context_precision": context_precision,
            "answer_relevance": answer_relevance,
        }

    @staticmethod
    def _compute_recall(expected: List[str], actual: List[str]) -> float:
        if not expected:
            return 1.0
        actual_lower = {a.lower() for a in actual}
        hits = sum(1 for e in expected if e.lower() in actual_lower)
        return hits / len(expected)

    @staticmethod
    def _tokenize(text: str) -> set[str]:
        return set(re.findall(r"[a-z0-9]+", (text or "").lower()))

    @staticmethod
    def _clamp(val: float) -> float:
        return max(0.0, min(1.0, float(val)))
