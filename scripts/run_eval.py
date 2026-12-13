"""
Phase 1 Evaluation Runner.
Loops through evaluation/golden_dataset.json, calls /api/v1/agent/query (or EvaluationService),
and reports Faithfulness, Context Precision, Answer Relevance, and ACL Compliance.
"""

import argparse
import json
import sys
from pathlib import Path

import httpx

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.config import settings
from app.dependencies import get_evaluation_service


def run_via_http(base_url: str, dataset_path: str, limit: int | None = None) -> None:
    path = Path(dataset_path)
    items = json.loads(path.read_text(encoding="utf-8"))
    if limit:
        items = items[:limit]

    eval_service = get_evaluation_service()
    results = []

    with httpx.Client(timeout=60.0) as client:
        for item in items:
            resp = client.post(
                f"{base_url.rstrip('/')}/api/v1/agent/query",
                json={
                    "query": item["query"],
                    "user_id": "eval-cli",
                    "user_roles": item.get("user_roles", []),
                    "top_k": settings.default_top_k,
                },
            )
            resp.raise_for_status()
            data = resp.json()

            citations = data.get("citations") or []
            matched_entities = list(
                {
                    e
                    for ev in (data.get("graph_evidence") or [])
                    for e in ev.get("matched_entities", [])
                }
            )
            doc_recall = eval_service._compute_recall(item.get("expected_documents", []), citations)
            ent_recall = eval_service._compute_recall(item.get("expected_entities", []), matched_entities)
            acl_ok = True if item.get("should_have_access", True) else (len(citations) == 0 and len(matched_entities) == 0)

            print(
                f"[{item['id']}] ACL={'OK' if acl_ok else 'FAIL'} | "
                f"DocRecall={doc_recall:.2f} | EntRecall={ent_recall:.2f} | "
                f"Answer={str(data.get('answer', ''))[:90]}..."
            )
            results.append(
                {
                    "id": item["id"],
                    "acl_compliant": acl_ok,
                    "document_recall": doc_recall,
                    "entity_recall": ent_recall,
                    "answer": data.get("answer"),
                }
            )

    print(f"\nCompleted HTTP evaluation of {len(results)} cases.")


def run_via_service(dataset_path: str, use_llm_judge: bool, limit: int | None = None) -> None:
    service = get_evaluation_service()
    summary = service.evaluate_dataset(
        dataset_path=dataset_path,
        use_llm_judge=use_llm_judge,
        limit=limit,
    )
    print(json.dumps(summary.model_dump(), indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GraphRAG Golden Dataset Evaluation")
    parser.add_argument("--dataset", default=settings.golden_dataset_path, help="Path to golden_dataset.json")
    parser.add_argument("--mode", choices=["service", "http"], default="service", help="Run via in-process service or HTTP API")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="FastAPI server base URL for http mode")
    parser.add_argument("--no-llm-judge", action="store_true", help="Use deterministic heuristic judge instead of OpenRouter LLM")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of dataset cases")
    args = parser.parse_args()

    if args.mode == "http":
        run_via_http(args.base_url, args.dataset, args.limit)
    else:
        run_via_service(args.dataset, use_llm_judge=not args.no_llm_judge, limit=args.limit)


if __name__ == "__main__":
    main()
