"""
Phase 2 Nightly Auditor Cron Script.
Evaluates the Golden Dataset, clusters negative feedback in Neo4j,
and generates (:Issue) nodes with LLM-proposed Cypher patches awaiting admin approval.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.dependencies import get_auditor_service
from app.schemas.auditor import AuditorRunRequest


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Nightly GraphRAG Auditor")
    parser.add_argument("--dataset", default=None, help="Optional golden dataset path override")
    parser.add_argument("--no-llm-judge", action="store_true", help="Disable OpenRouter LLM judge")
    parser.add_argument("--no-propose", action="store_true", help="Do not auto-create remediation issues")
    parser.add_argument("--limit", type=int, default=None, help="Limit golden dataset cases")
    args = parser.parse_args()

    auditor = get_auditor_service()
    result = auditor.run_audit(
        AuditorRunRequest(
            dataset_path=args.dataset,
            use_llm_judge=not args.no_llm_judge,
            auto_propose_fixes=not args.no_propose,
            limit=args.limit,
        )
    )
    print(json.dumps(result.model_dump(), indent=2))


if __name__ == "__main__":
    main()
