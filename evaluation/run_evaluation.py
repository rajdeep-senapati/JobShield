import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

from evaluation.evaluate_grounding import evaluate_grounding_and_system
from evaluation.evaluate_retrieval import DEFAULT_BENCHMARK_PATH, evaluate_retrieval


DEFAULT_REPORT_PATH = Path(__file__).parent / "reports" / "latest_eval.json"


def run_all_evaluations(
    top_k: int = 2,
    include_dense: bool = False,
    benchmark_path: Path = DEFAULT_BENCHMARK_PATH,
    output_path: Path = DEFAULT_REPORT_PATH,
) -> Dict[str, Any]:
    """Runs retrieval and grounding/system evaluations and writes JSON report."""
    retrieval_results = evaluate_retrieval(
        top_k=top_k,
        benchmark_path=benchmark_path,
        include_dense=include_dense,
    )
    grounding_results = evaluate_grounding_and_system(
        benchmark_path=benchmark_path,
        use_dense=include_dense,
    )

    report = {
        "benchmark_suite": "JobShield 3.0 Evaluation Framework",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark_dataset": str(benchmark_path),
        "configuration": {
            "top_k": top_k,
            "dense_retrieval_enabled": include_dense,
            "dense_model": "sentence-transformers/all-MiniLM-L6-v2" if include_dense else None,
        },
        "notes": {
            "retrieval": "Measured deterministically across benchmark cases with ground-truth relevant chunks.",
            "grounding_and_system": (
                "Measured deterministically via the conditional LangGraph workflow with mocked "
                "LLM/web responses (no paid API or LLM-as-a-judge service required). "
                "Does not represent live LLM quality."
            ),
            "latency": "Measured latencies are hardware- and runtime-dependent (including local CPU and model cache warm-up).",
        },
        "retrieval_metrics": retrieval_results,
        "grounding_and_system_metrics": grounding_results,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run JobShield 3.0 evaluation suite.")
    parser.add_argument("--top-k", type=int, default=2, help="Top-k for retrieval metrics.")
    parser.add_argument(
        "--include-dense",
        action="store_true",
        help="Include sentence-transformer dense retrieval in evaluation.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_REPORT_PATH,
        help="Output path for machine-readable JSON report.",
    )
    args = parser.parse_args()

    report = run_all_evaluations(
        top_k=args.top_k,
        include_dense=args.include_dense,
        output_path=args.output,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
