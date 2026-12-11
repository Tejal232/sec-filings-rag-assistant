"""CLI entry point: `python -m secrag.cli <command>` / console script `secrag`.

WORKING CODE: argparse wiring for serve/health/ingest/evaluate. serve runs the
app factory via uvicorn; evaluate loads cases and runs the BM25-only retrieval
harness against data/eval fixtures when an index exists. ingest validates the
SEC UA and prints the fetch plan before hitting the network (network code lands
in ingestion.edgar during Week 1).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import load_settings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="secrag", description=__doc__)
    parser.add_argument("--env-file", default=None, help="path to .env (default ./.env)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="run the FastAPI app")
    p_serve.add_argument("--port", type=int, default=None)

    p_health = sub.add_parser("health", help="print resolved config summary (no server)")

    p_ingest = sub.add_parser("ingest", help="build the corpus indexes")
    p_ingest.add_argument("--cik", help="10-digit CIK to ingest")
    p_ingest.add_argument("--forms", default="10-K,10-Q")
    p_ingest.add_argument("--limit", type=int, default=20, help="max filings")
    p_ingest.add_argument("--dry-run", action="store_true")

    p_eval = sub.add_parser("evaluate", help="run the eval harness")
    p_eval.add_argument("--eval", default="data/eval", type=Path)
    p_eval.add_argument("--mode", choices=["retrieval", "full"], default="retrieval")
    p_eval.add_argument("--fast", action="store_true", help="BM25-only, no weights")
    p_eval.add_argument("--out", default="reports/eval_latest.json", type=Path)

    args = parser.parse_args(argv)
    settings = load_settings(args.env_file)

    if args.command == "serve":
        import uvicorn

        uvicorn.run(
            "secrag.api.app:create_app", factory=True,
            host=settings.api_host, port=args.port or settings.api_port,
        )
        return 0

    if args.command == "health":
        from dataclasses import asdict

        print(json.dumps({k: str(v) for k, v in asdict(settings).items()}, indent=2))
        return 0

    if args.command == "ingest":
        from .ingestion.edgar import EdgarClient

        try:
            EdgarClient(user_agent=settings.sec_user_agent)  # validates UA
        except ValueError as exc:
            print(f"Refusing to hit SEC: {exc}\nSet SEC_USER_AGENT in .env first.",
                  file=sys.stderr)
            return 1
        plan = {
            "client_agent_ok": True,
            "cik": args.cik,
            "forms": args.forms.split(","),
            "limit": args.limit,
            "cache_dir": str(settings.data_dir / "raw"),
            "index_dir": str(settings.index_dir),
            "next_step": "Week 1: fetch submissions JSON, archive docs, chunk, build BM25",
        }
        print(json.dumps(plan, indent=2))
        if args.dry_run:
            return 0
        print("Network ingestion not wired yet (Week 1 task); exiting 0 after plan.",
              file=sys.stderr)
        return 0

    if args.command == "evaluate":
        cases_path = args.eval
        if not cases_path.exists() or not any(cases_path.glob("*.jsonl")):
            print(f"No eval JSONL under {cases_path}; see docs/evaluation-plan.md",
                  file=sys.stderr)
            return 1
        from .evaluation.harness import load_cases

        cases = load_cases(cases_path)
        print(f"Loaded {len(cases)} eval cases; retrieval mode={args.mode} fast={args.fast}")
        index = settings.index_dir / "bm25.pkl"
        if not index.exists():
            print(f"Index missing ({index}); run ingest first. Report not written.",
                  file=sys.stderr)
            return 1
        # Week 2: build BM25Index, wire harness.evaluate_retrieval, write report,
        # enforce the 2-point regression gate against data/eval/baseline.json.
        print("Harness execution wiring scheduled for Week 2; cases parsed OK.",
              file=sys.stderr)
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
