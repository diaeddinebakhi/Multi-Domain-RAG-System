"""
Multi-Domain RAG System — main entrypoint.

Usage:
    # First run: scrape + index + chat
    python src/main.py --setup --model gpt-4o

    # Subsequent runs: load existing index + chat
    python src/main.py --model gpt-4o

    # Single query
    python src/main.py --query "Which Toyota under $25,000 has low mileage?" --model gpt-4o

    # Use synthetic data (no scraping needed)
    python src/main.py --synthetic --model gpt-4o
"""

import argparse
import sys
from pathlib import Path

from scraper import generate_synthetic_data
from documents import load_documents
from indexer import build_all_indexes
from router import build_query_engines, MultiDomainRouter
from models import get_llm


def _print_result(result: dict) -> None:
    print(f"\nAgent: {result['merged_answer']}")

    if len(result["routed_to"]) > 0:
        print(f"\n  🔀 Routed to: {', '.join(result['routed_to'])}")

    for domain, resp in result["responses"].items():
        sources = resp.get("sources", [])
        if sources:
            print(f"\n  📄 Sources [{domain}]:")
            seen = set()
            for s in sources:
                label = f"{s['title']}  ({s['source']})"
                if label not in seen:
                    score = f"  — score: {s['score']}" if s["score"] else ""
                    print(f"    • {label}{score}")
                    seen.add(label)


def run_interactive(router: MultiDomainRouter, model_name: str):
    print(f"\n{'='*60}")
    print(f"  Multi-Domain RAG  |  model: {model_name}")
    print(f"  Domains: automotive (Autotrader) · electronics (BestBuy)")
    print(f"  Type 'exit' to quit")
    print(f"{'='*60}\n")

    while True:
        try:
            query = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if not query:
            continue
        if query.lower() == "exit":
            print("Goodbye.")
            break

        result = router.query(query)
        _print_result(result)
        print()


def main():
    parser = argparse.ArgumentParser(description="Multi-Domain RAG System")
    parser.add_argument("--model", default="gpt-4o",
                        choices=["gpt-4o", "gpt-3.5-turbo", "llama4", "deepseek-r1"])
    parser.add_argument("--query", default=None, help="Single query (non-interactive)")
    parser.add_argument("--setup", action="store_true", help="Scrape + index before chat")
    parser.add_argument("--synthetic", action="store_true",
                        help="Use synthetic data instead of live scraping")
    parser.add_argument("--data-dir",   default="data/raw")
    parser.add_argument("--chroma-dir", default=".chromadb")
    parser.add_argument("--top-k", type=int, default=4)
    args = parser.parse_args()

    data_dir   = Path(args.data_dir)
    chroma_dir = Path(args.chroma_dir)

    # Setup: generate / scrape data
    if args.synthetic or args.setup:
        if args.synthetic:
            print("Generating synthetic data…")
            generate_synthetic_data(data_dir)
        else:
            from scraper import AutotraderScraper, BestBuyScraper
            for Scraper in [AutotraderScraper, BestBuyScraper]:
                Scraper(data_dir).scrape(max_pages=3)

    # Load documents
    if not any(data_dir.iterdir() if data_dir.exists() else []):
        print("No data found. Run with --synthetic or --setup first.")
        sys.exit(1)

    domain_docs = load_documents(data_dir)
    if not domain_docs:
        print("No documents loaded. Check data directory.")
        sys.exit(1)

    # Build indexes
    llm     = get_llm(args.model)
    indexes = build_all_indexes(domain_docs, chroma_dir)
    engines = build_query_engines(indexes, llm, top_k=args.top_k)
    router  = MultiDomainRouter(engines, verbose=True)

    if args.query:
        result = router.query(args.query)
        _print_result(result)
    else:
        run_interactive(router, args.model)


if __name__ == "__main__":
    main()
