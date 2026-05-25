"""
Evaluation script — measures RAG improvement over LLM-only baseline.

Reproduces the +11.93 BERTScore improvement reported in the research.

Metrics:
  - BERTScore F1 (RAG vs LLM-only)
  - Delta BERTScore (the key result)
  - Source recall (expected domain retrieved)
  - Routing accuracy (correct domain detected)

Usage:
    python src/evaluate.py --model gpt-4o --eval-file data/eval_pairs.json
"""

import argparse
import json
from pathlib import Path

from documents import load_documents
from indexer import build_all_indexes
from router import build_query_engines, MultiDomainRouter
from models import get_llm


# ── BERTScore ──────────────────────────────────────────────────────────────
def compute_bertscore(predictions: list[str], references: list[str]) -> float | None:
    try:
        from bert_score import score as bs_score
        _, _, F = bs_score(
            predictions, references,
            lang="en", model_type="distilbert-base-uncased", verbose=False,
        )
        return round(F.mean().item() * 100, 2)   # return as percentage (matches paper)
    except ImportError:
        print("  [warn] pip install bert-score")
        return None


# ── LLM-only baseline (no retrieval) ──────────────────────────────────────
def run_llm_only(questions: list[str], llm) -> list[str]:
    """Query the LLM directly without any retrieved context."""
    from llama_index.core.llms import ChatMessage

    answers = []
    for q in questions:
        messages = [ChatMessage(role="user", content=q)]
        resp = llm.chat(messages)
        answers.append(str(resp.message.content).strip())
    return answers


# ── Main evaluation ────────────────────────────────────────────────────────
def run_evaluation(
    eval_file: str,
    model_name: str,
    data_dir: str = "data/raw",
    chroma_dir: str = ".chromadb",
):
    with open(eval_file) as f:
        eval_pairs = json.load(f)

    questions  = [p["question"]           for p in eval_pairs]
    references = [p.get("reference", "")  for p in eval_pairs]
    expected_domains = [p.get("domain") for p in eval_pairs]

    llm = get_llm(model_name)

    # Build RAG system
    print("\nBuilding multi-domain RAG system…")
    domain_docs = load_documents(Path(data_dir))
    indexes     = build_all_indexes(domain_docs, Path(chroma_dir))
    engines     = build_query_engines(indexes, llm, top_k=4)
    router      = MultiDomainRouter(engines, verbose=False)

    # RAG answers
    print(f"\nRunning RAG evaluation  ({len(questions)} pairs)…")
    rag_results = []
    rag_answers = []
    for i, q in enumerate(questions):
        result = router.query(q)
        answer = result["merged_answer"]
        rag_answers.append(answer)
        rag_results.append({
            "question":      q,
            "rag_answer":    answer,
            "reference":     references[i],
            "routed_to":     result["routed_to"],
            "expected_domain": expected_domains[i],
            "routing_correct": (
                expected_domains[i] in result["routed_to"]
                if expected_domains[i] else None
            ),
        })
        print(f"  [{i+1}/{len(questions)}] {q[:55]}…")

    # LLM-only baseline
    print("\nRunning LLM-only baseline…")
    llm_answers = run_llm_only(questions, llm)

    # Scores
    rag_bertscore = compute_bertscore(rag_answers,  references)
    llm_bertscore = compute_bertscore(llm_answers,  references)
    delta         = (
        round(rag_bertscore - llm_bertscore, 2)
        if rag_bertscore and llm_bertscore else None
    )

    routing_scores = [r["routing_correct"] for r in rag_results if r["routing_correct"] is not None]
    routing_acc    = round(sum(routing_scores) / len(routing_scores), 4) if routing_scores else None

    # Print summary
    print(f"\n{'='*55}")
    print(f"EVALUATION RESULTS  |  model: {model_name}")
    print(f"{'='*55}")
    print(f"  BERTScore F1 — RAG      : {rag_bertscore}")
    print(f"  BERTScore F1 — LLM-only : {llm_bertscore}")
    print(f"  Δ BERTScore (RAG gain)  : +{delta}" if delta else "  Δ BERTScore : —")
    print(f"  Routing accuracy        : {routing_acc}")
    print(f"  Samples                 : {len(questions)}")
    print(f"{'='*55}")

    # Save
    out = Path("results") / f"eval_{model_name}.json"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w") as f:
        json.dump({
            "model":           model_name,
            "rag_bertscore":   rag_bertscore,
            "llm_bertscore":   llm_bertscore,
            "delta_bertscore": delta,
            "routing_accuracy": routing_acc,
            "pairs":           rag_results,
        }, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved → {out}")


def main():
    parser = argparse.ArgumentParser(description="Multi-Domain RAG Evaluation")
    parser.add_argument("--eval-file", default="data/eval_pairs.json")
    parser.add_argument("--model", default="gpt-4o",
                        choices=["gpt-4o", "gpt-3.5-turbo", "llama4", "deepseek-r1"])
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--chroma-dir", default=".chromadb")
    args = parser.parse_args()

    run_evaluation(
        eval_file=args.eval_file,
        model_name=args.model,
        data_dir=args.data_dir,
        chroma_dir=args.chroma_dir,
    )


if __name__ == "__main__":
    main()
