"""
End-to-end runner: generates a suggested reply for each test-set email via
the RAG generator, scores it with the LLM judge + backstop metrics, and
writes both a per-response report and an aggregate summary.

Usage:
    python3 run_eval.py                 # full test.jsonl (17 examples)
    python3 run_eval.py --n 5           # first 5 only, for a quick smoke test
    python3 run_eval.py --pool          # sample from the unlabeled real pool instead

Outputs:
    reports/results.json   - one entry per email: input, generated reply,
                              retrieved context ids, judge scores, backstop metrics
    reports/summary.json   - mean score per axis, mean ROUGE-L, mean embedding sim
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "generator"))
sys.path.insert(0, str(Path(__file__).parent / "eval"))

from retrieval import Retriever
from generate import ReplyGenerator
from llm_judge import LLMJudge
from metrics import rouge_l, embedding_similarity

DATA_DIR = Path(__file__).parent / "data"
REPORTS_DIR = Path(__file__).parent / "reports"


def load_jsonl(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=None, help="limit number of examples")
    parser.add_argument("--pool", action="store_true", help="sample from unlabeled real pool instead of test.jsonl")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.pool:
        rows = load_jsonl(DATA_DIR / "unlabeled_pool.jsonl")
        random.Random(args.seed).shuffle(rows)
        if args.n:
            rows = rows[: args.n]
    else:
        rows = load_jsonl(DATA_DIR / "test.jsonl")
        if args.n:
            rows = rows[: args.n]

    retriever = Retriever()
    generator = ReplyGenerator(retriever=retriever)
    judge = LLMJudge()

    results = []
    for i, row in enumerate(rows, 1):
        email = row["incoming_email"]
        reference = row.get("reply")

        reply, context = generator.generate(email, k=3, return_context=True)
        judge_scores = judge.score(email, reply, reference_reply=reference)

        entry = {
            "id": row.get("id", f"pool-{i}"),
            "category": row.get("category"),
            "incoming_email": email,
            "generated_reply": reply,
            "retrieved_context_ids": [c["id"] for c in context],
            "judge": judge_scores,
        }

        if reference:
            entry["reference_reply"] = reference
            entry["rouge_l"] = rouge_l(reference, reply)
            entry["embedding_similarity"] = embedding_similarity(reference, reply)

        results.append(entry)
        print(f"[{i}/{len(rows)}] {entry['id']:22s} overall={judge_scores['overall']:.2f}")

    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "results.json").write_text(json.dumps(results, indent=2))

    axes = ["relevance", "groundedness", "completeness", "tone", "actionability", "overall"]
    summary = {
        "n": len(results),
        "mean_judge": {a: round(sum(r["judge"][a] for r in results) / len(results), 3) for a in axes},
    }
    with_ref = [r for r in results if "rouge_l" in r]
    if with_ref:
        summary["n_with_reference"] = len(with_ref)
        summary["mean_rouge_l_f1"] = round(sum(r["rouge_l"]["f1"] for r in with_ref) / len(with_ref), 3)
        summary["mean_embedding_similarity"] = round(
            sum(r["embedding_similarity"] for r in with_ref) / len(with_ref), 3
        )

    (REPORTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== Summary ===")
    print(json.dumps(summary, indent=2))
    print(f"\nFull per-response results -> {REPORTS_DIR / 'results.json'}")


if __name__ == "__main__":
    main()
