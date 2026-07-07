"""
Merges data/labeled_candidates.jsonl (real CFPB emails) with
data/authored_replies.py (our authored reference replies) into the final
labeled dataset, then splits it into:

  - train.jsonl : RAG knowledge base (few-shot / retrieval exemplars)
  - test.jsonl  : holdout used to evaluate the generator honestly

Also writes unlabeled_pool.jsonl: the remaining ~1200 real complaints with
NO authored reply, used to demonstrate the generator + reference-free
LLM-judge evaluation working at scale on genuine, unseen real-world input.

Run: python3 data/build_dataset.py
"""
import json
import random
from collections import defaultdict
from pathlib import Path

from authored_replies import REPLIES

SEED = 42
TEST_FRACTION = 0.25
OUT_DIR = Path(__file__).parent


def main():
    labeled = [json.loads(l) for l in open(OUT_DIR / "labeled_candidates.jsonl") if l.strip()]
    all_real = [json.loads(l) for l in open(OUT_DIR / "real_complaints_raw.jsonl") if l.strip()]

    missing = [r["source_id"] for r in labeled if r["source_id"] not in REPLIES]
    if missing:
        raise SystemExit(f"Missing authored replies for source_ids: {missing}")

    for r in labeled:
        r["reply"] = REPLIES[r["source_id"]]

    random.seed(SEED)
    by_category = defaultdict(list)
    for r in labeled:
        by_category[r["category"]].append(r)

    train, test = [], []
    counter = defaultdict(int)
    for category, items in sorted(by_category.items()):
        items = items[:]
        random.shuffle(items)
        n_test = max(1, round(len(items) * TEST_FRACTION))
        test_items, train_items = items[:n_test], items[n_test:]
        for split_name, split_items, bucket in (("train", train_items, train), ("test", test_items, test)):
            for r in split_items:
                counter[category] += 1
                r_out = dict(r)
                r_out["id"] = f"{category}-{counter[category]:03d}"
                r_out["split"] = split_name
                bucket.append(r_out)

    (OUT_DIR / "train.jsonl").write_text("\n".join(json.dumps(r) for r in train) + "\n")
    (OUT_DIR / "test.jsonl").write_text("\n".join(json.dumps(r) for r in test) + "\n")

    labeled_ids = {r["source_id"] for r in labeled}
    unlabeled = [r for r in all_real if r["source_id"] not in labeled_ids]
    (OUT_DIR / "unlabeled_pool.jsonl").write_text("\n".join(json.dumps(r) for r in unlabeled) + "\n")

    stats = {
        "labeled_total": len(labeled),
        "train": len(train),
        "test": len(test),
        "unlabeled_pool": len(unlabeled),
        "by_category": {
            cat: {
                "train": sum(1 for r in train if r["category"] == cat),
                "test": sum(1 for r in test if r["category"] == cat),
            }
            for cat in sorted(by_category)
        },
    }
    (OUT_DIR / "dataset_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
