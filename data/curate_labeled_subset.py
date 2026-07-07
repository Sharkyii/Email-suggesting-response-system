"""
Selects a stratified, diverse subset of the real CFPB complaints to become
the LABELED subset of the dataset (real incoming email + an authored
reference reply). Stratifies by (category, issue) so the labeled subset
covers the real spread of sub-problems, not just the most common one.

Prefers medium-length narratives (80-260 words): long enough to contain a
real, specific ask; short enough to hand-author a quality reply for quickly.

Run: python3 data/curate_labeled_subset.py
Writes: data/labeled_candidates.jsonl (~90 rows, no replies yet)
"""
import json
import random
from collections import defaultdict
from pathlib import Path

SEED = 7
PER_CATEGORY = 14
MIN_WORDS, MAX_WORDS = 80, 260

rows = [json.loads(l) for l in open(Path(__file__).parent / "real_complaints_raw.jsonl") if l.strip()]

by_cat = defaultdict(list)
for r in rows:
    if MIN_WORDS <= r["word_count"] <= MAX_WORDS:
        by_cat[r["category"]].append(r)

random.seed(SEED)
selected = []
for cat, items in sorted(by_cat.items()):
    by_issue = defaultdict(list)
    for r in items:
        by_issue[r["issue"]].append(r)
    issues = sorted(by_issue.keys(), key=lambda k: -len(by_issue[k]))
    per_issue_quota = max(1, PER_CATEGORY // max(1, len(issues)))
    picked = []
    for issue in issues:
        pool = by_issue[issue]
        random.shuffle(pool)
        picked.extend(pool[:per_issue_quota])
    random.shuffle(picked)
    picked = picked[:PER_CATEGORY]
    selected.extend(picked)
    print(f"{cat}: {len(picked)} selected (from {len(items)} eligible, {len(issues)} distinct issues)")

out = Path(__file__).parent / "labeled_candidates.jsonl"
out.write_text("\n".join(json.dumps(r) for r in selected) + "\n")
print(f"\nTotal selected: {len(selected)} -> {out}")
