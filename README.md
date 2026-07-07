# Hiver AI Reply Suggestion System

A RAG-grounded system that drafts suggested replies to customer support
emails, plus an evaluation harness that measures whether those suggestions
are actually good — not just plausible-looking.

**Live demo:** https://huggingface.co/spaces/Shark26/hiver-email-reply-suggester

## Approach

**Retrieval-augmented generation, not fine-tuning.** For each incoming
email, the system embeds it, retrieves the most similar past (email, reply)
pairs from a small labeled knowledge base, and asks Claude to draft a reply
in that same voice/format, grounded in the specific facts of the new email
(amounts, dates, account numbers) rather than a generic template.

Fine-tuning was rejected for three reasons: the labeled dataset is small
(53 training examples — nowhere near enough to fine-tune reliably), a shared
inbox's resolved-ticket history changes constantly and a RAG index can absorb
new examples instantly with no retraining, and RAG is inspectable — for any
suggestion, you can show *which* past tickets it was grounded in, which
matters for agent trust.

Retrieval is brute-force cosine similarity over `bge-small-en-v1.5`
embeddings (`generator/embeddings.py`, `generator/retrieval.py`), not a
vector database. At 53 training examples, an ANN index (Chroma/FAISS/etc.)
adds a dependency and a failure mode for zero speed benefit over a single
NumPy matrix multiply — it only earns its complexity at tens of thousands of
vectors. Swapping in FAISS later is a ~20-line change since embeddings are
already computed behind the same interface a vector DB would need.

Generation and judging both use **Claude Haiku 4.5** (`claude-haiku-4-5-20251001`)
— fast and inexpensive, which matters because every reply generation and every
judge call is a live API request repeated per email in the eval loop.

## Dataset provenance

The dataset is real consumer complaint narratives from the [CFPB Consumer
Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/)
public API (no auth required) — real, first-person, unedited text written by
real people about real billing/account/credit/loan problems, functionally
the same kind of message that lands in a company's support/billing@ shared
inbox, just routed through a financial regulator instead. CFPB already
redacts PII in the narrative text (replaced with `XXXX`), so no further
scrubbing was needed.

Pipeline (`data/`):

1. **`fetch_real_emails.py`** — pulls ~1200 real narratives across 6 CFPB
   product categories, mapped onto shared-inbox-style categories mirroring
   what Hiver customers actually handle:

   | CFPB product | Mapped category |
   |---|---|
   | Credit card | `billing` |
   | Debt collection | `collections` |
   | Checking or savings account | `account_access` |
   | Credit reporting or other personal consumer reports | `credit_reporting` |
   | Mortgage / Student loan / Vehicle loan or lease | `loan_servicing` |
   | Money transfer, virtual currency, or money service | `money_transfer` |

2. **`curate_labeled_subset.py`** — selects a stratified 70-example subset
   (by category × issue, so the labeled set covers the real spread of
   sub-problems rather than just the most common one), preferring
   medium-length narratives (80–260 words: long enough to contain a real,
   specific ask; short enough to hand-author a quality reply for quickly).

3. **`authored_replies.py`** — a hand-authored reference reply for each of
   the 70 curated real complaints, written the way a human agent would
   actually resolve that specific issue (not a template).

4. **`build_dataset.py`** — merges curated complaints + authored replies into
   the final split:

   | | count |
   |---|---|
   | `train.jsonl` (RAG knowledge base) | 53 |
   | `test.jsonl` (held out, labeled) | 17 |
   | `unlabeled_pool.jsonl` (real, unlabeled) | 1204 |

   Splits and per-category breakdown are in `data/dataset_stats.json`.

## Evaluation system

**The core problem with exact-match metrics**: a suggested reply can be
worded completely differently from any one reference reply and still be
equally (or more) correct. So the *primary* accuracy signal is an
**LLM-judge rubric** (`eval/llm_judge.py`), not string similarity.

### LLM-judge rubric

Five axes, each scored 1–5, reference-free by default (works on any real
email, labeled or not — most of the 1204-email real pool has no authored
reference):

- **relevance** — does it directly address what the customer actually asked?
- **groundedness** — does it avoid inventing facts/figures not in the email
  (a hallucinated refund amount is worse than a vaguer but honest reply)?
- **completeness** — does it address every distinct ask, not just the first?
- **tone** — professional and appropriately empathetic given the customer's
  apparent frustration?
- **actionability** — does it end with a concrete next step, rather than a
  vague "we'll look into it"?

`overall` is the unweighted mean of the five. A simple mean was chosen over
a weighted average deliberately: a reply that nails tone but invents a
dollar figure, or nails facts but ignores half the email, should not score
well overall, and averaging keeps any single failure visible rather than
letting strong axes fully compensate for a weak one.

If a reference reply is available, it's passed to the judge as one
additional data point ("here's how this was actually resolved") — not a
target to match. The generated reply is still scored on its own merits.

### Backstop metrics

`eval/metrics.py` also computes **ROUGE-L F1** and **embedding cosine
similarity** against the reference reply, when one exists. These are cheap,
deterministic signals reported alongside the judge score — not treated as
the primary correctness measure, and the validation suite below
demonstrates empirically why: a generic, low-value reply can share enough
vocabulary/topic with the reference to score fine on ROUGE while still
failing the judge rubric outright.

### Validation suite — does the judge actually measure quality?

`eval/validation_suite.py` is the answer to "how do you know your metric
means anything?" For 5 real test-set emails, it scores the *actual authored
reply* against four deliberately broken variants: **generic** (a template
non-answer), **wrong_facts** (invents/contradicts a specific figure),
**incomplete** (drops part of a multi-part request), and **rude**
(dismissive tone). If the judge tracks real quality, the real reply should
outscore every broken variant on every case.

**Result: 20/20** — the real reply scored strictly higher than every broken
variant, across all 5 cases (`eval/validation_results.json`).

## Results (full 17-example held-out test set, Haiku 4.5)

```
relevance:      3.71 / 5
groundedness:   2.94 / 5
completeness:   2.77 / 5
tone:           4.82 / 5
actionability:  2.59 / 5
overall:        3.37 / 5

ROUGE-L F1 (vs. reference):        0.253
Embedding similarity (vs. ref):    0.881
```

(`reports/results.json` has the full per-response breakdown — generated
reply, retrieved context IDs, and judge rationale for each of the 17 test
emails; `reports/summary.json` has the aggregate.)

Tone is consistently strong; groundedness, completeness, and actionability
are the weakest axes — the model sometimes speaks generically instead of
committing to a concrete next step, or answers part of a multi-part
complaint. This is exactly the kind of finding the rubric is designed to
surface, since a single "looks fine" pass/fail check would have missed it.

## Repo layout

```
data/            CFPB fetch -> curate -> author replies -> build final splits
generator/       embeddings, brute-force retrieval, RAG reply generator
eval/            LLM-judge rubric, ROUGE-L/embedding backstop metrics, validation suite
run_eval.py      orchestrates generate+score over test.jsonl (or the unlabeled pool), writes reports/
app.py           Gradio demo — pick or paste an email, see the reply + retrieved context + judge scores
reports/         results.json (per-response) + summary.json (aggregate), produced by run_eval.py
```

## Running it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
echo "ANTHROPIC_API_KEY=sk-..." > .env
```

`.env` is read automatically by every script here (`generate.py`, `llm_judge.py`,
`run_eval.py`, `app.py`) via `os.environ["ANTHROPIC_API_KEY"]` and is
git-ignored, so it never gets committed. If you're running commands
directly instead of relying on the scripts picking it up, export it into
your shell first:

```bash
set -a && source .env && set +a
```

**On the hosted demo** (Hugging Face Spaces), there is no `.env` file at
all — the key is stored as an encrypted **Space secret** instead (Settings →
Variables and secrets on the Space page, or via
`huggingface_hub.HfApi().add_space_secret(repo_id, "ANTHROPIC_API_KEY", value)`).
Spaces injects secrets as environment variables into the running container,
so the same `os.environ["ANTHROPIC_API_KEY"]` code path picks it up with no
code changes — only committed files are ever pushed to the Space, the key
itself never enters git history.

Rebuild the dataset from scratch (optional — `data/*.jsonl` is already committed):

```bash
python3 data/fetch_real_emails.py
python3 data/curate_labeled_subset.py
python3 data/build_dataset.py
```

Run the full evaluation over the 17-example held-out test set:

```bash
python3 run_eval.py            # full test set
python3 run_eval.py --n 3      # quick smoke test, first 3 examples
python3 run_eval.py --pool --n 10   # sample from the 1204-email unlabeled real pool
```

Sanity-check that the judge itself is measuring quality:

```bash
python3 eval/validation_suite.py
```

Launch the interactive demo:

```bash
python3 app.py
```
Then open the printed local URL. Pick a sample test-set email from the
dropdown (or paste your own) to see the suggested reply, the past emails it
was grounded in, and the live judge scores.

## Deployment

The live demo above runs on a Hugging Face Space (`Shark26/hiver-email-reply-suggester`,
free CPU tier). It's a separate, minimal deploy of just the runtime files
(`app.py`, `requirements.txt`, `generator/`, `eval/llm_judge.py` +
`eval/metrics.py`, and `data/train.jsonl` + `data/test.jsonl` — the RAG
knowledge base and the dropdown's sample emails). The dataset-build scripts,
validation suite, and eval reports stay in this GitHub repo only, since the
Space only needs to serve the app.

## AI tool usage disclosure

Built with Claude Code (Anthropic). Claude wrote the dataset pipeline, RAG
generator, evaluation system (judge rubric, backstop metrics, validation
suite), orchestration script, and Gradio demo, and authored the 70 reference
replies for the curated CFPB complaints, under direction and review at each
stage. Generation and judging at runtime use the Claude API
(`claude-haiku-4-5-20251001`).
