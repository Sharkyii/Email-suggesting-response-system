# Hiver AI Reply Suggestion System

This is a system that drafts suggested replies to customer support emails,
plus (the part I actually spent most of my time on) an evaluation harness
that tries to answer the harder question: are these suggestions *actually*
good, or do they just look plausible?

**Live demo:** https://huggingface.co/spaces/Shark26/hiver-email-reply-suggester

## Approach

I went with retrieval-augmented generation instead of fine-tuning. For each
incoming email, the system embeds it, pulls the most similar past
(email, reply) pairs out of a small labeled knowledge base, and hands those
to Claude as few-shot examples so it drafts a reply in the same voice and
format — grounded in the actual facts of the new email (amounts, dates,
account numbers) instead of a generic template.

Fine-tuning didn't make sense here for a few reasons. 53 training examples
is nowhere near enough to fine-tune anything reliably. A shared inbox's
resolved-ticket history also isn't static — new tickets get resolved every
day, and a RAG index absorbs those instantly with no retraining, whereas a
fine-tuned model would go stale. And RAG is inspectable: for any suggestion
you can point at exactly which past tickets it was grounded in, which
matters a lot if you want an agent to actually trust the suggestion instead
of treating it as a black box.

For retrieval itself I used plain brute-force cosine similarity over
`bge-small-en-v1.5` embeddings (`generator/embeddings.py`,
`generator/retrieval.py`) rather than reaching for a vector database. I did
try to set up Chroma first, but honestly, at 53 training examples a vector
DB is solving a problem I don't have — it's a dependency and a failure mode
in exchange for zero speed benefit over a single NumPy matrix multiply. That
trade flips once you're at tens of thousands of vectors, not before. If this
ever needs to scale that far, swapping in FAISS is maybe a 20-line change,
since the embedding step is already isolated behind the same interface a
vector DB would sit behind.

Generation and judging both run on **Claude Haiku 4.5**
(`claude-haiku-4-5-20251001`). It's fast and cheap, which matters here
because both a reply generation call and a judge call happen for every
single email in the eval loop — that adds up quickly on a bigger model.

## Where the dataset comes from

I didn't want to hand-write fake support emails — synthetic data tends to
be too clean and doesn't stress-test anything. So instead the incoming
emails are real consumer complaint narratives pulled from the [CFPB
Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/)
public API (no auth needed). These are real, first-person, unedited
complaints about real billing/account/credit/loan problems — functionally
the same kind of message that lands in a company's support@ or billing@
inbox, just routed through a financial regulator instead of straight to the
company. CFPB already redacts PII in the narrative (replaced with `XXXX`),
so there was no extra scrubbing needed on my end.

The pipeline, in `data/`, has four steps:

1. **`fetch_real_emails.py`** pulls ~1200 real narratives across 6 CFPB
   product categories. I mapped those onto categories that mirror what a
   Hiver customer's shared inbox would actually see:

   | CFPB product | Mapped category |
   |---|---|
   | Credit card | `billing` |
   | Debt collection | `collections` |
   | Checking or savings account | `account_access` |
   | Credit reporting or other personal consumer reports | `credit_reporting` |
   | Mortgage / Student loan / Vehicle loan or lease | `loan_servicing` |
   | Money transfer, virtual currency, or money service | `money_transfer` |

2. **`curate_labeled_subset.py`** picks a stratified 70-example subset —
   stratified by category *and* issue, so the labeled set covers the real
   spread of sub-problems instead of just whatever's most common. I biased
   toward medium-length narratives (80–260 words): long enough to contain a
   real, specific ask, short enough that I could hand-author a decent reply
   for each one without it taking forever.

3. **`authored_replies.py`** is where I wrote a reference reply for each of
   those 70 real complaints, the way I'd actually want a human agent to
   resolve that specific issue — not a canned template.

4. **`build_dataset.py`** merges the curated complaints with my authored
   replies into the final split:

   | | count |
   |---|---|
   | `train.jsonl` (the RAG knowledge base) | 53 |
   | `test.jsonl` (held out, labeled) | 17 |
   | `unlabeled_pool.jsonl` (real, unlabeled) | 1204 |

   Full per-category breakdown is in `data/dataset_stats.json`.

## How I evaluated it

The thing I kept coming back to: exact-match metrics are the wrong bar for
a generated reply. Two replies can be worded completely differently and
both be equally correct, so scoring against a single reference string
punishes good answers for not sounding like *my* answer. That's why the
primary signal here is an **LLM-judge rubric** (`eval/llm_judge.py`), not
string similarity.

### The rubric

Five axes, each scored 1–5, and it's reference-free by default (it needs to
work on any real email, labeled or not — most of the 1204-email pool has no
authored reference to compare against):

- **relevance** — does it actually address what the customer asked?
- **groundedness** — does it avoid inventing facts or figures that aren't in
  the email? (A hallucinated refund amount is worse than a vaguer but
  honest answer.)
- **completeness** — does it cover every distinct ask, not just the first
  one in a multi-part email?
- **tone** — professional, and empathetic in proportion to how frustrated
  the customer sounds?
- **actionability** — does it end with a concrete next step, instead of a
  vague "we'll look into it"?

`overall` is just the plain mean of the five — no weighting. I thought
about weighting groundedness higher since a hallucinated dollar figure feels
worse than a slightly flat tone, but a flat average has a nice property: a
reply that nails four axes and completely fails one doesn't get to hide
behind its other scores. Any single bad failure stays visible in the
overall number instead of getting averaged away.

If a reference reply exists for a given email, I pass it to the judge as
extra context ("here's how this was actually resolved") rather than as a
target to match against — the generated reply still gets scored on its own
merits, not on how close it is to that string.

### Backstop metrics

`eval/metrics.py` also computes ROUGE-L F1 and embedding cosine similarity
against the reference reply, where one exists. I report these alongside the
judge score, but I don't treat them as the real correctness signal — and the
validation suite below is basically the proof of why not: a generic,
low-value reply can share enough vocabulary with the reference to score
fine on ROUGE while still getting torn apart by the judge rubric.

### Does the judge actually measure anything?

This was the part I was most worried about — it's easy to build an
LLM-judge that produces confident-looking numbers that don't track
anything real. `eval/validation_suite.py` is my attempt to check that
before trusting it: for 5 real test-set emails, I score the *actual*
authored reply against four deliberately broken versions of it —
**generic** (a template non-answer), **wrong_facts** (invents or contradicts
a specific figure), **incomplete** (drops part of a multi-part request),
and **rude** (dismissive tone). If the judge is measuring real quality, the
authored reply should beat every broken variant, every time.

It did — **20/20**. The real reply scored strictly higher than all four
broken variants across all 5 cases (`eval/validation_results.json`). That's
the closest thing I have to ground truth without running a human annotation
panel, and it's what convinced me the rubric is worth trusting.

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
reply, retrieved context IDs, and the judge's rationale for each of the 17
test emails; `reports/summary.json` is just the aggregate.)

Tone is consistently the strongest axis; groundedness, completeness, and
actionability are the weakest. In practice that means the model sometimes
plays it generically safe instead of committing to a specific next step, or
answers the easy half of a two-part complaint and drops the rest. That's
exactly the kind of gap a single pass/fail check would have missed — the
whole point of scoring on five separate axes instead of one blended
"good/bad" number.

## What I'd do next with more time

If I had more runway, I wouldn't spend it on the generation prompt — I'd
spend it chasing down the specific failures the eval already surfaced,
because they're pointing at real, fixable problems rather than vague
"make it better" territory.

**Fix the sender/recipient confusion driving the worst groundedness scores.**
Looking at the lowest-scoring responses (`collections-009`, `credit_reporting-010`,
both scoring 1/5 on groundedness), the actual failure isn't the model being
sloppy — it's that a CFPB narrative is written by a consumer *to the
regulator, about a company*, not literally an email addressed *to* the
company. Reused as-is, that framing is ambiguous about who's who, and the
model sometimes resolves it wrong and confidently states things the company
never said. The real fix is upstream, in `curate_labeled_subset.py`: either
filter out narratives where the addressee is ambiguous, or add a
normalization pass that rewrites the CFPB narrative into a clean
company-directed email before it ever reaches the generator. That's a data
problem, not a prompting problem, and no amount of prompt tuning fixes it.

**Add a grounding self-check before the reply ships.** Right now generation
is one shot — draft the reply, done. A cheap second pass (ask the model, or
a smaller/cheaper one, to list every factual claim in the draft and flag any
that aren't traceable to the incoming email) would catch exactly the kind
of invented-capability claims that are dragging groundedness down, before
the reply ever reaches an agent. This is the single change I'd expect to
move the score the most, since groundedness is the weakest axis and the
failure mode is narrow enough to catch mechanically.

**Explicitly enumerate multi-part requests.** The completeness misses are
mostly the model answering the first ask in a multi-part email and dropping
the rest. Instead of leaving that to the model's judgment, I'd add an
extraction step — pull out the distinct asks as a list first, then require
the generation prompt to address each one — rather than hoping a single
holistic pass catches all of them.

**Grow the labeled set, but not randomly.** 53 training examples is thin,
and I'd rather add the next 50 where they help most than just pad the count.
I'd use the 1204-example unlabeled pool and prioritize authoring replies for
whichever emails currently get weak, low-similarity retrieval matches (i.e.
where the RAG system currently has nothing good to draw on) — that's where
labeling effort actually buys something, versus adding more examples in a
category that's already well covered.

**Sanity-check the judge against a stronger model, and against humans.**
The judge runs on Haiku for cost reasons, and I only validated it against
synthetically-broken replies, not against real disagreement with a human
rater. Before trusting these numbers for anything higher-stakes, I'd want
(a) the same eval run with a stronger judge model to see if the rankings
hold, and (b) a small sample scored by an actual support agent to check the
rubric's scores against a real human's sense of "would I send this."

**Try a cross-encoder rerank on top of retrieval.** Retrieval right now is
a single embedding-similarity pass. A cheap second stage — rerank the top
10 candidates with a cross-encoder before picking the final 3 few-shot
examples — usually buys a meaningful precision improvement over bi-encoder
similarity alone, and I haven't measured retrieval quality in isolation at
all yet (only end-to-end through the judge score), so I don't actually know
how much headroom is there.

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

Every script here (`generate.py`, `llm_judge.py`, `run_eval.py`, `app.py`)
reads the key via `os.environ["ANTHROPIC_API_KEY"]`, and `.env` is
git-ignored so it never ends up in the repo. If you're running things by
hand rather than through the scripts, export it into your shell first:

```bash
set -a && source .env && set +a
```

On the hosted demo (Hugging Face Spaces) there's no `.env` file at all — the
key lives as an encrypted **Space secret** instead (Settings → Variables and
secrets on the Space page, or programmatically via
`huggingface_hub.HfApi().add_space_secret(repo_id, "ANTHROPIC_API_KEY", value)`).
Spaces injects secrets into the running container as plain environment
variables, so the exact same `os.environ[...]` code path picks it up with
zero code changes — the key itself never touches git history either way.

Rebuild the dataset from scratch (optional — `data/*.jsonl` is already
committed, so you don't need to do this to run anything):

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

Sanity-check that the judge itself is measuring something real:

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

The live demo runs on a Hugging Face Space (`Shark26/hiver-email-reply-suggester`,
free CPU tier). It's a separate, deliberately minimal deploy — just the
runtime files (`app.py`, `requirements.txt`, `generator/`,
`eval/llm_judge.py` + `eval/metrics.py`, and `data/train.jsonl` +
`data/test.jsonl` for the RAG knowledge base and the dropdown's sample
emails). The dataset-build scripts, validation suite, and eval reports only
live in this GitHub repo, since the Space's only job is to serve the app.

## AI tool usage disclosure

Built with Claude Code (Anthropic). Claude wrote the dataset pipeline, RAG
generator, evaluation system (judge rubric, backstop metrics, validation
suite), orchestration script, and Gradio demo, and authored the 70 reference
replies for the curated CFPB complaints, under my direction and review at
each stage. Generation and judging at runtime use the Claude API
(`claude-haiku-4-5-20251001`).
