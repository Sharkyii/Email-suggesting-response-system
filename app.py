"""
Gradio demo: paste (or pick) a customer email, get the RAG-grounded suggested
reply, the past emails it was grounded in, and the LLM-judge quality scores
-- all in one page, no separate steps.

Run:
    python3 app.py
Then open the printed local URL (add share=True below for a public link).
"""
import json
import os
import sys
from pathlib import Path

import gradio as gr

sys.path.insert(0, str(Path(__file__).parent / "generator"))
sys.path.insert(0, str(Path(__file__).parent / "eval"))

from retrieval import Retriever
from generate import ReplyGenerator
from llm_judge import LLMJudge
from metrics import rouge_l, embedding_similarity

DATA_DIR = Path(__file__).parent / "data"

print("Loading retriever + models (one-time)...")
_retriever = Retriever()
_generator = ReplyGenerator(retriever=_retriever)
_judge = LLMJudge()

_test_rows = {r["id"]: r for r in (json.loads(l) for l in open(DATA_DIR / "test.jsonl") if l.strip())}
_example_ids = list(_test_rows.keys())


def load_example(example_id):
    if not example_id:
        return ""
    return _test_rows[example_id]["incoming_email"]


def run(incoming_email, example_id):
    if not incoming_email or not incoming_email.strip():
        return "Please enter or select an email first.", "", "", ""

    reference = None
    if example_id and example_id in _test_rows and _test_rows[example_id]["incoming_email"].strip() == incoming_email.strip():
        reference = _test_rows[example_id]["reply"]

    reply, context = _generator.generate(incoming_email, k=3, return_context=True)
    scores = _judge.score(incoming_email, reply, reference_reply=reference)

    context_md = "\n\n".join(
        f"**{c['id']}** ({c['category']}, sim={c['similarity']:.2f})\n"
        f"> {c['incoming_email'][:200]}...\n\n"
        f"Reply sent: {c['reply'][:200]}..."
        for c in context
    )

    scores_md = (
        f"| Axis | Score |\n|---|---|\n"
        f"| Relevance | {scores['relevance']}/5 |\n"
        f"| Groundedness | {scores['groundedness']}/5 |\n"
        f"| Completeness | {scores['completeness']}/5 |\n"
        f"| Tone | {scores['tone']}/5 |\n"
        f"| Actionability | {scores['actionability']}/5 |\n"
        f"| **Overall** | **{scores['overall']}/5** |\n\n"
        f"_{scores['rationale']}_"
    )

    backstop_md = ""
    if reference:
        rl = rouge_l(reference, reply)
        es = embedding_similarity(reference, reply)
        backstop_md = (
            f"**Backstop metrics vs. reference reply**\n"
            f"ROUGE-L F1: {rl['f1']:.3f}  |  Embedding similarity: {es:.3f}\n\n"
            f"**Reference reply (what a human agent actually sent):**\n{reference}"
        )

    return reply, context_md, scores_md, backstop_md


with gr.Blocks(title="Hiver AI Reply Suggestion - Demo") as demo:
    gr.Markdown(
        "# Hiver AI Reply Suggestion System\n"
        "Pick a sample customer email (from the held-out test set) or paste your own. "
        "The system retrieves the most similar past emails via embedding search, drafts a "
        "grounded reply with Claude, and scores the result with an LLM-judge rubric."
    )

    with gr.Row():
        example_dropdown = gr.Dropdown(
            choices=_example_ids, label="Load a sample test-set email (optional)"
        )
    email_box = gr.Textbox(label="Incoming customer email", lines=8, placeholder="Paste an email here...")
    example_dropdown.change(load_example, inputs=example_dropdown, outputs=email_box)

    submit_btn = gr.Button("Generate suggested reply", variant="primary")

    reply_box = gr.Textbox(label="Suggested reply", lines=8)
    with gr.Accordion("Retrieved context (what the reply was grounded in)", open=False):
        context_box = gr.Markdown()
    with gr.Accordion("LLM-judge scores", open=True):
        scores_box = gr.Markdown()
    with gr.Accordion("Reference comparison (only if a labeled sample was picked)", open=False):
        backstop_box = gr.Markdown()

    submit_btn.click(
        run,
        inputs=[email_box, example_dropdown],
        outputs=[reply_box, context_box, scores_box, backstop_box],
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
