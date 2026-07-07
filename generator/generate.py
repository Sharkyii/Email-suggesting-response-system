"""
RAG-grounded reply generator.

Pipeline: incoming email -> embed -> retrieve top-k most similar past
(email, reply) pairs from the RAG knowledge base -> format them as dynamic
few-shot examples -> ask Claude to draft a reply in that same voice/format,
grounded in the specific facts of the new email.

No fine-tuning: see README for the trade-off discussion (small dataset,
need for instant updates as new resolved tickets arrive, and inspectable
provenance -- we can always show *which* past tickets grounded a given
suggestion).
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from retrieval import Retriever

from anthropic import Anthropic

MODEL = "claude-sonnet-4-5-20250929"

SYSTEM_PROMPT = """You are an AI assistant embedded in Hiver, a shared-inbox tool support agents \
use to answer customer emails. Your job is to draft a suggested reply to an incoming customer \
email, for a human agent to review and send.

Ground your reply in the style, tone, and specific-fact conventions shown in the example past \
replies you're given: acknowledge the issue, reference specific details from the email (amounts, \
dates, account/order numbers) rather than speaking generically, and end with a concrete next step \
or resolution. Match the register of the examples (professional, empathetic, concise). Do not \
invent facts (like a specific refund amount) that are not stated or reasonably inferable from the \
incoming email -- if a detail is missing, phrase the reply so it doesn't require a number you don't \
have.

Output ONLY the reply text, no preamble, no explanation, no subject line."""


def format_fewshot(examples):
    blocks = []
    for ex in examples:
        blocks.append(
            f"--- Example past email ({ex['category']}) ---\n"
            f"Incoming email:\n{ex['incoming_email']}\n\n"
            f"Reply that was sent:\n{ex['reply']}"
        )
    return "\n\n".join(blocks)


class ReplyGenerator:
    def __init__(self, retriever=None, api_key=None):
        self.retriever = retriever or Retriever()
        self.client = Anthropic(api_key=api_key or os.environ["ANTHROPIC_API_KEY"])

    def generate(self, incoming_email, k=3, return_context=False):
        retrieved = self.retriever.retrieve(incoming_email, k=k)
        fewshot_block = format_fewshot(retrieved)

        user_msg = (
            f"Here are {len(retrieved)} similar past emails and the replies that were sent, "
            f"most similar first:\n\n{fewshot_block}\n\n"
            f"--- New incoming email to reply to ---\n{incoming_email}\n\n"
            "Write the suggested reply now."
        )

        resp = self.client.messages.create(
            model=MODEL,
            max_tokens=500,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_msg}],
        )
        reply_text = resp.content[0].text.strip()

        if return_context:
            return reply_text, retrieved
        return reply_text
