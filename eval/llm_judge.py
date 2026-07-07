"""
The primary accuracy signal: an LLM-as-judge rubric scorer.

Why this is the right notion of "accurate" for a suggested reply (not exact
match): a suggested reply is good if a human agent could send it (or send it
with light editing) and the customer's actual problem gets addressed
appropriately. That's a judgment about relevance, factual grounding, tone,
completeness, and next-step clarity -- not string similarity to one
particular reference reply, since there are many equally valid ways to word
a good reply.

Five axes, each 1-5:
  relevance       - does it directly address what the customer actually asked?
  groundedness    - does it avoid inventing facts/figures not in the email
                    (a hallucinated refund amount is worse than a vaguer
                    but honest reply)?
  completeness    - does it address every distinct ask in the email, not
                    just the first one?
  tone            - is the tone professional and appropriately empathetic
                    given the customer's apparent frustration level?
  actionability   - does it end with a concrete next step / resolution,
                    rather than a vague "we'll look into it"?

overall = mean of the five axes (equal weight: a reply that nails tone but
invents a dollar figure, or nails facts but ignores half the email, should
not score well overall -- averaging keeps any single failure visible rather
than letting strong axes fully compensate for a weak one, since it's a
simple mean rather than allowing correctness to be diluted by 4 other
high scores. See README for the trade-off vs a weighted average.)

Reference-free by default (works on any real email, labeled or not, which
matters because most of our real CFPB pool has no authored reference reply).
If a reference reply is supplied, it's given as one additional data point
("here is one example of how this was actually resolved") rather than a
target to match -- the rubric still scores the generated reply on its own
merits.
"""
import json
import os

from anthropic import Anthropic

MODEL = "claude-sonnet-4-5-20250929"

JUDGE_TOOL = {
    "name": "submit_scores",
    "description": "Submit rubric scores for a suggested email reply.",
    "input_schema": {
        "type": "object",
        "properties": {
            "relevance": {"type": "integer", "minimum": 1, "maximum": 5},
            "groundedness": {"type": "integer", "minimum": 1, "maximum": 5},
            "completeness": {"type": "integer", "minimum": 1, "maximum": 5},
            "tone": {"type": "integer", "minimum": 1, "maximum": 5},
            "actionability": {"type": "integer", "minimum": 1, "maximum": 5},
            "rationale": {
                "type": "string",
                "description": "2-4 sentences explaining the scores, citing specifics from the email/reply.",
            },
        },
        "required": ["relevance", "groundedness", "completeness", "tone", "actionability", "rationale"],
    },
}

SYSTEM_PROMPT = """You are a strict, impartial QA reviewer for a customer-support team, scoring an \
AI-suggested reply to a customer email before a human agent decides whether to send it.

Score honestly and critically. A reply that sounds polished but is generic, dodges the actual \
question, invents specifics not supported by the email, or ignores part of a multi-part request \
should score LOW on the relevant axis even if it reads smoothly. Do not let good tone/fluency \
compensate for factual or relevance problems in your scores -- score each axis independently on \
its own merits."""


def _build_user_prompt(incoming_email, generated_reply, reference_reply=None):
    parts = [
        f"Incoming customer email:\n{incoming_email}\n",
        f"AI-suggested reply to score:\n{generated_reply}\n",
    ]
    if reference_reply:
        parts.append(
            "For context only, here is one example of how a similar past issue was actually "
            f"resolved by a human agent (not a required match -- score the suggested reply on its "
            f"own merits, not on similarity to this):\n{reference_reply}\n"
        )
    parts.append("Call submit_scores with your rubric scores.")
    return "\n".join(parts)


class LLMJudge:
    def __init__(self, api_key=None):
        self.client = Anthropic(api_key=api_key or os.environ["ANTHROPIC_API_KEY"])

    def score(self, incoming_email, generated_reply, reference_reply=None):
        resp = self.client.messages.create(
            model=MODEL,
            max_tokens=500,
            system=SYSTEM_PROMPT,
            tools=[JUDGE_TOOL],
            tool_choice={"type": "tool", "name": "submit_scores"},
            messages=[{
                "role": "user",
                "content": _build_user_prompt(incoming_email, generated_reply, reference_reply),
            }],
        )
        tool_use = next(b for b in resp.content if b.type == "tool_use")
        scores = tool_use.input

        axes = ["relevance", "groundedness", "completeness", "tone", "actionability"]
        overall = sum(scores[a] for a in axes) / len(axes)

        return {
            **{a: scores[a] for a in axes},
            "overall": round(overall, 2),
            "rationale": scores["rationale"],
        }
