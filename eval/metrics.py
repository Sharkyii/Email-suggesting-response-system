"""
Lexical + semantic backstop metrics, computed against the reference reply
when one is available. These are classic NLG evaluation signals (ROUGE is
the standard summarization/generation overlap metric; embedding cosine
similarity is the standard "meaning overlap despite different wording"
signal used throughout modern NLG eval, e.g. BERTScore's core idea).

Neither is the primary accuracy signal here -- see llm_judge.py and the
README for why exact/lexical match is the wrong bar for a generative reply
(a reply can be worded completely differently from the reference and still
be equally or more correct). We report them because (a) they're cheap,
deterministic, and reproducible without an LLM call, and (b) the
validation suite uses them to empirically demonstrate *why* they're
insufficient alone -- a generic, low-value reply can still share vocabulary
with the reference and score fine on ROUGE while failing the judge rubric.
"""
import sys
from pathlib import Path

from rouge_score import rouge_scorer

sys.path.insert(0, str(Path(__file__).parent.parent / "generator"))
from embeddings import embed_passages, cosine_sim_matrix

_rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)


def rouge_l(reference, hypothesis):
    score = _rouge.score(reference, hypothesis)["rougeL"]
    return {"precision": score.precision, "recall": score.recall, "f1": score.fmeasure}


def embedding_similarity(reference, hypothesis):
    vecs = embed_passages([reference, hypothesis])
    return float(cosine_sim_matrix(vecs[0], vecs[1:2])[0])
