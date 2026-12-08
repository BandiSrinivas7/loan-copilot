"""Policy retrieval with clause-level citations (in-memory TF-IDF vector index)."""
import re
from functools import lru_cache

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from . import llm, profiles
from .config import POLICIES

MIN_SCORE = 0.08


class PolicyIndex:
    def __init__(self, files):
        self.chunks = []
        for path in files:
            parts = re.split(r"^## ", path.read_text(encoding="utf-8"), flags=re.M)[1:]
            for part in parts:
                head, _, body = part.partition("\n")
                clause, _, title = head.partition(" ")
                self.chunks.append({"clause": clause, "title": title, "text": body.strip(), "source": path.name})
        self.vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        self.matrix = self.vec.fit_transform(f"{c['title']} {c['title']} {c['text']}" for c in self.chunks)

    def search(self, query: str, k: int = 3) -> list:
        sims = cosine_similarity(self.vec.transform([query]), self.matrix)[0]
        order = sims.argsort()[::-1][:k]
        return [{**self.chunks[i], "score": round(float(sims[i]), 3)} for i in order if sims[i] >= MIN_SCORE]

    def get(self, clause: str):
        return next((c for c in self.chunks if c["clause"] == clause), None)


@lru_cache(maxsize=4)
def _index(policy_file: str) -> PolicyIndex:
    return PolicyIndex([POLICIES / policy_file])


def index() -> PolicyIndex:
    """The policy of the active profile only, so answers never cite the other profile's clauses."""
    return _index(profiles.active().policy_file)


def ask(question: str) -> dict:
    hits = index().search(question)
    if not hits:
        return {"answer": "Not found in the policy documents.", "citations": [], "mode": "none"}
    fallback = f"[{hits[0]['clause']}] {hits[0]['text']}"
    context = "\n".join(f"[{h['clause']}] {h['text']}" for h in hits)
    text = llm.grounded(
        "Answer the question using only the policy clauses. Cite clause ids in square brackets. "
        "If the clauses do not answer it, say so.",
        f"Clauses:\n{context}\n\nQuestion: {question}", allowed=context + " " + question)
    return {"answer": text or fallback, "citations": hits, "mode": "llm" if text else "extractive"}
