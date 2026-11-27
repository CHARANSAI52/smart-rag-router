"""Cost-aware routing: send easy questions to the small model, hard ones to the large one.

v1 is a transparent rule-based scorer (every decision comes with reasons, which
is great for the dashboard and for interviews). A natural v2 is to train a tiny
classifier on labels produced by scripts/benchmark.py --judge.
"""
import re
from dataclasses import dataclass, field

HARD_PATTERNS = {
    "why": r"\bwhy\b",
    "how-does": r"\bhow (does|do|would|could|should|can)\b",
    "compare": r"\b(compare|comparison|versus|vs\.?|difference|differ)\b",
    "explain": r"\b(explain|walk me through|step[- ]by[- ]step)\b",
    "tradeoff": r"\b(trade-?offs?|pros and cons|better|best|recommend|should i)\b",
    "reasoning": r"\b(calculate|estimate|analy[sz]e|impact|implications?)\b",
}

WEAK_ANSWER = re.compile(
    r"(i don'?t know|i'?m not sure|not (mentioned|provided|specified|stated)|"
    r"cannot (find|determine|answer)|no information|unable to)", re.I
)


@dataclass
class RouteDecision:
    tier: str                      # "small" | "large"
    score: float
    reasons: list[str] = field(default_factory=list)


class RuleRouter:
    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold

    def route(self, query: str, retrieved: list[dict]) -> RouteDecision:
        q = query.lower()
        score, reasons = 0.0, []

        words = len(q.split())
        if words > 25:
            score += 0.3; reasons.append(f"long query ({words} words)")
        elif words > 12:
            score += 0.15; reasons.append(f"medium query ({words} words)")

        hits = [name for name, pat in HARD_PATTERNS.items() if re.search(pat, q)]
        if hits:
            score += min(0.4 + 0.1 * (len(hits) - 1), 0.6)
            reasons.append("reasoning cues: " + ", ".join(hits))

        if q.count("?") > 1 or re.search(r"\?\s*(and|also)\b", q):
            score += 0.2; reasons.append("multi-part question")

        docs = {r["doc_id"] for r in retrieved}
        if len(docs) >= 3:
            score += 0.2; reasons.append(f"evidence spans {len(docs)} docs")

        if retrieved and retrieved[0]["score"] < 0.35:
            score += 0.15; reasons.append(f"weak retrieval match ({retrieved[0]['score']:.2f})")

        tier = "large" if score >= self.threshold else "small"
        if not reasons:
            reasons.append("simple lookup")
        return RouteDecision(tier=tier, score=round(score, 3), reasons=reasons)


def needs_escalation(answer: str) -> bool:
    """Cascade check: did the small model give up or answer suspiciously briefly?"""
    text = answer.strip()
    return len(text) < 15 or bool(WEAK_ANSWER.search(text))
