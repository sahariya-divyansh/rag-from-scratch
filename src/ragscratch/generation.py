"""Turning retrieved chunks into an answer.

LLMAnswerer
    Puts the chunks into a numbered context block and asks a language model to
    answer only from that context, citing passages as [1], [2], ... and to say
    it doesn't know when the context doesn't contain the answer.

ExtractiveAnswerer
    No model at all: picks the sentence from the retrieved chunks that best
    covers the question's terms (weighted by how rare each term is) and returns
    it verbatim with its citation. Useful offline, for tests, and as a baseline
    that shows how much of the work retrieval alone is doing.
"""

import re
from dataclasses import dataclass, field

from .retrieval import Hit
from .text import sentence_spans, tokenize

NO_ANSWER = "I don't know based on the provided documents."

SYSTEM_PROMPT = """You answer questions using only the numbered context passages you are given.

Rules:
- Use only facts stated in the passages. Do not use outside knowledge.
- After every sentence that uses a passage, cite it like [1] or [2][3].
- Be concise: answer the question directly, in one to three sentences.
- If the passages do not contain the answer, reply exactly: "I don't know based on the provided documents.\""""


@dataclass
class Answer:
    question: str
    text: str
    hits: list[Hit]
    citations: list[int] = field(default_factory=list)  # 1-based positions in hits
    mode: str = "extractive"

    @property
    def abstained(self) -> bool:
        return self.text.strip().startswith("I don't know")

    def sources(self) -> list[Hit]:
        return [self.hits[i - 1] for i in self.citations]

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "answer": self.text,
            "mode": self.mode,
            "citations": self.citations,
            "contexts": [
                {"rank": h.rank, "score": round(h.score, 4), "source": h.chunk.source,
                 "section": h.chunk.header, "chunk_id": h.chunk.id, "text": h.chunk.text}
                for h in self.hits
            ],
        }


def format_context(hits: list[Hit]) -> str:
    return "\n\n".join(f"[{i}] ({h.chunk.header})\n{h.chunk.text}" for i, h in enumerate(hits, 1))


def build_messages(question: str, hits: list[Hit]) -> list[dict]:
    user = f"Context passages:\n\n{format_context(hits)}\n\nQuestion: {question}"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def parse_citations(text: str, n_hits: int) -> list[int]:
    seen = []
    for m in re.finditer(r"\[(\d+)\]", text):
        i = int(m.group(1))
        if 1 <= i <= n_hits and i not in seen:
            seen.append(i)
    return seen


class LLMAnswerer:
    mode = "llm"

    def __init__(self, client):
        self.client = client

    def answer(self, question: str, hits: list[Hit]) -> Answer:
        if not hits:
            return Answer(question, NO_ANSWER, hits, [], self.mode)
        text = self.client.chat(build_messages(question, hits))
        return Answer(question, text, hits, parse_citations(text, len(hits)), self.mode)


_TABLE = re.compile(r"(?:^[ \t]*\|.*\|[ \t]*$\n?)+", re.M)
_SEPARATOR_ROW = re.compile(r"\|?[\s:|-]+\|?")


def _cells(row: str) -> list[str]:
    return [c.strip() for c in row.strip().strip("|").split("|")]


_LIST_ITEM = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")


def _with_lead_ins(sentences: list[str]) -> list[str]:
    """Attach the sentence that introduces a list to each of its items, so
    "1. The battery reaches 20%" becomes "The drone flies back ... when: the battery reaches 20%"."""
    out, lead = [], None
    for sent in sentences:
        if _LIST_ITEM.match(sent):
            item = _LIST_ITEM.sub("", sent)
            if lead:
                item = item[0].lower() + item[1:] if item[:2] != item[:2].upper() else item
                out.append(f"{lead} {item}")
            else:
                out.append(item)
        else:
            lead = sent if sent.rstrip().endswith(":") else None
            out.append(sent)
    return out


def candidate_sentences(text: str) -> list[str]:
    """Sentences of a chunk, with Markdown table rows rewritten as
    "Column: value; Column: value." so a row carries its own header."""
    out, pos = [], 0
    for m in _TABLE.finditer(text):
        out += _with_lead_ins([text[s:e] for s, e in sentence_spans(text, pos, m.start())])
        rows = [r for r in m.group().splitlines() if r.strip()]
        header = _cells(rows[0])
        for row in rows[1:]:
            if not _SEPARATOR_ROW.fullmatch(row.strip()):
                out.append("; ".join(f"{h}: {c}" for h, c in zip(header, _cells(row)) if c) + ".")
        pos = m.end()
    out += _with_lead_ins([text[s:e] for s, e in sentence_spans(text, pos, len(text))])
    return [o.strip() for o in out if len(o.strip()) >= 3 and not o.lstrip().startswith("#")]


_NUMERIC_Q = re.compile(r"\b(how (many|much|long|often|far|fast|high|old)|what (percentage|percent|time)|"
                        r"when|minimum|maximum|limit|budget|cost|price)\b", re.I)


class ExtractiveAnswerer:
    mode = "extractive"

    def __init__(self, idf: dict[str, float] | None = None, min_coverage: float = 0.25):
        self.idf = idf or {}
        self.min_coverage = min_coverage  # below this share of the question's weight, abstain
        # a word that never occurs in the corpus is as rare as it gets
        self._unseen = max(self.idf.values(), default=1.0)

    def _weight(self, term: str) -> float:
        return self.idf.get(term, self._unseen)

    def answer(self, question: str, hits: list[Hit]) -> Answer:
        q_terms = set(tokenize(question))
        total = sum(self._weight(t) for t in q_terms) or 1.0
        wants_number = bool(_NUMERIC_Q.search(question))

        best = None  # (score, coverage, hit_position, sentence)
        for pos, hit in enumerate(hits, 1):
            header_terms = set(tokenize(hit.chunk.header))
            for sent in candidate_sentences(hit.chunk.text):
                terms = set(tokenize(sent))
                matched = sum(self._weight(t) for t in q_terms & terms)
                # terms only found in the section heading still count, for half
                matched += 0.5 * sum(self._weight(t) for t in (q_terms & header_terms) - terms)
                coverage = matched / total
                score = coverage + 0.05 / pos
                if wants_number and re.search(r"\d", sent):
                    score += 0.15
                if best is None or score > best[0]:
                    best = (score, coverage, pos, sent)

        if best is None or best[1] < self.min_coverage:
            return Answer(question, NO_ANSWER, hits, [], self.mode)
        _, _, pos, sent = best
        return Answer(question, f"{sent} [{pos}]", hits, [pos], self.mode)
