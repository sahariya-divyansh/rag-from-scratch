"""Text utilities: tokenizing, stop words, a light stemmer and sentence splitting.

Retrieval quality depends a lot on these unglamorous details. Lexical search
only matches exact tokens, so "policies" and "policy" need to end up as the
same token, and words like "the" should not count as evidence of relevance.
"""

import re

STOP_WORDS = frozenset("""
a about above after again against all am an and any are aren't as at be because been before being
below between both but by can can't cannot could couldn't did didn't do does doesn't doing don't down
during each few for from further had hadn't has hasn't have haven't having he her here hers herself him
himself his how i if in into is isn't it it's its itself let's me more most mustn't my myself no nor not
of off on once only or other ought our ours ourselves out over own same shan't she should shouldn't so
some such than that that's the their theirs them themselves then there there's these they this those
through to too under until up very was wasn't we were weren't what what's when where which while who
whom why will with won't would wouldn't you your yours yourself yourselves also just may might must
shall us does etc
many much get gets got tell please kindly
""".split())

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")

# (suffix, replacement, minimum stem length left after stripping)
_SUFFIXES = (
    ("ational", "ate", 3), ("ization", "ize", 3), ("fulness", "ful", 3), ("iveness", "ive", 3),
    ("ousness", "ous", 3), ("ies", "y", 2), ("sses", "ss", 2), ("ness", "", 3), ("ings", "", 3),
    ("ing", "", 3), ("edly", "", 3), ("ed", "", 3), ("ly", "", 3), ("s", "", 3),
)


def stem(word: str) -> str:
    """A small suffix-stripping stemmer.

    Much simpler than Porter's algorithm, but it handles the cases that matter
    most for search: plurals, -ing/-ed forms and a few derivational suffixes.
    Both documents and queries go through the same function, so the stems
    only need to be consistent, not linguistically correct.
    """
    if len(word) <= 3 or word.isdigit():
        return word
    for suffix, repl, min_stem in _SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= min_stem:
            if suffix == "s" and word.endswith(("ss", "us", "is")):
                break
            word = word[: -len(suffix)] + repl
            break
    if len(word) > 4 and word.endswith("e"):
        word = word[:-1]  # approve / approved / approving -> approv
    return word


def tokenize(text: str, remove_stop_words: bool = True, stemming: bool = True) -> list[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    if remove_stop_words:
        tokens = [t for t in tokens if t not in STOP_WORDS]
    if stemming:
        tokens = [stem(t.replace("'", "")) for t in tokens]
    return tokens


# A sentence ends at . ! or ? followed by whitespace, at a blank line, or at a
# line break that starts a list item, table row or heading. Abbreviations like "e.g." will occasionally split early;
# for chunking and extractive answers that is harmless.
_SENTENCE_END = re.compile(
    r"\n[ \t]*\n\s*"                          # a blank line always ends a sentence
    r"|(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])"     # . ! ? followed by a capital or digit
    r"|\n+(?=\s*(?:[-*+]|\d+[.)])\s)"           # start of a list item
    r"|\n+(?=\s*[|#])"                          # start of a table row or a heading
)


def sentence_spans(text: str, start: int = 0, end: int | None = None) -> list[tuple[int, int]]:
    """Character spans of the sentences in text[start:end], whitespace trimmed."""
    end = len(text) if end is None else end
    spans = []
    pos = start
    for m in _SENTENCE_END.finditer(text, start, end):
        spans.append((pos, m.start()))
        pos = m.end()
    spans.append((pos, end))
    # "1. The battery..." must not split after the list number
    merged = []
    for s, e in spans:
        if merged and re.fullmatch(r"\s*\d{1,3}[.)]", text[merged[-1][0]:merged[-1][1]]):
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    spans = merged
    out = []
    for s, e in spans:
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if e <= s:
            continue
        nl = text.find("\n", s, e)
        if text[s] == "#" and nl != -1:
            # a heading line directly followed by text: the heading is its own unit
            out.append((s, nl))
            out.extend(sentence_spans(text, nl + 1, e))
        else:
            out.append((s, e))
    return out


def split_sentences(text: str) -> list[str]:
    return [text[s:e] for s, e in sentence_spans(text)]
