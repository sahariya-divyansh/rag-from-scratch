"""Splitting documents into overlapping chunks.

A chunk has to be small enough that retrieving it is a precise signal, and big
enough to carry a complete thought. The splitter works on sentences: it packs
whole sentences into a chunk until the word budget is reached, never cuts a
sentence in half unless the sentence alone is over budget, and starts the next
chunk with the last few sentences of the previous one (overlap) so a fact that
straddles a boundary is still retrievable.

Markdown headings are not put into chunks as text. Instead each chunk
remembers the heading path it falls under ("Leave policy > Sick leave"), which
is added to the text that gets indexed.
"""

import re
from dataclasses import asdict, dataclass

from .documents import Document
from .text import sentence_spans

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


@dataclass
class Chunk:
    id: str
    doc_id: str
    source: str
    title: str
    section: str
    text: str
    start: int   # character offsets into the original document
    end: int
    index: int   # position of the chunk within its document

    @property
    def header(self) -> str:
        return f"{self.title} > {self.section}" if self.section else self.title

    def indexed_text(self) -> str:
        return f"{self.header}\n{self.text}"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Chunk":
        return cls(**d)


def _blocks(text: str):
    """Yield (start, end, heading_match) blocks. Blank lines separate blocks and
    every Markdown heading is a block of its own. Lines inside ``` fences are
    never treated as headings (a Python comment is not a section title)."""
    pos, block_start, in_fence = 0, None, False
    for line in text.splitlines(keepends=True):
        s, e = pos, pos + len(line)
        pos = e
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
        m = None if in_fence else _HEADING.match(stripped)
        if (not stripped and not in_fence) or m:
            if block_start is not None:
                yield block_start, s, None
                block_start = None
            if m:
                yield s, e, m
        elif block_start is None:
            block_start = s
    if block_start is not None:
        yield block_start, pos, None


def _units(text: str):
    """Yield (start, end, section) for every sentence, tracking the heading path."""
    path: list[tuple[int, str]] = []
    for start, end, heading in _blocks(text):
        if heading:
            level = len(heading.group(1))
            path = [(lvl, t) for lvl, t in path if lvl < level] + [(level, heading.group(2))]
            continue
        # the top-level title is already the document title, so leave it out
        section = " > ".join(t for lvl, t in path if lvl > 1)
        block = text[start:end]
        if block.lstrip().startswith("|"):
            # a table is one unit: its rows mean nothing without the header row
            yield start + len(block) - len(block.lstrip()), start + len(block.rstrip()), section
            continue
        for s, e in sentence_spans(text, start, end):
            yield s, e, section


def _split_long(text, s, e, max_words):
    """Break a single over-long sentence at word boundaries."""
    words = list(re.finditer(r"\S+", text[s:e]))
    for i in range(0, len(words), max_words):
        group = words[i:i + max_words]
        yield s + group[0].start(), s + group[-1].end()


_WORD = re.compile(r"\w+")


def _label(sections: list[str]) -> str:
    """Name for a chunk that may cover several sections:
    ["Leave > Sick leave", "Leave > Parental leave"] -> "Leave > Sick leave / Parental leave"."""
    distinct = [x for x in dict.fromkeys(sections) if x]
    if len(distinct) <= 1:
        return distinct[0] if distinct else ""
    parts = [x.split(" > ") for x in distinct]
    common = 0
    while all(len(p) > common + 1 and p[common] == parts[0][common] for p in parts):
        common += 1
    prefix = " > ".join(parts[0][:common])
    rest = " / ".join(" > ".join(p[common:]) for p in parts)
    return f"{prefix} > {rest}" if prefix else rest


def _split_table(text, s, e, max_words):
    """Break an oversized table into groups of whole rows."""
    rows, pos = [], s
    for line in text[s:e].split("\n"):
        rows.append((pos, pos + len(line)))
        pos += len(line) + 1
    group_start, words = rows[0][0], 0
    for i, (rs, re_) in enumerate(rows):
        n = len(_WORD.findall(text[rs:re_]))
        if words and words + n > max_words:
            yield group_start, rows[i - 1][1]
            group_start, words = rs, 0
        words += n
    yield group_start, rows[-1][1]


def chunk_document(doc: Document, chunk_size: int = 180, overlap: int = 30) -> list[Chunk]:
    """Split a document into chunks of about `chunk_size` words.

    `overlap` is the approximate number of words repeated at the start of the
    next chunk. It is rounded to whole sentences.
    """
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    text = doc.text

    units = []  # (start, end, section, n_words)
    for s, e, section in _units(text):
        piece = text[s:e]
        if piece.startswith("|"):
            # count real words, not the | separators; tables may run up to twice the
            # budget before they get split, and then only between rows
            n = len(_WORD.findall(piece))
            if n > 2 * chunk_size:
                for ss, ee in _split_table(text, s, e, chunk_size):
                    units.append((ss, ee, section, len(_WORD.findall(text[ss:ee]))))
            else:
                units.append((s, e, section, min(n, chunk_size)))
        elif len(piece.split()) > chunk_size:
            for ss, ee in _split_long(text, s, e, chunk_size):
                units.append((ss, ee, section, len(text[ss:ee].split())))
        else:
            units.append((s, e, section, len(piece.split())))

    chunks: list[Chunk] = []
    i = 0
    while i < len(units):
        j, words = i, 0
        # pack sentences; a new section starts a new chunk once this one has content
        while j < len(units) and (words + units[j][3] <= chunk_size or j == i):
            if j > i and units[j][2] != units[i][2] and words >= chunk_size // 3:
                break
            words += units[j][3]
            j += 1
        start, end = units[i][0], units[j - 1][1]
        chunks.append(Chunk(
            id=f"{doc.id}-{len(chunks)}", doc_id=doc.id, source=doc.source, title=doc.title,
            section=_label([u[2] for u in units[i:j]]), text=text[start:end], start=start, end=end, index=len(chunks),
        ))
        if j >= len(units):
            break
        # step back over trailing sentences to create the overlap
        back, k = 0, j
        while k - 1 > i and back + units[k - 1][3] <= overlap and units[k - 1][2] == units[j][2]:
            k -= 1
            back += units[k][3]
        i = k
    return chunks


def chunk_documents(docs, chunk_size: int = 180, overlap: int = 30) -> list[Chunk]:
    out = []
    for d in docs:
        out.extend(chunk_document(d, chunk_size, overlap))
    return out
