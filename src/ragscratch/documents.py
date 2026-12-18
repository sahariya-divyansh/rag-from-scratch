"""Loading files into Document objects.

Plain text, Markdown and HTML are read with the standard library. PDF support
uses pypdf if it is installed (pip install "ragscratch[pdf]").
"""

import hashlib
import os
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path

SUPPORTED = {".txt", ".md", ".markdown", ".rst", ".html", ".htm", ".pdf"}


@dataclass
class Document:
    text: str
    source: str
    title: str = ""
    metadata: dict = field(default_factory=dict)

    @property
    def id(self) -> str:
        return hashlib.sha1(self.source.encode()).hexdigest()[:12]


class _HTMLText(HTMLParser):
    SKIP = {"script", "style", "noscript", "head"}
    BLOCK = {"p", "div", "br", "li", "tr", "section", "article", "h1", "h2", "h3", "h4", "h5", "h6", "pre"}

    def __init__(self):
        super().__init__()
        self.parts, self.title, self._skip, self._in_title = [], "", 0, False

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip += 1
        if tag == "title":
            self._in_title = True
        if tag in self.BLOCK:
            self.parts.append("\n\n")
        if tag in ("h1", "h2", "h3"):
            self.parts.append("#" * int(tag[1]) + " ")

    def handle_endtag(self, tag):
        if tag in self.SKIP:
            self._skip = max(0, self._skip - 1)
        if tag == "title":
            self._in_title = False
        if tag in self.BLOCK:
            self.parts.append("\n\n")

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        elif not self._skip:
            self.parts.append(data)


def _read_html(path: Path) -> tuple[str, str]:
    p = _HTMLText()
    p.feed(path.read_text(encoding="utf-8", errors="replace"))
    text = re.sub(r"[ \t]+", " ", "".join(p.parts))
    text = re.sub(r"\n\s*\n+", "\n\n", text).strip()
    return text, p.title.strip()


def _read_pdf(path: Path) -> tuple[str, dict]:
    try:
        from pypdf import PdfReader
    except ImportError as e:
        raise ImportError('Reading PDFs needs pypdf: pip install "ragscratch[pdf]"') from e
    reader = PdfReader(str(path))
    pages = [(page.extract_text() or "").strip() for page in reader.pages]
    return "\n\n".join(pages), {"pages": len(pages)}


def _guess_title(text: str, path: Path) -> str:
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("#"):
            return line.lstrip("#").strip()
        if line:
            break
    return path.stem.replace("-", " ").replace("_", " ").title()


def load_file(path: str | os.PathLike) -> Document:
    path = Path(path)
    ext = path.suffix.lower()
    meta = {}
    title = ""
    if ext in (".html", ".htm"):
        text, title = _read_html(path)
    elif ext == ".pdf":
        text, meta = _read_pdf(path)
    else:
        text = path.read_text(encoding="utf-8", errors="replace")
    text = text.replace("\r\n", "\n")
    return Document(text=text, source=str(path), title=title or _guess_title(text, path), metadata=meta)


def load_paths(paths) -> list[Document]:
    """Load files and every supported file inside the given directories."""
    if isinstance(paths, (str, os.PathLike)):
        paths = [paths]
    docs = []
    for p in map(Path, paths):
        if p.is_dir():
            files = sorted(f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in SUPPORTED)
        elif p.is_file():
            files = [p]
        else:
            raise FileNotFoundError(p)
        for f in files:
            doc = load_file(f)
            if doc.text.strip():
                docs.append(doc)
    return docs
