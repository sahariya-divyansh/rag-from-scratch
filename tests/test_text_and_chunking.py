from ragscratch.chunking import chunk_document
from ragscratch.documents import Document, load_paths
from ragscratch.text import sentence_spans, split_sentences, stem, tokenize


def test_stemmer_merges_common_forms():
    assert stem("policies") == stem("policy")
    assert stem("approved") == stem("approve") == stem("approving")
    assert stem("employees") == stem("employee")
    assert stem("class") == "class"   # don't strip the s from -ss words
    assert stem("2026") == "2026"


def test_tokenize_drops_stop_words():
    assert tokenize("How many days of leave do I get?") == ["day", "leav"]


def test_sentence_splitting():
    text = "First sentence. Second one? Yes!\n\n- a list item\n- another\n\n## Heading\nAfter."
    assert split_sentences(text) == ["First sentence.", "Second one?", "Yes!", "- a list item",
                                     "- another", "## Heading", "After."]
    for s, e in sentence_spans(text):
        assert text[s:e] == text[s:e].strip()


def test_chunks_respect_size_and_offsets(docs_dir):
    for doc in load_paths(docs_dir):
        chunks = chunk_document(doc, chunk_size=60, overlap=15)
        assert chunks
        for c in chunks:
            assert doc.text[c.start:c.end] == c.text
            assert len(c.text.split()) <= 60 or "|" in c.text   # tables are kept whole
        assert [c.index for c in chunks] == list(range(len(chunks)))


def test_chunks_overlap():
    sentences = [f"Sentence number {i} has exactly seven words." for i in range(30)]
    doc = Document(text=" ".join(sentences), source="s.txt", title="S")
    chunks = chunk_document(doc, chunk_size=35, overlap=14)
    assert len(chunks) > 1
    for a, b in zip(chunks, chunks[1:]):
        assert b.start < a.end, "consecutive chunks should share text"


def test_sections_are_tracked_and_tables_kept_whole():
    text = ("# Manual\n\nIntro text here.\n\n## Battery\nCharge it fully.\n\n## LEDs\n\n"
            "| Pattern | Meaning |\n|---|---|\n| Red | Error |\n| Green | Ready |\n")
    chunks = chunk_document(Document(text=text, source="m.md", title="Manual"), chunk_size=8, overlap=0)
    sections = [c.section for c in chunks]
    assert "Battery" in sections and "LEDs" in sections
    table = [c for c in chunks if c.section == "LEDs"][0]
    assert "| Red | Error |" in table.text and "| Pattern |" in table.text
    assert table.header == "Manual > LEDs"


def test_comments_in_code_blocks_are_not_headings():
    text = "# Guide\n\n## Setup\n\n```bash\n# install it\npip install x\n```\n\nDone."
    chunks = chunk_document(Document(text=text, source="g.md", title="Guide"), chunk_size=50, overlap=0)
    assert all(c.section == "Setup" for c in chunks)


def test_html_loading(tmp_path):
    page = tmp_path / "page.html"
    page.write_text("<html><head><title>Help</title><style>p{}</style></head>"
                    "<body><h2>Reset</h2><p>Hold the button for 10 seconds.</p><script>x()</script></body></html>")
    doc = load_paths(tmp_path)[0]
    assert doc.title == "Help"
    assert "Hold the button for 10 seconds." in doc.text
    assert "x()" not in doc.text and "p{}" not in doc.text
