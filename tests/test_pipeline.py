import pytest

from ragscratch import NO_ANSWER, RAG, ChatClient, LLMAnswerer
from ragscratch.cli import main
from ragscratch.embeddings import APIEmbedder

QUESTIONS = [
    ("How many days of annual leave do employees get?", "24 days"),
    ("How long does it take to charge the Falcon X2 battery?", "70 minutes"),
    ("What does a solid red LED mean?", "IMU or compass error"),
    ("What is the response time for a SEV2 incident?", "30 minutes"),
    ("When are salaries paid?", "last business day"),
    ("How long must passwords be?", "14 characters"),
    ("What is the default maximum altitude?", "120 m"),
    ("How many weeks of parental leave does the primary caregiver get?", "20 weeks"),
    # list items keep the sentence that introduces them
    ("What happens when the battery reaches 20%?", "flies back to its home point automatically when: the battery"),
]


@pytest.fixture(scope="module")
def rag(docs_dir):
    return RAG.from_paths(docs_dir)


@pytest.mark.parametrize("question,expected", QUESTIONS)
def test_extractive_answers(rag, question, expected):
    ans = rag.ask(question, mode="extractive")
    assert expected in ans.text
    assert ans.citations and ans.sources()[0].chunk.text


@pytest.mark.parametrize("retriever", ["bm25", "dense", "hybrid"])
def test_every_retriever_finds_the_battery_section(rag, retriever):
    hits = rag.search("battery charging time", k=3, retriever=retriever)
    assert any("Battery" in h.chunk.section for h in hits)


@pytest.mark.parametrize("question", ["Who is the chief executive officer?", "What is the company's stock price?"])
def test_abstains_when_answer_is_missing(rag, question):
    # "company" appears everywhere, but "stock" and "price" never do
    assert rag.ask(question, mode="extractive").text == NO_ANSWER


def test_save_and_load_give_same_results(rag, tmp_path):
    rag.save(tmp_path / "idx")
    loaded = RAG.load(tmp_path / "idx")
    q = "What is the meal allowance when travelling?"
    for r in ("bm25", "dense", "hybrid"):
        assert [h.chunk.id for h in rag.search(q, 4, r)] == [h.chunk.id for h in loaded.search(q, 4, r)]
    assert loaded.ask(q, mode="extractive").text == rag.ask(q, mode="extractive").text


def test_llm_mode_sends_numbered_context(rag, fake_llm):
    client = ChatClient(model="test-model", base_url=fake_llm.base_url, api_key="secret")
    ans = LLMAnswerer(client).answer("How many days of annual leave?", rag.search("annual leave days", k=3))
    assert ans.mode == "llm" and ans.citations == [1]
    req = fake_llm.requests[-1]
    assert req["auth"] == "Bearer secret"
    assert req["body"]["model"] == "test-model"
    user_msg = req["body"]["messages"][1]["content"]
    assert user_msg.startswith("Context passages:") and "[1] (" in user_msg and "[3] (" in user_msg
    assert user_msg.rstrip().endswith("Question: How many days of annual leave?")


def test_auto_mode_uses_llm_when_configured(docs_dir, fake_llm, monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", fake_llm.base_url)
    rag = RAG.from_paths(docs_dir)
    ans = rag.ask("How many days of annual leave do employees get?")
    assert ans.mode == "llm" and "24 days" in ans.text


def test_invalid_citations_are_ignored(rag, fake_llm):
    fake_llm.reply = "Something [9] and [2] and [2]."
    rag.llm = ChatClient(base_url=fake_llm.base_url)
    try:
        ans = rag.ask("annual leave", k=3, mode="llm")
    finally:
        rag.llm = None
    assert ans.citations == [2]


def test_api_embedder(docs_dir, fake_llm, tmp_path):
    rag = RAG.from_paths(docs_dir, embedder=APIEmbedder(model="emb", base_url=fake_llm.base_url))
    assert rag.stats()["vector_dim"] == 16
    assert len(rag.search("battery", k=2, retriever="dense")) == 2
    rag.save(tmp_path / "idx")
    n_requests = len(fake_llm.requests)
    loaded = RAG.load(tmp_path / "idx")       # vectors come from disk, nothing re-embedded
    assert len(fake_llm.requests) == n_requests
    assert loaded.embedder.base_url == fake_llm.base_url


def test_cli_round_trip(docs_dir, tmp_path, capsys):
    idx = str(tmp_path / "idx")
    assert main(["index", str(docs_dir), "--out", idx]) == 0
    assert main(["ask", "What is the daily meal allowance?", "--index", idx, "--mode", "extractive"]) == 0
    out = capsys.readouterr().out
    assert "$60" in out and "Sources:" in out
    assert main(["ask", "anything", "--index", str(tmp_path / "missing")]) == 1
