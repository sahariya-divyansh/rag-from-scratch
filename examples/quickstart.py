"""Index the sample documents and ask a few questions.

    python examples/quickstart.py

Uses extractive answers unless LLM_BASE_URL or LLM_MODEL is set.
"""

from pathlib import Path

from ragscratch import RAG

docs = Path(__file__).parent / "docs"
rag = RAG.from_paths(docs)
print(rag.stats(), "\n")

questions = [
    "How many days of annual leave do employees get?",
    "What happens when the Falcon X2 battery reaches 20%?",
    "Who should I contact if I clicked a phishing link?",
    "How often are performance reviews?",
    "What is the company's stock price?",
]

for q in questions:
    ans = rag.ask(q, k=4)
    print(f"Q: {q}\nA: {ans.text}")
    for hit in ans.sources():
        print(f"   source: {Path(hit.chunk.source).name} ({hit.chunk.header})")
    print()
