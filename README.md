# rag-from-scratch

A retrieval-augmented generation (RAG) system where every part is written by hand: document
loading, chunking, tokenization, BM25, dense embeddings, the vector store, hybrid search, prompt
construction and answer citations. The only dependency is `numpy`.

Point it at a folder of documents, ask a question, and it answers from those documents and
tells you which passage each answer came from. With a language model connected (a local Ollama
model or any OpenAI-compatible API) it writes the answer. Without one it falls back to
extractive mode and quotes the best sentence, so everything also works offline.

```
$ ragscratch index examples/docs
indexed 5 documents into 36 chunks (avg 72.9 words, lsa vectors of dim 18) -> .rag_index

$ ragscratch ask "What should I do if my laptop is stolen?"

A lost or stolen device must be reported to the Security team within 1 hour, so that it can be wiped remotely. [1]

Sources:
  [1] examples/docs/security-policy.md - Information Security Policy > Devices

$ ragscratch ask "What is the response time for a SEV2 incident?"

Severity: SEV2; Description: Major feature broken, no workaround; Response time: 30 minutes. [2]

$ ragscratch ask "Who is the CEO?"

I don't know based on the provided documents.
```

Note that the laptop question never uses the word "device", and the SEV2 answer comes from a
row in a Markdown table. Both come up again below.

## Why build it from scratch?

Frameworks make RAG a three-line program, which is great until the answers are wrong and you
have to figure out why. Was the right passage never retrieved? Was it split in half by the
chunker? Did the keyword search miss a synonym? Did the model ignore the context? Building each
stage myself was the best way I found to understand where RAG systems fail and what each knob
actually does.

## How it works

```mermaid
flowchart LR
    subgraph Indexing
        F[files: md, txt, html, pdf] --> L[load + clean]
        L --> C[chunk by sentences<br/>with overlap + section path]
        C --> T[tokenize, stop words, stem]
        T --> B[(BM25 inverted index)]
        C --> E[TF-IDF -> SVD<br/>LSA embeddings]
        E --> V[(vector store)]
    end
    subgraph Answering
        Q[question] --> BQ[BM25 search]
        Q --> DQ[dense search]
        BQ --> R[reciprocal rank fusion]
        DQ --> R
        R --> K[top-k chunks]
        K --> P[numbered context prompt]
        P --> M{LLM configured?}
        M -->|yes| G[LLM answer with citations]
        M -->|no| X[extractive: best sentence]
    end
    B -.-> BQ
    V -.-> DQ
```

### 1. Loading (`documents.py`)

Markdown and text are read as-is. HTML goes through a small `HTMLParser` subclass that drops
`<script>`, `<style>` and `<head>`, keeps the `<title>`, and turns `<h1>`-`<h3>` into Markdown
headings so the chunker can still see the structure. PDFs are read with `pypdf` if it is installed.

### 2. Chunking (`chunking.py`)

The chunker splits a document into sentences and packs whole sentences into chunks of about
180 words. Some rules that turned out to matter:

- **Never cut a sentence in half**, unless that one sentence is longer than the whole budget.
- **Overlap**: each chunk starts with the last ~30 words of the previous one, rounded to whole
  sentences, so a fact sitting on a boundary is still retrievable.
- **Track the heading path.** Every chunk remembers which section it came from
  (`Employee Handbook > Leave policy > Parental leave`). The path is added to the text that gets
  indexed, so a chunk that says "employees receive 20 weeks" is still found by a question about
  *parental leave*, even though those words are only in the heading.
- **Keep tables whole.** A table row like `| SEV2 | Major feature broken | 30 minutes |`
  means nothing without the header row that says the third column is "Response time".
- `# comments` inside fenced code blocks are not section headings.

Every chunk stores character offsets into the original file, so a citation can point at the
exact text.

### 3. Tokenizing (`text.py`)

Lowercase, split on non-alphanumerics, drop stop words (including question filler such as
*many*, *much*, *get*), and run a small suffix-stripping stemmer so that *policy* and *policies*,
or *approve*, *approved* and *approving*, become the same token.

### 4. Lexical search: BM25 (`bm25.py`)

Okapi BM25 over an inverted index (`term -> [(chunk, term frequency)]`):

$$
\text{score}(D, Q) = \sum_{t \in Q} \text{idf}(t) \cdot
\frac{f(t, D)\,(k_1 + 1)}{f(t, D) + k_1 \left(1 - b + b \frac{|D|}{\text{avgdl}}\right)}
\qquad
\text{idf}(t) = \ln\left(1 + \frac{N - n_t + 0.5}{n_t + 0.5}\right)
$$

Rare words count more (idf), repeating a word has diminishing returns (k1 = 1.5), and long chunks
are penalised because they match more words by chance (b = 0.75). BM25 is hard to beat on
exact names, numbers and codes like "SEV2" or "IP43".

### 5. Dense search: LSA embeddings (`embeddings.py`)

BM25 fails when the question uses different words than the document. Dense retrieval maps text
to vectors where related words end up close together. The default embedder is **Latent Semantic
Analysis**, implemented with numpy:

1. Build a TF-IDF matrix *X* (chunks x vocabulary), with sublinear term frequency.
2. Factor it: *X = U S V<sup>T</sup>*.
3. Keep the top *r* singular directions. A chunk's embedding is *X V<sub>r</sub>*, and a
   question is projected the same way.

Dropping the weak directions is what merges words that appear in similar contexts. For example,
"laptop" and "device" both co-occur with "encryption", "security" and "company". It needs no
model download or GPU, and you can inspect every number. It is much weaker than a neural
embedding model, so for real use you can swap in `APIEmbedder`, which calls any OpenAI-compatible
`/embeddings` endpoint (for example Ollama's `nomic-embed-text`):

```bash
EMBED_MODEL=nomic-embed-text ragscratch index docs/ --embedder api
```

### 6. Vector store (`vectorstore.py`)

A numpy matrix of L2-normalised vectors. Cosine similarity is then a single matrix-vector
product, and `argpartition` picks the top k in linear time. For a few tens of thousands of chunks,
exact brute force takes milliseconds. Approximate indexes like HNSW only start to pay off well
beyond that.

### 7. Hybrid search: reciprocal rank fusion (`retrieval.py`)

BM25 scores and cosine similarities are on completely different scales, so they can't be added.
RRF ignores scores and fuses by rank:

$$
\text{rrf}(d) = \sum_{r \in \text{retrievers}} \frac{1}{k + \text{rank}_r(d)}, \qquad k = 60
$$

A chunk ranked well by both retrievers beats a chunk ranked first by only one. Hybrid is the
default.

### 8. Answering (`generation.py`)

**LLM mode.** The top chunks become a numbered context block:

```
Context passages:

[1] (Information Security Policy > Devices)
Company laptops must have full-disk encryption enabled ...

[2] (Kestrel Dynamics Employee Handbook > Equipment)
...

Question: What should I do if my laptop is stolen?
```

The system prompt tells the model to use only the passages, cite them as `[n]`, and reply
"I don't know based on the provided documents." when the answer isn't there. Citations in the
reply are parsed and checked: a `[9]` when only four passages were given is dropped.

**Extractive mode** (no model). Every sentence of the retrieved chunks is scored by how much of
the question's idf-weighted terms it covers, with a small bonus for numeric sentences when the
question asks "how many / how long / when". The best sentence is returned with its citation.
Table rows are rewritten as `Column: value; Column: value` first, which is how the SEV2 answer
above comes out readable. If no sentence covers at least 25% of the question's weight, it
abstains instead of guessing.

## Quickstart

```bash
git clone https://github.com/sahariya-divyansh/rag-from-scratch.git
cd rag-from-scratch
pip install -e .            # add ".[pdf]" for PDF support

ragscratch index examples/docs            # writes .rag_index/
ragscratch ask "How long does the Falcon X2 battery take to charge?"
ragscratch ask "What is the meal allowance?" --show-context
ragscratch search "parental leave" -k 3   # retrieval only
ragscratch chat                           # interactive
```

Options: `--retriever bm25|dense|hybrid`, `-k 4`, `--mode auto|llm|extractive`, `--json`.

### From Python

```python
from ragscratch import RAG

rag = RAG.from_paths("examples/docs", chunk_size=180, overlap=30)
answer = rag.ask("How many days of annual leave do employees get?")
print(answer.text)                 # Full-time employees receive 24 days of paid annual leave per year ... [1]
for hit in answer.sources():
    print(hit.chunk.source, hit.chunk.header)

rag.save("my_index")               # chunks, vectors and embedder state
rag = RAG.load("my_index")
```

## Connecting a language model

Anything that speaks the OpenAI-style `POST /chat/completions` works. Configure it with
environment variables. When `LLM_BASE_URL` or `LLM_MODEL` is set, `--mode auto` switches from
extractive to LLM answers.

| Provider | Settings |
|---|---|
| Ollama (local, free) | `ollama pull llama3.2` then `LLM_MODEL=llama3.2` (base URL defaults to `http://localhost:11434/v1`) |
| LM Studio | `LLM_BASE_URL=http://localhost:1234/v1 LLM_MODEL=<loaded model>` |
| Groq | `LLM_BASE_URL=https://api.groq.com/openai/v1 LLM_MODEL=llama-3.1-8b-instant LLM_API_KEY=...` |
| OpenAI | `LLM_BASE_URL=https://api.openai.com/v1 LLM_MODEL=gpt-4o-mini LLM_API_KEY=...` |

```bash
export LLM_MODEL=llama3.2
ragscratch ask "Can I bring my dog to the office?"
```

The HTTP client is about 20 lines of `urllib` (`http.py`); there is no SDK dependency.

## Project layout

```
src/ragscratch/
  documents.py    loading txt / md / html / pdf
  chunking.py     sentence-aware chunking with overlap, sections, tables
  text.py         tokenizer, stop words, stemmer, sentence splitter
  bm25.py         Okapi BM25 with an inverted index
  embeddings.py   LSA embedder (numpy SVD) and OpenAI-compatible API embedder
  vectorstore.py  cosine similarity search
  retrieval.py    BM25 / dense / hybrid retrievers, reciprocal rank fusion
  generation.py   prompt, LLM answerer, extractive answerer, citation parsing
  llm.py          OpenAI-compatible chat client
  pipeline.py     the RAG class: build, search, ask, save, load
  cli.py          command line interface
examples/docs/    sample corpus: handbook, product manual, security policy, runbook, FAQ
tests/            33 tests, including a fake OpenAI-compatible server for the LLM paths
```

The sample documents describe a made-up drone company, Kestrel Dynamics. Because the company
is fictional, a language model can't answer from memory, and every correct answer has to come
from retrieval.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

The tests cover the stemmer and sentence splitter, chunk offsets/overlap/sections/tables, BM25
properties (idf ordering, term-frequency saturation, length normalisation), RRF math, the
vector store, LSA, end-to-end answers for all three retrievers, save/load round trips, the CLI,
and the LLM and embedding API paths against a local fake server.

## Measuring it

How good is it? "It answered my five test questions" is not an answer. The companion project
[rag-eval-mcp](https://github.com/sahariya-divyansh/rag-eval-mcp) runs this pipeline over a
labelled question set and reports retrieval hit rate, MRR, exact match, token F1 and abstention
accuracy for each retriever. It also exposes the whole thing as an MCP server so an AI assistant
can query and evaluate it directly.

## Limitations

- LSA is a teaching-grade embedder. Use `--embedder api` with a real embedding model for
  serious corpora.
- The stemmer is deliberately simple and English-only.
- Extractive mode returns one sentence. It can't combine facts from two places, which is
  exactly what the LLM mode is for.
- The extractive abstain rule is easy to fool. "Who is the CEO?" is declined, but "Who is the CEO
  of Kestrel Dynamics?" gets an unrelated sentence about the company, because the company name
  alone covers more than 25% of the question's weight. On the labelled question set in
  [rag-eval-mcp](https://github.com/sahariya-divyansh/rag-eval-mcp) it declines only 1 of 6
  unanswerable questions. Raising the threshold refuses more of them, but it also starts
  refusing questions it could answer. An LLM is much better at saying "not in the documents".
- Everything is held in memory, which is fine up to roughly 100k chunks.

## License

MIT
