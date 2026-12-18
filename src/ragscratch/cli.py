"""Command line interface.

    ragscratch index examples/docs --out .rag_index
    ragscratch ask "How long does the Falcon X2 battery last?" --index .rag_index
    ragscratch search "parental leave" --index .rag_index -k 3
    ragscratch chat --index .rag_index
"""

import argparse
import json
import sys
import textwrap

from .http import APIError
from .pipeline import RAG, RETRIEVERS


def _print_answer(ans, show_context: bool):
    print(f"\n{ans.text}\n")
    if ans.citations:
        print("Sources:")
        for i in ans.citations:
            h = ans.hits[i - 1]
            print(f"  [{i}] {h.chunk.source} - {h.chunk.header}")
    if show_context:
        print("\nRetrieved context:")
        for i, h in enumerate(ans.hits, 1):
            snippet = textwrap.shorten(h.chunk.text.replace("\n", " "), 220)
            print(f"  [{i}] score={h.score:.4f}  {h.chunk.header}\n      {snippet}")
    print(f"\n(mode: {ans.mode})")


def cmd_index(args):
    rag = RAG(chunk_size=args.chunk_size, overlap=args.overlap, embedder=args.embedder)
    rag.add_paths(args.paths).build()
    rag.save(args.out)
    s = rag.stats()
    print(f"indexed {s['documents']} documents into {s['chunks']} chunks "
          f"(avg {s['avg_chunk_words']} words, {s['embedder']} vectors of dim {s['vector_dim']}) -> {args.out}")


def cmd_ask(args):
    rag = RAG.load(args.index)
    ans = rag.ask(args.question, k=args.k, retriever=args.retriever, mode=args.mode)
    if args.json:
        print(json.dumps(ans.to_dict(), indent=2, ensure_ascii=False))
    else:
        _print_answer(ans, args.show_context)


def cmd_search(args):
    rag = RAG.load(args.index)
    for h in rag.search(args.query, k=args.k, retriever=args.retriever):
        print(f"{h.rank}. score={h.score:.4f}  {h.chunk.source} - {h.chunk.header}")
        print(textwrap.indent(textwrap.fill(h.chunk.text.replace("\n", " "), 100), "   "), "\n")


def cmd_chat(args):
    rag = RAG.load(args.index)
    print(f"Loaded {rag.stats()['chunks']} chunks. Ask a question (empty line or Ctrl-D to quit).")
    while True:
        try:
            q = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            break
        try:
            _print_answer(rag.ask(q, k=args.k, retriever=args.retriever, mode=args.mode), args.show_context)
        except APIError as e:
            print(f"error: {e}")


def cmd_info(args):
    print(json.dumps(RAG.load(args.index).stats(), indent=2))


def main(argv=None):
    p = argparse.ArgumentParser(prog="ragscratch", description="Ask questions about your documents.")
    sub = p.add_subparsers(dest="command", required=True)

    def query_opts(sp):
        sp.add_argument("--index", default=".rag_index", help="index directory (default .rag_index)")
        sp.add_argument("-k", type=int, default=4, help="number of chunks to retrieve")
        sp.add_argument("--retriever", choices=RETRIEVERS, default="hybrid")

    sp = sub.add_parser("index", help="chunk and index files or folders")
    sp.add_argument("paths", nargs="+")
    sp.add_argument("--out", default=".rag_index")
    sp.add_argument("--chunk-size", type=int, default=180, help="target words per chunk")
    sp.add_argument("--overlap", type=int, default=30, help="words repeated between chunks")
    sp.add_argument("--embedder", choices=["lsa", "api"], default="lsa")
    sp.set_defaults(func=cmd_index)

    for name, func, helptext in (("ask", cmd_ask, "answer a question"), ("chat", cmd_chat, "interactive Q&A")):
        sp = sub.add_parser(name, help=helptext)
        if name == "ask":
            sp.add_argument("question")
            sp.add_argument("--json", action="store_true", help="print the full answer as JSON")
        query_opts(sp)
        sp.add_argument("--mode", choices=["auto", "llm", "extractive"], default="auto",
                        help="auto uses an LLM when LLM_BASE_URL or LLM_MODEL is set")
        sp.add_argument("--show-context", action="store_true")
        sp.set_defaults(func=func)

    sp = sub.add_parser("search", help="show the retrieved chunks only")
    sp.add_argument("query")
    query_opts(sp)
    sp.set_defaults(func=cmd_search)

    sp = sub.add_parser("info", help="print index statistics")
    sp.add_argument("--index", default=".rag_index")
    sp.set_defaults(func=cmd_info)

    args = p.parse_args(argv)
    try:
        args.func(args)
    except (APIError, FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
