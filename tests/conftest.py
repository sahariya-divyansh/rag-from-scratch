import hashlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

DOCS = Path(__file__).resolve().parent.parent / "examples" / "docs"


@pytest.fixture(scope="session")
def docs_dir():
    return DOCS


class FakeLLM:
    """A stand-in for an OpenAI-compatible server: records requests, returns canned replies."""

    def __init__(self):
        self.requests = []
        self.reply = "Employees receive 24 days of paid annual leave per year [1]."

    @staticmethod
    def vector(text, dim=16):
        digest = hashlib.sha256(text.encode()).digest()
        return [b / 255 for b in digest[:dim]]


@pytest.fixture
def fake_llm(monkeypatch):
    fake = FakeLLM()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            fake.requests.append({"path": self.path, "body": body, "auth": self.headers.get("Authorization")})
            if self.path.endswith("/chat/completions"):
                out = {"choices": [{"message": {"role": "assistant", "content": fake.reply}}]}
            elif self.path.endswith("/embeddings"):
                inputs = body["input"] if isinstance(body["input"], list) else [body["input"]]
                out = {"data": [{"index": i, "embedding": fake.vector(t)} for i, t in enumerate(inputs)]}
            else:
                self.send_response(404)
                self.end_headers()
                return
            data = json.dumps(out).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    fake.base_url = f"http://127.0.0.1:{server.server_address[1]}/v1"
    yield fake
    server.shutdown()
