"""A real HTTP model server that replays scripted turns, so the whole loop is tested offline."""

import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer

from valuation_agent.llm import ChatModel


@contextmanager
def scripted_model(turns, requests):
    """`turns`: each a list of (tool, arguments) calls, a string, or {"stop": reason, "calls": [...]}, or {"http": status}."""
    remaining = iter(turns)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send({"data": [{"id": "test-model"}]})

        def do_POST(self):
            requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            turn = next(remaining, "nothing more to say")
            if isinstance(turn, dict) and "http" in turn:
                self.send({"error": "unparsed output"}, turn["http"])
                return
            stop, calls, text = "tool_calls", turn, None
            if isinstance(turn, str):
                stop, calls, text = "stop", [], turn
            elif isinstance(turn, dict):
                stop, calls = turn["stop"], turn["calls"]
            message = {"role": "assistant", "content": text}
            if calls:
                message["tool_calls"] = [
                    {"id": f"c{len(requests)}_{i}", "type": "function",
                     "function": {"name": name, "arguments": a if isinstance(a, str) else json.dumps(a)}}
                    for i, (name, a) in enumerate(calls)]
            self.send({"choices": [{"message": message, "finish_reason": stop}],
                       "usage": {"prompt_tokens": 10, "completion_tokens": 5}})

        def send(self, data, status=200):
            body = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield ChatModel(f"http://127.0.0.1:{server.server_port}/v1", "test-model")
    finally:
        server.shutdown()
        server.server_close()
