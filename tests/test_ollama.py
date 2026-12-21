import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

from leaselab.llm import OllamaModel, make_model


class FakeOllama(BaseHTTPRequestHandler):
    seen: list = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        FakeOllama.seen.append((self.path, body))
        out = json.dumps({"message": {"content": '{"status": "not_stated", "answer": "x", "citations": []}'},
                          "prompt_eval_count": 120, "eval_count": 15}).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


class Ollama(unittest.TestCase):
    def test_talks_to_the_local_ollama_chat_api(self):
        server = HTTPServer(("127.0.0.1", 0), FakeOllama)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            m = OllamaModel("ollama:qwen2.5:7b", host=f"http://127.0.0.1:{server.server_port}")
            reply = m.complete("system rules", "question")
            path, body = FakeOllama.seen[-1]
            self.assertEqual(path, "/api/chat")
            self.assertEqual(body["model"], "qwen2.5:7b")
            self.assertEqual(body["format"], "json")
            self.assertEqual(body["messages"][0], {"role": "system", "content": "system rules"})
            self.assertIn("not_stated", reply)
            self.assertEqual(m.last_usage["input_tokens"], 120)
        finally:
            server.shutdown()
            server.server_close()

    def test_unreachable_ollama_gives_a_clear_message(self):
        m = OllamaModel("ollama:qwen2.5:7b", host="http://127.0.0.1:9")
        with self.assertRaisesRegex(RuntimeError, "Is it running"):
            m.complete("s", "u")

    def test_model_names_pick_the_right_backend(self):
        self.assertIsInstance(make_model("ollama:llama3.1:8b"), OllamaModel)


if __name__ == "__main__":
    unittest.main()
