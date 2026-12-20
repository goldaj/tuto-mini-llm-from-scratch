import json
import unittest
from http.server import BaseHTTPRequestHandler,HTTPServer
import threading
from pretrained_llm.gguf import commands,LocalServerBackend

class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        data=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert self.path=="/v1/chat/completions" and data["messages"][0]["content"]=="Bonjour"
        out=json.dumps({"choices":[{"message":{"content":"Salut"}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length",str(len(out)))
        self.end_headers()
        self.wfile.write(out)
    def log_message(self,*args): pass

class GGUFTests(unittest.TestCase):
    def test_plan_and_local_client(self):
        plan=commands("model","convert.py","quantize","f16.gguf","model.gguf")
        self.assertEqual(plan[1][-1],"Q4_K_M")
        with self.assertRaises(ValueError): LocalServerBackend("http://example.org:8080")
        with HTTPServer(("127.0.0.1",0),Handler) as server:
            thread=threading.Thread(target=server.serve_forever)
            thread.start()
            try:
                backend=LocalServerBackend(f"http://127.0.0.1:{server.server_port}")
                self.assertEqual(backend.reply([{"role":"user","content":"Bonjour"}]),"Salut")
            finally:
                server.shutdown()
                thread.join()
