#!/usr/bin/env python3
"""Static server with the COOP/COEP headers that multi-threaded WASM needs.
   python3 tools/serve.py [dir] [port]          e.g. python3 tools/serve.py dist/site 8080"""
import functools, http.server, sys

class H(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, ".mjs": "text/javascript",
                      ".js": "text/javascript", ".wasm": "application/wasm", ".onnx": "application/octet-stream"}
    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

root = sys.argv[1] if len(sys.argv) > 1 else "."
port = int(sys.argv[2]) if len(sys.argv) > 2 else 8080
print(f"http://localhost:{port}/  (serving {root})")
http.server.ThreadingHTTPServer(("", port), functools.partial(H, directory=root)).serve_forever()
