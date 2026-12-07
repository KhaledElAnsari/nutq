#!/usr/bin/env python3
"""Static server with the COOP/COEP headers that multi-threaded WASM needs.  python serve.py [port]"""
import http.server, sys

class H(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, ".mjs": "text/javascript",
                      ".wasm": "application/wasm", ".onnx": "application/octet-stream"}
    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        if not self.path.split("?")[0].endswith((".onnx", ".bin", ".wasm")):
            self.send_header("Cache-Control", "no-store")  # always serve the latest page/scripts
        super().end_headers()

port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
print(f"http://localhost:{port}/")
http.server.ThreadingHTTPServer(("", port), H).serve_forever()
