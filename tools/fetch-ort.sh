#!/usr/bin/env bash
# Puts onnxruntime-web (the three files the pages use) into <dir>/vendor/ort/. It is not kept in git.
#   tools/fetch-ort.sh voices/kareem/web            one folder
#   tools/fetch-ort.sh                              every voices/*/web folder and demo/
set -euo pipefail
VERSION=1.31.1
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
FILES="ort.webgpu.min.mjs ort-wasm-simd-threaded.asyncify.mjs ort-wasm-simd-threaded.asyncify.wasm"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
(cd "$TMP" && npm pack --silent "onnxruntime-web@$VERSION" >/dev/null && tar -xzf onnxruntime-web-$VERSION.tgz)
dirs=("$@")
[ ${#dirs[@]} -eq 0 ] && dirs=("$ROOT"/voices/*/web "$ROOT/demo")
for d in "${dirs[@]}"; do
  [ -d "$d" ] || continue
  [ -L "$d/vendor/ort" ] && { echo "skip $d/vendor/ort (a link)"; continue; }
  mkdir -p "$d/vendor/ort"
  for f in $FILES; do cp "$TMP/package/dist/$f" "$d/vendor/ort/"; done
  echo "onnxruntime-web $VERSION -> $d/vendor/ort/"
done
