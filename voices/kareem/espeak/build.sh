#!/usr/bin/env bash
# Build espeak-ng to WebAssembly for Kareem's browser G2P, matching piper-tts 1.8.0 exactly:
#   same espeak-ng source commit (724808c, pinned in piper1-gpl v1.8.0 CMakeLists.txt),
#   same compiled data files (copied from the piper-tts install, not rebuilt), same calls (glue.c).
#   brew install emscripten cmake      (once)
#   ./build.sh [<piper espeak-ng-data dir>]     default: the kareem conda env's piper-tts install
# Output: ../web/vendor/espeak/espeak-ng.mjs + espeak-ng.wasm (Arabic data embedded) + DATA_SHA256.txt
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PY=/opt/homebrew/Caskroom/miniforge/base/envs/kareem/bin/python
DATA="${1:-$($PY -c 'import piper,os; print(os.path.join(os.path.dirname(piper.__file__), "espeak-ng-data"))')}"
COMMIT=724808c
WORK="${WORK:-$HERE/.build}"
OUT="$HERE/../web/vendor/espeak"
mkdir -p "$WORK" "$OUT"

if [ ! -d "$WORK/espeak-ng" ]; then
  git clone -q https://github.com/espeak-ng/espeak-ng "$WORK/espeak-ng"
fi
git -C "$WORK/espeak-ng" checkout -q "$COMMIT"
cd "$WORK"
emcmake cmake -S espeak-ng -B lib -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
  -DUSE_ASYNC=OFF -DUSE_MBROLA=OFF -DUSE_LIBSONIC=OFF -DUSE_LIBPCAUDIO=OFF -DUSE_KLATT=OFF \
  -DUSE_SPEECHPLAYER=OFF -DBUILD_TESTING=OFF -DESPEAK_BUILD_MANPAGES=OFF \
  -DCMAKE_C_FLAGS="-include wchar.h" > cmake.log   # compat/wctype.h macros must come after wchar.h
cmake --build lib --target espeak-ng ucd -j 8 > build.log

# Arabic-only data tree (+ en_dict: espeak switches to English for Latin words)
rm -rf data && mkdir -p data/espeak-ng-data/lang/sem
for f in phontab phondata phonindex intonations ar_dict en_dict; do cp "$DATA/$f" data/espeak-ng-data/; done
cp "$DATA/lang/sem/ar" data/espeak-ng-data/lang/sem/ar

UCD=$(find lib -name 'libucd.a' | head -1)
LIB=$(find lib -name 'libespeak-ng.a' | head -1)
emcc -O2 "$HERE/glue.c" "$LIB" "$UCD" -I espeak-ng/src/include -o "$OUT/espeak-ng.mjs" \
  -sMODULARIZE=1 -sEXPORT_ES6=1 -sEXPORT_NAME=createEspeak -sENVIRONMENT=web,worker,node \
  -sALLOW_MEMORY_GROWTH=1 -sFILESYSTEM=1 -sINCOMING_MODULE_JS_API=wasmBinary,locateFile \
  -sEXPORTED_FUNCTIONS=_kareem_espeak_init,_kareem_espeak_clauses,_malloc,_free \
  -sEXPORTED_RUNTIME_METHODS=ccall,UTF8ToString \
  --embed-file data/espeak-ng-data@/espeak-ng-data
(cd "$DATA" && shasum -a 256 phontab phondata phonindex intonations ar_dict en_dict lang/sem/ar) > "$OUT/DATA_SHA256.txt"
echo "built from espeak-ng $COMMIT (piper-tts 1.8.0 pin) + data in $DATA" >> "$OUT/DATA_SHA256.txt"
ls -la "$OUT"

