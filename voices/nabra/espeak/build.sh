#!/usr/bin/env bash
# Build espeak-ng 1.52.0 to WebAssembly with only the Arabic data, for the browser G2P.
#   brew install emscripten cmake      (once)
#   ./build.sh <espeak-ng-data dir>    default: the one bundled with Python's espeakng_loader (what the demo uses)
# Output: ../web/vendor/espeak/espeak-ng.mjs + espeak-ng.wasm (data embedded).
#
# The compiled data files (ar_dict, phontab, phondata, phonindex, intonations, lang/sem/ar) are copied from the
# Python install, not rebuilt, so the browser uses byte-for-byte the same dictionary as the reference pipeline.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
DATA="${1:-$(python3 -c 'import espeakng_loader as e; print(e.get_data_path())' 2>/dev/null || \
  /opt/homebrew/Caskroom/miniforge/base/envs/nabra/bin/python -c 'import espeakng_loader as e; print(e.get_data_path())')}"
WORK="${WORK:-$HERE/.build}"
OUT="$HERE/../web/vendor/espeak"
mkdir -p "$WORK" "$OUT"

if [ ! -d "$WORK/espeak-ng" ]; then
  git clone -q --depth 1 --branch 1.52.0 https://github.com/espeak-ng/espeak-ng "$WORK/espeak-ng"
fi
cd "$WORK"
emcmake cmake -S espeak-ng -B lib -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
  -DUSE_ASYNC=OFF -DUSE_MBROLA=OFF -DUSE_LIBSONIC=OFF -DUSE_LIBPCAUDIO=OFF -DUSE_KLATT=OFF \
  -DUSE_SPEECHPLAYER=OFF -DBUILD_TESTING=OFF -DESPEAK_BUILD_MANPAGES=OFF \
  -DCMAKE_C_FLAGS="-include wchar.h" > cmake.log   # compat/wctype.h macros must come after wchar.h
cmake --build lib --target espeak-ng ucd -j 8 > build.log

# Arabic-only data tree
rm -rf data && mkdir -p data/espeak-ng-data/lang/sem
# en_dict too: espeak switches to English for some input, and the Python install has it
for f in phontab phondata phonindex intonations ar_dict en_dict; do cp "$DATA/$f" data/espeak-ng-data/; done
cp "$DATA/lang/sem/ar" data/espeak-ng-data/lang/sem/ar

UCD=$(find lib -name 'libucd.a' | head -1)
LIB=$(find lib -name 'libespeak-ng.a' | head -1)
emcc -O2 "$HERE/glue.c" "$LIB" "$UCD" -I espeak-ng/src/include -o "$OUT/espeak-ng.mjs" \
  -sMODULARIZE=1 -sEXPORT_ES6=1 -sEXPORT_NAME=createEspeak -sENVIRONMENT=web,worker,node \
  -sALLOW_MEMORY_GROWTH=1 -sFILESYSTEM=1 \
  -sEXPORTED_FUNCTIONS=_nabra_espeak_init,_nabra_espeak_phonemize,_malloc,_free \
  -sEXPORTED_RUNTIME_METHODS=ccall,UTF8ToString \
  --embed-file data/espeak-ng-data@/espeak-ng-data
ls -la "$OUT"
(cd "$DATA" && shasum -a 256 phontab phondata phonindex intonations ar_dict en_dict lang/sem/ar) > "$OUT/DATA_SHA256.txt"
echo "built from espeak-ng 1.52.0 + data in $DATA" >> "$OUT/DATA_SHA256.txt"

