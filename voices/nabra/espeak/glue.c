// Minimal espeak-ng -> WASM glue: text -> IPA phonemes, exactly as Python's phonemizer
// (EspeakWrapper.text_to_phonemes with tie=True) calls espeak-ng.
#include <emscripten/emscripten.h>
#include <espeak-ng/speak_lib.h>
#include <stdlib.h>
#include <string.h>

static char *out = NULL;
static size_t out_cap = 0;

// path: folder holding espeak-ng-data (embedded in the WASM file system); voice: e.g. "ar"
EMSCRIPTEN_KEEPALIVE int nabra_espeak_init(const char *path, const char *voice) {
    if (espeak_Initialize(0x02 /* AUDIO_OUTPUT_SYNCHRONOUS */, 0, path, 0) <= 0) return -1;
    return espeak_SetVoiceByName(voice) == EE_OK ? 0 : -2;
}

// phonemizer: text_mode 1 (UTF-8); phonemes_mode = IPA (0x02) | tie (0x01 << 7) | U+0361 << 8.
// espeak returns one clause per call; phonemizer joins the clauses with ' '.
EMSCRIPTEN_KEEPALIVE const char *nabra_espeak_phonemize(const char *text) {
    const void *ptr = text;
    const int mode = 0x02 | (0x01 << 7) | (0x0361 << 8);
    size_t len = 0;
    int first = 1;
    while (ptr != NULL) {
        const char *ph = espeak_TextToPhonemes(&ptr, espeakCHARS_UTF8, mode);
        if (!ph || !*ph) continue;  // phonemizer skips empty results (`if phonemes:`)
        size_t n = strlen(ph);
        if (len + n + 2 > out_cap) {
            out_cap = (len + n + 2) * 2;
            out = realloc(out, out_cap);
        }
        if (!first) out[len++] = ' ';
        memcpy(out + len, ph, n);
        len += n;
        first = 0;
    }
    if (!out) { out_cap = 1; out = malloc(1); }
    out[len] = 0;
    return out;
}
