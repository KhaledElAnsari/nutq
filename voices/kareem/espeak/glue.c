// Minimal espeak-ng -> WASM glue for Kareem (Piper): calls espeak-ng exactly like Piper's espeakbridge.c
// (piper-tts 1.8.0): espeak_TextToPhonemesWithTerminator(CHARS_AUTO, PHONEMES_IPA), one clause per call,
// terminator classified into . ? ! , : ; and an end-of-sentence flag.
// Returns all clauses in one string: clause\x1Eclause..., each clause = phonemes \x1F terminator \x1F eos(0|1).
#include <emscripten/emscripten.h>
#include <espeak-ng/speak_lib.h>
#include <stdlib.h>
#include <string.h>

#define CLAUSE_INTONATION_FULL_STOP 0x00000000
#define CLAUSE_INTONATION_COMMA 0x00001000
#define CLAUSE_INTONATION_QUESTION 0x00002000
#define CLAUSE_INTONATION_EXCLAMATION 0x00003000
#define CLAUSE_TYPE_CLAUSE 0x00040000
#define CLAUSE_TYPE_SENTENCE 0x00080000
#define CLAUSE_PERIOD (40 | CLAUSE_INTONATION_FULL_STOP | CLAUSE_TYPE_SENTENCE)
#define CLAUSE_COMMA (20 | CLAUSE_INTONATION_COMMA | CLAUSE_TYPE_CLAUSE)
#define CLAUSE_QUESTION (40 | CLAUSE_INTONATION_QUESTION | CLAUSE_TYPE_SENTENCE)
#define CLAUSE_EXCLAMATION (45 | CLAUSE_INTONATION_EXCLAMATION | CLAUSE_TYPE_SENTENCE)
#define CLAUSE_COLON (30 | CLAUSE_INTONATION_FULL_STOP | CLAUSE_TYPE_CLAUSE)
#define CLAUSE_SEMICOLON (30 | CLAUSE_INTONATION_COMMA | CLAUSE_TYPE_CLAUSE)

static char *out = NULL;
static size_t out_cap = 0, len = 0;

static void put(const char *s, size_t n) {
    if (len + n + 1 > out_cap) { out_cap = (len + n + 1) * 2; out = realloc(out, out_cap); }
    memcpy(out + len, s, n); len += n; out[len] = 0;
}

EMSCRIPTEN_KEEPALIVE int kareem_espeak_init(const char *path, const char *voice) {
    if (espeak_Initialize(AUDIO_OUTPUT_SYNCHRONOUS, 0, path, 0) < 0) return -1;
    return espeak_SetVoiceByName(voice) == EE_OK ? 0 : -2;
}

EMSCRIPTEN_KEEPALIVE const char *kareem_espeak_clauses(const char *text) {
    const void *ptr = text;
    len = 0; put("", 0);
    int first = 1;
    while (ptr != NULL) {
        int terminator = 0;
        const char *t = "";
        const char *ph = espeak_TextToPhonemesWithTerminator(&ptr, espeakCHARS_AUTO, espeakPHONEMES_IPA, &terminator);
        terminator &= 0x000FFFFF;
        if (terminator == CLAUSE_PERIOD) t = ".";
        else if (terminator == CLAUSE_QUESTION) t = "?";
        else if (terminator == CLAUSE_EXCLAMATION) t = "!";
        else if (terminator == CLAUSE_COMMA) t = ",";
        else if (terminator == CLAUSE_COLON) t = ":";
        else if (terminator == CLAUSE_SEMICOLON) t = ";";
        if (!first) put("\x1E", 1);
        first = 0;
        if (ph) put(ph, strlen(ph));
        put("\x1F", 1); put(t, strlen(t)); put("\x1F", 1);
        put((terminator & CLAUSE_TYPE_SENTENCE) == CLAUSE_TYPE_SENTENCE ? "1" : "0", 1);
    }
    return out;
}
