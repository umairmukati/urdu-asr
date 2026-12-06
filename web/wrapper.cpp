// Browser entry points around transcribe.cpp (single-threaded WebAssembly, so it runs on static
// hosting such as GitHub Pages without cross-origin isolation): load a GGUF from the in-memory file
// system, transcribe 16 kHz mono float PCM, return the text.
#include <emscripten/emscripten.h>
#include <stdio.h>
#include "transcribe.h"

static struct transcribe_session * g_session = NULL;

extern "C" EMSCRIPTEN_KEEPALIVE int tc_load(const char * path) {
    if (g_session) { transcribe_session_free(g_session); g_session = NULL; }
    transcribe_init_backends_default();
    struct transcribe_session_params sp;
    transcribe_session_params_init(&sp);
    sp.n_threads = 1;
    int st = (int)transcribe_open(path, NULL, &sp, &g_session);
    if (st != 0) fprintf(stderr, "transcribe_open: %s\n", transcribe_status_string(st));
    return st;
}

extern "C" EMSCRIPTEN_KEEPALIVE const char * tc_run(const float * pcm, int n, const char * lang) {
    if (!g_session) return "";
    struct transcribe_run_params p;
    transcribe_run_params_init(&p);
    p.language = lang;
    int st = (int)transcribe_run(g_session, pcm, n, &p);
    if (st != 0) {                       // a model without a language input refuses the hint
        transcribe_run_params_init(&p);
        st = (int)transcribe_run(g_session, pcm, n, &p);
    }
    if (st != 0) { fprintf(stderr, "transcribe_run: %s\n", transcribe_status_string(st)); return ""; }
    return transcribe_full_text(g_session);
}
