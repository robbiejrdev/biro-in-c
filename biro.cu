// biro.cu -- the `biro` command-line interface for Biro v1.03.
//
// A single binary that links the pure-C BPE tokenizer (tokenizer.c) with the
// pure CUDA C GPT (gpt.cu) and adds a real CLI on top: generation, an
// interactive multi-line completion REPL, validation loss/perplexity,
// tokenize/detokenize, model info, and training passthrough.
//
// Build (see Makefile):
//   gcc -O3 -DTOK_NO_MAIN -c tokenizer.c -o tokenizer.o
//   nvcc -O3 -arch=sm_75 -c biro.cu -o biro.o
//   nvcc -O3 -arch=sm_75 biro.o tokenizer.o -o biro
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <errno.h>
#include <inttypes.h>
#include <stdarg.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/types.h>

#define GPT_NO_MAIN
#include "gpt.cu"

// ---- tokenizer.c library API (compiled as C, linked in) -------------------
extern "C" {
int    bpe_load(const char *path);
size_t bpe_encode(const unsigned char *data, size_t n, uint16_t **out_out);
void   bpe_decode_token(uint16_t id, FILE *out);
size_t bpe_token_text(uint16_t id, char *buf, size_t cap);
uint32_t bpe_vocab(void);
uint32_t bpe_nmerges(void);
}

#define BIRO_VERSION "1.03"

// ------------------------------ small helpers ------------------------------
static void biro_die(int code, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "biro: ");
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    va_end(ap);
    exit(code);
}

static int have_color(void) {
    static int c = -1;
    if (c < 0) {
        const char *nc = getenv("NO_COLOR");
        c = isatty(STDOUT_FILENO) && !(nc && *nc);
    }
    return c;
}
static const char *c_bold(void) { return have_color() ? "\033[1m" : ""; }
static const char *c_dim(void)  { return have_color() ? "\033[2m" : ""; }
static const char *c_cyan(void) { return have_color() ? "\033[36m" : ""; }
static const char *c_reset(void){ return have_color() ? "\033[0m" : ""; }

typedef struct { char *p; size_t n, cap; } SB;

static void sb_reserve(SB *b, size_t extra) {
    if (b->n + extra + 1 <= b->cap) return;
    size_t nc = b->cap ? b->cap * 2 : 256;
    while (nc < b->n + extra + 1) nc *= 2;
    char *np = (char *)realloc(b->p, nc);
    if (!np) biro_die(1, "out of memory");
    b->p = np; b->cap = nc;
}
static void sb_add(SB *b, const void *data, size_t n) {
    sb_reserve(b, n);
    if (n) memcpy(b->p + b->n, data, n);
    b->n += n;
    b->p[b->n] = 0;
}
static void sb_adds(SB *b, const char *s) { sb_add(b, s, strlen(s)); }
static void sb_clear(SB *b) { b->n = 0; if (b->p) b->p[0] = 0; }
static void sb_free(SB *b) { free(b->p); b->p = NULL; b->n = b->cap = 0; }

static int file_readable(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    fclose(f);
    return 1;
}

static void ensure_readable(const char *path, const char *kind) {
    FILE *f = fopen(path, "rb");
    if (f) { fclose(f); return; }
    biro_die(1, "cannot open %s '%s': %s\n"
                "hint: run from the directory containing model.ckpt/model.tok, pass "
                "-m/--model and --tok, or set BIRO_MODEL and BIRO_TOK",
             kind, path, strerror(errno));
}

// Default artifact lookup: $ENV, then ./name, then <dir-of-biro>/name.
static const char *default_artifact(const char *envname, const char *name,
                                    char *buf, size_t cap) {
    const char *e = getenv(envname);
    if (e && *e) return e;
    if (file_readable(name)) return name;
    char exe[4096];
    ssize_t n = readlink("/proc/self/exe", exe, sizeof(exe) - 1);
    if (n > 0) {
        exe[n] = 0;
        char *slash = strrchr(exe, '/');
        if (slash) {
            *slash = 0;
            size_t el = strlen(exe), nl = strlen(name);
            if (el + 1 + nl + 1 <= cap) {
                memcpy(buf, exe, el);
                buf[el] = '/';
                memcpy(buf + el + 1, name, nl + 1);
                if (file_readable(buf)) return buf;
            }
        }
    }
    return name;
}

static unsigned char *read_all_fp(FILE *f, size_t *n_out, const char *what) {
    size_t cap = 1 << 16, n = 0;
    unsigned char *buf = (unsigned char *)malloc(cap + 1);
    if (!buf) biro_die(1, "out of memory");
    for (;;) {
        if (n == cap) {
            cap *= 2;
            unsigned char *nb = (unsigned char *)realloc(buf, cap + 1);
            if (!nb) biro_die(1, "out of memory");
            buf = nb;
        }
        size_t got = fread(buf + n, 1, cap - n, f);
        n += got;
        if (got == 0) {
            if (ferror(f)) biro_die(1, "read error on %s: %s", what, strerror(errno));
            break;
        }
    }
    buf[n] = 0;
    *n_out = n;
    return buf;
}

static unsigned char *read_all_path(const char *path, size_t *n_out) {
    FILE *f = fopen(path, "rb");
    if (!f) biro_die(1, "cannot open '%s': %s", path, strerror(errno));
    unsigned char *buf = read_all_fp(f, n_out, path);
    fclose(f);
    return buf;
}

// Option matching: --long, --long=VALUE, or -x. Returns 1 on match; for the
// bare forms *inline_val is NULL, for --long=VALUE it points at VALUE.
static int opt_is(const char *arg, const char *lng, char shrt, const char **inline_val) {
    size_t n = strlen(lng);
    if (!strcmp(arg, lng)) { *inline_val = NULL; return 1; }
    if (!strncmp(arg, lng, n) && arg[n] == '=') { *inline_val = arg + n + 1; return 1; }
    if (shrt && arg[0] == '-' && arg[1] == shrt && arg[2] == '\0') {
        *inline_val = NULL;
        return 1;
    }
    return 0;
}

static const char *opt_val(int argc, char **argv, int *i,
                           const char *inline_val, const char *optname) {
    if (inline_val) {
        if (!*inline_val) biro_die(2, "option %s requires a value", optname);
        return inline_val;
    }
    if (*i + 1 >= argc) biro_die(2, "option %s requires a value", optname);
    return argv[++(*i)];
}

static int parse_int_range(const char *s, const char *what, int lo, int hi) {
    errno = 0;
    char *end = NULL;
    long v = strtol(s, &end, 10);
    if (errno || end == s || *end || v < lo || v > hi)
        biro_die(2, "invalid %s '%s' (expected an integer in %d..%d)", what, s, lo, hi);
    return (int)v;
}

static float parse_temp(const char *s) {
    errno = 0;
    char *end = NULL;
    float v = strtof(s, &end);
    if (errno || end == s || *end || !isfinite(v) || v < 0.0f || v > 100.0f)
        biro_die(2, "invalid temperature '%s' (expected 0..100; 0 = greedy)", s);
    return v;
}

static uint64_t parse_seed(const char *s) {
    if (s[0] == '-')
        biro_die(2, "invalid seed '%s' (expected a non-negative integer)", s);
    errno = 0;
    char *end = NULL;
    unsigned long long v = strtoull(s, &end, 10);
    if (errno || end == s || *end)
        biro_die(2, "invalid seed '%s' (expected a non-negative integer)", s);
    return (uint64_t)v;
}

// Soft parsers for the REPL (:set must not exit the process on bad input).
static int soft_int(const char *s, int lo, int hi, int *out) {
    if (!s || !*s) return 0;
    errno = 0;
    char *end = NULL;
    long v = strtol(s, &end, 10);
    if (errno || end == s || *end || v < lo || v > hi) return 0;
    *out = (int)v;
    return 1;
}
static int soft_temp(const char *s, float *out) {
    if (!s || !*s) return 0;
    errno = 0;
    char *end = NULL;
    float v = strtof(s, &end);
    if (errno || end == s || *end || !isfinite(v) || v < 0.0f || v > 100.0f) return 0;
    *out = v;
    return 1;
}
static int soft_seed(const char *s, uint64_t *out) {
    if (!s || !*s || s[0] == '-') return 0;
    errno = 0;
    char *end = NULL;
    unsigned long long v = strtoull(s, &end, 10);
    if (errno || end == s || *end) return 0;
    *out = (uint64_t)v;
    return 1;
}

static void fmt_commas(unsigned long long v, char *buf, size_t cap) {
    char tmp[32];
    int n = snprintf(tmp, sizeof(tmp), "%llu", v);
    size_t o = 0;
    for (int i = 0; i < n && o + 1 < cap; i++) {
        if (i > 0 && (n - i) % 3 == 0 && o + 1 < cap) buf[o++] = ',';
        if (o + 1 < cap) buf[o++] = tmp[i];
    }
    if (cap) buf[o < cap ? o : cap - 1] = 0;
}

static double wall_sec(void) { return now_sec(); }

static int ends_with(const char *s, const char *suffix) {
    size_t a = strlen(s), b = strlen(suffix);
    return a >= b && !strcmp(s + a - b, suffix);
}

// ------------------------------ generator ----------------------------------
typedef struct {
    Model *m;
    int *d_win;
    int h_win[CTX];
    int pos;
    float *h_logits;
    float *h_sorted;
    uint64_t seed;
    uint32_t rng;
} Generator;

static void gen_init(Generator *g, Model *m, uint64_t seed) {
    memset(g, 0, sizeof(*g));
    g->m = m; g->seed = seed;
    CHECK(cudaMalloc(&g->d_win, sizeof(int) * CTX));
    g->h_logits = (float *)malloc(sizeof(float) * VOCAB);
    g->h_sorted = (float *)malloc(sizeof(float) * VOCAB);
    if (!g->h_logits || !g->h_sorted) biro_die(1, "out of memory");
}

static void gen_reset(Generator *g) {
    g->pos = 0;
    g->rng = (uint32_t)g->seed * 2654435761u + 99991u;
}

static void gen_push(Generator *g, int tok) {
    if (g->pos < CTX) g->h_win[g->pos++] = tok;
    else {
        memmove(g->h_win, g->h_win + 1, sizeof(int) * (CTX - 1));
        g->h_win[CTX - 1] = tok;
    }
}

// Sample one token given the current context window. temp <= 0 is greedy;
// otherwise temperature + top-k sampling identical to `gpt gen` (so the
// published samples reproduce bit-for-bit).
static int gen_sample(Generator *g, float temp, int topk) {
    CHECK(cudaMemcpy(g->d_win, g->h_win, sizeof(int) * g->pos, cudaMemcpyHostToDevice));
    forward(g->m, g->d_win, 1, g->pos);
    int last = g->pos - 1;
    CHECK(cudaMemcpy(g->h_logits, g->m->logits + (size_t)last * VOCAB,
                     sizeof(float) * VOCAB, cudaMemcpyDeviceToHost));
    float *lg = g->h_logits;
    int picked = -1;

    if (temp <= 0.0f) {
        float best = -1e30f;
        for (int i = 0; i < VOCAB; i++)
            if (lg[i] > best) { best = lg[i]; picked = i; }
    } else {
        for (int i = 0; i < VOCAB; i++) lg[i] /= temp;
        float thresh = -1e30f;
        if (topk > 0 && topk < VOCAB) {
            memcpy(g->h_sorted, lg, sizeof(float) * VOCAB);
            qsort(g->h_sorted, VOCAB, sizeof(float), cmp_desc);
            thresh = g->h_sorted[topk - 1];
        }
        float mx = -1e30f;
        for (int i = 0; i < VOCAB; i++) {
            if (lg[i] < thresh) lg[i] = -1e30f;
            if (lg[i] > mx) mx = lg[i];
        }
        double sum = 0.0;
        int last_valid = VOCAB - 1;
        for (int i = 0; i < VOCAB; i++) {
            if (lg[i] <= -1e29f) { lg[i] = 0.f; continue; }
            float e = expf(lg[i] - mx);
            lg[i] = e;
            sum += e;
            last_valid = i;
        }
        double r = (double)xs32(&g->rng) / 4294967296.0 * sum;
        for (int i = 0; i < VOCAB; i++) {
            r -= (double)lg[i];
            if (r <= 0.0) { picked = i; break; }
        }
        if (picked < 0) picked = last_valid;
    }
    gen_push(g, picked);
    return picked;
}

typedef struct {
    int new_tokens;     // sampled tokens, including a final end-of-text token
    int early;          // stopped on token 0
    int wrote_bytes;
    char last_byte;
} GenResult;

static GenResult gen_run(Generator *g, const uint16_t *prompt, size_t np,
                         int ngen, float temp, int topk, int stop_eot, FILE *out) {
    GenResult r;
    memset(&r, 0, sizeof(r));
    gen_reset(g);
    for (size_t i = 0; i < np; i++) gen_push(g, prompt[i]);
    char tbuf[1024];
    for (int i = 0; i < ngen; i++) {
        int tok = gen_sample(g, temp, topk);
        r.new_tokens++;
        if (tok == 0 && stop_eot) { r.early = 1; break; }
        size_t tl = bpe_token_text((uint16_t)tok, tbuf, sizeof(tbuf));
        if (tl > sizeof(tbuf)) tl = sizeof(tbuf);   // cannot happen: chunks <= 256 bytes
        if (tl) {
            if (fwrite(tbuf, 1, tl, out) != tl)
                biro_die(1, "write error: %s", strerror(errno));
            fflush(out);
            r.wrote_bytes += (int)tl;
            r.last_byte = tbuf[tl - 1];
        }
    }
    return r;
}

// ------------------------------ shared usage -------------------------------
static void common_paths_help(FILE *f) {
    fprintf(f,
        "Model paths:\n"
        "  -m, --model PATH      checkpoint (default: $BIRO_MODEL, ./model.ckpt, or\n"
        "                        next to the biro binary)\n"
        "      --tok PATH        tokenizer  (default: $BIRO_TOK, ./model.tok, or\n"
        "                        next to the biro binary)\n");
}

static void load_common(const char *model_arg, const char *tok_arg,
                        int need_model, int need_tok,
                        const char **model_path, const char **tok_path,
                        char *mbuf, size_t mcap, char *tbuf, size_t tcap) {
    *model_path = model_arg ? model_arg
                            : default_artifact("BIRO_MODEL", "model.ckpt", mbuf, mcap);
    *tok_path = tok_arg ? tok_arg
                        : default_artifact("BIRO_TOK", "model.tok", tbuf, tcap);
    if (need_tok) ensure_readable(*tok_path, "tokenizer");
    if (need_model) ensure_readable(*model_path, "checkpoint");
}

static void load_tokenizer_or_die(const char *tok_path) {
    bpe_load(tok_path);
    if (bpe_vocab() != VOCAB)
        biro_die(1, "tokenizer vocabulary %u does not match model vocabulary %d",
                 bpe_vocab(), VOCAB);
}

// ================================== gen ====================================
static void gen_usage(FILE *f) {
    fprintf(f,
        "%sUsage:%s biro gen [options] [PROMPT...]\n\n"
        "Generate a Python code continuation from a prompt.\n\n"
        "PROMPT is literal text (multiple arguments are joined with spaces),\n"
        "'-' to read the prompt from stdin, or omitted to read stdin when piped.\n"
        "Use --file FILE to read the prompt from a file (or --file - for stdin).\n\n"
        "%sOptions:%s\n"
        "  -f, --file FILE       read the prompt from FILE\n"
        "  -n, --tokens N        number of tokens to generate (default: 200, 0..100000)\n"
        "  -t, --temp X          sampling temperature (default: 0.8; 0 = greedy)\n"
        "  -k, --top-k N         top-k filtering (default: 40; 0 = full vocabulary)\n"
        "  -s, --seed N          random seed (default: 42)\n"
        "  -o, --output FILE     write the generated text to FILE\n"
        "      --only-new        print only the continuation (no prompt)\n"
        "      --no-stop         do not stop at the <|endoftext|> token\n"
        "  -q, --quiet           suppress the statistics line on stderr\n"
        "  -h, --help            show this help\n\n",
        c_bold(), c_reset(), c_bold(), c_reset());
    common_paths_help(f);
    fprintf(f,
        "\n%sText goes to stdout; statistics go to stderr. The prompt is printed\n"
        "first by default, so the output is a complete snippet.\n\n"
        "%sExamples:%s\n"
        "  biro gen \"def add(a, b):\\n\"\n"
        "  biro gen -n 300 -t 0.5 -k 20 \"class Stack:\\n    def __init__(self):\"\n"
        "  biro gen --only-new -f prompt.txt > continuation.py\n"
        "  cat prompt.py | biro gen > completed.py\n",
        c_reset(), c_bold(), c_reset());
}

static int cli_gen(int argc, char **argv) {
    int ngen = 200, topk = 40, stop_eot = 1, only_new = 0, quiet = 0;
    float temp = 0.8f;
    uint64_t seed = 42;
    const char *model_arg = NULL, *tok_arg = NULL, *file_arg = NULL, *out_arg = NULL;
    SB ptext = {0};
    int have_pos = 0;

    for (int i = 2; i < argc; i++) {
        const char *a = argv[i], *iv = NULL;
        if (!strcmp(a, "-h") || !strcmp(a, "--help")) {
            sb_free(&ptext);
            gen_usage(stdout);
            return 0;
        } else if (opt_is(a, "--file", 'f', &iv)) {
            file_arg = opt_val(argc, argv, &i, iv, "--file");
        } else if (opt_is(a, "--tokens", 'n', &iv)) {
            ngen = parse_int_range(opt_val(argc, argv, &i, iv, "--tokens"),
                                   "token count", 0, 100000);
        } else if (opt_is(a, "--temp", 't', &iv)) {
            temp = parse_temp(opt_val(argc, argv, &i, iv, "--temp"));
        } else if (opt_is(a, "--top-k", 'k', &iv)) {
            topk = parse_int_range(opt_val(argc, argv, &i, iv, "--top-k"),
                                   "top-k", 0, VOCAB);
        } else if (opt_is(a, "--seed", 's', &iv)) {
            seed = parse_seed(opt_val(argc, argv, &i, iv, "--seed"));
        } else if (opt_is(a, "--model", 'm', &iv)) {
            model_arg = opt_val(argc, argv, &i, iv, "--model");
        } else if (opt_is(a, "--tok", 0, &iv)) {
            tok_arg = opt_val(argc, argv, &i, iv, "--tok");
        } else if (opt_is(a, "--output", 'o', &iv)) {
            out_arg = opt_val(argc, argv, &i, iv, "--output");
        } else if (!strcmp(a, "--only-new")) {
            only_new = 1;
        } else if (!strcmp(a, "--no-stop")) {
            stop_eot = 0;
        } else if (!strcmp(a, "-q") || !strcmp(a, "--quiet")) {
            quiet = 1;
        } else if (!strcmp(a, "--")) {
            for (i++; i < argc; i++) {
                if (have_pos) sb_add(&ptext, " ", 1);
                sb_adds(&ptext, argv[i]);
                have_pos = 1;
            }
            break;
        } else if (a[0] == '-' && a[1] != '\0') {
            sb_free(&ptext);
            biro_die(2, "unknown option '%s' for 'gen'\nTry 'biro gen --help'", a);
        } else {
            if (have_pos) sb_add(&ptext, " ", 1);
            sb_adds(&ptext, a);
            have_pos = 1;
        }
    }

    if (file_arg && have_pos) {
        sb_free(&ptext);
        biro_die(2, "give the prompt either as text, with --file, or on stdin (not several)\n"
                    "Try 'biro gen --help'");
    }

    unsigned char *prompt = NULL;
    size_t plen = 0;
    int prompt_owned = 1;
    if (file_arg) {
        if (!strcmp(file_arg, "-")) prompt = read_all_fp(stdin, &plen, "stdin");
        else prompt = read_all_path(file_arg, &plen);
    } else if (have_pos) {
        if (ptext.n == 1 && ptext.p[0] == '-') {
            prompt = read_all_fp(stdin, &plen, "stdin");
        } else {
            prompt = (unsigned char *)ptext.p;
            plen = ptext.n;
            prompt_owned = 0;
        }
    } else {
        if (isatty(STDIN_FILENO)) {
            sb_free(&ptext);
            biro_die(2, "no prompt given\nTry 'biro gen \"def add(a, b):\\n\"' or pipe text on stdin");
        }
        prompt = read_all_fp(stdin, &plen, "stdin");
    }
    if (plen == 0) {
        if (prompt_owned) free(prompt);
        sb_free(&ptext);
        biro_die(1, "prompt is empty");
    }

    char mbuf[4096], tbuf[4096];
    const char *model_path, *tok_path;
    load_common(model_arg, tok_arg, 1, 1, &model_path, &tok_path,
                mbuf, sizeof(mbuf), tbuf, sizeof(tbuf));
    load_tokenizer_or_die(tok_path);
    uint16_t *ptoks = NULL;
    size_t np = bpe_encode(prompt, plen, &ptoks);
    if (np == 0) {
        if (prompt_owned) free(prompt);
        sb_free(&ptext);
        biro_die(1, "prompt produced no tokens");
    }

    Model *m = model_new(seed);
    load_ckpt(model_path);
    Generator g;
    gen_init(&g, m, seed);

    FILE *out = stdout;
    if (out_arg) {
        out = fopen(out_arg, "wb");
        if (!out) {
            if (prompt_owned) free(prompt);
            sb_free(&ptext);
            biro_die(1, "cannot open output '%s': %s", out_arg, strerror(errno));
        }
    }

    if (!only_new) {
        if (fwrite(prompt, 1, plen, out) != plen)
            biro_die(1, "write error: %s", strerror(errno));
        fflush(out);
    }

    double t0 = wall_sec();
    GenResult r = gen_run(&g, ptoks, np, ngen, temp, topk, stop_eot, out);
    double dt = wall_sec() - t0;

    int wrote_any = (!only_new && plen > 0) || r.wrote_bytes > 0;
    char last = r.wrote_bytes > 0 ? r.last_byte
                                  : (plen ? (char)prompt[plen - 1] : '\n');
    if (out == stdout && isatty(STDOUT_FILENO) && wrote_any && last != '\n')
        fputc('\n', out);
    fflush(out);
    if (out_arg) fclose(out);

    if (!quiet) {
        double tps = dt > 0.0 ? (double)r.new_tokens / dt : 0.0;
        fprintf(stderr,
                "biro: generated %d token%s in %.2fs (%.0f tok/s) | temp %g, top-k %d, seed %" PRIu64 "%s\n",
                r.new_tokens, r.new_tokens == 1 ? "" : "s", dt, tps,
                temp, topk, seed, r.early ? " | stopped at end-of-text" : "");
        if (out_arg) fprintf(stderr, "biro: wrote %s\n", out_arg);
    }

    free(ptoks);
    if (prompt_owned) free(prompt);
    sb_free(&ptext);
    return 0;
}

// ================================== repl ===================================
typedef struct { int tokens; float temp; int topk; uint64_t seed; } GenOpts;

static void opts_default(GenOpts *o) {
    o->tokens = 200; o->temp = 0.8f; o->topk = 40; o->seed = 42;
}

static void repl_usage(FILE *f) {
    fprintf(f,
        "%sUsage:%s biro repl [options]\n\n"
        "Interactive multi-line Python completion REPL. The model is loaded once\n"
        "and reused for every prompt.\n\n"
        "%sInput:%s\n"
        "  Type a prompt, then press Enter twice (a blank line submits it). Lines\n"
        "  are joined with newlines; no trailing newline is added, so a line with\n"
        "  only spaces lets you end the prompt with indentation.\n\n"
        "%sCommands:%s\n"
        "  :set                  show current settings\n"
        "  :set tokens N         tokens to generate per prompt (default: 200)\n"
        "  :set temp X           temperature, 0 = greedy (default: 0.8)\n"
        "  :set topk N           top-k filtering, 0 = off (default: 40)\n"
        "  :set seed N           random seed (default: 42)\n"
        "  :reset                restore default settings\n"
        "  :cancel               discard the current multi-line prompt\n"
        "  :help                 show this help\n"
        "  :quit                 exit (also :q, :exit, or Ctrl-D)\n\n"
        "%sOptions:%s\n"
        "  -n, --tokens N        initial tokens per prompt (default: 200)\n"
        "  -t, --temp X          initial temperature (default: 0.8)\n"
        "  -k, --top-k N         initial top-k (default: 40)\n"
        "  -s, --seed N          initial seed (default: 42)\n"
        "  -h, --help            show this help\n\n",
        c_bold(), c_reset(), c_bold(), c_reset(), c_bold(), c_reset(),
        c_bold(), c_reset());
    common_paths_help(f);
    fprintf(f,
        "\nWhen stdin is not a terminal, prompts are still submitted on blank lines\n"
        "but banners, prompts, and footers are suppressed, so the output is just\n"
        "the generated continuations.\n\n"
        "%sExample session:%s\n"
        "  $ biro repl\n"
        "  biro> def factorial(n):\n"
        "  ...     if n <= 1:\n"
        "  ...         return 1\n"
        "  ... \n"
        "  --- generating 200 tokens (temp 0.8, top-k 40, seed 42) ---\n"
        "      return n * factorial(n - 1)\n"
        "  --- 200 tokens in 1.21s (165 tok/s) ---\n",
        c_bold(), c_reset());
}

static void repl_help(void) {
    printf("%sREPL commands%s\n", c_bold(), c_reset());
    printf("  :set                  show current settings\n");
    printf("  :set tokens N         tokens to generate per prompt (0..100000)\n");
    printf("  :set temp X           temperature; 0 = greedy (0..100)\n");
    printf("  :set topk N           top-k filtering; 0 = full vocabulary (0..%d)\n", VOCAB);
    printf("  :set seed N           random seed\n");
    printf("  :reset                restore defaults (tokens 200, temp 0.8, top-k 40, seed 42)\n");
    printf("  :cancel               discard the current multi-line prompt\n");
    printf("  :help                 show this help\n");
    printf("  :quit                 exit (also :q, :exit, or Ctrl-D)\n");
    printf("Input: press Enter on an empty line to submit; lines are joined with\n");
    printf("newlines and no trailing newline is added (a whitespace-only line lets\n");
    printf("you end the prompt with indentation).\n");
}

static void opts_print(const GenOpts *o) {
    printf("tokens=%d temp=%g topk=%d seed=%" PRIu64 "\n",
           o->tokens, o->temp, o->topk, o->seed);
}

// Returns 1 if the REPL should exit. `line` is modified by strtok_r.
static int repl_command(char *line, GenOpts *o, SB *buf, int show_ui) {
    char *save = NULL;
    char *cmd = strtok_r(line, " \t", &save);
    if (!cmd) return 0;
    if (!strcmp(cmd, ":quit") || !strcmp(cmd, ":q") || !strcmp(cmd, ":exit")) return 1;
    if (!strcmp(cmd, ":help") || !strcmp(cmd, ":h") || !strcmp(cmd, ":?")) {
        repl_help();
        return 0;
    }
    if (!strcmp(cmd, ":cancel")) {
        sb_clear(buf);
        if (show_ui) printf("%s(input cleared)%s\n", c_dim(), c_reset());
        return 0;
    }
    if (!strcmp(cmd, ":reset")) {
        opts_default(o);
        if (show_ui) { printf("%s(reset) ", c_dim()); opts_print(o); printf("%s", c_reset()); }
        return 0;
    }
    if (!strcmp(cmd, ":set")) {
        char *key = strtok_r(NULL, " \t", &save);
        if (!key) { opts_print(o); return 0; }
        char *val = strtok_r(NULL, " \t", &save);
        char *extra = strtok_r(NULL, " \t", &save);
        if (!val) {
            fprintf(stderr, "biro: :set %s needs a value (try :help)\n", key);
            return 0;
        }
        if (extra) {
            fprintf(stderr, "biro: too many arguments for :set (try :help)\n");
            return 0;
        }
        if (!strcmp(key, "tokens") || !strcmp(key, "n") || !strcmp(key, "ntokens")) {
            int v;
            if (!soft_int(val, 0, 100000, &v)) {
                fprintf(stderr, "biro: tokens must be an integer in 0..100000\n");
                return 0;
            }
            o->tokens = v;
        } else if (!strcmp(key, "temp") || !strcmp(key, "temperature") || !strcmp(key, "t")) {
            float v;
            if (!soft_temp(val, &v)) {
                fprintf(stderr, "biro: temp must be a number in 0..100 (0 = greedy)\n");
                return 0;
            }
            o->temp = v;
        } else if (!strcmp(key, "topk") || !strcmp(key, "top-k") || !strcmp(key, "k")) {
            int v;
            if (!soft_int(val, 0, VOCAB, &v)) {
                fprintf(stderr, "biro: topk must be an integer in 0..%d\n", VOCAB);
                return 0;
            }
            o->topk = v;
        } else if (!strcmp(key, "seed") || !strcmp(key, "s")) {
            uint64_t v;
            if (!soft_seed(val, &v)) {
                fprintf(stderr, "biro: seed must be a non-negative integer\n");
                return 0;
            }
            o->seed = v;
        } else {
            fprintf(stderr, "biro: unknown setting '%s' (try :help)\n", key);
            return 0;
        }
        if (show_ui) { printf("%s(", c_dim()); opts_print(o); printf(")%s\n", c_reset()); }
        return 0;
    }
    fprintf(stderr, "biro: unknown REPL command '%s' (try :help)\n", cmd);
    return 0;
}

static void repl_generate(Generator *g, const char *prompt, size_t plen,
                          const GenOpts *o, int show_ui) {
    g->seed = o->seed;
    uint16_t *ptoks = NULL;
    size_t np = bpe_encode((const unsigned char *)prompt, plen, &ptoks);
    if (show_ui) {
        printf("%s--- generating %d tokens (temp %g, top-k %d, seed %" PRIu64 ") ---%s\n",
               c_dim(), o->tokens, o->temp, o->topk, o->seed, c_reset());
        fflush(stdout);
    }
    double t0 = wall_sec();
    GenResult r = gen_run(g, ptoks, np, o->tokens, o->temp, o->topk, 1, stdout);
    double dt = wall_sec() - t0;
    free(ptoks);
    fflush(stdout);
    if (show_ui) {
        if (r.wrote_bytes > 0 && r.last_byte != '\n') fputc('\n', stdout);
        double tps = dt > 0.0 ? (double)r.new_tokens / dt : 0.0;
        printf("%s--- %d token%s in %.2fs (%.0f tok/s)%s ---%s\n",
               c_dim(), r.new_tokens, r.new_tokens == 1 ? "" : "s", dt, tps,
               r.early ? ", stopped at end-of-text" : "", c_reset());
        fflush(stdout);
    } else {
        if (r.wrote_bytes > 0 && r.last_byte != '\n') { fputc('\n', stdout); fflush(stdout); }
    }
}

static int cli_repl(int argc, char **argv) {
    GenOpts o;
    opts_default(&o);
    const char *model_arg = NULL, *tok_arg = NULL;
    for (int i = 2; i < argc; i++) {
        const char *a = argv[i], *iv = NULL;
        if (!strcmp(a, "-h") || !strcmp(a, "--help")) { repl_usage(stdout); return 0; }
        else if (opt_is(a, "--tokens", 'n', &iv))
            o.tokens = parse_int_range(opt_val(argc, argv, &i, iv, "--tokens"), "token count", 0, 100000);
        else if (opt_is(a, "--temp", 't', &iv))
            o.temp = parse_temp(opt_val(argc, argv, &i, iv, "--temp"));
        else if (opt_is(a, "--top-k", 'k', &iv))
            o.topk = parse_int_range(opt_val(argc, argv, &i, iv, "--top-k"), "top-k", 0, VOCAB);
        else if (opt_is(a, "--seed", 's', &iv))
            o.seed = parse_seed(opt_val(argc, argv, &i, iv, "--seed"));
        else if (opt_is(a, "--model", 'm', &iv))
            model_arg = opt_val(argc, argv, &i, iv, "--model");
        else if (opt_is(a, "--tok", 0, &iv))
            tok_arg = opt_val(argc, argv, &i, iv, "--tok");
        else
            biro_die(2, "unknown option '%s' for 'repl'\nTry 'biro repl --help'", a);
    }

    char mbuf[4096], tbuf[4096];
    const char *model_path, *tok_path;
    load_common(model_arg, tok_arg, 1, 1, &model_path, &tok_path,
                mbuf, sizeof(mbuf), tbuf, sizeof(tbuf));
    load_tokenizer_or_die(tok_path);
    Model *m = model_new(o.seed);
    load_ckpt(model_path);
    Generator g;
    gen_init(&g, m, o.seed);

    int show_ui = isatty(STDIN_FILENO) && isatty(STDOUT_FILENO);
    if (show_ui) {
        printf("%sBiro v%s REPL%s — Python code completion (ctx %d)\n",
               c_bold(), BIRO_VERSION, c_reset(), CTX);
        printf("%sType :help for commands, :quit or Ctrl-D to exit.%s\n",
               c_dim(), c_reset());
        fflush(stdout);
    }

    SB buf = {0};
    char *line = NULL;
    size_t cap = 0;
    for (;;) {
        if (show_ui) {
            fputs(buf.n ? c_cyan() : c_bold(), stdout);
            fputs(buf.n ? "... " : "biro> ", stdout);
            fputs(c_reset(), stdout);
            fflush(stdout);
        }
        errno = 0;
        ssize_t len = getline(&line, &cap, stdin);
        if (len < 0) {
            if (show_ui) fputc('\n', stdout);
            if (buf.n > 0) {
                repl_generate(&g, buf.p, buf.n, &o, show_ui);
                sb_clear(&buf);
            }
            break;
        }
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = 0;
        if (len > 0 && line[0] == ':') {
            if (repl_command(line, &o, &buf, show_ui)) break;
            continue;
        }
        if (len == 0) {
            if (buf.n == 0) continue;
            repl_generate(&g, buf.p, buf.n, &o, show_ui);
            sb_clear(&buf);
            continue;
        }
        if (buf.n > 0) sb_add(&buf, "\n", 1);
        sb_add(&buf, line, (size_t)len);
    }
    free(line);
    sb_free(&buf);
    return 0;
}

// ================================== eval ===================================
static void eval_usage(FILE *f) {
    fprintf(f,
        "%sUsage:%s biro eval [options] [FILE]\n\n"
        "Compute next-token loss and perplexity with the model.\n\n"
        "FILE is a tokenized uint16 shard (e.g. val.bin) or a text file. Input\n"
        "ending in .bin is treated as a token shard, anything else as UTF-8/text\n"
        "to be tokenized first; use --bin or --text to override. With no FILE,\n"
        "text is read from stdin (unless --bin).\n\n"
        "%sOptions:%s\n"
        "  -b, --bin             input is raw little-endian uint16 token IDs\n"
        "      --text            input is text; tokenize it first\n"
        "      --ctx N           context length per window (default: 256, 2..256)\n"
        "      --batch N         number of windows scored (default: 32, 1..32)\n"
        "  -h, --help            show this help\n\n",
        c_bold(), c_reset(), c_bold(), c_reset());
    common_paths_help(f);
    fprintf(f,
        "\nWindows are spread evenly across the input and scored on their next-token\n"
        "targets. Perplexity = exp(loss).\n\n"
        "%sExamples:%s\n"
        "  biro eval val.bin\n"
        "  biro eval --text --ctx 256 corpus_sample.txt\n"
        "  cat validation.py | biro eval --text --batch 8\n",
        c_bold(), c_reset());
}

static int cli_eval(int argc, char **argv) {
    const char *model_arg = NULL, *tok_arg = NULL, *file_arg = NULL;
    int mode = 0; // 0 auto, 1 bin, 2 text
    int ctx = CTX, batch = BATCH;
    for (int i = 2; i < argc; i++) {
        const char *a = argv[i], *iv = NULL;
        if (!strcmp(a, "-h") || !strcmp(a, "--help")) { eval_usage(stdout); return 0; }
        else if (opt_is(a, "--bin", 'b', &iv)) mode = 1;
        else if (!strcmp(a, "--text")) mode = 2;
        else if (opt_is(a, "--ctx", 0, &iv))
            ctx = parse_int_range(opt_val(argc, argv, &i, iv, "--ctx"), "context length", 2, CTX);
        else if (opt_is(a, "--batch", 0, &iv))
            batch = parse_int_range(opt_val(argc, argv, &i, iv, "--batch"), "batch size", 1, BATCH);
        else if (opt_is(a, "--model", 'm', &iv))
            model_arg = opt_val(argc, argv, &i, iv, "--model");
        else if (opt_is(a, "--tok", 0, &iv))
            tok_arg = opt_val(argc, argv, &i, iv, "--tok");
        else if (a[0] == '-' && a[1] != '\0')
            biro_die(2, "unknown option '%s' for 'eval'\nTry 'biro eval --help'", a);
        else if (!file_arg) file_arg = a;
        else biro_die(2, "too many input files (expected at most one)\nTry 'biro eval --help'");
    }

    int input_stdin = !file_arg || !strcmp(file_arg, "-");
    if (mode == 0) {
        mode = (!input_stdin && ends_with(file_arg, ".bin")) ? 1 : 2;
    }
    const char *display = input_stdin ? "<stdin>" : file_arg;

    char mbuf[4096], tbuf[4096];
    const char *model_path, *tok_path;
    load_common(model_arg, tok_arg, 1, mode == 2, &model_path, &tok_path,
                mbuf, sizeof(mbuf), tbuf, sizeof(tbuf));

    uint16_t *toks = NULL;
    size_t ntok = 0, nchars = 0;
    if (mode == 1) {
        unsigned char *raw = NULL;
        size_t nraw = 0;
        if (input_stdin) raw = read_all_fp(stdin, &nraw, "stdin");
        else raw = read_all_path(file_arg, &nraw);
        if (nraw % 2) biro_die(1, "token file has an odd number of bytes (%zu)", nraw);
        ntok = nraw / 2;
        toks = (uint16_t *)malloc(ntok * 2 + 2);
        if (!toks) biro_die(1, "out of memory");
        for (size_t i = 0; i < ntok; i++) {
            uint16_t id = (uint16_t)(raw[2 * i] | ((uint16_t)raw[2 * i + 1] << 8));
            if (id >= VOCAB)
                biro_die(1, "token %zu has id %u, outside vocabulary 0..%d", i, id, VOCAB - 1);
            toks[i] = id;
        }
        free(raw);
    } else {
        load_tokenizer_or_die(tok_path);
        unsigned char *raw = NULL;
        if (input_stdin) raw = read_all_fp(stdin, &nchars, "stdin");
        else raw = read_all_path(file_arg, &nchars);
        if (nchars == 0) biro_die(1, "input is empty");
        ntok = bpe_encode(raw, nchars, &toks);
        free(raw);
    }
    if (ntok < (size_t)ctx + 2) {
        if (toks) free(toks);
        biro_die(1, "not enough tokens to evaluate: have %zu, need at least %d "
                    "(context %d + 2)", ntok, ctx + 2, ctx);
    }

    Model *m = model_new(1);
    load_ckpt(model_path);
    batch_bufs_init();
    float loss = eval_batch(m, toks, ntok, batch, ctx);
    double ppl = exp((double)loss);

    char tb[32], sb[32], cb[32];
    fmt_commas((unsigned long long)ntok, tb, sizeof(tb));
    fmt_commas((unsigned long long)batch * (unsigned long long)ctx, sb, sizeof(sb));
    fmt_commas((unsigned long long)nchars, cb, sizeof(cb));
    printf("%sInput:%s       %s (%s)\n", c_bold(), c_reset(), display,
           mode == 1 ? "uint16 tokens" : "text");
    if (mode == 2)
        printf("%sChars:%s       %s (%.2f chars/token)\n", c_bold(), c_reset(),
               cb, (double)nchars / (double)ntok);
    printf("%sTokens:%s      %s\n", c_bold(), c_reset(), tb);
    printf("%sWindows:%s     %d x %d (%s scored, spread across the input)\n",
           c_bold(), c_reset(), batch, ctx, sb);
    printf("%sLoss:%s        %.4f\n", c_bold(), c_reset(), loss);
    printf("%sPerplexity:%s  %.4f\n", c_bold(), c_reset(), ppl);

    free(toks);
    return 0;
}

// ================================ tokenize =================================
static void tokenize_usage(FILE *f) {
    fprintf(f,
        "%sUsage:%s biro tokenize [options] [TEXT...]\n\n"
        "Encode text to token IDs (default), or decode token IDs back to text (-d).\n"
        "TEXT arguments are joined with spaces; if omitted, input is read from stdin.\n"
        "Use --file FILE to read from a file (--file - for stdin).\n\n"
        "%sOptions:%s\n"
        "  -f, --file FILE       read input from FILE\n"
        "  -d, --decode          decode token IDs to text\n"
        "  -b, --bin             with --decode, read a raw uint16 token file\n"
        "  -s, --stats           print character/token statistics to stderr\n"
        "  -h, --help            show this help\n\n",
        c_bold(), c_reset(), c_bold(), c_reset());
    fprintf(f,
        "%sTokenizer path:%s\n"
        "      --tok PATH        tokenizer (default: $BIRO_TOK, ./model.tok, or\n"
        "                        next to the biro binary)\n",
        c_bold(), c_reset());
    fprintf(f,
        "\n%sExamples:%s\n"
        "  biro tokenize \"def add(a, b):\"\n"
        "  biro tokenize -s -f prompt.txt\n"
        "  biro tokenize -d \"785 1234 99\"\n"
        "  biro tokenize -d -b -f out.bin\n"
        "  biro tokenize -d -b < out.bin\n",
        c_bold(), c_reset());
}

static int cli_tokenize(int argc, char **argv) {
    const char *tok_arg = NULL, *file_arg = NULL;
    int decode = 0, bin = 0, stats = 0;
    SB text = {0};
    int have_pos = 0;
    for (int i = 2; i < argc; i++) {
        const char *a = argv[i], *iv = NULL;
        if (!strcmp(a, "-h") || !strcmp(a, "--help")) {
            sb_free(&text);
            tokenize_usage(stdout);
            return 0;
        } else if (opt_is(a, "--file", 'f', &iv)) {
            file_arg = opt_val(argc, argv, &i, iv, "--file");
        } else if (opt_is(a, "--decode", 'd', &iv)) {
            decode = 1;
        } else if (opt_is(a, "--bin", 'b', &iv)) {
            bin = 1;
        } else if (opt_is(a, "--stats", 's', &iv)) {
            stats = 1;
        } else if (opt_is(a, "--tok", 0, &iv)) {
            tok_arg = opt_val(argc, argv, &i, iv, "--tok");
        } else if (!strcmp(a, "--")) {
            for (i++; i < argc; i++) {
                if (have_pos) sb_add(&text, " ", 1);
                sb_adds(&text, argv[i]);
                have_pos = 1;
            }
            break;
        } else if (a[0] == '-' && a[1] != '\0' &&
                   !(isdigit((unsigned char)a[1]) || a[1] == '.')) {
            sb_free(&text);
            biro_die(2, "unknown option '%s' for 'tokenize'\nTry 'biro tokenize --help'", a);
        } else {
            if (have_pos) sb_add(&text, " ", 1);
            sb_adds(&text, a);
            have_pos = 1;
        }
    }
    if (file_arg && have_pos) {
        sb_free(&text);
        biro_die(2, "give input either as text, with --file, or on stdin (not several)\n"
                    "Try 'biro tokenize --help'");
    }
    if (bin && !decode) {
        sb_free(&text);
        biro_die(2, "--bin is only valid with --decode (it reads a uint16 token file)\n"
                    "Try 'biro tokenize --help'");
    }

    char tbuf[4096];
    const char *tok_path = tok_arg ? tok_arg
                                   : default_artifact("BIRO_TOK", "model.tok", tbuf, sizeof(tbuf));
    ensure_readable(tok_path, "tokenizer");
    load_tokenizer_or_die(tok_path);

    unsigned char *data = NULL;
    size_t n = 0;
    int owns_data = 1;
    if (file_arg) {
        if (!strcmp(file_arg, "-")) data = read_all_fp(stdin, &n, "stdin");
        else data = read_all_path(file_arg, &n);
    } else if (have_pos) {
        data = (unsigned char *)text.p;
        n = text.n;
        owns_data = 0;
    } else {
        data = read_all_fp(stdin, &n, "stdin");
    }

    if (!decode) {
        uint16_t *toks = NULL;
        size_t nt = bpe_encode(data, n, &toks);
        for (size_t i = 0; i < nt; i++)
            printf("%u%c", (unsigned)toks[i], i + 1 < nt ? ' ' : '\n');
        if (nt == 0) putchar('\n');
        if (stats)
            fprintf(stderr, "chars: %zu | tokens: %zu | chars/token: %.2f\n",
                    n, nt, nt ? (double)n / (double)nt : 0.0);
        free(toks);
    } else if (bin) {
        if (have_pos) {
            if (owns_data) free(data);
            sb_free(&text);
            biro_die(2, "--bin reads a uint16 file or stdin; positional text is not allowed\n"
                        "Use --file FILE or pipe the binary on stdin");
        }
        if (n % 2) {
            if (owns_data) free(data);
            sb_free(&text);
            biro_die(1, "token file has an odd number of bytes (%zu)", n);
        }
        uint32_t vocab = bpe_vocab();
        size_t nt = n / 2, bytes = 0;
        char tmp[1024];
        for (size_t i = 0; i < nt; i++) {
            uint16_t id = (uint16_t)(data[2 * i] | ((uint16_t)data[2 * i + 1] << 8));
            if (id >= vocab) {
                if (owns_data) free(data);
                sb_free(&text);
                biro_die(1, "token %zu has id %u, outside vocabulary 0..%u", i, id, vocab - 1);
            }
            if (stats) bytes += bpe_token_text(id, tmp, sizeof(tmp));
            bpe_decode_token(id, stdout);
        }
        fflush(stdout);
        if (stats) fprintf(stderr, "tokens: %zu | bytes: %zu\n", nt, bytes);
    } else {
        uint32_t vocab = bpe_vocab();
        size_t cap = 16, nt = 0;
        uint16_t *ids = (uint16_t *)malloc(sizeof(uint16_t) * cap);
        if (!ids) { if (owns_data) free(data); sb_free(&text); biro_die(1, "out of memory"); }
        size_t i = 0;
        while (i < n) {
            while (i < n && isspace(data[i])) i++;
            if (i >= n) break;
            size_t st = i;
            while (i < n && !isspace(data[i])) i++;
            size_t tl = i - st;
            if (tl == 0 || tl >= 24) {
                free(ids);
                if (owns_data) free(data);
                sb_free(&text);
                biro_die(1, "invalid token ID near byte %zu", st);
            }
            char tok[24];
            memcpy(tok, data + st, tl);
            tok[tl] = 0;
            if (tok[0] == '-' || tok[0] == '+') {
                free(ids);
                if (owns_data) free(data);
                sb_free(&text);
                biro_die(1, "invalid token ID '%s'", tok);
            }
            errno = 0;
            char *end = NULL;
            unsigned long v = strtoul(tok, &end, 10);
            if (errno || end == tok || *end || v >= vocab) {
                free(ids);
                if (owns_data) free(data);
                sb_free(&text);
                biro_die(1, "invalid token ID '%s' (expected 0..%u)", tok, vocab - 1);
            }
            if (nt == cap) {
                cap *= 2;
                uint16_t *nids = (uint16_t *)realloc(ids, sizeof(uint16_t) * cap);
                if (!nids) { free(ids); if (owns_data) free(data); sb_free(&text); biro_die(1, "out of memory"); }
                ids = nids;
            }
            ids[nt++] = (uint16_t)v;
        }
        size_t bytes = 0;
        char tmp[1024];
        for (size_t k = 0; k < nt; k++) {
            if (stats) bytes += bpe_token_text(ids[k], tmp, sizeof(tmp));
            bpe_decode_token(ids[k], stdout);
        }
        fflush(stdout);
        if (stats) fprintf(stderr, "tokens: %zu | bytes: %zu\n", nt, bytes);
        free(ids);
    }

    if (owns_data) free(data);
    sb_free(&text);
    return 0;
}

// ================================== info ===================================
static void info_usage(FILE *f) {
    fprintf(f,
        "%sUsage:%s biro info [options]\n\n"
        "Show checkpoint, tokenizer, and CUDA runtime/device information.\n\n"
        "Options:\n"
        "  -h, --help            show this help\n\n",
        c_bold(), c_reset());
    common_paths_help(f);
}

typedef struct {
    int cfg[6];
    int ntensors;
    unsigned long long nparams;
    unsigned long long file_size;
} CkptInfo;

static CkptInfo inspect_ckpt(const char *path) {
    CkptInfo ci;
    memset(&ci, 0, sizeof(ci));
    FILE *f = fopen(path, "rb");
    if (!f) biro_die(1, "cannot open checkpoint '%s': %s", path, strerror(errno));
    char mg[8];
    if (fread(mg, 1, 8, f) != 8 || memcmp(mg, CKPT_MAGIC, 8) != 0) {
        fclose(f);
        biro_die(1, "'%s' is not a CURGPT01 checkpoint", path);
    }
    if (fread(ci.cfg, 4, 6, f) != 6 || fread(&ci.ntensors, 4, 1, f) != 1) {
        fclose(f);
        biro_die(1, "truncated checkpoint header in '%s'", path);
    }
    if (ci.ntensors <= 0 || ci.ntensors > g_nt + 1024) {
        fclose(f);
        biro_die(1, "implausible tensor count %d in '%s'", ci.ntensors, path);
    }
    for (int t = 0; t < ci.ntensors; t++) {
        int sz = 0;
        if (fread(&sz, 4, 1, f) != 1 || sz <= 0 || sz > 500000000) {
            fclose(f);
            biro_die(1, "bad tensor header %d in '%s'", t, path);
        }
        ci.nparams += (unsigned long long)sz;
        if (fseek(f, (long)sz * 4, SEEK_CUR) != 0) {
            fclose(f);
            biro_die(1, "truncated data for tensor %d in '%s'", t, path);
        }
    }
    long end = ftell(f);
    fclose(f);
    if (end < 0) biro_die(1, "ftell failed on '%s'", path);
    struct stat st;
    if (stat(path, &st) != 0) biro_die(1, "stat failed on '%s': %s", path, strerror(errno));
    ci.file_size = (unsigned long long)st.st_size;
    if ((unsigned long long)end != ci.file_size)
        biro_die(1, "checkpoint '%s' size mismatch: header describes %ld bytes, file has %llu",
                 path, end, ci.file_size);
    return ci;
}

static int cli_info(int argc, char **argv) {
    const char *model_arg = NULL, *tok_arg = NULL;
    for (int i = 2; i < argc; i++) {
        const char *a = argv[i], *iv = NULL;
        if (!strcmp(a, "-h") || !strcmp(a, "--help")) { info_usage(stdout); return 0; }
        else if (opt_is(a, "--model", 'm', &iv))
            model_arg = opt_val(argc, argv, &i, iv, "--model");
        else if (opt_is(a, "--tok", 0, &iv))
            tok_arg = opt_val(argc, argv, &i, iv, "--tok");
        else
            biro_die(2, "unknown option '%s' for 'info'\nTry 'biro info --help'", a);
    }

    char mbuf[4096], tbuf[4096];
    const char *model_path, *tok_path;
    load_common(model_arg, tok_arg, 1, 1, &model_path, &tok_path,
                mbuf, sizeof(mbuf), tbuf, sizeof(tbuf));
    CkptInfo ci = inspect_ckpt(model_path);
    load_tokenizer_or_die(tok_path);
    struct stat tst;
    if (stat(tok_path, &tst) != 0) biro_die(1, "stat failed on '%s': %s", tok_path, strerror(errno));

    char ps[32], fs[32], ts[32];
    fmt_commas(ci.nparams, ps, sizeof(ps));
    fmt_commas(ci.file_size, fs, sizeof(fs));
    fmt_commas((unsigned long long)tst.st_size, ts, sizeof(ts));

    printf("%sBiro v%s%s — pure C / CUDA C GPT for Python code\n\n", c_bold(), BIRO_VERSION, c_reset());
    printf("%sCheckpoint%s\n", c_bold(), c_reset());
    printf("  path        %s\n", model_path);
    printf("  format      CURGPT01 (native CUDA C format)\n");
    printf("  size        %s bytes\n", fs);
    printf("  tensors     %d\n", ci.ntensors);
    printf("  parameters  %s (%.2fM)\n", ps, (double)ci.nparams / 1e6);
    printf("  config      vocab %d | dim %d | layers %d | heads %d | ffn %d | ctx %d\n",
           ci.cfg[0], ci.cfg[1], ci.cfg[2], ci.cfg[3], ci.cfg[5], ci.cfg[4]);
    int want[6] = { VOCAB, DIM, NLAYER, NHEAD, CTX, FF };
    if (memcmp(ci.cfg, want, sizeof(want)) != 0)
        printf("  %swarning:%s checkpoint config differs from this biro build "
               "(vocab %d dim %d layers %d heads %d ffn %d ctx %d)\n",
               c_bold(), c_reset(), want[0], want[1], want[2], want[3], want[5], want[4]);

    printf("\n%sTokenizer%s\n", c_bold(), c_reset());
    printf("  path        %s\n", tok_path);
    printf("  format      CURTOK1 (byte-level BPE)\n");
    printf("  size        %s bytes\n", ts);
    printf("  vocab       %u (1 special + 256 byte tokens + %u merges)\n",
           bpe_vocab(), bpe_nmerges());

    printf("\n%sRuntime%s\n", c_bold(), c_reset());
    int rt = 0;
    if (cudaRuntimeGetVersion(&rt) == cudaSuccess)
        printf("  CUDA        %d.%d\n", rt / 1000, (rt % 1000) / 10);
    else
        printf("  CUDA        unavailable\n");
    int cnt = 0;
    cudaError_t ce = cudaGetDeviceCount(&cnt);
    if (ce == cudaSuccess && cnt > 0) {
        cudaDeviceProp prop;
        if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess)
            printf("  device      %s (compute %d.%d, %llu MiB, %d SMs)\n",
                   prop.name, prop.major, prop.minor,
                   (unsigned long long)(prop.totalGlobalMem >> 20),
                   prop.multiProcessorCount);
        else
            printf("  device      unavailable (%s)\n", cudaGetErrorString(cudaGetLastError()));
    } else {
        printf("  device      unavailable (%s)\n", cudaGetErrorString(ce));
    }
    printf("  build       biro %s\n", BIRO_VERSION);
    return 0;
}

// ================================== train ==================================
static void train_usage(FILE *f) {
    fprintf(f,
        "%sUsage:%s biro train TRAIN.bin VAL.bin OUT.ckpt [STEPS] [LR] [SEED]\n\n"
        "Train a CuraGPT checkpoint from tokenized uint16 .bin shards (same engine\n"
        "as `gpt train`; the released v1.03 model used 2600 steps, lr 1e-3, seed 1337).\n\n"
        "Defaults: STEPS=2000, LR=1e-3, SEED=1337. Training progress and validation\n"
        "loss are printed as training runs; the checkpoint is saved every 500 steps\n"
        "and at the end.\n",
        c_bold(), c_reset());
}

// ================================== main ===================================
static void top_usage(FILE *f) {
    fprintf(f,
        "%sbiro v%s%s — a GPT-style LLM for Python code in pure C / CUDA C\n\n"
        "%sUsage:%s\n"
        "  biro <command> [options]\n\n"
        "%sCommands:%s\n"
        "  gen        Generate a code continuation from a prompt or file\n"
        "  repl       Interactive multi-line completion prompt\n"
        "  eval       Compute loss and perplexity on validation data\n"
        "  tokenize   Encode text to token IDs or decode IDs back to text\n"
        "  info       Show model, tokenizer, and CUDA device information\n"
        "  train      Train a checkpoint from tokenized .bin shards\n"
        "  help       Show this help (or 'biro help <command>')\n\n",
        c_bold(), BIRO_VERSION, c_reset(), c_bold(), c_reset(), c_bold(), c_reset());
    common_paths_help(f);
    fprintf(f,
        "\nArtifacts come from https://huggingface.co/Robbiejr/biroaiv1 (models/v1.03).\n"
        "Put model.ckpt and model.tok next to the binary, in the current directory,\n"
        "or point BIRO_MODEL / BIRO_TOK (or -m / --tok) at them.\n\n"
        "%sQuick start:%s\n"
        "  biro gen \"def add(a, b):\\n\"\n"
        "  biro repl\n"
        "  biro eval val.bin\n"
        "  biro info\n\n"
        "Run 'biro <command> --help' for command options and examples.\n",
        c_bold(), c_reset());
}

static int is_cmd(const char *s, const char *a, const char *b) {
    return !strcmp(s, a) || (b && !strcmp(s, b));
}

int main(int argc, char **argv) {
    if (argc < 2) { top_usage(stdout); return 0; }
    const char *cmd = argv[1];
    if (is_cmd(cmd, "-h", "--help") || !strcmp(cmd, "help")) {
        if (argc >= 3 && strcmp(cmd, "help") == 0) {
            char *h[3] = { (char *)"biro", argv[2], (char *)"--help" };
            if (is_cmd(argv[2], "gen", "generate")) return cli_gen(3, h);
            if (is_cmd(argv[2], "repl", NULL)) return cli_repl(3, h);
            if (is_cmd(argv[2], "eval", NULL)) return cli_eval(3, h);
            if (is_cmd(argv[2], "tokenize", "tok")) return cli_tokenize(3, h);
            if (is_cmd(argv[2], "info", NULL)) return cli_info(3, h);
            if (is_cmd(argv[2], "train", NULL)) { train_usage(stdout); return 0; }
            fprintf(stderr, "biro: unknown command '%s'\nTry 'biro --help'.\n", argv[2]);
            return 2;
        }
        top_usage(stdout);
        return 0;
    }
    if (is_cmd(cmd, "-v", "--version") || !strcmp(cmd, "version")) {
        printf("biro %s (CuraGPT, pure C / CUDA C)\n", BIRO_VERSION);
        return 0;
    }
    if (is_cmd(cmd, "gen", "generate")) return cli_gen(argc, argv);
    if (!strcmp(cmd, "repl")) return cli_repl(argc, argv);
    if (!strcmp(cmd, "eval")) return cli_eval(argc, argv);
    if (is_cmd(cmd, "tokenize", "tok")) return cli_tokenize(argc, argv);
    if (!strcmp(cmd, "info")) return cli_info(argc, argv);
    if (!strcmp(cmd, "train")) {
        if (argc >= 3 && (!strcmp(argv[2], "-h") || !strcmp(argv[2], "--help"))) {
            train_usage(stdout);
            return 0;
        }
        if (argc < 5) {
            fprintf(stderr, "biro: 'train' needs TRAIN.bin, VAL.bin and OUT.ckpt\n\n");
            train_usage(stderr);
            return 2;
        }
        return cmd_train(argc, argv);
    }
    fprintf(stderr, "biro: unknown command '%s'\nTry 'biro --help'.\n", cmd);
    return 2;
}
