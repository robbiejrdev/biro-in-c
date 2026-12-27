// tokenizer.c -- pure C byte-level BPE tokenizer for CuraGPT.
//
// Token ids: 0 = <|endoftext|>, 1..256 = raw bytes 0..255, 257.. = BPE merges.
// Everything (chunking, pair counting, merge application, decode) is C.
//
// Usage:
//   tok train  corpus.txt vocab_size out.tok [max_chars]
//   tok encode out.tok corpus.txt out.bin
//   tok decode out.tok in.bin out.txt
//   tok info   out.tok
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <ctype.h>
#include <limits.h>

#define CHUNK_LIMIT 256
static const char SEP[] = "\n<|endoftext|>\n";
#define SEPLEN ((int)sizeof(SEP) - 1)

static void die(const char *msg) { fprintf(stderr, "error: %s\n", msg); exit(1); }

static uint64_t hash64(const void *data, size_t len) {
    const unsigned char *p = (const unsigned char *)data;
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < len; i++) { h ^= p[i]; h *= 1099511628211ULL; }
    return h ? h : 1;
}

// ---------------------------------------------------------------------------
// Chunk scanner shared by train + encode. Returns 2 on document separator,
// 1 on a chunk, 0 at end of input.
// ---------------------------------------------------------------------------
static int starts_sep(const unsigned char *s, size_t n, size_t p) {
    return p + (size_t)SEPLEN <= n && memcmp(s + p, SEP, SEPLEN) == 0;
}

static int next_chunk(const unsigned char *s, size_t n, size_t *pos, size_t *start, size_t *len) {
    size_t p = *pos;
    if (p >= n) return 0;
    if (starts_sep(s, n, p)) { *pos = p + SEPLEN; return 2; }
    unsigned char c = s[p];
    size_t st = p;
    if (isspace(c)) {
        while (p < n && isspace(s[p]) && p - st < CHUNK_LIMIT) {
            if (starts_sep(s, n, p)) break;
            p++;
        }
    } else if (isalpha(c) || c == '_') {
        p++;
        while (p < n && (isalnum(s[p]) || s[p] == '_') && p - st < CHUNK_LIMIT) p++;
    } else if (isdigit(c)) {
        p++;
        while (p < n && isdigit(s[p]) && p - st < CHUNK_LIMIT) p++;
    } else {
        p++;
    }
    *start = st; *len = p - st; *pos = p;
    return 1;
}

// ===========================================================================
//                          BPE TRAINING
// ===========================================================================
typedef struct { uint64_t hash; uint64_t off; uint32_t len; int32_t wid; } WSlot;
static WSlot *wtab = NULL; static uint64_t wcap = 0, wused = 0;
static uint16_t **wtok = NULL; static int *wlen = NULL; static int64_t *wcount = NULL;
static int nwords = 0, capwords = 0;
static uint16_t *scratch = NULL;

static void wtab_grow(void) {
    uint64_t nc = wcap ? wcap * 2 : (1u << 20);
    WSlot *nt = (WSlot *)calloc(nc, sizeof(WSlot));
    if (!nt) die("oom wtab");
    for (uint64_t i = 0; i < wcap; i++) {
        if (!wtab[i].hash) continue;
        uint64_t j = wtab[i].hash & (nc - 1);
        while (nt[j].hash) j = (j + 1) & (nc - 1);
        nt[j] = wtab[i];
    }
    free(wtab); wtab = nt; wcap = nc;
}

static int32_t wfind_or_add(const unsigned char *s, uint32_t len) {
    if (wcap == 0 || wused * 10 > wcap * 7) wtab_grow();
    uint64_t h = hash64(s, len);
    uint64_t j = h & (wcap - 1);
    while (wtab[j].hash) {
        if (wtab[j].hash == h && wtab[j].len == len &&
            memcmp((const unsigned char *)(uintptr_t)wtab[j].off, s, len) == 0)
            return wtab[j].wid;
        j = (j + 1) & (wcap - 1);
    }
    if (nwords == capwords) {
        capwords = capwords ? capwords * 2 : (1 << 20);
        wtok = (uint16_t **)realloc(wtok, sizeof(uint16_t *) * capwords);
        wlen = (int *)realloc(wlen, sizeof(int) * capwords);
        wcount = (int64_t *)realloc(wcount, sizeof(int64_t) * capwords);
        if (!wtok || !wlen || !wcount) die("oom words");
    }
    int32_t wid = nwords++;
    uint16_t *t = (uint16_t *)malloc(sizeof(uint16_t) * (len ? len : 1));
    if (!t) die("oom tokens");
    for (uint32_t i = 0; i < len; i++) t[i] = (uint16_t)(s[i] + 1);
    wtok[wid] = t; wlen[wid] = (int)len; wcount[wid] = 0;
    wtab[j].hash = h; wtab[j].off = (uint64_t)(uintptr_t)s; wtab[j].len = len; wtab[j].wid = wid;
    wused++;
    return wid;
}

// ---- pair table (chained hash, stable entry indices) + indexed max-heap ----
typedef struct { uint64_t key; int64_t count; int32_t hpos; int32_t next; } PEntry;
static PEntry *pent = NULL; static int32_t npent = 0, cappent = 0;
static int32_t *pbuck = NULL; static uint64_t pbmask = 0;
static int32_t *heap = NULL; static int hn = 0, hcap = 0;

static void pb_init(uint64_t nb) { pbuck = (int32_t *)malloc(sizeof(int32_t) * nb); if (!pbuck) die("oom pair buckets"); for (uint64_t i = 0; i < nb; i++) pbuck[i] = -1; pbmask = nb - 1; }
static void pb_grow(void) {
    uint64_t nb = (pbmask + 1) * 2;
    int32_t *nbk = (int32_t *)malloc(sizeof(int32_t) * nb);
    if (!nbk) die("oom pair buckets");
    for (uint64_t i = 0; i < nb; i++) nbk[i] = -1;
    for (int32_t e = 0; e < npent; e++) {
        uint64_t b = (pent[e].key * 11400714819323198485ULL) >> 32;
        b &= nb - 1;
        pent[e].next = nbk[b]; nbk[b] = e;
    }
    free(pbuck); pbuck = nbk; pbmask = nb - 1;
}
static inline uint64_t pkey(uint32_t a, uint32_t b) { return ((uint64_t)a << 32) | b; }
static int32_t pair_find(uint64_t key) {
    uint64_t b = ((key * 11400714819323198485ULL) >> 32) & pbmask;
    for (int32_t e = pbuck[b]; e >= 0; e = pent[e].next) if (pent[e].key == key) return e;
    return -1;
}
static int32_t pair_new(uint64_t key) {
    if (npent == cappent) {
        cappent = cappent ? cappent * 2 : (1 << 20);
        pent = (PEntry *)realloc(pent, sizeof(PEntry) * cappent);
        if (!pent) die("oom pairs");
    }
    if ((uint64_t)npent * 2 > (pbmask + 1)) pb_grow();
    int32_t e = npent++;
    uint64_t b = ((key * 11400714819323198485ULL) >> 32) & pbmask;
    pent[e].key = key; pent[e].count = 0; pent[e].hpos = -1; pent[e].next = pbuck[b]; pbuck[b] = e;
    return e;
}
static void heap_swap(int i, int j) {
    int32_t a = heap[i], b = heap[j];
    heap[i] = b; heap[j] = a;
    pent[b].hpos = i; pent[a].hpos = j;
}
static void heap_up(int i) {
    while (i > 0) {
        int p = (i - 1) / 2;
        if (pent[heap[p]].count < pent[heap[i]].count) { heap_swap(p, i); i = p; } else break;
    }
}
static void heap_down(int i) {
    for (;;) {
        int l = 2 * i + 1, r = l + 1, b = i;
        if (l < hn && pent[heap[l]].count > pent[heap[b]].count) b = l;
        if (r < hn && pent[heap[r]].count > pent[heap[b]].count) b = r;
        if (b == i) break;
        heap_swap(i, b); i = b;
    }
}
static void heap_push(int32_t e) {
    if (hn == hcap) { hcap = hcap ? hcap * 2 : (1 << 20); heap = (int32_t *)realloc(heap, sizeof(int32_t) * hcap); if (!heap) die("oom heap"); }
    heap[hn] = e; pent[e].hpos = hn; hn++;
    heap_up(hn - 1);
}
static int32_t heap_popmax(void) {
    if (hn <= 0) return -1;
    int32_t e = heap[0];
    pent[e].hpos = -1;
    hn--;
    if (hn > 0) { heap[0] = heap[hn]; pent[heap[0]].hpos = 0; heap_down(0); }
    return e;
}

static void pair_add(uint32_t a, uint32_t b, int64_t delta) {
    if (delta == 0) return;
    uint64_t key = pkey(a, b);
    int32_t e = pair_find(key);
    if (e < 0) {
        if (delta < 0) return;
        e = pair_new(key);
    }
    int64_t nc = pent[e].count + delta;
    if (nc < 0) nc = 0;
    pent[e].count = nc;
    if (delta > 0) {
        if (pent[e].hpos >= 0) heap_up(pent[e].hpos);
        else if (nc > 0) heap_push(e);
    } else {
        if (pent[e].hpos >= 0) heap_down(pent[e].hpos);
    }
}

// ---- tokenizer file io ----
static const char MAGIC[8] = { 'C','U','R','T','O','K','1','\0' };

static void write_tokfile(const char *path, uint32_t *ma, uint32_t *mb, uint32_t nmerges) {
    FILE *f = fopen(path, "wb"); if (!f) die("cannot open tok output");
    fwrite(MAGIC, 1, 8, f);
    uint32_t hdr[2] = { 257u + nmerges, nmerges };
    fwrite(hdr, 4, 2, f);
    for (uint32_t i = 0; i < nmerges; i++) { uint32_t p[2] = { ma[i], mb[i] }; fwrite(p, 4, 2, f); }
    fclose(f);
}
static uint32_t *load_tokfile(const char *path, uint32_t *nmerges_out) {
    FILE *f = fopen(path, "rb"); if (!f) die("cannot open tok file");
    char m[8]; if (fread(m, 1, 8, f) != 8 || memcmp(m, MAGIC, 8) != 0) die("bad tok file");
    uint32_t hdr[2]; if (fread(hdr, 4, 2, f) != 2) die("bad tok header");
    uint32_t nm = hdr[1];
    uint32_t *pairs = (uint32_t *)malloc(sizeof(uint32_t) * 2 * nm + 8);
    if (!pairs || fread(pairs, 4, 2 * nm, f) != 2 * nm) die("truncated tok file");
    fclose(f);
    *nmerges_out = nm;
    return pairs;
}

static unsigned char *read_file(const char *path, size_t *n_out) {
    FILE *f = fopen(path, "rb"); if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    if (sz < 0) die("ftell failed");
    unsigned char *buf = (unsigned char *)malloc((size_t)sz + 2);
    if (!buf) die("oom file");
    if (sz > 0 && fread(buf, 1, (size_t)sz, f) != (size_t)sz) die("read failed");
    fclose(f);
    buf[sz] = 0; buf[sz + 1] = 0;
    *n_out = (size_t)sz;
    return buf;
}

static int cmd_train(int argc, char **argv) {
    if (argc < 5) { fprintf(stderr, "usage: tok train corpus.txt vocab_size out.tok [max_chars]\n"); return 1; }
    const char *corpus_path = argv[2];
    int vocab = atoi(argv[3]);
    const char *out_path = argv[4];
    size_t max_chars = argc > 5 ? (size_t)strtoull(argv[5], NULL, 10) : (size_t)32 << 20;
    if (vocab < 258 || vocab > 65536) die("vocab_size must be in [258, 65536]");
    uint32_t nmerges = (uint32_t)(vocab - 257);

    size_t n = 0;
    unsigned char *data = read_file(corpus_path, &n);
    if (n > max_chars) n = max_chars;

    scratch = (uint16_t *)malloc(sizeof(uint16_t) * (CHUNK_LIMIT + 4));
    if (!scratch) die("oom scratch");
    pb_init(1u << 21);

    // 1) scan chunks -> unique word table
    size_t pos = 0, st, ln;
    int kind;
    int64_t total_chunks = 0;
    while ((kind = next_chunk(data, n, &pos, &st, &ln)) != 0) {
        if (kind == 2) continue;
        int32_t wid = wfind_or_add(data + st, (uint32_t)ln);
        wcount[wid]++;
        total_chunks++;
    }
    printf("chunks: %lld scanned, %d unique\n", (long long)total_chunks, nwords);
    fflush(stdout);

    // 2) initial pair counts
    for (int w = 0; w < nwords; w++) {
        uint16_t *t = wtok[w];
        int L = wlen[w];
        for (int i = 0; i + 1 < L; i++) pair_add(t[i], t[i + 1], wcount[w]);
    }
    printf("initial distinct pairs: %d\n", npent);
    fflush(stdout);

    uint32_t *ma = (uint32_t *)malloc(sizeof(uint32_t) * nmerges);
    uint32_t *mb = (uint32_t *)malloc(sizeof(uint32_t) * nmerges);
    if (!ma || !mb) die("oom merges");

    uint32_t done = 0;
    for (uint32_t it = 0; it < nmerges; it++) {
        int32_t e = -1;
        while ((e = heap_popmax()) >= 0 && pent[e].count <= 0) { /* skip dead */ }
        if (e < 0) break;  // no pairs left (tiny corpus)
        uint64_t key = pent[e].key;
        uint32_t a = (uint32_t)(key >> 32), b = (uint32_t)(key & 0xffffffffu);
        int64_t cnt = pent[e].count;
        uint32_t nid = 257u + it;
        ma[it] = a; mb[it] = b;
        done++;

        for (int w = 0; w < nwords; w++) {
            uint16_t *t = wtok[w];
            int L = wlen[w];
            if (L < 2) continue;
            int has = 0;
            for (int i = 0; i + 1 < L; i++) if (t[i] == a && t[i + 1] == b) { has = 1; break; }
            if (!has) continue;
            int64_t wc = wcount[w];
            for (int i = 0; i + 1 < L; i++) pair_add(t[i], t[i + 1], -wc);
            int j = 0, i = 0;
            while (i < L) {
                if (i + 1 < L && t[i] == a && t[i + 1] == b) { scratch[j++] = (uint16_t)nid; i += 2; }
                else scratch[j++] = t[i++];
            }
            memcpy(t, scratch, sizeof(uint16_t) * j);
            wlen[w] = j;
            for (int i2 = 0; i2 + 1 < j; i2++) pair_add(t[i2], t[i2 + 1], wc);
        }
        if ((it + 1) % 500 == 0) {
            printf("merge %u/%u: (%u,%u) count %lld\n", it + 1, nmerges, a, b, (long long)cnt);
            fflush(stdout);
        }
    }
    write_tokfile(out_path, ma, mb, done);
    printf("trained %u merges -> %s (vocab %u)\n", done, out_path, 257u + done);
    free(ma); free(mb);
    return 0;
}

// ===========================================================================
//                              ENCODE
// ===========================================================================
typedef struct { uint64_t key; int32_t rank; } RSlot;
static RSlot *rtab = NULL; static uint64_t rcap = 0;

static void rank_build(const uint32_t *pairs, uint32_t nm) {
    uint64_t need = 1;
    while (need < (uint64_t)nm * 4 + 16) need <<= 1;
    rtab = (RSlot *)calloc(need, sizeof(RSlot));
    if (!rtab) die("oom ranks");
    rcap = need;
    for (uint32_t i = 0; i < nm; i++) {
        uint64_t key = pkey(pairs[2 * i], pairs[2 * i + 1]);
        uint64_t j = hash64(&key, 8) & (rcap - 1);
        while (rtab[j].key) j = (j + 1) & (rcap - 1);
        rtab[j].key = key; rtab[j].rank = (int32_t)i;
    }
}
static inline int32_t rank_of(uint32_t a, uint32_t b) {
    uint64_t key = pkey(a, b);
    uint64_t j = hash64(&key, 8) & (rcap - 1);
    while (rtab[j].key) {
        if (rtab[j].key == key) return rtab[j].rank;
        j = (j + 1) & (rcap - 1);
    }
    return -1;
}

static int cmd_encode(int argc, char **argv) {
    if (argc < 5) { fprintf(stderr, "usage: tok encode tokfile text_in out.bin\n"); return 1; }
    uint32_t nm = 0;
    uint32_t *pairs = load_tokfile(argv[2], &nm);
    rank_build(pairs, nm);
    size_t n = 0;
    unsigned char *data = read_file(argv[3], &n);
    FILE *out = fopen(argv[4], "wb"); if (!out) die("cannot open bin output");

    uint16_t *outbuf = (uint16_t *)malloc(sizeof(uint16_t) * (1 << 20));
    size_t outn = 0;
    uint64_t total_tokens = 0;
    uint16_t buf[CHUNK_LIMIT + 4];

    size_t pos = 0, st, ln;
    int kind;
    while ((kind = next_chunk(data, n, &pos, &st, &ln)) != 0) {
        if (kind == 2) {
            if (outn == (1 << 20)) { fwrite(outbuf, 2, outn, out); outn = 0; }
            outbuf[outn++] = 0; total_tokens++;
            continue;
        }
        int L = (int)ln;
        for (int i = 0; i < L; i++) buf[i] = (uint16_t)(data[st + i] + 1);
        // repeatedly apply the lowest-rank merge present in the chunk
        while (L >= 2) {
            int best = INT_MAX, bi = -1;
            for (int i = 0; i + 1 < L; i++) {
                int32_t r = rank_of(buf[i], buf[i + 1]);
                if (r >= 0 && r < best) { best = r; bi = i; }
            }
            if (bi < 0) break;
            uint16_t a = buf[bi], b = buf[bi + 1], nid = (uint16_t)(257 + best);
            int j = 0, i = 0;
            while (i < L) {
                if (i + 1 < L && buf[i] == a && buf[i + 1] == b) { buf[j++] = nid; i += 2; }
                else buf[j++] = buf[i++];
            }
            L = j;
        }
        for (int i = 0; i < L; i++) {
            if (outn == (1 << 20)) { fwrite(outbuf, 2, outn, out); outn = 0; }
            outbuf[outn++] = buf[i]; total_tokens++;
        }
    }
    if (outn) fwrite(outbuf, 2, outn, out);
    fclose(out);
    printf("encoded %llu bytes -> %llu tokens (%.2f chars/token) -> %s\n",
           (unsigned long long)n, (unsigned long long)total_tokens,
           total_tokens ? (double)n / (double)total_tokens : 0.0, argv[4]);
    free(outbuf); free(data); free(pairs); free(rtab);
    return 0;
}

// ===========================================================================
//                              DECODE
// ===========================================================================
static uint32_t *DMA, *DMB; static uint32_t DNM;

static void emit_token(uint32_t id, FILE *out) {
    if (id == 0) { fwrite(SEP, 1, SEPLEN, out); return; }
    if (id <= 256) { unsigned char c = (unsigned char)(id - 1); fwrite(&c, 1, 1, out); return; }
    uint32_t k = id - 257;
    if (k >= DNM) { fputc('?', out); return; }
    emit_token(DMA[k], out);
    emit_token(DMB[k], out);
}

static int cmd_decode(int argc, char **argv) {
    if (argc < 5) { fprintf(stderr, "usage: tok decode tokfile in.bin out.txt\n"); return 1; }
    uint32_t nm = 0;
    uint32_t *pairs = load_tokfile(argv[2], &nm);
    DMA = (uint32_t *)malloc(sizeof(uint32_t) * nm + 4);
    DMB = (uint32_t *)malloc(sizeof(uint32_t) * nm + 4);
    if (!DMA || !DMB) die("oom decode");
    for (uint32_t i = 0; i < nm; i++) { DMA[i] = pairs[2 * i]; DMB[i] = pairs[2 * i + 1]; }
    DNM = nm;

    size_t n = 0;
    unsigned char *raw = read_file(argv[3], &n);
    size_t ntok = n / 2;
    FILE *out = fopen(argv[4], "wb"); if (!out) die("cannot open text output");
    const uint16_t *toks = (const uint16_t *)raw;
    for (size_t i = 0; i < ntok; i++) emit_token(toks[i], out);
    fclose(out);
    printf("decoded %zu tokens -> %s\n", ntok, argv[4]);
    free(raw); free(pairs); free(DMA); free(DMB);
    return 0;
}

static int cmd_info(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: tok info tokfile\n"); return 1; }
    uint32_t nm = 0;
    uint32_t *pairs = load_tokfile(argv[2], &nm);
    printf("tokfile: %s\nvocab: %u (1 sep + 256 bytes + %u merges)\n", argv[2], 257u + nm, nm);
    for (uint32_t i = 0; i < nm && i < 10; i++)
        printf("  merge %u: %u + %u -> %u\n", i, pairs[2 * i], pairs[2 * i + 1], 257u + i);
    free(pairs);
    return 0;
}

// ===========================================================================
//                      LIBRARY API (used by the biro CLI)
// ===========================================================================
// Compile with -DTOK_NO_MAIN to link this file as a library without the
// standalone `tok` CLI's main().
int bpe_load(const char *path) {
    uint32_t nm = 0;
    uint32_t *pairs = load_tokfile(path, &nm);
    if (rtab) { free(rtab); rtab = NULL; rcap = 0; }
    rank_build(pairs, nm);
    free(DMA); free(DMB);
    DMA = (uint32_t *)malloc(sizeof(uint32_t) * nm + 4);
    DMB = (uint32_t *)malloc(sizeof(uint32_t) * nm + 4);
    if (!DMA || !DMB) die("oom decode");
    for (uint32_t i = 0; i < nm; i++) { DMA[i] = pairs[2 * i]; DMB[i] = pairs[2 * i + 1]; }
    DNM = nm;
    free(pairs);
    return (int)(257u + nm);
}

size_t bpe_encode(const unsigned char *data, size_t n, uint16_t **out_out) {
    if (!rtab) die("tokenizer not loaded");
    uint16_t *out = (uint16_t *)malloc(sizeof(uint16_t) * (n + 4));
    if (!out) die("oom encode");
    size_t outn = 0, pos = 0, st, ln;
    int kind;
    uint16_t buf[CHUNK_LIMIT + 4];
    while ((kind = next_chunk(data, n, &pos, &st, &ln)) != 0) {
        if (kind == 2) { out[outn++] = 0; continue; }
        int L = (int)ln;
        for (int i = 0; i < L; i++) buf[i] = (uint16_t)(data[st + i] + 1);
        while (L >= 2) {
            int best = INT_MAX, bi = -1;
            for (int i = 0; i + 1 < L; i++) {
                int32_t r = rank_of(buf[i], buf[i + 1]);
                if (r >= 0 && r < best) { best = r; bi = i; }
            }
            if (bi < 0) break;
            uint16_t a = buf[bi], b = buf[bi + 1], nid = (uint16_t)(257 + best);
            int j = 0, i = 0;
            while (i < L) {
                if (i + 1 < L && buf[i] == a && buf[i + 1] == b) { buf[j++] = nid; i += 2; }
                else buf[j++] = buf[i++];
            }
            L = j;
        }
        for (int i = 0; i < L; i++) out[outn++] = buf[i];
    }
    *out_out = out;
    return outn;
}

void bpe_decode_token(uint16_t id, FILE *out) { emit_token(id, out); }

// Render a token's bytes into buf (no NUL terminator needed). Writes at most
// cap bytes but always returns the full byte length, so callers can detect
// truncation. A token expands to at most CHUNK_LIMIT bytes (or SEPLEN for 0).
static size_t token_text_into(uint32_t id, char *buf, size_t cap, size_t pos) {
    if (id == 0) {
        int L = SEPLEN;
        for (int i = 0; i < L; i++) { if (pos < cap) buf[pos] = SEP[i]; pos++; }
        return pos;
    }
    if (id <= 256) {
        if (pos < cap) buf[pos] = (char)(unsigned char)(id - 1);
        return pos + 1;
    }
    uint32_t k = id - 257;
    if (k >= DNM) {
        if (pos < cap) buf[pos] = '?';
        return pos + 1;
    }
    pos = token_text_into(DMA[k], buf, cap, pos);
    return token_text_into(DMB[k], buf, cap, pos);
}

size_t bpe_token_text(uint16_t id, char *buf, size_t cap) {
    return token_text_into(id, buf, cap, 0);
}

uint32_t bpe_vocab(void) { return 257u + DNM; }
uint32_t bpe_nmerges(void) { return DNM; }

#ifndef TOK_NO_MAIN
int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "CuraGPT tokenizer (pure C byte-level BPE)\n"
                        "usage:\n  %s train corpus.txt vocab_size out.tok [max_chars]\n"
                        "  %s encode out.tok text_in out.bin\n"
                        "  %s decode out.tok in.bin out.txt\n"
                        "  %s info out.tok\n", argv[0], argv[0], argv[0], argv[0]);
        return 1;
    }
    if (!strcmp(argv[1], "train")) return cmd_train(argc, argv);
    if (!strcmp(argv[1], "encode")) return cmd_encode(argc, argv);
    if (!strcmp(argv[1], "decode")) return cmd_decode(argc, argv);
    if (!strcmp(argv[1], "info")) return cmd_info(argc, argv);
    fprintf(stderr, "unknown command: %s\n", argv[1]);
    return 1;
}
#endif
