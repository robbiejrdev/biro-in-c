// gpt.cu -- CuraGPT: GPT-style next-token-prediction LLM in pure C / CUDA C.
// No Python ML frameworks, no cuBLAS: embedding, LayerNorm, causal
// self-attention, GELU MLP, softmax cross-entropy, backward pass, AdamW and
// sampling are all hand-written CUDA kernels with a plain C host program.
//
// Model: vocab 4096, d_model 256, 8 layers, 4 heads, FFN 1024, ctx 256,
//        tied token embedding / LM head -> ~7.4M parameters.
//
// Build:  nvcc -O3 -arch=sm_75 gpt.cu -o gpt
// Usage:
//   ./gpt train train.bin val.bin out.ckpt [steps] [lr] [seed]
//   ./gpt gen   in.ckpt prompt.bin n_tokens temp topk out.bin [seed]
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>

// ------------------------------- config ------------------------------------
#define VOCAB     4096
#define DIM       256
#define NLAYER    8
#define NHEAD     4
#define HD        (DIM / NHEAD)     // 64
#define FF        (4 * DIM)         // 1024
#define CTX       256
#define BATCH     32
#define MAXROWS   (BATCH * CTX)
#define LN_EPS    1e-5f
#define ATTN_SCALE (1.0f / 8.0f)    // 1/sqrt(HD)

#define CHECK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); \
    exit(1); } } while (0)

static double now_sec(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

// ---------------------------- tensor registry ------------------------------
typedef struct { const char *name; float *d, *g, *m, *v; int size; int decay; } Tensor;
static Tensor *g_tensors[512]; static int g_nt = 0;

static Tensor *mk(const char *name, int size, int decay) {
    Tensor *t = (Tensor *)calloc(1, sizeof(Tensor));
    t->name = name; t->size = size; t->decay = decay;
    CHECK(cudaMalloc(&t->d, (size_t)size * 4));
    CHECK(cudaMalloc(&t->g, (size_t)size * 4));
    CHECK(cudaMalloc(&t->m, (size_t)size * 4));
    CHECK(cudaMalloc(&t->v, (size_t)size * 4));
    CHECK(cudaMemset(t->d, 0, (size_t)size * 4));
    CHECK(cudaMemset(t->m, 0, (size_t)size * 4));
    CHECK(cudaMemset(t->v, 0, (size_t)size * 4));
    g_tensors[g_nt++] = t;
    return t;
}

__global__ void fill_k(float *w, int n, float v) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) w[i] = v;
}
static void set_const(Tensor *t, float v) {
    fill_k<<<(t->size + 255) / 256, 256>>>(t->d, t->size, v);
}

// Normal(0, std) init from a counter-based hash (Box-Muller), no RNG library.
__global__ void init_normal_k(float *w, int n, float std, uint64_t seed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint64_t x = seed + (uint64_t)i * 0x9E3779B97F4A7C15ULL + 1;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    x = x ^ (x >> 31);
    uint64_t y = seed * 0xD1B54A32D192ED03ULL + (uint64_t)i * 0x94D049BB133111EBULL + 7;
    y = (y ^ (y >> 30)) * 0xBF58476D1CE4E5B9ULL;
    y = (y ^ (y >> 27)) * 0x94D049BB133111EBULL;
    y = y ^ (y >> 31);
    float u1 = (float)((x >> 40) + 1) / 16777216.0f;
    float u2 = (float)((y >> 40) + 1) / 16777216.0f;
    w[i] = std * sqrtf(-2.0f * logf(u1)) * cosf(6.28318530718f * u2);
}
static void init_normal(Tensor *t, float std, uint64_t seed) {
    init_normal_k<<<(t->size + 255) / 256, 256>>>(t->d, t->size, std, seed);
}

// ------------------------------ GEMM core ----------------------------------
// C[M,N] = opA(A)[M,K] @ opB(B)[K,N] + bias[N]
// TA=false: A is [M,K] row-major; TA=true: A is [K,M] (transposed).
// TB=false: B is [K,N] row-major; TB=true: B is [N,K] (weight layout).
// Tiled 32x32 output per block, BK=16, 16x16 threads each computing 2x2.
template<bool TA, bool TB, bool BIAS>
__global__ void gemm_k(const float *A, const float *B, const float *bias, float *C,
                       int M, int N, int K) {
    __shared__ float As[16][33];
    __shared__ float Bs[16][33];
    int tx = threadIdx.x, ty = threadIdx.y;
    int row0 = blockIdx.y * 32, col0 = blockIdx.x * 32;
    float a00 = 0.f, a01 = 0.f, a10 = 0.f, a11 = 0.f;
    for (int k0 = 0; k0 < K; k0 += 16) {
        int tid = tx + ty * 16;
        for (int i = tid; i < 16 * 32; i += 256) {
            // choose the fastest-varying tile dim to match global contiguity
            int kk, mm;
            if (TA) { kk = i / 32; mm = i % 32; }   // A is [K,M]: m contiguous
            else    { mm = i >> 4; kk = i & 15; }   // A is [M,K]: k contiguous
            int m = row0 + mm, k = k0 + kk;
            float v = 0.f;
            if (m < M && k < K) v = TA ? A[(size_t)k * M + m] : A[(size_t)m * K + k];
            As[kk][mm] = v;
        }
        for (int i = tid; i < 16 * 32; i += 256) {
            int kk, nn;
            if (TB) { nn = i >> 4; kk = i & 15; }   // B is [N,K]: k contiguous
            else    { kk = i / 32; nn = i % 32; }   // B is [K,N]: n contiguous
            int k = k0 + kk, n = col0 + nn;
            float v = 0.f;
            if (k < K && n < N) v = TB ? B[(size_t)n * K + k] : B[(size_t)k * N + n];
            Bs[kk][nn] = v;
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < 16; kk++) {
            float x0 = As[kk][ty], x1 = As[kk][ty + 16];
            float y0 = Bs[kk][tx], y1 = Bs[kk][tx + 16];
            a00 += x0 * y0; a01 += x0 * y1; a10 += x1 * y0; a11 += x1 * y1;
        }
        __syncthreads();
    }
    int r0 = row0 + ty, r1 = r0 + 16, c0 = col0 + tx, c1 = c0 + 16;
    if (r0 < M && c0 < N) C[(size_t)r0 * N + c0] = a00 + (BIAS ? bias[c0] : 0.f);
    if (r0 < M && c1 < N) C[(size_t)r0 * N + c1] = a01 + (BIAS ? bias[c1] : 0.f);
    if (r1 < M && c0 < N) C[(size_t)r1 * N + c0] = a10 + (BIAS ? bias[c0] : 0.f);
    if (r1 < M && c1 < N) C[(size_t)r1 * N + c1] = a11 + (BIAS ? bias[c1] : 0.f);
}

template<bool TA, bool TB, bool BIAS>
static void launch_gemm(const float *A, const float *B, const float *bias, float *C,
                        int M, int N, int K) {
    dim3 blk(16, 16);
    dim3 grd((N + 31) / 32, (M + 31) / 32);
    gemm_k<TA, TB, BIAS><<<grd, blk>>>(A, B, bias, C, M, N, K);
}
// C[M,N] = A[M,K] @ W[N,K]^T + bias[N]   (linear layer forward)
static void gemm_fwd(const float *A, const float *W, const float *bias, float *C, int M, int N, int K) {
    if (bias) launch_gemm<false, true, true>(A, W, bias, C, M, N, K);
    else      launch_gemm<false, true, false>(A, W, NULL, C, M, N, K);
}
// dX[M,K] = dY[M,N] @ W[N,K]            (linear layer backward wrt input)
static void gemm_dx(const float *dY, const float *W, float *dX, int M, int N, int K) {
    launch_gemm<false, false, false>(dY, W, NULL, dX, M, K, N);
}
// dW[N,K] = dY[M,N]^T @ X[M,K]          (linear layer backward wrt weight)
static void gemm_dw(const float *dY, const float *X, float *dW, int M, int N, int K) {
    launch_gemm<true, false, false>(dY, X, NULL, dW, N, K, M);
}

// ----------------------------- small kernels -------------------------------
__global__ void add_inplace_k(float *a, const float *b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] += b[i];
}
static void add_inplace(float *a, const float *b, int n) {
    add_inplace_k<<<(n + 255) / 256, 256>>>(a, b, n);
}
__global__ void add2_k(const float *a, const float *b, float *c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}
static void add2(const float *a, const float *b, float *c, int n) {
    add2_k<<<(n + 255) / 256, 256>>>(a, b, c, n);
}
__global__ void copy_k(float *dst, const float *src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}
static void copy_buf(float *dst, const float *src, int n) {
    copy_k<<<(n + 255) / 256, 256>>>(dst, src, n);
}
// bias grad: db[n] = sum_m dY[m,n]
__global__ void bias_grad_k(const float *dY, float *db, int M, int N) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    float s = 0.f;
    for (int m = 0; m < M; m++) s += dY[(size_t)m * N + n];
    db[n] = s;
}
static void bias_grad(const float *dY, float *db, int M, int N) {
    bias_grad_k<<<(N + 255) / 256, 256>>>(dY, db, M, N);
}

// ---------------------------- embeddings -----------------------------------
// Row r = b*T + t: x[r] = wte[tok[r]] + wpe[t]
__global__ void embed_fwd_k(const int *toks, const float *wte, const float *wpe,
                            float *x, int T) {
    int r = blockIdx.x, c = threadIdx.x;
    int tok = toks[r], t = r % T;
    x[(size_t)r * DIM + c] = wte[(size_t)tok * DIM + c] + wpe[(size_t)t * DIM + c];
}
static void embed_fwd(const int *toks, const float *wte, const float *wpe,
                      float *x, int R, int T) {
    embed_fwd_k<<<R, DIM>>>(toks, wte, wpe, x, T);
}
__global__ void embed_bwd_k(const float *dx, const int *toks, float *dwte, float *dwpe, int T) {
    int r = blockIdx.x, c = threadIdx.x;
    int tok = toks[r], t = r % T;
    float v = dx[(size_t)r * DIM + c];
    atomicAdd(&dwte[(size_t)tok * DIM + c], v);
    atomicAdd(&dwpe[(size_t)t * DIM + c], v);
}
static void embed_bwd(const float *dx, const int *toks, float *dwte, float *dwpe, int R, int T) {
    embed_bwd_k<<<R, DIM>>>(dx, toks, dwte, dwpe, T);
}

// ---------------------------- LayerNorm ------------------------------------
// One block per row (DIM threads).
__global__ void ln_fwd_k(const float *x, const float *g, const float *b, float *out,
                         float *xhat, float *mean, float *rstd, int R) {
    int r = blockIdx.x, c = threadIdx.x;
    __shared__ float sh[DIM];
    float v = x[(size_t)r * DIM + c];
    sh[c] = v;
    __syncthreads();
    for (int off = DIM / 2; off > 0; off >>= 1) {
        if (c < off) sh[c] += sh[c + off];
        __syncthreads();
    }
    float m = sh[0] / (float)DIM;
    __syncthreads();
    float xc = v - m;
    sh[c] = xc * xc;
    __syncthreads();
    for (int off = DIM / 2; off > 0; off >>= 1) {
        if (c < off) sh[c] += sh[c + off];
        __syncthreads();
    }
    float var = sh[0] / (float)DIM;
    float rs = rsqrtf(var + LN_EPS);
    float xh = xc * rs;
    if (c == 0) { mean[r] = m; rstd[r] = rs; }
    xhat[(size_t)r * DIM + c] = xh;
    out[(size_t)r * DIM + c] = xh * g[c] + b[c];
}
static void ln_fwd(const float *x, const float *g, const float *b, float *out,
                   float *xhat, float *mean, float *rstd, int R) {
    ln_fwd_k<<<R, DIM>>>(x, g, b, out, xhat, mean, rstd, R);
}

// dx (may alias dy) from dy, gamma, saved xhat/rstd.
__global__ void ln_bwd_dx_k(const float *dy, const float *g, const float *xhat,
                            const float *rstd, float *dx, int R) {
    int r = blockIdx.x, c = threadIdx.x;
    const float *dyr = dy + (size_t)r * DIM;
    float dyv = dyr[c];
    float xh = xhat[(size_t)r * DIM + c];
    float rs = rstd[r];
    float dgh = dyv * g[c];
    float t1 = dgh, t2 = dgh * xh;
    __shared__ float sh[DIM];
    sh[c] = t1; __syncthreads();
    for (int off = DIM / 2; off > 0; off >>= 1) {
        if (c < off) sh[c] += sh[c + off];
        __syncthreads();
    }
    float m1 = sh[0] / (float)DIM; __syncthreads();
    sh[c] = t2; __syncthreads();
    for (int off = DIM / 2; off > 0; off >>= 1) {
        if (c < off) sh[c] += sh[c + off];
        __syncthreads();
    }
    float m2 = sh[0] / (float)DIM;
    dx[(size_t)r * DIM + c] = rs * (dgh - m1 - xh * m2);
}
static void ln_bwd_dx(const float *dy, const float *g, const float *xhat,
                      const float *rstd, float *dx, int R) {
    ln_bwd_dx_k<<<R, DIM>>>(dy, g, xhat, rstd, dx, R);
}

// dgamma[c] = sum_r dy[r,c]*xhat[r,c], dbeta[c] = sum_r dy[r,c]
__global__ void ln_bwd_stats_k(const float *dy, const float *xhat, float *dg, float *db, int R) {
    int col = blockIdx.x * 32 + threadIdx.x;
    int lane = threadIdx.y;
    float sg = 0.f, sb = 0.f;
    if (col < DIM) {
        for (int r = lane; r < R; r += blockDim.y) {
            float d = dy[(size_t)r * DIM + col];
            sg += d * xhat[(size_t)r * DIM + col];
            sb += d;
        }
    }
    __shared__ float shg[8][32], shb[8][32];
    shg[lane][threadIdx.x] = sg; shb[lane][threadIdx.x] = sb;
    __syncthreads();
    if (lane == 0 && col < DIM) {
        float tg = 0.f, tb = 0.f;
        for (int i = 0; i < blockDim.y; i++) { tg += shg[i][threadIdx.x]; tb += shb[i][threadIdx.x]; }
        dg[col] = tg; db[col] = tb;
    }
}
static void ln_bwd_stats(const float *dy, const float *xhat, float *dg, float *db, int R) {
    dim3 blk(32, 8);
    ln_bwd_stats_k<<<(DIM + 31) / 32, blk>>>(dy, xhat, dg, db, R);
}

// --------------------------- causal attention ------------------------------
// forward: one block per (b, h, t), 256 threads. T must be <= CTX.
__global__ void attn_fwd_k(const float *qkv, float *probs, float *out, int T) {
    int t = blockIdx.x, h = blockIdx.y, b = blockIdx.z;
    int ti = threadIdx.x;
    int r = b * T + t;
    const float *q = qkv + (size_t)r * 3 * DIM + h * HD;
    const float *K = qkv + (size_t)(b * T) * 3 * DIM + DIM + h * HD;
    const float *V = K + DIM;
    __shared__ float s[CTX];
    float score = -1e30f;
    if (ti <= t) {
        const float *ks = K + (size_t)ti * 3 * DIM;
        float dot = 0.f;
        for (int d = 0; d < HD; d++) dot += q[d] * ks[d];
        score = dot * ATTN_SCALE;
    }
    s[ti] = score;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (ti < off) s[ti] = fmaxf(s[ti], s[ti + off]);
        __syncthreads();
    }
    float mx = s[0];
    __syncthreads();
    float p = (ti <= t) ? __expf(score - mx) : 0.f;
    s[ti] = p;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (ti < off) s[ti] += s[ti + off];
        __syncthreads();
    }
    float inv = 1.f / s[0];
    __syncthreads();
    p *= inv;
    s[ti] = p;
    __syncthreads();
    probs[((size_t)r * NHEAD + h) * CTX + ti] = p;
    if (ti < HD) {
        float acc = 0.f;
        for (int sidx = 0; sidx <= t; sidx++)
            acc += s[sidx] * V[(size_t)sidx * 3 * DIM + ti];
        out[(size_t)r * DIM + h * HD + ti] = acc;
    }
}
static void attn_fwd(const float *qkv, float *probs, float *out, int B, int T) {
    dim3 grd(T, NHEAD, B);
    attn_fwd_k<<<grd, 256>>>(qkv, probs, out, T);
}

// backward pass 1: for each (b,h,t): dp = dout[t] . V[s]; ds = p*(dp - sum p*dp);
// writes ds and dQ[t]. One block per (b,h,t), 256 threads.
__global__ void attn_bwd1_k(const float *dout, const float *qkv, const float *probs,
                            float *ds, float *dqkv, int T) {
    int t = blockIdx.x, h = blockIdx.y, b = blockIdx.z;
    int ti = threadIdx.x;
    int r = b * T + t;
    const float *p_row = probs + ((size_t)r * NHEAD + h) * CTX;
    const float *dvr = dout + (size_t)r * DIM + h * HD;
    __shared__ float sdp[CTX];
    __shared__ float sred[CTX];
    float dp = 0.f;
    if (ti <= t) {
        const float *vs = qkv + (size_t)(b * T + ti) * 3 * DIM + 2 * DIM + h * HD;
        for (int d = 0; d < HD; d++) dp += dvr[d] * vs[d];
    }
    sdp[ti] = dp;
    sred[ti] = p_row[ti] * dp;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (ti < off) sred[ti] += sred[ti + off];
        __syncthreads();
    }
    float sum = sred[0];
    float dsi = p_row[ti] * (sdp[ti] - sum);
    ds[((size_t)r * NHEAD + h) * CTX + ti] = dsi;
    __syncthreads();
    sdp[ti] = dsi;
    __syncthreads();
    if (ti < HD) {
        float acc = 0.f;
        const float *K = qkv + (size_t)(b * T) * 3 * DIM + DIM + h * HD;
        for (int sidx = 0; sidx <= t; sidx++)
            acc += sdp[sidx] * K[(size_t)sidx * 3 * DIM + ti];
        dqkv[(size_t)r * 3 * DIM + h * HD + ti] = acc * ATTN_SCALE;
    }
}
static void attn_bwd1(const float *dout, const float *qkv, const float *probs,
                      float *ds, float *dqkv, int B, int T) {
    dim3 grd(T, NHEAD, B);
    attn_bwd1_k<<<grd, 256>>>(dout, qkv, probs, ds, dqkv, T);
}

// backward pass 2: for each (b,h,s): dK[s], dV[s] summed over t >= s.
// One block per (b,h,s), HD threads.
__global__ void attn_bwd2_k(const float *qkv, const float *probs, const float *dout,
                            const float *ds, float *dqkv, int T) {
    int s = blockIdx.x, h = blockIdx.y, b = blockIdx.z;
    int d = threadIdx.x;
    int rs = b * T + s;
    float aK = 0.f, aV = 0.f;
    for (int t = s; t < T; t++) {
        int r = b * T + t;
        size_t pi = ((size_t)r * NHEAD + h) * CTX + s;
        float w = ds[pi];
        float p = probs[pi];
        const float *qt = qkv + (size_t)r * 3 * DIM + h * HD;
        const float *dvt = dout + (size_t)r * DIM + h * HD;
        aK += w * qt[d];
        aV += p * dvt[d];
    }
    float *dk = dqkv + (size_t)rs * 3 * DIM + DIM + h * HD;
    float *dv = dk + DIM;
    dk[d] = aK * ATTN_SCALE;
    dv[d] = aV;
}
static void attn_bwd2(const float *qkv, const float *probs, const float *dout,
                      const float *ds, float *dqkv, int B, int T) {
    dim3 grd(T, NHEAD, B);
    attn_bwd2_k<<<grd, HD>>>(qkv, probs, dout, ds, dqkv, T);
}

// -------------------------------- GELU -------------------------------------
#define GELU_K 0.7978845608f
#define GELU_C 0.044715f
__device__ __forceinline__ float gelu_f(float x) {
    float u = GELU_K * (x + GELU_C * x * x * x);
    return 0.5f * x * (1.0f + tanhf(u));
}
__global__ void gelu_fwd_k(const float *x, float *y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = gelu_f(x[i]);
}
static void gelu_fwd(const float *x, float *y, int n) {
    gelu_fwd_k<<<(n + 255) / 256, 256>>>(x, y, n);
}
__global__ void gelu_bwd_k(const float *dy, const float *x, float *dx, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float xv = x[i];
    float x2 = xv * xv;
    float u = GELU_K * (xv + GELU_C * xv * x2);
    float th = tanhf(u);
    float sech2 = 1.0f - th * th;
    float du = GELU_K * (1.0f + 3.0f * GELU_C * x2);
    float gr = 0.5f * (1.0f + th) + 0.5f * xv * sech2 * du;
    dx[i] = dy[i] * gr;
}
static void gelu_bwd(const float *dy, const float *x, float *dx, int n) {
    gelu_bwd_k<<<(n + 255) / 256, 256>>>(dy, x, dx, n);
}

// --------------------- softmax cross-entropy loss --------------------------
// One block per row (256 threads). Overwrites logits with dlogits
// = (softmax(logits) - onehot(target)) / R. Accumulates mean loss.
__global__ void ce_loss_k(float *logits, const int *targets, float *loss_out, int R, int V) {
    int r = blockIdx.x;
    int tid = threadIdx.x;
    float *row = logits + (size_t)r * V;
    __shared__ float sh[256];
    float mx = -1e30f;
    for (int i = tid; i < V; i += 256) mx = fmaxf(mx, row[i]);
    sh[tid] = mx;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) sh[tid] = fmaxf(sh[tid], sh[tid + off]);
        __syncthreads();
    }
    float m = sh[0];
    __syncthreads();
    float sum = 0.f;
    for (int i = tid; i < V; i += 256) sum += __expf(row[i] - m);
    sh[tid] = sum;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) sh[tid] += sh[tid + off];
        __syncthreads();
    }
    float s = sh[0];
    __syncthreads();
    int tgt = targets[r];
    if (tid == 0) atomicAdd(loss_out, (m + logf(s) - row[tgt]) / (float)R);
    float inv = 1.f / s;
    float scale = 1.f / (float)R;
    for (int i = tid; i < V; i += 256) {
        float p = __expf(row[i] - m) * inv;
        float dl = p - (i == tgt ? 1.f : 0.f);
        row[i] = dl * scale;
    }
}
static void ce_loss(float *logits, const int *targets, float *loss_out, int R, int V) {
    ce_loss_k<<<R, 256>>>(logits, targets, loss_out, R, V);
}

// sum of squares of a grad tensor into *out (atomicAdd once per block)
__global__ void gnorm_k(const float *g, int n, float *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float v = (i < n) ? g[i] : 0.f;
    __shared__ float sh[256];
    sh[threadIdx.x] = v * v;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (threadIdx.x < off) sh[threadIdx.x] += sh[threadIdx.x + off];
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicAdd(out, sh[0]);
}
static void gnorm_acc(const float *g, int n, float *out) {
    gnorm_k<<<(n + 255) / 256, 256>>>(g, n, out);
}

// ------------------------------ the model ----------------------------------
static char g_nb[128][24]; static int g_nn = 0;
static const char *mkname(const char *fmt, int l) {
    snprintf(g_nb[g_nn], 24, fmt, l);
    return g_nb[g_nn++];
}
static float *alloc_f(size_t n) {
    float *p = NULL;
    CHECK(cudaMalloc(&p, n * sizeof(float)));
    CHECK(cudaMemset(p, 0, n * sizeof(float)));
    return p;
}

typedef struct {
    Tensor *ln1_w, *ln1_b, *qkv_w, *qkv_b, *proj_w, *proj_b;
    Tensor *ln2_w, *ln2_b, *fc_w, *fc_b, *fc2_w, *fc2_b;
    float *ln1_out, *ln1_xhat, *ln1_mean, *ln1_rstd;
    float *qkv, *probs, *attn;
    float *ln2_out, *ln2_xhat, *ln2_mean, *ln2_rstd;
    float *fc_pre, *gelu_out;
} Layer;

typedef struct {
    Tensor *wte, *wpe, *lnf_w, *lnf_b;
    Layer layers[NLAYER];
    float *x, *tmp, *lnf_out, *lnf_xhat, *lnf_mean, *lnf_rstd, *logits;
    float *gRes, *gA, *gB, *gFF1, *gFF2, *gQKV, *gAttn, *gDS;
} Model;

static Model *model_new(uint64_t seed) {
    Model *m = (Model *)calloc(1, sizeof(Model));
    size_t R = MAXROWS;
    m->wte = mk("wte", VOCAB * DIM, 1);
    m->wpe = mk("wpe", CTX * DIM, 1);
    init_normal(m->wte, 0.02f, seed);
    init_normal(m->wpe, 0.02f, seed + 1);
    float pstd = 0.02f / sqrtf(2.0f * NLAYER);
    for (int l = 0; l < NLAYER; l++) {
        Layer *L = &m->layers[l];
        L->ln1_w = mk(mkname("l%d.ln1_w", l), DIM, 0);
        L->ln1_b = mk(mkname("l%d.ln1_b", l), DIM, 0);
        L->qkv_w = mk(mkname("l%d.qkv_w", l), 3 * DIM * DIM, 1);
        L->qkv_b = mk(mkname("l%d.qkv_b", l), 3 * DIM, 0);
        L->proj_w = mk(mkname("l%d.proj_w", l), DIM * DIM, 1);
        L->proj_b = mk(mkname("l%d.proj_b", l), DIM, 0);
        L->ln2_w = mk(mkname("l%d.ln2_w", l), DIM, 0);
        L->ln2_b = mk(mkname("l%d.ln2_b", l), DIM, 0);
        L->fc_w = mk(mkname("l%d.fc_w", l), FF * DIM, 1);
        L->fc_b = mk(mkname("l%d.fc_b", l), FF, 0);
        L->fc2_w = mk(mkname("l%d.fc2_w", l), DIM * FF, 1);
        L->fc2_b = mk(mkname("l%d.fc2_b", l), DIM, 0);
        set_const(L->ln1_w, 1.f);
        set_const(L->ln2_w, 1.f);
        init_normal(L->qkv_w, 0.02f, seed + 100 + l * 4 + 0);
        init_normal(L->proj_w, pstd, seed + 100 + l * 4 + 1);
        init_normal(L->fc_w, 0.02f, seed + 100 + l * 4 + 2);
        init_normal(L->fc2_w, pstd, seed + 100 + l * 4 + 3);
        L->ln1_out = alloc_f(R * DIM);
        L->ln1_xhat = alloc_f(R * DIM);
        L->ln1_mean = alloc_f(R);
        L->ln1_rstd = alloc_f(R);
        L->qkv = alloc_f(R * 3 * DIM);
        L->probs = alloc_f(R * NHEAD * CTX);
        L->attn = alloc_f(R * DIM);
        L->ln2_out = alloc_f(R * DIM);
        L->ln2_xhat = alloc_f(R * DIM);
        L->ln2_mean = alloc_f(R);
        L->ln2_rstd = alloc_f(R);
        L->fc_pre = alloc_f(R * FF);
        L->gelu_out = alloc_f(R * FF);
    }
    m->lnf_w = mk("lnf_w", DIM, 0);
    m->lnf_b = mk("lnf_b", DIM, 0);
    set_const(m->lnf_w, 1.f);
    m->x = alloc_f(R * DIM);
    m->tmp = alloc_f(R * DIM);
    m->lnf_out = alloc_f(R * DIM);
    m->lnf_xhat = alloc_f(R * DIM);
    m->lnf_mean = alloc_f(R);
    m->lnf_rstd = alloc_f(R);
    m->logits = alloc_f(R * VOCAB);
    m->gRes = alloc_f(R * DIM);
    m->gA = alloc_f(R * DIM);
    m->gB = alloc_f(R * DIM);
    m->gFF1 = alloc_f(R * FF);
    m->gFF2 = alloc_f(R * FF);
    m->gQKV = alloc_f(R * 3 * DIM);
    m->gAttn = alloc_f(R * DIM);
    m->gDS = alloc_f(R * NHEAD * CTX);
    return m;
}

static void forward(Model *m, const int *d_tokens, int B, int T) {
    int R = B * T;
    embed_fwd(d_tokens, m->wte->d, m->wpe->d, m->x, R, T);
    for (int l = 0; l < NLAYER; l++) {
        Layer *L = &m->layers[l];
        ln_fwd(m->x, L->ln1_w->d, L->ln1_b->d, L->ln1_out, L->ln1_xhat,
               L->ln1_mean, L->ln1_rstd, R);
        gemm_fwd(L->ln1_out, L->qkv_w->d, L->qkv_b->d, L->qkv, R, 3 * DIM, DIM);
        attn_fwd(L->qkv, L->probs, L->attn, B, T);
        gemm_fwd(L->attn, L->proj_w->d, L->proj_b->d, m->tmp, R, DIM, DIM);
        add_inplace(m->x, m->tmp, R * DIM);
        ln_fwd(m->x, L->ln2_w->d, L->ln2_b->d, L->ln2_out, L->ln2_xhat,
               L->ln2_mean, L->ln2_rstd, R);
        gemm_fwd(L->ln2_out, L->fc_w->d, L->fc_b->d, L->fc_pre, R, FF, DIM);
        gelu_fwd(L->fc_pre, L->gelu_out, R * FF);
        gemm_fwd(L->gelu_out, L->fc2_w->d, L->fc2_b->d, m->tmp, R, DIM, FF);
        add_inplace(m->x, m->tmp, R * DIM);
    }
    ln_fwd(m->x, m->lnf_w->d, m->lnf_b->d, m->lnf_out, m->lnf_xhat,
           m->lnf_mean, m->lnf_rstd, R);
    gemm_fwd(m->lnf_out, m->wte->d, NULL, m->logits, R, VOCAB, DIM);
}

static void layer_backward(Model *m, int l, float *dx, int B, int T) {
    Layer *L = &m->layers[l];
    size_t RD = (size_t)B * T * DIM;
    size_t RFF = (size_t)B * T * FF;
    int R = B * T;
    // ---- MLP path: dx = d(mlp_out)
    copy_buf(m->gRes, dx, (int)RD);
    gemm_dw(dx, L->gelu_out, L->fc2_w->g, R, DIM, FF);
    bias_grad(dx, L->fc2_b->g, R, DIM);
    gemm_dx(dx, L->fc2_w->d, m->gFF1, R, DIM, FF);          // dgelu
    gelu_bwd(m->gFF1, L->fc_pre, m->gFF2, (int)RFF);        // dfc_pre
    gemm_dw(m->gFF2, L->ln2_out, L->fc_w->g, R, FF, DIM);
    bias_grad(m->gFF2, L->fc_b->g, R, FF);
    gemm_dx(m->gFF2, L->fc_w->d, m->gA, R, FF, DIM);        // dln2_out
    ln_bwd_stats(m->gA, L->ln2_xhat, L->ln2_w->g, L->ln2_b->g, R);
    ln_bwd_dx(m->gA, L->ln2_w->d, L->ln2_xhat, L->ln2_rstd, m->gA, R);  // dx2
    add2(m->gRes, m->gA, m->gB, (int)RD);                   // d_x2 = dx + dx2
    // ---- attention path
    gemm_dw(m->gB, L->attn, L->proj_w->g, R, DIM, DIM);
    bias_grad(m->gB, L->proj_b->g, R, DIM);
    gemm_dx(m->gB, L->proj_w->d, m->gAttn, R, DIM, DIM);    // dattn
    attn_bwd1(m->gAttn, L->qkv, L->probs, m->gDS, m->gQKV, B, T);
    attn_bwd2(L->qkv, L->probs, m->gAttn, m->gDS, m->gQKV, B, T);
    gemm_dw(m->gQKV, L->ln1_out, L->qkv_w->g, R, 3 * DIM, DIM);
    bias_grad(m->gQKV, L->qkv_b->g, R, 3 * DIM);
    gemm_dx(m->gQKV, L->qkv_w->d, m->gA, R, 3 * DIM, DIM);  // dln1_out
    ln_bwd_stats(m->gA, L->ln1_xhat, L->ln1_w->g, L->ln1_b->g, R);
    ln_bwd_dx(m->gA, L->ln1_w->d, L->ln1_xhat, L->ln1_rstd, m->gA, R);  // dx1
    add2(m->gB, m->gA, dx, (int)RD);                        // dx_out = d_x2 + dx1
}

// Assumes zeroed grads and computed forward + loss (logits now hold dlogits).
static void backward(Model *m, const int *d_tokens, int B, int T) {
    int R = B * T;
    size_t RD = (size_t)R * DIM;
    // LM head (tied to wte)
    gemm_dx(m->logits, m->wte->d, m->gA, R, VOCAB, DIM);        // dlnf_out
    gemm_dw(m->logits, m->lnf_out, m->wte->g, R, VOCAB, DIM);   // dWTE (overwrite)
    ln_bwd_stats(m->gA, m->lnf_xhat, m->lnf_w->g, m->lnf_b->g, R);
    ln_bwd_dx(m->gA, m->lnf_w->d, m->lnf_xhat, m->lnf_rstd, m->tmp, R); // dx
    for (int l = NLAYER - 1; l >= 0; l--)
        layer_backward(m, l, m->tmp, B, T);
    embed_bwd(m->tmp, d_tokens, m->wte->g, m->wpe->g, R, T);    // adds into wte/wpe
}

// ------------------------------ optimizer ----------------------------------
__global__ void adamw_k(float *w, const float *g, float *m, float *v, int n,
                        float lr, float b1, float b2, float eps, float wd,
                        float gscale, float bc1, float bc2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gi = g[i] * gscale;
    float mi = b1 * m[i] + (1.f - b1) * gi;
    float vi = b2 * v[i] + (1.f - b2) * gi * gi;
    m[i] = mi; v[i] = vi;
    float mh = mi / bc1, vh = vi / bc2;
    w[i] -= lr * (mh / (sqrtf(vh) + eps) + wd * w[i]);
}

static void adamw_step(Model *m, float lr, float gscale, int step) {
    (void)m;
    float b1 = 0.9f, b2 = 0.95f, eps = 1e-8f, wd = 0.1f;
    float bc1 = 1.f - powf(b1, (float)step);
    float bc2 = 1.f - powf(b2, (float)step);
    for (int t = 0; t < g_nt; t++) {
        Tensor *T = g_tensors[t];
        int n = T->size;
        adamw_k<<<(n + 255) / 256, 256>>>(T->d, T->g, T->m, T->v, n, lr, b1, b2, eps,
                                          T->decay ? wd : 0.f, gscale, bc1, bc2);
    }
}

static int *d_tokens = NULL, *d_targets = NULL;
static float *d_loss = NULL, *d_gnorm = NULL;
static void batch_bufs_init(void) {
    CHECK(cudaMalloc(&d_tokens, MAXROWS * sizeof(int)));
    CHECK(cudaMalloc(&d_targets, MAXROWS * sizeof(int)));
    CHECK(cudaMalloc(&d_loss, sizeof(float)));
    CHECK(cudaMalloc(&d_gnorm, sizeof(float)));
}

static float compute_gnorm(void) {
    CHECK(cudaMemset(d_gnorm, 0, 4));
    for (int t = 0; t < g_nt; t++)
        gnorm_acc(g_tensors[t]->g, g_tensors[t]->size, d_gnorm);
    float nrm = 0.f;
    CHECK(cudaMemcpy(&nrm, d_gnorm, 4, cudaMemcpyDeviceToHost));
    return sqrtf(nrm);
}

// ------------------------------ checkpoint ---------------------------------
static const char CKPT_MAGIC[8] = { 'C','U','R','G','P','T','0','1' };

static void save_ckpt(const char *path) {
    FILE *f = fopen(path, "wb");
    if (!f) { perror(path); exit(1); }
    fwrite(CKPT_MAGIC, 1, 8, f);
    int cfg[6] = { VOCAB, DIM, NLAYER, NHEAD, CTX, FF };
    fwrite(cfg, 4, 6, f);
    fwrite(&g_nt, 4, 1, f);
    int maxsz = 0;
    for (int t = 0; t < g_nt; t++) if (g_tensors[t]->size > maxsz) maxsz = g_tensors[t]->size;
    float *buf = (float *)malloc((size_t)maxsz * 4);
    if (!buf) { fprintf(stderr, "oom ckpt\n"); exit(1); }
    for (int t = 0; t < g_nt; t++) {
        Tensor *T = g_tensors[t];
        fwrite(&T->size, 4, 1, f);
        CHECK(cudaMemcpy(buf, T->d, (size_t)T->size * 4, cudaMemcpyDeviceToHost));
        fwrite(buf, 4, (size_t)T->size, f);
    }
    free(buf); fclose(f);
}

static void load_ckpt(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    char mg[8];
    if (fread(mg, 1, 8, f) != 8 || memcmp(mg, CKPT_MAGIC, 8) != 0) {
        fprintf(stderr, "bad checkpoint magic\n"); exit(1);
    }
    int cfg[6];
    if (fread(cfg, 4, 6, f) != 6) { fprintf(stderr, "bad ckpt header\n"); exit(1); }
    int want[6] = { VOCAB, DIM, NLAYER, NHEAD, CTX, FF };
    for (int i = 0; i < 6; i++)
        if (cfg[i] != want[i]) { fprintf(stderr, "checkpoint config mismatch\n"); exit(1); }
    int nt = 0;
    if (fread(&nt, 4, 1, f) != 1 || nt != g_nt) { fprintf(stderr, "ckpt tensor count mismatch\n"); exit(1); }
    for (int t = 0; t < g_nt; t++) {
        int sz = 0;
        if (fread(&sz, 4, 1, f) != 1 || sz != g_tensors[t]->size) {
            fprintf(stderr, "ckpt tensor %d size mismatch\n", t); exit(1);
        }
        float *buf = (float *)malloc((size_t)sz * 4);
        if (fread(buf, 4, (size_t)sz, f) != (size_t)sz) { fprintf(stderr, "ckpt truncated\n"); exit(1); }
        CHECK(cudaMemcpy(g_tensors[t]->d, buf, (size_t)sz * 4, cudaMemcpyHostToDevice));
        free(buf);
    }
    fclose(f);
}

// -------------------------------- data -------------------------------------
static void read_bin_u16(const char *path, uint16_t **out, size_t *n_out) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    if (sz < 0) { fprintf(stderr, "ftell fail\n"); exit(1); }
    uint16_t *buf = (uint16_t *)malloc((size_t)sz + 2);
    if (!buf) { fprintf(stderr, "oom data\n"); exit(1); }
    if (sz > 0 && fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        fprintf(stderr, "short read %s\n", path); exit(1);
    }
    fclose(f);
    *out = buf; *n_out = (size_t)sz / 2;
}

static uint32_t xs32(uint32_t *s) {
    uint32_t x = *s;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *s = x; return x;
}

static int h_tok[MAXROWS], h_tgt[MAXROWS];

static void get_batch(const uint16_t *data, size_t n, int B, int T, uint32_t *rng) {
    for (int b = 0; b < B; b++) {
        uint32_t x = xs32(rng);
        size_t off = (size_t)x % (n - (size_t)T - 1);
        for (int t = 0; t < T; t++) {
            h_tok[b * T + t] = data[off + t];
            h_tgt[b * T + t] = data[off + t + 1];
        }
    }
    CHECK(cudaMemcpy(d_tokens, h_tok, (size_t)B * T * sizeof(int), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_targets, h_tgt, (size_t)B * T * sizeof(int), cudaMemcpyHostToDevice));
}

static float eval_batch(Model *m, const uint16_t *data, size_t n, int B, int T) {
    for (int b = 0; b < B; b++) {
        size_t off = (n - (size_t)T - 2) * (size_t)(b + 1) / (size_t)(B + 1);
        for (int t = 0; t < T; t++) {
            h_tok[b * T + t] = data[off + t];
            h_tgt[b * T + t] = data[off + t + 1];
        }
    }
    CHECK(cudaMemcpy(d_tokens, h_tok, (size_t)B * T * sizeof(int), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_targets, h_tgt, (size_t)B * T * sizeof(int), cudaMemcpyHostToDevice));
    forward(m, d_tokens, B, T);
    CHECK(cudaMemset(d_loss, 0, 4));
    ce_loss(m->logits, d_targets, d_loss, B * T, VOCAB);
    float l = 0.f;
    CHECK(cudaMemcpy(&l, d_loss, 4, cudaMemcpyDeviceToHost));
    return l;
}

// ------------------------------- commands ----------------------------------
static void usage(const char *p) {
    fprintf(stderr,
        "CuraGPT (pure C / CUDA C GPT)\n"
        "usage:\n"
        "  %s train train.bin val.bin out.ckpt [steps] [lr] [seed]\n"
        "  %s gen   in.ckpt prompt.bin n_tokens temp topk out.bin [seed]\n", p, p);
}

static int cmd_train(int argc, char **argv) {
    if (argc < 5) { usage(argv[0]); return 1; }
    const char *train_path = argv[2], *val_path = argv[3], *ckpt_path = argv[4];
    int steps = argc > 5 ? atoi(argv[5]) : 2000;
    float lr = argc > 6 ? (float)atof(argv[6]) : 1e-3f;
    uint64_t seed = argc > 7 ? strtoull(argv[7], NULL, 10) : 1337;
    uint16_t *train_data = NULL, *val_data = NULL;
    size_t ntrain = 0, nval = 0;
    read_bin_u16(train_path, &train_data, &ntrain);
    read_bin_u16(val_path, &val_data, &nval);
    printf("corpus: train %zu tokens, val %zu tokens\n", ntrain, nval);
    if (ntrain <= (size_t)CTX + 1 || nval <= (size_t)CTX + 2) {
        fprintf(stderr, "not enough tokens\n"); return 1;
    }
    Model *m = model_new(seed);
    long long nparams = 0;
    for (int t = 0; t < g_nt; t++) nparams += g_tensors[t]->size;
    printf("model: vocab=%d dim=%d layers=%d heads=%d ff=%d ctx=%d batch=%d | params=%lld (%.2fM)\n",
           VOCAB, DIM, NLAYER, NHEAD, FF, CTX, BATCH, nparams, (double)nparams / 1e6);
    batch_bufs_init();
    uint32_t rng = (uint32_t)seed * 2654435761u + 12345u;
    int warmup = steps / 20;
    if (warmup < 20) warmup = 20;
    if (warmup > 100) warmup = 100;
    float lr_min = lr * 0.1f;
    double t0 = now_sec();
    for (int step = 1; step <= steps; step++) {
        get_batch(train_data, ntrain, BATCH, CTX, &rng);
        forward(m, d_tokens, BATCH, CTX);
        CHECK(cudaMemset(d_loss, 0, 4));
        ce_loss(m->logits, d_targets, d_loss, MAXROWS, VOCAB);
        for (int t = 0; t < g_nt; t++)
            CHECK(cudaMemset(g_tensors[t]->g, 0, (size_t)g_tensors[t]->size * 4));
        backward(m, d_tokens, BATCH, CTX);
        float loss = 0.f;
        CHECK(cudaMemcpy(&loss, d_loss, 4, cudaMemcpyDeviceToHost));
        float gn = compute_gnorm();
        float gscale = gn > 1.0f ? 1.0f / gn : 1.0f;
        float cur_lr;
        if (step <= warmup) cur_lr = lr * (float)step / (float)warmup;
        else {
            int denom = steps - warmup > 0 ? steps - warmup : 1;
            float prog = (float)(step - warmup) / (float)denom;
            cur_lr = lr_min + 0.5f * (lr - lr_min) * (1.0f + cosf(3.14159265f * prog));
        }
        adamw_step(m, cur_lr, gscale, step);
        if (step == 1 || step % 10 == 0) {
            double el = now_sec() - t0;
            printf("step %4d | loss %.4f | lr %.2e | gnorm %.2f | %.0f tok/s | %.1fs\n",
                   step, loss, cur_lr, gn, (double)step * MAXROWS / el, el);
            fflush(stdout);
        }
        if (step % 100 == 0 || step == steps) {
            float vl = eval_batch(m, val_data, nval, BATCH, CTX);
            printf("  val loss %.4f (step %d)\n", vl, step);
            fflush(stdout);
        }
        if (step % 500 == 0) save_ckpt(ckpt_path);
    }
    save_ckpt(ckpt_path);
    printf("saved checkpoint -> %s\n", ckpt_path);
    return 0;
}

static int cmp_desc(const void *a, const void *b) {
    float x = *(const float *)a, y = *(const float *)b;
    return (x < y) - (x > y);
}

static int cmd_gen(int argc, char **argv) {
    if (argc < 8) { usage(argv[0]); return 1; }
    const char *ckpt = argv[2], *prompt_path = argv[3];
    int ngen = atoi(argv[4]);
    float temp = (float)atof(argv[5]);
    int topk = atoi(argv[6]);
    const char *out_path = argv[7];
    uint64_t seed = argc > 8 ? strtoull(argv[8], NULL, 10) : 42;

    Model *m = model_new(seed);
    load_ckpt(ckpt);
    uint16_t *prompt = NULL; size_t np = 0;
    read_bin_u16(prompt_path, &prompt, &np);
    if (np == 0) { fprintf(stderr, "empty prompt\n"); return 1; }

    int h_win[CTX];
    int *d_win = NULL;
    CHECK(cudaMalloc(&d_win, sizeof(int) * CTX));
    uint16_t *out = (uint16_t *)malloc(sizeof(uint16_t) * (np + ngen + 2));
    size_t outn = 0;
    for (size_t i = 0; i < np; i++) out[outn++] = prompt[i];
    int pos = 0;
    for (size_t i = 0; i < np; i++) {
        if (pos < CTX) h_win[pos++] = prompt[i];
        else { memmove(h_win, h_win + 1, sizeof(int) * (CTX - 1)); h_win[CTX - 1] = prompt[i]; }
    }
    float *h_logits = (float *)malloc(sizeof(float) * VOCAB);
    float *h_sorted = (float *)malloc(sizeof(float) * VOCAB);
    uint32_t rng = (uint32_t)seed * 2654435761u + 99991u;
    if (temp <= 0.f) temp = 1.0f;
    int early = 0;
    for (int gidx = 0; gidx < ngen; gidx++) {
        CHECK(cudaMemcpy(d_win, h_win, sizeof(int) * pos, cudaMemcpyHostToDevice));
        forward(m, d_win, 1, pos);
        int last = pos - 1;
        CHECK(cudaMemcpy(h_logits, m->logits + (size_t)last * VOCAB,
                         sizeof(float) * VOCAB, cudaMemcpyDeviceToHost));
        for (int i = 0; i < VOCAB; i++) h_logits[i] /= temp;
        float thresh = -1e30f;
        if (topk > 0 && topk < VOCAB) {
            memcpy(h_sorted, h_logits, sizeof(float) * VOCAB);
            qsort(h_sorted, VOCAB, sizeof(float), cmp_desc);
            thresh = h_sorted[topk - 1];
        }
        float mx = -1e30f;
        for (int i = 0; i < VOCAB; i++) {
            if (h_logits[i] < thresh) h_logits[i] = -1e30f;
            if (h_logits[i] > mx) mx = h_logits[i];
        }
        double sum = 0.0;
        int tok = VOCAB - 1;
        for (int i = 0; i < VOCAB; i++) {
            if (h_logits[i] <= -1e29f) { h_logits[i] = 0.f; continue; }
            float e = expf(h_logits[i] - mx);
            h_logits[i] = e;
            sum += e;
            tok = i;
        }
        double r = (double)xs32(&rng) / 4294967296.0 * sum;
        int picked = -1;
        for (int i = 0; i < VOCAB; i++) {
            r -= (double)h_logits[i];
            if (picked < 0 && r <= 0.0) { picked = i; break; }
        }
        if (picked < 0) picked = tok;
        out[outn++] = (uint16_t)picked;
        if (pos < CTX) h_win[pos++] = picked;
        else { memmove(h_win, h_win + 1, sizeof(int) * (CTX - 1)); h_win[CTX - 1] = picked; }
        if (picked == 0) { early = 1; break; }
    }
    FILE *f = fopen(out_path, "wb");
    if (!f) { perror(out_path); exit(1); }
    fwrite(out, 2, outn, f);
    fclose(f);
    printf("wrote %zu tokens (%zu prompt + %zu new%s) -> %s\n",
           outn, np, outn - np, early ? ", stopped at endoftext" : "", out_path);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) { usage(argv[0]); return 1; }
    if (!strcmp(argv[1], "train")) return cmd_train(argc, argv);
    if (!strcmp(argv[1], "gen")) return cmd_gen(argc, argv);
    usage(argv[0]);
    return 1;
}
