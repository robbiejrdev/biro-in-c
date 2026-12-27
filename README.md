# biro-in-c — a GPT-style LLM in pure C / CUDA C

**Biro v1.03** is a ~7.4M-parameter decoder-only transformer (GPT) that learns to
predict the next token of Python code. Everything after data download — tokenizer,
model, training, optimizer, and generation — is plain C and hand-written CUDA C.
No PyTorch, no TensorFlow, no cuBLAS, no Python ML code.

Python is used **only** in `download.py` to fetch the code corpus.

Weights and tokenizer for this release are published on Hugging Face in
[`Robbiejr/biroaiv1`](https://huggingface.co/Robbiejr/biroaiv1) under `models/v1.03/`:
`model.ckpt` (native CUDA C checkpoint), `model.tok` (byte-level BPE tokenizer),
`config.json`, `tokenizer_config.json`, `generation_config.json`, and `training_state.json`.

## Files

| file | what it is |
|---|---|
| `download.py` | Python-only step: downloads tarballs of popular Python repos from GitHub until a 140 MB cap, keeps `.py` files, shuffles at file level, and joins them with `<\|endoftext\|>` separators into `corpus/corpus.txt` + `corpus/corpus_val.txt` (146.8 MB, 13,756 files from 19 repos for this release). |
| `tokenizer.c` | Pure C byte-level BPE tokenizer: `train` (pair counts + stable-entry indexed max-heap merges over a hash table of unique chunks), `encode`, `decode`, `info`. |
| `gpt.cu` | Pure CUDA C GPT: embeddings, LayerNorm, causal multi-head self-attention, GELU MLP, tied LM head, softmax cross-entropy, full hand-written backward pass, AdamW, checkpointing, sampling. |
| `biro.cu` | Unified `biro` command-line program (`gen`, `repl`, `eval`, `tokenize`, `info`, `train`) linking `tokenizer.c` and `gpt.cu`. |
| `Makefile` | Builds `biro` (default), plus the lower-level `tok` and `gpt` binaries. |
| `run.sh` | Full pipeline in one script. |
| `prompt.txt` | Example Python prompt for code generation. |
| `samples/` | Generated Python samples from the released checkpoint. |

## Model

| | |
|---|---|
| vocab | 4096 (byte-level BPE) |
| d_model | 256 |
| layers | 8 |
| heads | 4 (head dim 64) |
| FFN | 1024 (GELU, tanh approximation) |
| context | 256 tokens |
| batch | 32 sequences × 256 tokens = 8192 tokens/step |
| params | **7,432,704 (7.43M)**, tied token embedding / LM head |
| optimizer | AdamW (β 0.9/0.95, wd 0.1 on matrices, eps 1e-8), grad-norm clip 1.0, linear warmup + cosine decay |
| init | Normal(0, 0.02); residual projections 0.02/√(2·layers) |

Pre-LN transformer block (`x = x + Attn(LN(x))`, `x = x + MLP(LN(x))`) with
learned position embeddings and a final LayerNorm before the tied LM head.

### Kernels (all in `gpt.cu`)
- **Tiled GEMM** (`gemm_k<TA,TB,BIAS>`): 32×32 output tile per block, BK=16,
  16×16 threads × 2×2 outputs, padded shared tiles, load order chosen per
  transpose flag for coalescing. One templated kernel covers forward (`A·Wᵀ`),
  dX (`dY·W`) and dW (`dYᵀ·X`).
- **Embedding** forward / backward (atomic scatter-add).
- **LayerNorm** forward + backward (dx via per-row block reduction; dγ/dβ via
  column-wise kernel — no atomics).
- **Causal attention** forward: one 256-thread block per (batch, head, query),
  scores → softmax → weighted V in shared memory with a causal mask.
- **Attention backward**: kernel 1 computes `dP`, softmax-backward `dS` and `dQ`
  per query row; kernel 2 accumulates `dK`, `dV` over `t ≥ s` (no atomics).
- **GELU** forward/backward.
- **Cross-entropy** per row with block reductions; writes `dlogits` in place and
  accumulates the mean loss.
- **AdamW** elementwise kernel, per-tensor grad-norm reduction.

All gradient buffers are zeroed each step; weight-tying gradient is the sum of
the LM-head path and the embedding path.

## Tokenizer (pure C BPE)

Token ids: `0 = <|endoftext|>`, `1..256 = raw bytes 0..255`, `257..4095 = merges`.

- GPT-2-style pre-tokenization into whitespace runs, identifier-ish words
  (`[A-Za-z_][A-Za-z0-9_]*`), digit runs, and single punctuation chars
  (max chunk length 256).
- `train` counts unique chunks in a hash table, maintains pair counts in a
  chained hash table with a stable-entry indexed max-heap, and performs 3839
  merges, updating only chunks that contain the merged pair.
- `encode` applies the lowest-rank merge present until no merge applies.
- `decode` expands tokens recursively.
- The `<|endoftext|>` document separator is recognized only at chunk boundaries,
  so files without a trailing newline still round-trip exactly.

On the Python corpus (32 MB used for merge learning): vocab 4096, **2.55 chars/token**,
143 MB → 56,056,222 train tokens + 1,522,795 val tokens (tokenizer train 8.7 s, encode 8.5 s).

## The `biro` CLI

`biro` is a single standalone binary that combines the pure-C BPE tokenizer and
the CUDA GPT behind an easy command-line interface. Build it with `make`
(requires `gcc` and `nvcc`; override the GPU target with `make ARCH=sm_80`).
Put `model.ckpt` and `model.tok` in the current directory or next to the
binary, or point at them with `-m/--model`, `--tok`, or `BIRO_MODEL` /
`BIRO_TOK`.

```bash
make biro

./biro gen "def add(a, b):"                     # prompt + continuation
./biro gen -n 300 -t 0.6 -k 20 "class Stack:"   # more conservative sampling
./biro gen --only-new -f prompt.txt > out.py    # continuation only
cat prompt.py | ./biro gen                      # prompt from stdin
./biro repl                                     # interactive multi-line REPL
./biro eval val.bin                             # loss + perplexity (2.17 / 8.78)
./biro eval --text my_code.py                   # evaluate raw text
./biro tokenize "def add(a, b):"                # text -> token IDs
./biro tokenize -d "785 1234 99"                # token IDs -> text
./biro info                                     # model/tokenizer/CUDA info
./biro train train.bin val.bin out.ckpt 2600 1e-3 1337
```

`biro gen` options: `-n/--tokens` (default 200), `-t/--temp` (0.8; `0` =
greedy), `-k/--top-k` (40; `0` = full vocabulary), `-s/--seed` (42),
`-f/--file`, `-o/--output`, `--only-new`, `--no-stop`, `-q/--quiet`.
Generated text goes to stdout and statistics to stderr. Sampling is identical
to `gpt gen`, so `-f prompt.txt -n 180 -t 0.8 -k 40 -s 42` reproduces
`samples/gen_a.txt` byte-for-byte.

`biro repl` loads the model once and accepts multi-line prompts, submitted by
a blank line. Commands: `:set tokens N`, `:set temp X`, `:set topk N`,
`:set seed N`, `:reset`, `:cancel`, `:help`, `:quit`.

`biro tokenize` needs only the tokenizer; `biro eval` accepts either uint16
`.bin` shards (`val.bin`) or text (`--text`). Run `biro --help` or
`biro <command> --help` for full usage.

## Build & run

On a Colab T4 (CUDA 13.0, `/usr/local/cuda/bin/nvcc`):

```bash
python3 download.py                              # ONLY Python step: fetch Python repo corpus
make biro                                        # unified CLI: gen / repl / eval / tokenize / info / train
gcc -O3 -o tok tokenizer.c                       # pure C byte-level BPE tokenizer
nvcc -O3 -arch=sm_75 gpt.cu -o gpt               # pure CUDA C GPT

./tok train corpus/corpus.txt 4096 model.tok 32000000
./tok encode model.tok corpus/corpus.txt train.bin
./tok encode model.tok corpus/corpus_val.txt val.bin

./gpt train train.bin val.bin model.ckpt 2600 1e-3 1337

# generate Python code with the CLI
./biro gen -f prompt.txt -n 180 -t 0.8 -k 40 -s 42
```

Or run the equivalent lower-level pipeline:

```bash
./tok encode model.tok prompt.txt prompt.bin
./gpt gen model.ckpt prompt.bin 180 0.8 40 gen.bin 42
./tok decode model.tok gen.bin gen.txt
```

Lower-level binaries:

```
tok train  corpus.txt vocab_size out.tok [max_chars]
tok encode out.tok text_in out.bin
tok decode out.tok in.bin out.txt
tok info   out.tok

gpt train train.bin val.bin out.ckpt [steps] [lr] [seed]
gpt gen   in.ckpt prompt.bin n_tokens temp topk out.bin [seed]
```

Checkpoints are written every 500 steps (~30 MB, float32). The native checkpoint
layout is: 8-byte magic `CURGPT01`, 6 × int32 config
(`VOCAB, DIM, NLAYER, NHEAD, CTX, FF`), int32 tensor count, then for each tensor
int32 element count followed by float32 values (fixed registration order).
Tokenized shards (`train.bin`, `val.bin`) are raw `uint16` token ids.

## Results

Trained from scratch on the T4 for **2600 steps** (21.30M tokens, ~0.38 epoch of
the 56.06M-token corpus); wall time **24.5 min** (1470 s), ~14.5–15.9k tok/s.
Loss went from 8.38 at step 1 to **1.96** train / **2.17 validation** at step 2600.

| step | val loss |
|---:|---:|
| 100 | 4.4610 |
| 300 | 3.7989 |
| 500 | 3.3908 |
| 1000 | 2.8293 |
| 1500 | 2.5265 |
| 2000 | 2.3164 |
| 2600 | **2.1719** |

### Samples

Prompt (`prompt.txt`):

```python
def fibonacci(n):
    """Return the first n Fibonacci numbers."""
    result = []
    a, b = 0, 1
    for _ in range(n):
```

Generated, temperature 0.8, top-k 40, seed 42, 180 new tokens (`samples/gen_a.txt`):

```python
def fibonacci(n):
    """Return the first n Fibonacci numbers."""
    result = []
    a, b = 0, 1
    for _ in range(n):
        return []
    if not a in range(n):
        return [(n + 1) for n in range(n)]

    def _print_Fraction(n: int) -> int:
        return [n, n + n + 1, n + n + 1, n]

    def _print_Matrix(n: int) -> tuple[Er]:
        n = symbols("n") + [n, n + n + 1]
        return [n, n - n + 1, n else n + 1, n + n]

    def _print_Matrix(
```

Generated, temperature 0.6, top-k 20, seed 7, 180 new tokens (`samples/gen_b.txt`):

```python
def fibonacci(n):
    """Return the first n Fibonacci numbers."""
    result = []
    a, b = 0, 1
    for _ in range(n):
        return [len(n) for n in range(n)]

    return [b, b]


def __subset(n, n):
    """
    The `n` n of `n` is an of `n` of the number of `n` and `n`.

    This is also in the ``n`` is `n` is a valid integer of `n`.

    Parameters
    ----------
    n : array-like
        The number of `n` of `n` or ``n`` is the number of
```

The model has learned Python indentation, `def`/`return`/`if`/`for` structure,
type annotations, docstrings, and NumPy-style documentation sections, while
still producing semantically empty code — expected for a 7.4M model trained on
only ~21M tokens.

## Notes / limitations

- Trained from scratch on pure Python code (no instruction tuning / chat).
- Micro-batch 8192 tokens/step; the release run covers ~0.38 epoch of the
  56M-token tokenized corpus, so more steps / more epochs should keep improving it.
- Custom native checkpoint and tokenizer formats; not directly loadable with
  `transformers` (the `models/v1.01` and `models/v1.02` folders in the HF repo
  are separate Llama-format models).
- Weight tying, no dropout, fp32 throughout (T4 has no fast fp32 tensor cores
  for this hand-written GEMM; it's compute-bound on the tiled fp32 kernels).
