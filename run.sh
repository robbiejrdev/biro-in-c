#!/usr/bin/env bash
# CuraGPT end-to-end pipeline. Python is used ONLY in step 1 (data download).
set -euo pipefail
cd "$(dirname "$0")"

python3 download.py                             # ONLY Python step: fetch Python repo corpus
gcc -O3 -o tok tokenizer.c                      # pure C byte-level BPE tokenizer
nvcc -O3 -arch=sm_75 gpt.cu -o gpt              # pure CUDA C GPT (no cuBLAS / frameworks)
make -s biro                                    # unified CLI (biro gen / repl / eval / ...)

./tok train corpus/corpus.txt 4096 model.tok 32000000
./tok encode model.tok corpus/corpus.txt train.bin
./tok encode model.tok corpus/corpus_val.txt val.bin

./gpt train train.bin val.bin model.ckpt 2600 1e-3 1337

# generate Python code: encode prompt -> sample -> decode
./tok encode model.tok prompt.txt prompt.bin
./gpt gen model.ckpt prompt.bin 180 0.8 40 gen.bin 42
./tok decode model.tok gen.bin gen.txt
