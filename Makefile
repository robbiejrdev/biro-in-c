# Build the Biro command-line tool and the lower-level pipeline binaries.
#   make            -> biro (CLI)
#   make tok gpt    -> standalone tokenizer and generator/trainer
# Override the GPU target with e.g. `make ARCH=sm_80`.
NVCC  ?= nvcc
CC    ?= gcc
ARCH  ?= sm_75
CFLAGS ?= -O3
NVFLAGS ?= -O3 -arch=$(ARCH)

all: biro

biro: biro.cu gpt.cu tokenizer.c
	$(CC) $(CFLAGS) -DTOK_NO_MAIN -c tokenizer.c -o tokenizer.o
	$(NVCC) $(NVFLAGS) -c biro.cu -o biro.o
	$(NVCC) $(NVFLAGS) biro.o tokenizer.o -o $@

tok: tokenizer.c
	$(CC) $(CFLAGS) tokenizer.c -o $@

gpt: gpt.cu
	$(NVCC) $(NVFLAGS) gpt.cu -o $@

clean:
	rm -f biro biro.o tokenizer.o tok gpt

.PHONY: all clean
