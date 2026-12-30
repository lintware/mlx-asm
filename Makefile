UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)

ifeq ($(UNAME_S),Darwin)
  CC ?= clang
else
  CC ?= gcc
endif

CFLAGS ?= -O2 -std=c11 -Wall -Wextra -Wpedantic
LDFLAGS ?= -lm -lpthread
BUILD := build
PORTABLE ?= 0

ifeq ($(PORTABLE),1)
  ARCH_DIR :=
  OPT_FLAGS := -O3 -std=c11 -ffast-math
  ASM_FLAGS :=
  CFLAGS += -DAI_PORTABLE=1
else ifeq ($(UNAME_M),x86_64)
  ARCH_DIR := src/x86_64
  OPT_FLAGS := -O3 -std=c11 -mavx2 -mfma -mf16c -ffast-math
  ASM_FLAGS :=
else ifeq ($(UNAME_M),arm64)
  ARCH_DIR := src/aarch64
  OPT_FLAGS := -O3 -std=c11 -ffast-math -mcpu=native
  ASM_FLAGS := -march=armv8.2-a+dotprod+fp16
else ifeq ($(UNAME_M),aarch64)
  ARCH_DIR := src/aarch64
  OPT_FLAGS := -O3 -std=c11 -ffast-math -mcpu=native
  ASM_FLAGS := -march=armv8.2-a+dotprod+fp16
else
  ARCH_DIR :=
  OPT_FLAGS := -O3 -std=c11 -ffast-math
  ASM_FLAGS :=
  CFLAGS += -DAI_PORTABLE=1
endif

METAL_OBJ :=
METAL_MODEL_OBJ :=
ifeq ($(UNAME_S),Darwin)
  CFLAGS += -DAI_HAS_METAL=1
  LDFLAGS += -framework Metal -framework Foundation -framework CoreML -framework CoreVideo -framework IOSurface
  METAL_OBJ := $(BUILD)/metal_backend.o
  METAL_MODEL_OBJ := $(BUILD)/metal_model.o $(BUILD)/qwen4_metal.o $(BUILD)/nemochonk_metal.o $(BUILD)/glimmer_metal.o $(BUILD)/glimmer_ane.o $(BUILD)/nc_radix_cache.o $(BUILD)/server.o
endif

ifneq ($(ARCH_DIR),)
  ASM_SRC := $(wildcard $(ARCH_DIR)/*.S)
  ASM_OBJ := $(patsubst $(ARCH_DIR)/%.S,$(BUILD)/asm_%.o,$(ASM_SRC))
else
  ASM_SRC :=
  ASM_OBJ :=
endif
REF_OPT_SRC := $(wildcard src/ref/opt_*.c)
REF_PLAIN_SRC := $(filter-out src/ref/opt_%,$(wildcard src/ref/*.c))

REF_OPT_OBJ := $(patsubst src/ref/opt_%.c,$(BUILD)/ref_opt_%.o,$(REF_OPT_SRC))
REF_PLAIN_OBJ := $(patsubst src/ref/%.c,$(BUILD)/ref_%.o,$(REF_PLAIN_SRC))
KERNEL_OBJ := $(ASM_OBJ) $(BUILD)/cpu_dispatch.o $(REF_PLAIN_OBJ) $(REF_OPT_OBJ) $(METAL_OBJ)
MODEL_OBJ := $(BUILD)/gguf.o $(BUILD)/tokenizer.o $(BUILD)/model.o $(BUILD)/safetensors.o $(BUILD)/tekken.o $(BUILD)/hf_tokenizer.o $(BUILD)/ngram_sam.o $(METAL_MODEL_OBJ)

.PHONY: all test test-gguf test-server test-metal4 test-sam test-prefix test-pixrenderer pixrenderer test-tinyasr tinyasr test-minicpmo minicpmo bench bench-0.8b clean

all: $(BUILD)/mlx-asm $(BUILD)/test_dot $(BUILD)/test_kernels $(BUILD)/test_tokenizer $(BUILD)/test_glimmer $(BUILD)/bench_dot $(BUILD)/bench_0_8b $(BUILD)/test_pixrenderer $(BUILD)/pixrenderer-cli $(BUILD)/test_tinyasr $(BUILD)/tinyasr-cli $(BUILD)/test_minicpmo $(BUILD)/minicpmo-cli

$(BUILD):
	mkdir -p $(BUILD)

ifneq ($(ARCH_DIR),)
$(BUILD)/asm_%.o: $(ARCH_DIR)/%.S src/asm_macros.h | $(BUILD)
	$(CC) $(ASM_FLAGS) -Isrc -c $< -o $@
endif

$(BUILD)/cpu_dispatch.o: src/cpu_dispatch.c src/kernels.h | $(BUILD)
	$(CC) $(CFLAGS) -Isrc -c $< -o $@

$(BUILD)/ref_opt_%.o: src/ref/opt_%.c src/kernels.h | $(BUILD)
	$(CC) $(OPT_FLAGS) -Isrc -c $< -o $@

$(BUILD)/ref_%.o: src/ref/%.c src/kernels.h | $(BUILD)
	$(CC) $(CFLAGS) -Isrc -fno-tree-vectorize -c $< -o $@

$(BUILD)/metal_backend.o: src/metal/metal_backend.m src/kernels.h | $(BUILD)
	$(CC) -O2 -fobjc-arc -DAI_HAS_METAL=1 -Isrc -c $< -o $@

$(BUILD)/metal_model.o: src/metal/metal_model.m src/model.h src/kernels.h | $(BUILD)
	$(CC) -O2 -fobjc-arc -DAI_HAS_METAL=1 -Isrc -c $< -o $@

$(BUILD)/qwen4_metal.o: src/metal/qwen4_metal.m src/metal/qwen4_q4a_interleave.h src/qwen4_prefix.h src/qwen4.h src/gguf.h src/kernels.h src/tokenizer.h src/ngram_sam.h | $(BUILD)
	$(CC) -O2 -fobjc-arc -DAI_HAS_METAL=1 -Isrc -c $< -o $@

$(BUILD)/nc_radix_cache.o: src/metal/nc_radix_cache.c src/metal/nc_radix_cache.h | $(BUILD)
	$(CC) $(CFLAGS) -Isrc -c $< -o $@

$(BUILD)/nemochonk_metal.o: src/metal/nemochonk_metal.m src/nemochonk.h src/safetensors.h src/tekken.h src/ngram_sam.h src/metal/nc_radix_cache.h | $(BUILD)
	$(CC) -O2 -fobjc-arc -DAI_HAS_METAL=1 -Isrc -c $< -o $@

$(BUILD)/glimmer_ane.o: src/metal/glimmer_ane.m src/metal/glimmer_ane.h | $(BUILD)
	$(CC) -O2 -fobjc-arc -Wall -Wextra -Isrc -c $< -o $@

$(BUILD)/glimmer_metal.o: src/metal/glimmer_metal.m src/glimmer.h src/safetensors.h src/hf_tokenizer.h src/ngram_sam.h src/metal/nc_radix_cache.h src/metal/glimmer_ane.h | $(BUILD)
	$(CC) -O2 -fobjc-arc -Wall -Wextra -DAI_HAS_METAL=1 -Isrc -c $< -o $@

$(BUILD)/hf_tokenizer.o: src/hf_tokenizer.c src/hf_tokenizer.h src/unicode_tables.h | $(BUILD)
	$(CC) $(CFLAGS) -Isrc -c $< -o $@

$(BUILD)/safetensors.o: src/safetensors.c src/safetensors.h | $(BUILD)
	$(CC) $(CFLAGS) -Isrc -c $< -o $@

$(BUILD)/tekken.o: src/tekken.c src/tekken.h | $(BUILD)
	$(CC) $(CFLAGS) -Isrc -c $< -o $@

$(BUILD)/ngram_sam.o: src/ngram_sam.c src/ngram_sam.h | $(BUILD)
	$(CC) $(CFLAGS) -Isrc -c $< -o $@

$(BUILD)/server.o: src/server.c src/qwen4.h src/nemochonk.h src/glimmer.h src/web_ui.h | $(BUILD)
	$(CC) $(CFLAGS) -Wno-overlength-strings -Isrc -c $< -o $@

$(BUILD)/test_server_parse: tests/test_server_parse.c src/server.c $(KERNEL_OBJ) $(filter-out $(BUILD)/server.o,$(MODEL_OBJ))
	$(CC) $(CFLAGS) -Wno-overlength-strings -Isrc $(filter-out src/server.c,$^) $(LDFLAGS) -o $@

$(BUILD)/gguf.o: src/gguf.c src/gguf.h src/kernels.h | $(BUILD)
	$(CC) $(CFLAGS) -Isrc -c $< -o $@

$(BUILD)/tokenizer.o: src/tokenizer.c src/tokenizer.h src/gguf.h src/unicode_tables.h | $(BUILD)
	$(CC) $(CFLAGS) -Isrc -c $< -o $@

$(BUILD)/model.o: src/model.c src/model.h src/gguf.h src/kernels.h | $(BUILD)
	$(CC) $(CFLAGS) -Isrc -c $< -o $@

$(BUILD)/mlx-asm: src/main.c $(KERNEL_OBJ) $(MODEL_OBJ)
	$(CC) $(CFLAGS) -Isrc $^ $(LDFLAGS) -o $@

$(BUILD)/test_dot: tests/test_dot.c $(KERNEL_OBJ)
	$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@

$(BUILD)/test_kernels: tests/test_kernels.c $(KERNEL_OBJ)
	$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@

$(BUILD)/test_tokenizer: tests/test_tokenizer.c $(BUILD)/tokenizer.o
	$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@

$(BUILD)/test_glimmer: tests/test_glimmer.c $(BUILD)/safetensors.o $(BUILD)/hf_tokenizer.o $(BUILD)/ngram_sam.o $(if $(METAL_OBJ),$(BUILD)/nc_radix_cache.o $(BUILD)/glimmer_metal.o $(BUILD)/glimmer_ane.o)
	$(CC) $(CFLAGS) -Isrc $^ $(LDFLAGS) -o $@

$(BUILD)/bench_dot: bench/bench_dot.c $(KERNEL_OBJ)
	$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@

$(BUILD)/bench_0_8b: bench/bench_0_8b.c $(KERNEL_OBJ)
	$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@

$(BUILD)/test_qwen4_metal4: tests/test_qwen4_metal4.m src/metal/qwen4_q4a_interleave.h | $(BUILD)
	$(CC) -O2 -fobjc-arc -framework Metal -framework Foundation $< -o $@

METAL4_PARITY := gemm hc moe int8

test-metal4: $(BUILD)/test_qwen4_metal4
	@pids=""; for g in $(METAL4_PARITY); do $(BUILD)/test_qwen4_metal4 $$g > $(BUILD)/metal4_$$g.log 2>&1 & pids="$$pids $$!"; done; \
	failed=0; for p in $$pids; do wait $$p || failed=1; done; \
	for g in $(METAL4_PARITY); do cat $(BUILD)/metal4_$$g.log; done; exit $$failed
	$(BUILD)/test_qwen4_metal4 bench

$(BUILD)/test_ngram_sam: tests/test_ngram_sam.c src/ngram_sam.c src/ngram_sam.h | $(BUILD)
	$(CC) -O1 -g -std=c11 -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all -Isrc $(filter %.c,$^) -o $@

$(BUILD)/test_qwen4_prefix: tests/test_qwen4_prefix.c src/qwen4_prefix.h | $(BUILD)
	$(CC) -O1 -g -std=c11 -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all -Isrc $< -o $@

PIXR_METAL_OBJ :=
PIXR_ZLIB_CFLAGS :=
PIXR_ZLIB_LDFLAGS :=
ifeq ($(UNAME_S),Darwin)
  PIXR_METAL_OBJ := $(BUILD)/pixrenderer_metal.o
  PIXR_ZLIB_CFLAGS := -DPIXR_HAVE_ZLIB=1
  PIXR_ZLIB_LDFLAGS := -lz -framework Accelerate
$(BUILD)/pixrenderer_metal.o: src/metal/pixrenderer_metal.m src/pixrenderer.h src/safetensors.h | $(BUILD)
	$(CC) -O3 -fobjc-arc -DAI_HAS_METAL=1 -Isrc -c $< -o $@
endif

$(BUILD)/pixrenderer_core.o: src/pixrenderer_core.c src/pixrenderer.h | $(BUILD)
	$(CC) $(CFLAGS) $(PIXR_ZLIB_CFLAGS) -Isrc -c $< -o $@

$(BUILD)/pixrenderer-cli: src/pixrenderer_cli.c $(BUILD)/pixrenderer_core.o $(BUILD)/safetensors.o $(PIXR_METAL_OBJ) | $(BUILD)
	$(CC) $(CFLAGS) -Isrc $^ $(LDFLAGS) $(PIXR_ZLIB_LDFLAGS) -o $@

$(BUILD)/test_pixrenderer: tests/test_pixrenderer.c $(BUILD)/pixrenderer_core.o $(BUILD)/safetensors.o | $(BUILD)
	$(CC) $(CFLAGS) -Isrc $^ $(LDFLAGS) $(PIXR_ZLIB_LDFLAGS) -o $@

pixrenderer: $(BUILD)/pixrenderer-cli $(BUILD)/test_pixrenderer

test-pixrenderer: $(BUILD)/test_pixrenderer
	$(BUILD)/test_pixrenderer

TASR_METAL_OBJ :=
TASR_ZLIB_CFLAGS :=
TASR_ZLIB_LDFLAGS :=
ifeq ($(UNAME_S),Darwin)
  TASR_METAL_OBJ := $(BUILD)/tinyasr_metal.o
  TASR_ZLIB_CFLAGS := -DTASR_HAVE_ZLIB=1
  TASR_ZLIB_LDFLAGS := -lz -framework Accelerate
$(BUILD)/tinyasr_metal.o: src/metal/tinyasr_metal.m src/tinyasr.h | $(BUILD)
	$(CC) -O3 -fobjc-arc -DAI_HAS_METAL=1 -Isrc -c $< -o $@
endif

$(BUILD)/tinyasr_core.o: src/tinyasr_core.c src/tinyasr.h | $(BUILD)
	$(CC) $(CFLAGS) -O3 $(TASR_ZLIB_CFLAGS) -Isrc -c $< -o $@

$(BUILD)/tinyasr_cpu.o: src/tinyasr_cpu.c src/tinyasr.h | $(BUILD)
	$(CC) $(CFLAGS) -O3 -Isrc -c $< -o $@

$(BUILD)/tinyasr-cli: src/tinyasr_cli.c $(BUILD)/tinyasr_core.o $(BUILD)/tinyasr_cpu.o $(TASR_METAL_OBJ) | $(BUILD)
	$(CC) $(CFLAGS) -O3 -Isrc $^ $(LDFLAGS) $(TASR_ZLIB_LDFLAGS) -o $@

$(BUILD)/test_tinyasr: tests/test_tinyasr.c $(BUILD)/tinyasr_core.o $(BUILD)/tinyasr_cpu.o $(TASR_METAL_OBJ) | $(BUILD)
	$(CC) $(CFLAGS) -O3 -Isrc $^ $(LDFLAGS) $(TASR_ZLIB_LDFLAGS) -o $@

tinyasr: $(BUILD)/tinyasr-cli $(BUILD)/test_tinyasr

test-tinyasr: $(BUILD)/test_tinyasr
	$(BUILD)/test_tinyasr

MCPO_METAL_OBJ :=
MCPO_METALLIBS :=
ifeq ($(UNAME_S),Darwin)
  MCPO_METAL_OBJ := $(BUILD)/minicpmo_metal.o
  METAL_CC := $(shell xcrun -sdk macosx --find metal 2>/dev/null)
  ifneq ($(METAL_CC),)
    MCPO_METALLIBS := $(BUILD)/minicpmo.metallib
$(BUILD)/minicpmo.metallib: src/metal/minicpmo.metal | $(BUILD)
	xcrun -sdk macosx metal -std=metal3.2 -O2 -c $< -o $(BUILD)/minicpmo.air
	xcrun -sdk macosx metallib $(BUILD)/minicpmo.air -o $@
	rm -f $(BUILD)/minicpmo.air
  endif
$(BUILD)/minicpmo_metal.o: src/metal/minicpmo_metal.m src/minicpmo.h src/gguf.h src/tokenizer.h src/ngram_sam.h | $(BUILD)
	$(CC) -O3 -fobjc-arc -DAI_HAS_METAL=1 -Isrc -c $< -o $@
endif

$(BUILD)/minicpmo_core.o: src/minicpmo_core.c src/minicpmo.h src/gguf.h src/tokenizer.h | $(BUILD)
	$(CC) $(CFLAGS) -O3 -Isrc -c $< -o $@

$(BUILD)/minicpmo-cli: src/minicpmo_cli.c $(BUILD)/minicpmo_core.o $(BUILD)/gguf.o $(BUILD)/tokenizer.o $(BUILD)/ngram_sam.o $(MCPO_METAL_OBJ) | $(BUILD)
	$(CC) $(CFLAGS) -O3 -Isrc $^ $(LDFLAGS) -o $@

$(BUILD)/test_minicpmo: tests/test_minicpmo.c $(BUILD)/minicpmo_core.o $(BUILD)/gguf.o $(BUILD)/tokenizer.o $(BUILD)/ngram_sam.o $(MCPO_METAL_OBJ) | $(BUILD)
	$(CC) $(CFLAGS) -O3 -Isrc $^ $(LDFLAGS) -o $@

minicpmo: $(BUILD)/minicpmo-cli $(BUILD)/test_minicpmo $(MCPO_METALLIBS)

test-minicpmo: $(BUILD)/test_minicpmo
	$(BUILD)/test_minicpmo

test-prefix: $(BUILD)/test_qwen4_prefix
	$(BUILD)/test_qwen4_prefix

test-sam: $(BUILD)/test_ngram_sam
	$(BUILD)/test_ngram_sam

test: $(BUILD)/test_dot $(BUILD)/test_kernels $(BUILD)/test_tokenizer $(BUILD)/test_glimmer
	$(BUILD)/test_dot
	$(BUILD)/test_kernels
	$(BUILD)/test_tokenizer
	$(BUILD)/test_glimmer
	$(if $(METAL_OBJ),$(MAKE) test-server)

test-server: $(BUILD)/test_server_parse
	$(BUILD)/test_server_parse

# Needs Python 3; uses generated files, no model download.
test-gguf: $(BUILD)/mlx-asm
	python3 tests/test_malformed_gguf.py $(BUILD)/mlx-asm

bench: $(BUILD)/bench_dot
	$(BUILD)/bench_dot

bench-0.8b: $(BUILD)/bench_0_8b
	$(BUILD)/bench_0_8b

clean:
	rm -rf $(BUILD)
