# ==============================================================================
# Zero-PyTorch GPT-2 124M Pure C/CUDA Makefile
# Target GPU: NVIDIA GeForce GTX 1650 (Turing sm_75, 4GB VRAM)
# ==============================================================================

NVCC        := nvcc
PYTHON      ?= $(shell if [ -x ../neural_networks/.venv/bin/python ]; then echo ../neural_networks/.venv/bin/python; else echo python3; fi)
GPU_ARCH    := -arch=sm_75
# Toggle KERNEL_MODE=naive (Phase 1) or KERNEL_MODE=optimized (Phase 2)
KERNEL_MODE ?= naive

INCLUDES    := -Iinclude
NVCC_FLAGS  := $(GPU_ARCH) -O3 -lineinfo --use_fast_math -Xcompiler "-Wall -Wextra -Wno-unused-parameter" $(INCLUDES)
LDFLAGS     := -lm

BUILD_DIR   := build

HOST_SRCS   := src/memory.cu src/tokenizer.c src/sampler.c

ifeq ($(KERNEL_MODE),optimized)
    KERNEL_SRCS := \
        kernels/naive/embedding_naive.cu \
        kernels/optimized/layernorm_warp.cu \
        kernels/optimized/gemm_tiled.cu \
        kernels/optimized/gemv_warp.cu \
        kernels/optimized/attention_online.cu \
        kernels/optimized/elementwise_vec4.cu
    NVCC_FLAGS  += -DUSE_OPTIMIZED_KERNELS=1
else
    KERNEL_SRCS := \
        kernels/naive/embedding_naive.cu \
        kernels/naive/layernorm_naive.cu \
        kernels/naive/linear_naive.cu \
        kernels/naive/attention_naive.cu \
        kernels/naive/elementwise_naive.cu
    NVCC_FLAGS  += -DUSE_OPTIMIZED_KERNELS=0
endif

COMMON_OBJS := $(patsubst %,$(BUILD_DIR)/%.o,$(HOST_SRCS) $(KERNEL_SRCS))
GPT2_BIN    := $(BUILD_DIR)/gpt2
TEST_BIN    := $(BUILD_DIR)/test_gpt2

.PHONY: all gpt2 test export verify bench clean info

all: info $(GPT2_BIN) $(TEST_BIN)

info:
	@echo "============================================================"
	@echo " Building gpt2_cuda | Arch: $(GPU_ARCH) | Mode: $(KERNEL_MODE)"
	@echo "============================================================"

gpt2: $(GPT2_BIN)

test: $(TEST_BIN)

$(GPT2_BIN): $(BUILD_DIR)/src/gpt2.cu.o $(COMMON_OBJS)
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCC_FLAGS) $^ -o $@ $(LDFLAGS)

$(TEST_BIN): $(BUILD_DIR)/tests/test_gpt2.cu.o $(COMMON_OBJS)
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCC_FLAGS) $^ -o $@ $(LDFLAGS)

$(BUILD_DIR)/%.cu.o: %.cu
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

$(BUILD_DIR)/%.c.o: %.c
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCC_FLAGS) -x c -c $< -o $@

export:
	$(PYTHON) scripts/export_gpt2.py --out models/gpt2_124M.bin
	$(PYTHON) scripts/export_tokenizer.py --out models/gpt2_tokenizer.bin

verify:
	$(PYTHON) scripts/verify_pytorch.py --out models/reference_debug.bin

bench:
	$(PYTHON) scripts/benchmark.py

clean:
	rm -rf $(BUILD_DIR)
