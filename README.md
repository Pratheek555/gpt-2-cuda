# Zero-PyTorch GPT-2 124M Inference Engine in Pure C/CUDA (`gpt2.cu`)

**Target Hardware:** NVIDIA GeForce GTX 1650 (4096 MiB GDDR5/GDDR6, Compute Capability `sm_75` Turing, 14–16 SMs, 48–64 KB Shared Memory / SM, 32 threads/warp, FP32/FP16).
**Foundation:** Builds directly on Chapters 1–5 of Elliot Arledge's *CUDA for LLMs* (`neural_networks/nn_cuda.cu` and `transformer_inference/csrc/inference/kernels/`).

---

## 1. Folder Structure

```text
gpt2_cuda/
├── Makefile                        # Pure nvcc (-arch=sm_75 -O3) build system + test/bench targets
├── README.md                       # Architecture reference, VRAM budget, KV-cache layout, & roadmap
├── .gitignore                      # Ignores build/, binaries, and large .bin weights
│
├── include/                        # Pure C/CUDA Headers (No PyTorch / ATen dependencies!)
│   ├── common.h                    # CUDA_CHECK macro, CUDA event / CPU timers, basic utilities
│   ├── gpt2_types.h                # GPT2Config, ParameterTensors, ActivationTensors, KVCache structs
│   ├── kernels.cuh                 # Unified launch signatures (naive vs. sm_75 warp/tiled dispatch)
│   ├── tokenizer.h                 # Pure C GPT-2 BPE decoder & encoder interface
│   └── sampler.h                   # Greedy argmax, temperature, top-k / top-p sampling interface
│
├── src/                            # Host C / CUDA Orchestration
│   ├── gpt2.cu                     # Main CLI entry point, model loader, prefill & decode forward loop
│   ├── memory.cu                   # Contiguous single-allocation GPU arena for weights, acts & KV cache
│   ├── tokenizer.c                 # Zero-dependency C BPE tokenizer reading gpt2_tokenizer.bin
│   └── sampler.c                   # CPU/GPU logits sampling (greedy, top-k, temperature)
│
├── kernels/                        # Your CUDA Kernel Playground (TODOs left for you to write!)
│   ├── naive/                      # Phase 1: Port & adapt from transformer_inference/csrc/inference/
│   │   ├── embedding_naive.cu      # Token + positional embedding lookup: wte[tok] + wpe[pos]
│   │   ├── layernorm_naive.cu      # 1-thread-per-token LayerNorm (mean, var, affine scale/shift)
│   │   ├── linear_naive.cu         # Naive GEMM (prefill T>1) and GEMV (decode T=1): x @ W^T + b
│   │   ├── attention_naive.cu      # QKV split -> KV cache write -> Q*K^T/sqrt(64) -> causal softmax -> *V
│   │   └── elementwise_naive.cu    # Tanh-approx GELU and residual add
│   │
│   └── optimized/                  # Phase 2: Turing sm_75 Warp-Shuffle, Shared-Mem Tiled & Fused
│       ├── layernorm_warp.cu       # Warp-shuffle (__shfl_down_sync) Welford / 2-pass LayerNorm + fused residual
│       ├── gemm_tiled.cu           # 32x32 shared-memory tiled GEMM (bank-conflict padded) + bias fusion
│       ├── gemv_warp.cu            # Coalesced float4 vectorized warp-per-row GEMV for T=1 token decode
│       ├── attention_online.cu     # Online-softmax (Flash-style) multi-head causal attention over KV cache
│       └── elementwise_vec4.cu     # Vectorized float4 GELU + fused bias/residual kernels
│
├── tests/                          # Standalone C/CUDA Verification
│   └── test_gpt2.cu                # Compares pure CUDA forward pass & intermediate tensors vs reference_debug.bin
│
├── scripts/                        # Python Tooling (Offline Export, Reference & Benchmarks ONLY)
│   ├── export_gpt2.py              # Exports HF openai-community/gpt2 (124M) -> models/gpt2_124M.bin
│   ├── export_tokenizer.py         # Exports GPT-2 50,257 vocab & BPE merges -> models/gpt2_tokenizer.bin
│   ├── verify_pytorch.py           # Dumps prompt tokens, intermediate layer acts & step-by-step logits
│   └── benchmark.py                # Compares PyTorch GPU vs gpt2_cuda (Naive) vs gpt2_cuda (Optimized)
│
├── models/                         # Binary Checkpoints & Verification Fixtures (gitignored)
│   └── .gitkeep                    # Holds gpt2_124M.bin (~498 MB), gpt2_tokenizer.bin, reference_debug.bin
└── build/                          # Compiled .o objects and binaries (gpt2, test_gpt2)
```

---

## 2. GTX 1650 (`sm_75`, 4 GB VRAM) Memory Budget & Arena Layout

GPT-2 Small (`124,439,808` parameters) fits comfortably in your GTX 1650's **4,096 MiB VRAM** in pure FP32 with zero fragmentation when allocated via **3 contiguous `cudaMalloc` arenas**:

| Arena | Dimensions (`B=1, T_max=1024, L=12, H=12, D=64, C=768, V=50257`) | Exact Elements | FP32 Size |
| :--- | :--- | :---: | :---: |
| **1. Model Parameters (`ParameterTensors`)** | `wte` (50257×768, shared with `lm_head`), `wpe` (1024×768), 12× (`ln1`, `qkv_w/b`, `proj_w/b`, `ln2`, `fc_w/b`, `fcproj_w/b`), `lnf` | 124,439,808 | **474.70 MiB** |
| **2. KV Cache (`KVCache`)** | `K` and `V`: `2 × [L=12, H=12, T_max=1024, D=64]` | 18,874,368 | **72.00 MiB** |
| **3. Scratch Activations (`ActivationTensors`)** | Double-buffered hidden states `[T_max, C]`, `qkv` `[T_max, 3C]`, `att_out` `[T_max, C]`, `att_scores` `[H, T_max, T_max]`, `mlp_fc` `[T_max, 4C]`, `logits` `[V]` | ~63,000,000 | **~240.50 MiB** |
| **CUDA Context Overhead** | Driver + runtime context on `sm_75` | — | **~120.00 MiB** |
| **Total GPU VRAM Footprint** | | | **~907.20 MiB / 4096 MiB (22%)** |

> **Important Note on HuggingFace GPT-2 `Conv1D` Weights:**
> OpenAI/HuggingFace GPT-2 stores linear weights as `Conv1D(in_features, out_features)` with shape `[in_features, out_features]`, whereas standard GEMV (`y = W * x + b`) wants row-major `[out_features, in_features]` so warp lanes read contiguous `in_features` elements with **coalesced memory transactions** during `T=1` decode! `scripts/export_gpt2.py` transposes all `Conv1D` weights to `[out_features, in_features]` at export time and pads `V=50257` → `V_padded=50304` (divisible by 64 and 4 for `float4` loads) if desired.

---

## 3. KV-Cache Memory Layout Design

Unlike a naive `[L, T_max, C]` layout—which forces strided memory jumps across heads when computing attention over past tokens—we store the KV Cache **head-major**:

```text
K_cache: [L = 12][H = 12][T_max = 1024][D = 64]   (contiguous row-major FP32)
V_cache: [L = 12][H = 12][T_max = 1024][D = 64]   (contiguous row-major FP32)

Flat offset(layer l, head h, token t, dim d) =
    (((l * H + h) * T_max + t) * D) + d
```

### Why `[L, H, T_max, D]` is ideal for Turing `sm_75`:
1. **Zero-copy append per step:** When decoding token at position `pos`, each head `h` writes 64 contiguous floats (`256 bytes` = two 128-byte cache lines) directly into `&K_cache[((l * H + h) * T_max + pos) * D]`.
2. **Coalesced `Q · K^T` across `D=64`:** A single warp (32 threads) processes one head's query `q[0..63]` (2 floats per thread in registers) and streams across `t = 0 .. pos`, reading `K_cache[..., t, 0..63]` with 100% coalesced 128-byte L1/global transactions.
3. **Prefill & Decode share the exact same cache:** During prefill (`T_prompt` tokens), we populate `t = 0 .. T_prompt - 1`. During decode (`T = 1`), we write `t = pos` and attend over `0 .. pos`.

---

## 4. Step-by-Step Build Roadmap (Write the Core CUDA Yourself!)

We have provided the host wiring, headers, weight/tokenizer exporters, PyTorch golden verifier, and `Makefile`—while leaving the **core CUDA kernel bodies** in `kernels/naive/` and `kernels/optimized/` clearly documented with tensor shapes, math formulas, and step-by-step `TODO` blocks for you to implement.

### Step 0: Export Weights, Tokenizer & Golden Reference Tensors
```bash
cd /home/pratheek/Projects/book-learning/gpt2_cuda
python3 scripts/export_gpt2.py --out models/gpt2_124M.bin
python3 scripts/export_tokenizer.py --out models/gpt2_tokenizer.bin
python3 scripts/verify_pytorch.py --prompt "Alan Turing theorized that computers would one day" --out models/reference_debug.bin
```

### Step 1: Naive End-to-End Baseline (`kernels/naive/*.cu`)
Adapt what you already built in `transformer_inference/csrc/inference/kernels/` into pure standalone CUDA (no `torch::Tensor` wrappers!):
1. **`embedding_naive.cu`**: Implement `out[t, c] = wte[tokens[t], c] + wpe[pos_offset + t, c]`.
2. **`layernorm_naive.cu`**: Port `layernorm_fwd.cu` (1 block or 1 thread per token position `t`, hidden size `C=768`, `eps=1e-5f`).
3. **`linear_naive.cu`**: Port `matmul_fwd.cu` & `gemv_fwd.cu` to compute `Y[t, o] = bias[o] + sum_i X[t, i] * W[o, i]` (note `W` is `[O, I]`!). Handle `lm_head` where `bias == NULL`.
4. **`elementwise_naive.cu`**: Port `activation_fwd.cu` (`gelu_forward` with GPT-2 tanh approximation) and residual `add`.
5. **`attention_naive.cu`**:
   - Unpack `qkv[t, 3*C]` (laid out as `[Q(768) | K(768) | V(768)]`) into `Q` and write `K, V` directly into `K_cache` and `V_cache` at `pos_offset + t`.
   - Compute scaled dot-product `score = (q · k) * (1.0f / sqrtf(64.0f))`, apply causal mask (`k_pos > q_pos => -INFINITY`), row-wise `softmax`, and weighted sum over `V_cache`.
6. **Verify Bit-Accuracy:**
   ```bash
   make test KERNEL_MODE=naive
   ./build/test_gpt2 models/gpt2_124M.bin models/reference_debug.bin
   ```
   Target: max absolute logit diff `< 1e-3` across all `50,257` vocab logits!

### Step 2: Autoregressive Generation Loop (`src/gpt2.cu`)
Once `test_gpt2` passes on the prefill prompt:
1. Complete the `gpt2_forward()` orchestration in `src/gpt2.cu` so it handles both **Prefill** (`T = prompt_len, pos_offset = 0`) and **Decode** (`T = 1, pos_offset = cur_pos`).
2. Only compute `lm_head` projection on the **final token** `[1, C] -> [1, V]` instead of all prompt tokens!
3. Run live pure-C/CUDA text generation:
   ```bash
   make gpt2 KERNEL_MODE=naive
   ./build/gpt2 --model models/gpt2_124M.bin --tokenizer models/gpt2_tokenizer.bin \
       --prompt "Alan Turing theorized that computers would one day" --steps 64 --temp 0.0
   ```

### Step 3: Turing `sm_75` Warp & Shared-Memory Optimizations (`kernels/optimized/*.cu`)
Profile naive decode with `nvprof` / `ncu` (you'll notice `linear` GEMV and `layernorm`/`softmax` dominate latency):
1. **`layernorm_warp.cu`**: Replace the single-thread 768-loop with a 256-thread (8-warp) or 32-thread (1-warp, 24 elements/lane) reduction using `__shfl_down_sync(0xffffffff, val, offset)`. Fuse residual addition (`res_out = x + residual`) right before LayerNorm to save global memory round-trips.
2. **`gemv_warp.cu` (Biggest Decode Speedup!)**: During `T=1` decode, every projection (`768->2304`, `768->768`, `768->3072`, `3072->768`, `768->50257`) is memory-bandwidth bound on the GTX 1650 (~128–192 GB/s). Assign **1 warp per output row**, load `float4` (`reinterpret_cast<const float4*>`) from `W` and `x` (caching `x` in shared memory or L1), and reduce across the 32 lanes with `__shfl_down_sync`.
3. **`gemm_tiled.cu` (Prefill Speedup)**: Implement `TILE = 32` shared-memory tiled GEMM (`__shared__ float As[32][33]`, `+1` padding to eliminate 32-way shared-memory bank conflicts on Turing) for `T > 1` prefill and fuse `+ bias[col]` at store time.
4. **`attention_online.cu`**: Implement single-pass **online softmax** (Milakov & Gimelshein / FlashDecoding style): assign 1 warp per `(layer_head)` during decode, maintain running `(m_i, l_i, acc_o[2])` across `t = 0 .. pos` in registers—eliminating the `[H, T_max, T_max]` intermediate score buffer write/read completely!
5. **`elementwise_vec4.cu`**: Vectorize GELU and residual add with `float4` loads/stores (4× fewer memory instructions) and optionally fuse bias + GELU.

### Step 4: Benchmark Against PyTorch GPU
```bash
make all KERNEL_MODE=naive && cp build/gpt2 build/gpt2_naive
make all KERNEL_MODE=optimized && cp build/gpt2 build/gpt2_opt
python3 scripts/benchmark.py
```
Compare **Time-To-First-Token (TTFT ms)**, **Decode Throughput (tokens/sec)**, and **Peak VRAM (MiB)** across PyTorch FP32, Naive Pure CUDA, and Optimized `sm_75` Pure CUDA!
