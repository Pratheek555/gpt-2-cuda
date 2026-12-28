# gpt-2-cuda

GPT-2 124M inference engine in C and CUDA. The runtime loads exported FP32 weights, runs a 12-layer decoder with a head-major KV cache, and samples tokens with a pure-C BPE tokenizer. Forward-pass math is implemented as custom CUDA kernels; PyTorch is used only offline to export weights and dump golden reference tensors.

The current milestone is a **naive kernel baseline**: all five naive kernels are implemented, the 8/8 correctness checkpoints pass, and decode throughput is **17.45 tok/s** on a laptop NVIDIA GeForce GTX 1650 (`sm_75`). Optimized `sm_75` kernels are stubbed in `kernels/optimized/` and are not implemented yet.

## Status

| Item | Value |
| :--- | :--- |
| Model | GPT-2 124M (`openai-community/gpt2` / Hugging Face `gpt2`) |
| Precision | FP32 |
| Default kernel mode | `KERNEL_MODE=naive` |
| Correctness | **8 / 8** checkpoints passing |
| Decode throughput | **17.45 tok/s** naive baseline |
| Hardware | Laptop NVIDIA GeForce GTX 1650, compute capability `sm_75` |

The 17.45 tok/s figure is the naive decode baseline **before** any optimization pass. It is not a tuned or optimized result.

### Naive baseline

Measured on GTX 1650 (`sm_75`) with `KERNEL_MODE=naive`:

| Metric | Naive baseline |
| :--- | :--- |
| Checkpoints | 8 / 8 pass |
| Decode throughput | 17.45 tok/s |
| Kernel set | `kernels/naive/*.cu` |

### Correctness checkpoints

`tests/test_gpt2.cu` compares CUDA outputs against `models/reference_debug.bin` produced by `scripts/verify_pytorch.py`. Micro-checkpoints CP1–CP5 feed golden PyTorch tensors into each kernel independently. CP6–CP8 run the full prefill, one KV-cached decode step, and a 16-token greedy rollout.

| ID | Stage | Target | Tolerance |
| :--- | :--- | :--- | :--- |
| CP1 | Token + position embedding | `embedding_naive.cu` | max abs diff `< 1e-5` |
| CP2 | LayerNorm | `layernorm_naive.cu` | max abs diff `< 1e-4` |
| CP3 | Linear projection (GEMM / GEMV) | `linear_naive.cu` | max abs diff `< 5e-4` |
| CP4 | NewGELU and residual add | `elementwise_naive.cu` | max abs diff `< 1e-4` |
| CP5 | Causal MHA + head-major KV cache | `attention_naive.cu` | max abs diff `< 5e-4` |
| CP6 | Full 12-layer prefill logits | `src/gpt2.cu` (`T = prompt`) | max abs diff `< 5e-3` and top-1 match |
| CP7 | `T=1` KV-cache decode step | `src/gpt2.cu` (`T = 1`) | max abs diff `< 5e-3` and top-1 match |
| CP8 | 16-token greedy generation | end-to-end rollout | exact token match |

## Requirements

- NVIDIA GPU and CUDA toolkit with `nvcc`. The Makefile currently compiles with `-arch=sm_75`.
- Python 3 with `torch`, `transformers`, and `huggingface_hub` for export, reference dumps, and benchmarking.
- Network access on first export to download the Hugging Face `gpt2` checkpoint and tokenizer files.

Runtime inference (`./build/gpt2`) does not depend on Python or PyTorch.

## Setup

From the repository root:

```bash
python3 -m pip install torch transformers huggingface_hub

python3 scripts/export_gpt2.py --out models/gpt2_124M.bin
python3 scripts/export_tokenizer.py --out models/gpt2_tokenizer.bin
python3 scripts/verify_pytorch.py \
    --prompt "Alan Turing theorized that computers would one day" \
    --out models/reference_debug.bin
```

Equivalent Makefile targets:

```bash
make export PYTHON=python3
make verify PYTHON=python3
```

`scripts/export_gpt2.py` writes a 256-int32 header (`magic=0x47505432`, version 1) followed by contiguous FP32 tensors. Hugging Face GPT-2 stores linear layers as `Conv1D` with shape `[in_features, out_features]`; the exporter transposes those weights to `[out_features, in_features]` and pads the vocabulary from 50257 to 50304.

`scripts/export_tokenizer.py` writes `models/gpt2_tokenizer.bin` (`magic=0x47544F4B`) with the 50,257-token vocabulary and BPE merges.

`scripts/verify_pytorch.py` writes the 8-checkpoint fixture `models/reference_debug.bin`. Default prompt and rollout length match the commands above (`--steps 16`).

Exported binaries stay under `models/` and are gitignored.

## Build

```bash
make all KERNEL_MODE=naive
```

This produces:

- `build/gpt2` — CLI generator
- `build/test_gpt2` — checkpoint verifier

Other useful targets: `make gpt2`, `make test`, `make clean`, `make info`.

`KERNEL_MODE` defaults to `naive`. `KERNEL_MODE=optimized` links `kernels/optimized/*.cu`, which currently contain unimplemented stubs and should not be used for inference or testing.

## Test

```bash
make test KERNEL_MODE=naive
./build/test_gpt2 models/gpt2_124M.bin models/reference_debug.bin
```

`test_gpt2` defaults to those same paths if arguments are omitted. It prints a checkpoint table, writes `models/checkpoint_status.json`, and exits 0 only when all 8 checkpoints pass.

Optional HTML dashboard from that JSON:

```bash
python3 scripts/render_checkpoints.py \
    --json models/checkpoint_status.json \
    --out models/checkpoints.html
```

## Run

```bash
make gpt2 KERNEL_MODE=naive
./build/gpt2 \
    --model models/gpt2_124M.bin \
    --tokenizer models/gpt2_tokenizer.bin \
    --prompt "Alan Turing theorized that computers would one day" \
    --steps 64 \
    --temp 0.0
```

CLI flags:

| Flag | Default | Meaning |
| :--- | :--- | :--- |
| `--model` | `models/gpt2_124M.bin` | Exported FP32 checkpoint |
| `--tokenizer` | `models/gpt2_tokenizer.bin` | Exported BPE tokenizer |
| `--prompt` | interactive if stdin is a TTY | Input text |
| `--steps` | `64` | Number of new tokens |
| `--temp` | `0.0` | Sampling temperature; `0.0` is greedy |
| `--topk` | `40` | Top-k cutoff |
| `--topp` | `1.0` | Nucleus cutoff |
| `--seed` | `42` | Sampler RNG seed |

A positional prompt string is also accepted. The process prints GPU info, streams tokens, then reports prefill TTFT and decode tok/s.

## Benchmark

```bash
make all KERNEL_MODE=naive
cp build/gpt2 build/gpt2_naive
python3 scripts/benchmark.py
```

`scripts/benchmark.py` compares PyTorch FP32 against any of `build/gpt2_naive`, `build/gpt2_opt`, and `build/gpt2` that exist. It reports prefill TTFT (ms) and decode throughput (tok/s). Default prompt is `Alan Turing theorized that computers would one day` with `--steps 128`.

`build/gpt2_opt` is only meaningful after the optimized kernels are implemented.

## Architecture

GPT-2 124M configuration used by this engine:

| Field | Value |
| :--- | :--- |
| Layers / heads / channels | 12 / 12 / 768 |
| Head dim | 64 |
| Max sequence length | 1024 |
| Vocab / padded vocab | 50257 / 50304 |

Forward pass (`src/gpt2.cu`):

1. Token + position embedding
2. For each of 12 layers: pre-norm LayerNorm → QKV linear → causal attention with KV cache → output projection → residual; then LayerNorm → MLP up-projection → NewGELU → down-projection → residual
3. Final LayerNorm and tied `lm_head` on the last token only

KV cache layout is head-major:

```text
K, V: [L=12][H=12][T_max=1024][D=64]
offset(l, h, t, d) = (((l * H + h) * T_max + t) * D) + d
```

Prefill (`T = prompt_len`, `pos_offset = 0`) and decode (`T = 1`) share this cache.

Device memory is three contiguous arenas allocated in `src/memory.cu`:

| Arena | Contents | FP32 size |
| :--- | :--- | ---: |
| Parameters | padded `wte`, `wpe`, 12 blocks, final LayerNorm | 474.84 MiB |
| KV cache | K and V, `[12, 12, 1024, 64]` each | 72.00 MiB |
| Activations | residual stream, QKV, attention scores, MLP buffers, logits | 93.19 MiB |
| **Total arenas** | | **640.03 MiB** |

Naive kernels in `kernels/naive/`:

| File | Kernels |
| :--- | :--- |
| `embedding_naive.cu` | token + position embedding |
| `layernorm_naive.cu` | 1 thread per token LayerNorm |
| `linear_naive.cu` | GEMM for `T > 1`, GEMV for `T = 1` |
| `attention_naive.cu` | KV-cache append + causal multi-head attention |
| `elementwise_naive.cu` | NewGELU (tanh approximation) and residual add |

Host sampling (`src/sampler.c`) supports greedy argmax, temperature, top-k, and top-p. Tokenization (`src/tokenizer.c`) is a byte-level BPE encoder/decoder over the exported merge table.

## Repository layout

```text
.
├── Makefile
├── README.md
├── include/
│   ├── common.h
│   ├── gpt2_types.h
│   ├── kernels.cuh
│   ├── sampler.h
│   └── tokenizer.h
├── src/
│   ├── gpt2.cu
│   ├── memory.cu
│   ├── sampler.c
│   └── tokenizer.c
├── kernels/
│   ├── naive/
│   │   ├── attention_naive.cu
│   │   ├── elementwise_naive.cu
│   │   ├── embedding_naive.cu
│   │   ├── layernorm_naive.cu
│   │   └── linear_naive.cu
│   └── optimized/
│       ├── attention_online.cu
│       ├── elementwise_vec4.cu
│       ├── gemm_tiled.cu
│       ├── gemv_warp.cu
│       └── layernorm_warp.cu
├── tests/
│   └── test_gpt2.cu
├── scripts/
│   ├── benchmark.py
│   ├── export_gpt2.py
│   ├── export_tokenizer.py
│   ├── render_checkpoints.py
│   └── verify_pytorch.py
└── models/
    └── .gitkeep
```

## Roadmap

Naive kernels are the current working baseline. Next work is the unimplemented `sm_75` set in `kernels/optimized/`:

1. `layernorm_warp.cu` — warp-shuffle LayerNorm
2. `gemv_warp.cu` — warp-per-row GEMV for `T=1` decode
3. `gemm_tiled.cu` — shared-memory tiled GEMM for prefill
4. `attention_online.cu` — online-softmax causal attention
5. `elementwise_vec4.cu` — `float4` GELU and residual add

After those kernels land, re-run the 8 checkpoints under `KERNEL_MODE=optimized` and compare decode throughput against the 17.45 tok/s naive baseline.
