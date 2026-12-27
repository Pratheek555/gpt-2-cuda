#!/usr/bin/env python3
"""
Export HuggingFace GPT-2 124M (`openai-community/gpt2`) weights into a flat,
zero-dependency FP32 binary (`models/gpt2_124M.bin`) ready for pure C/CUDA `cudaMemcpy`.

Crucial Layout Detail:
  HuggingFace GPT-2 uses `Conv1D(in_features, out_features)` where weights have shape
  `[in_features, out_features]`. We TRANSPOSE every Conv1D weight to `[out_features, in_features]`
  so C/CUDA GEMV (`y = W @ x + b`) reads contiguous `in_features` rows with 100% warp coalescing!

Binary Format:
  - 256 x int32 header (1024 bytes):
      [0] = 0x47505432 ("GPT2" magic)
      [1] = 1          (version)
      [2] = 1024       (max_seq_len)
      [3] = 50257      (vocab_size)
      [4] = 12         (num_layers)
      [5] = 12         (num_heads)
      [6] = 768        (channels)
      [7] = 50304      (padded_vocab_size, multiple of 64 & 4)
  - Contiguous float32 tensors in exact `ParameterTensors` order (see `include/gpt2_types.h`).
"""

import argparse
import os
import struct
import torch
from transformers import GPT2LMHeadModel


GPT2_BIN_MAGIC = 0x47505432
GPT2_BIN_VERSION = 1


def write_fp32(fp, tensor: torch.Tensor):
    arr = tensor.detach().cpu().to(torch.float32).contiguous().numpy()
    fp.write(arr.tobytes())
    return arr.size


def export_gpt2(model_name: str, out_path: str):
    print(f"[Export] Loading HuggingFace checkpoint '{model_name}'...")
    model = GPT2LMHeadModel.from_pretrained(model_name)
    model.eval()
    sd = model.state_dict()
    cfg = model.config

    max_seq_len = cfg.n_positions      # 1024
    vocab_size = cfg.vocab_size        # 50257
    num_layers = cfg.n_layer           # 12
    num_heads = cfg.n_head             # 12
    channels = cfg.n_embd              # 768
    padded_vocab_size = ((vocab_size + 63) // 64) * 64  # 50304

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    header = [0] * 256
    header[0] = GPT2_BIN_MAGIC
    header[1] = GPT2_BIN_VERSION
    header[2] = max_seq_len
    header[3] = vocab_size
    header[4] = num_layers
    header[5] = num_heads
    header[6] = channels
    header[7] = padded_vocab_size

    total_floats = 0
    with open(out_path, "wb") as fp:
        fp.write(struct.pack("<256i", *header))

        # 1. wte padded from [50257, 768] -> [50304, 768] with zeros
        wte = sd["transformer.wte.weight"]
        wte_padded = torch.zeros((padded_vocab_size, channels), dtype=torch.float32)
        wte_padded[:vocab_size, :] = wte
        total_floats += write_fp32(fp, wte_padded)

        # 2. wpe [1024, 768]
        total_floats += write_fp32(fp, sd["transformer.wpe.weight"])

        # 3. Per-layer weights grouped by parameter type (matches memory.cu!)
        for l in range(num_layers):
            total_floats += write_fp32(fp, sd[f"transformer.h.{l}.ln_1.weight"])
        for l in range(num_layers):
            total_floats += write_fp32(fp, sd[f"transformer.h.{l}.ln_1.bias"])

        # Conv1D [C, 3*C] -> transpose to [3*C, C]
        for l in range(num_layers):
            total_floats += write_fp32(fp, sd[f"transformer.h.{l}.attn.c_attn.weight"].t())
        for l in range(num_layers):
            total_floats += write_fp32(fp, sd[f"transformer.h.{l}.attn.c_attn.bias"])

        # Conv1D [C, C] -> transpose to [C, C]
        for l in range(num_layers):
            total_floats += write_fp32(fp, sd[f"transformer.h.{l}.attn.c_proj.weight"].t())
        for l in range(num_layers):
            total_floats += write_fp32(fp, sd[f"transformer.h.{l}.attn.c_proj.bias"])

        for l in range(num_layers):
            total_floats += write_fp32(fp, sd[f"transformer.h.{l}.ln_2.weight"])
        for l in range(num_layers):
            total_floats += write_fp32(fp, sd[f"transformer.h.{l}.ln_2.bias"])

        # Conv1D [C, 4*C] -> transpose to [4*C, C]
        for l in range(num_layers):
            total_floats += write_fp32(fp, sd[f"transformer.h.{l}.mlp.c_fc.weight"].t())
        for l in range(num_layers):
            total_floats += write_fp32(fp, sd[f"transformer.h.{l}.mlp.c_fc.bias"])

        # Conv1D [4*C, C] -> transpose to [C, 4*C]
        for l in range(num_layers):
            total_floats += write_fp32(fp, sd[f"transformer.h.{l}.mlp.c_proj.weight"].t())
        for l in range(num_layers):
            total_floats += write_fp32(fp, sd[f"transformer.h.{l}.mlp.c_proj.bias"])

        # 4. Final LayerNorm
        total_floats += write_fp32(fp, sd["transformer.ln_f.weight"])
        total_floats += write_fp32(fp, sd["transformer.ln_f.bias"])

    size_mib = os.path.getsize(out_path) / (1024.0 * 1024.0)
    print(f"[Export] Wrote {total_floats:,} FP32 params ({size_mib:.2f} MiB) -> {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gpt2", help="HuggingFace GPT-2 model ID (default: gpt2 = 124M)")
    parser.add_argument("--out", default="models/gpt2_124M.bin", help="Output binary checkpoint path")
    args = parser.parse_args()
    export_gpt2(args.model, args.out)
