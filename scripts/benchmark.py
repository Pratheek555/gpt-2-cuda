#!/usr/bin/env python3
"""
End-to-End Benchmark: PyTorch FP32 (cuBLAS/cuDNN) vs Pure CUDA Naive vs Pure CUDA Optimized (sm_75)
on NVIDIA GeForce GTX 1650 (4GB VRAM).

Measures:
  - Prefill Time-To-First-Token (TTFT in ms)
  - Incremental KV-Cached Decode Throughput (tokens/sec & ms/token)
  - Peak GPU VRAM Allocation (MiB)
"""

import argparse
import os
import re
import subprocess
import time
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer


@torch.no_grad()
def bench_pytorch(prompt: str, steps: int, warmup: int = 2, trials: int = 5):
    tok = GPT2Tokenizer.from_pretrained("gpt2")
    model = GPT2LMHeadModel.from_pretrained("gpt2").cuda().eval()
    input_ids = tok.encode(prompt, return_tensors="pt").cuda()

    for _ in range(warmup):
        _ = model.generate(input_ids, max_new_tokens=8, do_sample=False, pad_token_id=tok.eos_token_id)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    prefill_times = []
    decode_times = []

    for _ in range(trials):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model(input_ids=input_ids, use_cache=True)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        prefill_times.append((t1 - t0) * 1000.0)

        past_kv = out.past_key_values
        next_tok = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)

        t2 = time.perf_counter()
        for _s in range(1, steps):
            out = model(input_ids=next_tok, past_key_values=past_kv, use_cache=True)
            past_kv = out.past_key_values
            next_tok = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
        torch.cuda.synchronize()
        t3 = time.perf_counter()
        decode_times.append((t3 - t2) * 1000.0)

    avg_prefill = sum(prefill_times) / len(prefill_times)
    avg_decode = sum(decode_times) / len(decode_times)
    tok_per_s = ((steps - 1) * 1000.0) / avg_decode
    peak_mib = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    return avg_prefill, tok_per_s, peak_mib


def bench_cuda_binary(binary_path: str, prompt: str, steps: int):
    if not os.path.exists(binary_path):
        return None
    cmd = [
        binary_path,
        "--model", "models/gpt2_124M.bin",
        "--tokenizer", "models/gpt2_tokenizer.bin",
        "--prompt", prompt,
        "--steps", str(steps),
        "--temp", "0.0",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    prefill_m = re.search(r"Prefill TTFT.*?:\s*([\d.]+)\s*ms", proc.stdout)
    decode_m = re.search(r"Decode.*?:\s*[\d.]+\s*ms\s*\(([\d.]+)\s*tok/s", proc.stdout)
    ttft = float(prefill_m.group(1)) if prefill_m else 0.0
    tps = float(decode_m.group(1)) if decode_m else 0.0
    return ttft, tps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default="Alan Turing theorized that computers would one day")
    parser.add_argument("--steps", type=int, default=128)
    args = parser.parse_args()

    print(f"=== Benchmarking GPT-2 124M on {torch.cuda.get_device_name(0)} (steps={args.steps}) ===\n")
    pt_ttft, pt_tps, pt_mem = bench_pytorch(args.prompt, args.steps)
    print(f"1. PyTorch FP32 (cuBLAS):     TTFT = {pt_ttft:7.2f} ms | Decode = {pt_tps:7.2f} tok/s | Tensor VRAM = {pt_mem:.1f} MiB")

    for label, bin_path in [
        ("2. Pure CUDA (Naive):        ", "build/gpt2_naive"),
        ("3. Pure CUDA (sm_75 Opt):    ", "build/gpt2_opt"),
        ("   Pure CUDA (current build):", "build/gpt2"),
    ]:
        res = bench_cuda_binary(bin_path, args.prompt, args.steps)
        if res is not None:
            ttft, tps = res
            speedup = tps / pt_tps if pt_tps > 0 else 0.0
            print(f"{label} TTFT = {ttft:7.2f} ms | Decode = {tps:7.2f} tok/s ({speedup:.2f}x vs PyTorch)")


if __name__ == "__main__":
    main()
