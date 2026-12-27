#!/usr/bin/env python3
"""
PyTorch Golden Reference & 8-Stage Checkpoint Fixture Generator for `tests/test_gpt2.cu`.

Dumps isolated Layer-0 intermediate tensors + full-model prefill/decode tensors so EVERY single
CUDA kernel you write turns a dedicated checkpoint GREEN immediately — without waiting for the
rest of the model!

Checkpoints stored in `models/reference_debug.bin`:
  [CP1] Embedding:        ref_emb        [T, C]    = wte[tokens] + wpe[0..T-1]
  [CP2] LayerNorm (L0):   ref_l0_ln1     [T, C]    = ln_1(ref_emb)
  [CP3] Linear QKV (L0):  ref_l0_qkv     [T, 3*C]  = c_attn(ref_l0_ln1)
  [CP4] Causal Attn (L0): ref_l0_att_out [T, C]    = causal_mha(ref_l0_qkv)  (pre-c_proj!)
  [CP5] Residual + GELU:  ref_l0_res1    [T, C]    = ref_emb + c_proj(ref_l0_att_out)
                          ref_l0_mlp_fc  [T, 4*C]  = c_fc(ln_2(ref_l0_res1))
                          ref_l0_gelu    [T, 4*C]  = NewGELU(ref_l0_mlp_fc)
  [CP6] Full 12L Prefill: ref_logits     [V]       = final token logits after all 12 layers
  [CP7] KV-Cache Decode:  ref_next_logits[V]       = step-1 T=1 incremental KV-cache logits
  [CP8] 16-Tok Rollout:   expected_gen   [16]      = exact greedy autoregressive token IDs
"""

import argparse
import os
import struct
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer


REF_DEBUG_MAGIC = 0x47524547  # "GREG" v2 (8-checkpoint layout)


def write_f32(fp, t: torch.Tensor):
    fp.write(t.detach().cpu().to(torch.float32).contiguous().numpy().tobytes())


@torch.no_grad()
def generate_reference(model_name: str, prompt: str, gen_steps: int, out_path: str):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Verify] Running PyTorch GPT-2 124M golden reference on {device}")
    print(f"[Verify] Prompt: {prompt!r}")

    tok = GPT2Tokenizer.from_pretrained(model_name)
    model = GPT2LMHeadModel.from_pretrained(model_name).to(device).eval()

    input_ids = tok.encode(prompt, return_tensors="pt").to(device)
    prompt_len = input_ids.shape[1]
    vocab_size = model.config.vocab_size
    C = model.config.n_embd

    # --- Isolated Layer-0 Micro-Checkpoints (CP1 .. CP5) ---
    pos_ids = torch.arange(0, prompt_len, dtype=torch.long, device=device).unsqueeze(0)
    ref_emb = model.transformer.wte(input_ids) + model.transformer.wpe(pos_ids)  # [1, T, C]

    block0 = model.transformer.h[0]
    ref_l0_ln1 = block0.ln_1(ref_emb)                                            # [1, T, C]
    ref_l0_qkv = block0.attn.c_attn(ref_l0_ln1)                                  # [1, T, 3*C]

    # Exact GPT-2 multi-head causal self-attention BEFORE c_proj
    H = model.config.n_head
    D = C // H
    q, k, v = ref_l0_qkv.split(C, dim=2)
    q = q.view(1, prompt_len, H, D).transpose(1, 2)  # [1, H, T, D]
    k = k.view(1, prompt_len, H, D).transpose(1, 2)
    v = v.view(1, prompt_len, H, D).transpose(1, 2)
    att_scores = (q @ k.transpose(-2, -1)) * (1.0 / (D ** 0.5))
    causal_mask = torch.tril(torch.ones((prompt_len, prompt_len), device=device, dtype=torch.bool))
    att_scores = att_scores.masked_fill(~causal_mask, float("-inf"))
    att_probs = torch.softmax(att_scores, dim=-1)
    ref_l0_att_out = (att_probs @ v).transpose(1, 2).contiguous().view(1, prompt_len, C)  # [1, T, C]

    ref_l0_att_proj = block0.attn.c_proj(ref_l0_att_out)
    ref_l0_res1 = ref_emb + ref_l0_att_proj                                      # [1, T, C]
    ref_l0_ln2 = block0.ln_2(ref_l0_res1)
    ref_l0_mlp_fc = block0.mlp.c_fc(ref_l0_ln2)                                  # [1, T, 4*C]
    ref_l0_gelu = block0.mlp.act(ref_l0_mlp_fc)                                  # [1, T, 4*C]

    # --- Full 12-Layer Prefill & KV-Cached Decode Checkpoints (CP6 .. CP8) ---
    out_prefill = model(input_ids=input_ids, use_cache=True)
    ref_logits = out_prefill.logits[0, -1, :]  # [V]
    past_kv = out_prefill.past_key_values

    expected_gen = []
    next_tok = int(torch.argmax(ref_logits).item())
    expected_gen.append(next_tok)

    step1_in = torch.tensor([[next_tok]], dtype=torch.long, device=device)
    out_step1 = model(input_ids=step1_in, past_key_values=past_kv, use_cache=True)
    ref_next_logits = out_step1.logits[0, -1, :]
    past_kv = out_step1.past_key_values
    next_tok = int(torch.argmax(ref_next_logits).item())
    expected_gen.append(next_tok)

    for _ in range(2, gen_steps):
        step_in = torch.tensor([[next_tok]], dtype=torch.long, device=device)
        out_step = model(input_ids=step_in, past_key_values=past_kv, use_cache=True)
        past_kv = out_step.past_key_values
        next_tok = int(torch.argmax(out_step.logits[0, -1, :]).item())
        expected_gen.append(next_tok)

    full_text = tok.decode(input_ids[0].tolist() + expected_gen)
    print(f"[Verify] Prompt tokens ({prompt_len}): {input_ids[0].tolist()}")
    print(f"[Verify] Greedy {gen_steps} tokens:   {expected_gen}")
    print(f"[Verify] Golden output:\n  {full_text}\n")

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as fp:
        fp.write(struct.pack("<8i", REF_DEBUG_MAGIC, prompt_len, gen_steps, vocab_size, C, 0, 0, 0))
        fp.write(input_ids[0].detach().cpu().to(torch.int32).numpy().tobytes())
        fp.write(torch.tensor(expected_gen, dtype=torch.int32).numpy().tobytes())
        write_f32(fp, ref_emb[0])         # CP1: [T, C]
        write_f32(fp, ref_l0_ln1[0])      # CP2: [T, C]
        write_f32(fp, ref_l0_qkv[0])      # CP3: [T, 3*C]
        write_f32(fp, ref_l0_att_out[0])  # CP4: [T, C]
        write_f32(fp, ref_l0_att_proj[0]) # CP5a input: [T, C]
        write_f32(fp, ref_l0_res1[0])     # CP5a out: [T, C]
        write_f32(fp, ref_l0_mlp_fc[0])   # CP5b input: [T, 4*C]
        write_f32(fp, ref_l0_gelu[0])     # CP5b out: [T, 4*C]
        write_f32(fp, ref_logits)         # CP6: [V]
        write_f32(fp, ref_next_logits)    # CP7: [V]

    print(f"[Verify] Saved 8-checkpoint golden fixture -> {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gpt2")
    parser.add_argument("--prompt", default="Alan Turing theorized that computers would one day")
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--out", default="models/reference_debug.bin")
    args = parser.parse_args()
    generate_reference(args.model, args.prompt, args.steps, args.out)
