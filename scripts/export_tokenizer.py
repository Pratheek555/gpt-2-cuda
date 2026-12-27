#!/usr/bin/env python3
"""
Export GPT-2's 50,257-token byte-level BPE vocabulary and 50,000 merge rules into
`models/gpt2_tokenizer.bin` so `src/tokenizer.c` can encode prompts and stream decoded
UTF-8 bytes in pure C without Python or HuggingFace at runtime!
"""

import argparse
import json
import os
import struct
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer


GPT2_TOK_MAGIC = 0x47544F4B  # "GTOK"


def bytes_to_unicode():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(2**8):
        if b not in bs:
            bs.append(b)
            cs.append(2**8 + n)
            n += 1
    cs = [chr(c) for c in cs]
    return dict(zip(bs, cs))


def export_tokenizer(model_name: str, out_path: str):
    tok = AutoTokenizer.from_pretrained(model_name)
    byte_encoder = bytes_to_unicode()
    byte_decoder = {v: k for k, v in byte_encoder.items()}

    vocab = tok.get_vocab()  # token_str -> id
    vocab_size = len(vocab)
    id_to_str = {idx: s for s, idx in vocab.items()}

    merges = []
    merges_path = hf_hub_download(repo_id=model_name, filename="merges.txt")
    with open(merges_path, "r", encoding="utf-8") as mf:
        for line in mf:
            line = line.strip()
            if not line or line.startswith("#version"):
                continue
            parts = line.split()
            if len(parts) == 2:
                left_s, right_s = parts[0], parts[1]
                merged_s = left_s + right_s
                if left_s in vocab and right_s in vocab and merged_s in vocab:
                    merges.append((vocab[left_s], vocab[right_s], vocab[merged_s]))

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as fp:
        # Header: magic, version=1, vocab_size, num_merges
        fp.write(struct.pack("<4I", GPT2_TOK_MAGIC, 1, vocab_size, len(merges)))

        for i in range(vocab_size):
            s = id_to_str[i]
            if s == "<|endoftext|>":
                raw = b"<|endoftext|>"
            else:
                raw = bytes([byte_decoder[ch] for ch in s])
            fp.write(struct.pack("<I", len(raw)))
            fp.write(raw)

        for left_id, right_id, out_id in merges:
            fp.write(struct.pack("<3I", left_id, right_id, out_id))

    print(f"[Tokenizer] Exported {vocab_size:,} tokens & {len(merges):,} BPE merges -> {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gpt2")
    parser.add_argument("--out", default="models/gpt2_tokenizer.bin")
    args = parser.parse_args()
    export_tokenizer(args.model, args.out)
