#!/usr/bin/env python3
"""mkquokkamock.py -- tiny quokka-shaped HF checkpoint for bring-up.

Writes a SHRUNK quokka-shaped HF dir (default /tmp/quokka-mock) with RANDOM
fake weights (tens of MB, hard-capped at 1 GiB) WITHOUT downloading the real
78 GB model. Shape follows aijuus/plans/quokka-evidence/:

  * config.json: model_type=quokka, architectures=[QuokkaForCausalLM],
    4 layers on an interval-4 schedule [GDN,GDN,GDN,full], hidden=512,
    4Q/2KV heads, head_dim=256 (rot = 256*0.25 = 64, q_proj fused
    q+gate [2*q_dim, hidden]), ffn=512, vocab=2048, max_pos=4096,
    relay_after_layer=2, rope partial_rotary_factor=0.25,
    GDN heads 1x128 K / 2x128 V (head_k/head_v==128 kernel rule).
  * Geometry note: this generator is prod-faithful (head_dim 256, the real
    checkpoint's width). tests/quokka_convert_test.cpp instead builds a tiny
    runtime mock at head_dim 128 -- kernel-faithful at small scale (libr4d's
    h128 paged attention + k128/v128 GDN scan) so the convert test proves byte
    movement without prod-sized weights. Both satisfy the head_k==128 /
    head_v==128 / chunk==64 device contracts.
  * model.safetensors: single-file safetensors, F32 tensors, pure-python
    writer (stdlib only -- no torch/numpy/safetensors dependency).
    Key names mirror model.safetensors.index.json (1277-key listing):
    top-level lm_head.weight / model.embed_tokens.weight / model.norm.weight,
    per-layer model.layers.<l>.*, relay model.relay.weight/bias.
    GDN layer (L0-style): 14 keys; full layer (L3-style): 11 keys.
  * tokenizer.json: tiny BPE (byte symbols + dummy merges, no dropout),
    same pipeline shape as evidence (NFC + Split-Isolated + ByteLevel).
  * tokenizer_config.json: Qwen3_5Tokenizer, bos None / eos <|im_end|> /
    pad <|endoftext|> / add_bos False.
  * generation_config.json: bos/pad=eot id, eos=[im_end, eot] ids.

Usage:
  python3 tools/mkquokkamock.py --plan-only     # print keys + estimate, write nothing
  python3 tools/mkquokkamock.py [--out DIR] [--seed N]

The script REFUSES to write more than --cap-bytes (default 1 GiB).
"""

import argparse
import json
import os
import random
import struct
import sys

# ---------------------------------------------------------------- shape

HIDDEN = 512
LAYERS = 4
N_Q = 4
N_KV = 2
# Full-attention head dim: 256 = production geometry (h256 kernel rows,
# rot = 256*0.25 = 64). GDN heads stay 128-dim via LIN_* below; HEAD_DIM
# is not used on the GDN side at all.
HEAD_DIM = 256
FFN = 512
VOCAB = 2048
MAX_POS = 4096
INTERVAL = 4
RELAY_AFTER_LAYER = 2

# Shrunk GDN geometry (real: k_heads=16/k_dim=128, v_heads=48/v_dim=128).
# Kernel constraint (libr4d): head_k==128, head_v==128, chunk=64 -- so the
# mock MUST use 128-dim GDN heads (verified Dec 17: head_k=32 refused).
# Minimal fix per V3: K 1x128, V 2x128 keeps KDIM/VDIM/CONV_DIM identical
# to the original 4x32/8x32 layout, so byte counts barely move.
LIN_K_HEADS = 1
LIN_K_DIM = 128
LIN_V_HEADS = 2
LIN_V_DIM = 128
LIN_CONV = 4
KDIM = LIN_K_HEADS * LIN_K_DIM          # 128
VDIM = LIN_V_HEADS * LIN_V_DIM          # 256
CONV_DIM = 2 * KDIM + VDIM              # 512

Q_DIM = N_Q * HEAD_DIM                   # 1024
KV_DIM = N_KV * HEAD_DIM                 # 512
# Real ckpt: q_proj is ALREADY fused q+gate: [2*q_dim, hidden]
# (verified: [12288,5120] = 2*6144). Mock mirrors that.
QG_DIM = 2 * Q_DIM                       # 2048

# Tokenizer layout: 256 byte symbols + dummy BPE entries, then 33 specials
# mirroring the evidence added-token order (eot, im_start, im_end, ...).
N_BASE = VOCAB - 33                      # 2015
SPECIALS = [
    "<|endoftext|>", "<|im_start|>", "<|im_end|>",
    "<|object_ref_start|>", "<|object_ref_end|>",
    "<|box_start|>", "<|box_end|>",
    "<|quad_start|>", "<|quad_end|>",
    "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>",
    "<|image_pad|>", "<|video_pad|>",
    "<tool_call>", "</tool_call>",
    "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|fim_pad|>",
    "<|repo_name|>", "<|file_sep|>",
    "<tool_response>", "</tool_response>",
    "<think>", "</think>",
    "<|audio_start|>", "<|audio_end|>",
    "<tts_pad>", "<tts_text_bos>", "<tts_text_eod>",
    "<tts_text_bos_single>", "<|audio_pad|>",
]
assert len(SPECIALS) == 33
EOT_ID = N_BASE                           # 2015
IM_END_ID = N_BASE + 2                    # 2017

CAP_DEFAULT = 1 << 30                     # 1 GiB hard cap


def is_full(layer: int) -> bool:
    return (layer + 1) % INTERVAL == 0


# ---------------------------------------------------------------- tensors

def spec():
    """Ordered (name, shape, dtype, kind) list. kind steers the random scale."""
    ts = [
        ("model.embed_tokens.weight", [VOCAB, HIDDEN], "F32", "emb"),
        ("model.norm.weight", [HIDDEN], "F32", "norm"),
        ("lm_head.weight", [VOCAB, HIDDEN], "F32", "head"),
    ]
    for l in range(LAYERS):
        p = "model.layers.%d." % l
        ts.append((p + "input_layernorm.weight", [HIDDEN], "F32", "norm"))
        if is_full(l):
            ts.append((p + "self_attn.q_proj.weight", [QG_DIM, HIDDEN], "F32", "lin"))
            ts.append((p + "self_attn.k_proj.weight", [KV_DIM, HIDDEN], "F32", "lin"))
            ts.append((p + "self_attn.v_proj.weight", [KV_DIM, HIDDEN], "F32", "lin"))
            ts.append((p + "self_attn.o_proj.weight", [HIDDEN, Q_DIM], "F32", "branch"))
            ts.append((p + "self_attn.q_norm.weight", [HEAD_DIM], "F32", "norm"))
            ts.append((p + "self_attn.k_norm.weight", [HEAD_DIM], "F32", "norm"))
        else:
            ts.append((p + "linear_attn.in_proj_qkv.weight", [CONV_DIM, HIDDEN], "F32", "lin"))
            ts.append((p + "linear_attn.in_proj_z.weight", [VDIM, HIDDEN], "F32", "lin"))
            ts.append((p + "linear_attn.in_proj_a.weight", [LIN_V_HEADS, HIDDEN], "F32", "lin"))
            ts.append((p + "linear_attn.in_proj_b.weight", [LIN_V_HEADS, HIDDEN], "F32", "lin"))
            ts.append((p + "linear_attn.conv1d.weight", [CONV_DIM, 1, LIN_CONV], "F32", "conv"))
            ts.append((p + "linear_attn.A_log", [LIN_V_HEADS], "F32", "gdn_a"))
            ts.append((p + "linear_attn.dt_bias", [LIN_V_HEADS], "F32", "gdn_dt"))
            ts.append((p + "linear_attn.norm.weight", [LIN_V_DIM], "F32", "gdn_norm"))
            ts.append((p + "linear_attn.out_proj.weight", [HIDDEN, VDIM], "F32", "branch"))
        ts.append((p + "post_attention_layernorm.weight", [HIDDEN], "F32", "norm"))
        ts.append((p + "mlp.gate_proj.weight", [FFN, HIDDEN], "F32", "lin"))
        ts.append((p + "mlp.up_proj.weight", [FFN, HIDDEN], "F32", "lin"))
        ts.append((p + "mlp.down_proj.weight", [HIDDEN, FFN], "F32", "branch"))
    ts.append(("model.relay.weight", [HIDDEN, HIDDEN], "F32", "lin"))
    ts.append(("model.relay.bias", [HIDDEN], "F32", "zero"))
    return ts


def numel(shape):
    n = 1
    for s in shape:
        n *= s
    return n


def fill(name, shape, kind, rng):
    """Random F32 payload, variance-scaled like tests/tiny_model.h."""
    n = numel(shape)
    if len(shape) == 2:
        fan_in = shape[1]
        amp = (3.0 / fan_in) ** 0.5
        if kind == "branch":
            amp *= 0.5
        if kind == "head":
            amp *= 2.0
        vals = [rng.uniform(-amp, amp) for _ in range(n)]
    elif kind == "norm":
        vals = [1.0 + rng.uniform(-0.1, 0.1) for _ in range(n)]
    elif kind == "gdn_norm":
        vals = [1.0 + rng.uniform(-0.1, 0.1) for _ in range(n)]
    elif kind == "gdn_a":
        vals = [1.0 + rng.uniform(-1.0, 1.0) for _ in range(n)]
    elif kind == "gdn_dt":
        vals = [1.0 + rng.uniform(-0.5, 0.5) for _ in range(n)]
    elif kind == "emb":
        vals = [rng.uniform(-1.0, 1.0) for _ in range(n)]
    elif kind == "conv":
        vals = [rng.uniform(-0.5, 0.5) for _ in range(n)]
    else:  # zero-centred vectors (relay bias)
        vals = [rng.uniform(-0.1, 0.1) for _ in range(n)]
    return struct.pack("<%df" % n, *vals)


def safetensors_blob(tensors):
    """Build a single-file safetensors blob. tensors: [(name, shape, dtype, bytes)]."""
    header = {}
    off = 0
    for name, shape, dtype, raw in tensors:
        header[name] = {"dtype": dtype, "shape": shape,
                        "data_offsets": [off, off + len(raw)]}
        off += len(raw)
    hdr = json.dumps(header, separators=(",", ":")).encode()
    while len(hdr) % 8:
        hdr += b" "
    return struct.pack("<Q", len(hdr)) + hdr + b"".join(r for _, _, _, r in tensors)


# ---------------------------------------------------------------- json sidecars

def config_json():
    layer_types = ["full_attention" if is_full(l) else "linear_attention"
                   for l in range(LAYERS)]
    return {
        "architectures": ["QuokkaForCausalLM"],
        "model_type": "quokka",
        "hidden_size": HIDDEN,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": N_Q,
        "num_key_value_heads": N_KV,
        "head_dim": HEAD_DIM,
        "intermediate_size": FFN,
        "vocab_size": VOCAB,
        "max_position_embeddings": MAX_POS,
        "full_attention_interval": INTERVAL,
        "layer_types": layer_types,
        "relay_after_layer": RELAY_AFTER_LAYER,
        "tie_word_embeddings": False,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-6,
        "attention_bias": False,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000000,
            "partial_rotary_factor": 0.25,
            "mrope_interleaved": True,
            "mrope_section": [11, 11, 10],
        },
        "partial_rotary_factor": 0.25,
        "linear_num_key_heads": LIN_K_HEADS,
        "linear_key_head_dim": LIN_K_DIM,
        "linear_num_value_heads": LIN_V_HEADS,
        "linear_value_head_dim": LIN_V_DIM,
        "linear_conv_kernel_dim": LIN_CONV,
        "bos_token_id": EOT_ID,
        "eos_token_id": EOT_ID,
        "pad_token_id": None,
    }


def byte_symbol(b):
    printable = ((0x21 <= b <= 0x7E) or (0xA1 <= b <= 0xAC) or (0xAE <= b <= 0xFF))
    if printable:
        cp = b
    else:
        k = sum(1 for c in range(b)
                if not ((0x21 <= c <= 0x7E) or (0xA1 <= c <= 0xAC) or (0xAE <= c <= 0xFF)))
        cp = 0x100 + k
    if cp < 0x80:
        return chr(cp)
    return chr(0xC0 | (cp >> 6)) + chr(0x80 | (cp & 0x3F))


def tokenizer_json():
    vocab = {}
    for b in range(256):
        vocab[byte_symbol(b)] = b
    for i in range(256, N_BASE):
        vocab["tok_%d" % i] = i
    for j, s in enumerate(SPECIALS):
        vocab[s] = N_BASE + j
    added = [{"id": N_BASE + j, "content": s, "single_word": False,
              "lstrip": False, "rstrip": False, "normalized": False,
              "special": True} for j, s in enumerate(SPECIALS)]
    return {
        "version": "1.0",
        "model": {"type": "BPE", "dropout": None, "unk_token": None,
                  "continuing_subword_prefix": "", "end_of_word_suffix": "",
                  "fuse_unk": False, "byte_fallback": False,
                  "vocab": vocab, "merges": []},
        "normalizer": {"type": "NFC"},
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split",
             "pattern": {"Regex": "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},
             "behavior": "Isolated", "invert": False},
            {"type": "ByteLevel", "add_prefix_space": False,
             "trim_offsets": False, "use_regex": False}]},
        "post_processor": {"type": "ByteLevel", "add_prefix_space": False,
                            "trim_offsets": False, "use_regex": False},
        "decoder": {"type": "ByteLevel", "add_prefix_space": False,
                    "trim_offsets": False, "use_regex": False},
        "added_tokens": added,
    }


CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{% if message['role'] == 'system' %}"
    "<|im_start|>system\n{{ message['content'] }}<|im_end|>\n"
    "{% elif message['role'] == 'user' %}"
    "<|im_start|>user\n{{ message['content'] }}<|im_end|>\n"
    "{% elif message['role'] == 'assistant' %}"
    "<|im_start|>assistant\n{{ message['content'] }}<|im_end|>\n"
    "{% endif %}{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


def tokenizer_config_json():
    return {
        "tokenizer_class": "Qwen3_5Tokenizer",
        "bos_token": None,
        "eos_token": "<|im_end|>",
        "pad_token": "<|endoftext|>",
        "unk_token": None,
        "add_bos_token": False,
        "add_eos_token": False,
        "chat_template": CHAT_TEMPLATE,
        "model_max_length": MAX_POS,
    }


def generation_config_json():
    return {
        "bos_token_id": EOT_ID,
        "eos_token_id": [IM_END_ID, EOT_ID],
        "pad_token_id": EOT_ID,
    }


# ---------------------------------------------------------------- driver

def estimate():
    rows = [(n, s, d, numel(s) * 4) for n, s, d, _ in spec()]
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="/tmp/quokka-mock")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plan-only", action="store_true",
                    help="print key list + byte estimate, write nothing")
    ap.add_argument("--cap-bytes", type=int, default=CAP_DEFAULT)
    args = ap.parse_args()

    rows = estimate()
    weights_total = sum(b for _, _, _, b in rows)

    sidecars = {
        "config.json": json.dumps(config_json(), indent=1),
        "tokenizer.json": json.dumps(tokenizer_json()),
        "tokenizer_config.json": json.dumps(tokenizer_config_json(), indent=1),
        "generation_config.json": json.dumps(generation_config_json(), indent=1),
    }
    side_total = sum(len(v.encode()) for v in sidecars.values())
    # safetensors header: ~150 B/key JSON + 8-byte length prefix.
    hdr_total = sum(150 + len(n) for n, _, _, _ in rows) + 8
    grand = weights_total + hdr_total + side_total

    print("quokka mock plan: hidden=%d layers=%d schedule=%s heads=%dQ/%dKV "
          "head_dim=%d ffn=%d vocab=%d max_pos=%d relay_after_layer=%d" % (
              HIDDEN, LAYERS, [("full" if is_full(l) else "GDN") for l in range(LAYERS)],
              N_Q, N_KV, HEAD_DIM, FFN, VOCAB, MAX_POS, RELAY_AFTER_LAYER))
    print("keys: %d  weights: %d B (%.2f MiB)  header~%d B  sidecars: %d B  "
          "TOTAL~%d B (%.2f MiB)  cap: %d B" % (
              len(rows), weights_total, weights_total / 2.0 ** 20,
              hdr_total, side_total, grand, grand / 2.0 ** 20, args.cap_bytes))
    for n, s, d, b in rows:
        print("  %-55s %-4s %-18s %9d B" % (n, d, "x".join(map(str, s)), b))
    for fn, body in sidecars.items():
        print("  %-55s JSON  %-18s %9d B" % (fn, "", len(body.encode())))

    if grand > args.cap_bytes:
        print("REFUSED: estimate %d B exceeds cap %d B" % (grand, args.cap_bytes),
              file=sys.stderr)
        return 2
    if args.plan_only:
        return 0

    rng = random.Random(args.seed)
    tensors = [(n, s, d, fill(n, s, k, rng)) for n, s, d, k in spec()]
    blob = safetensors_blob(tensors)
    if len(blob) > args.cap_bytes:
        print("REFUSED: wrote %d B exceeds cap %d B" % (len(blob), args.cap_bytes),
              file=sys.stderr)
        return 2
    os.makedirs(args.out, exist_ok=False)
    with open(os.path.join(args.out, "model.safetensors"), "wb") as f:
        f.write(blob)
    for fn, body in sidecars.items():
        with open(os.path.join(args.out, fn), "w") as f:
            f.write(body)
    print("wrote %s (%d B weights blob)" % (args.out, len(blob)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
