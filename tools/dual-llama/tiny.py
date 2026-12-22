"""Write a deterministic, non-trained Qwen3 GGUF for CPU split tests."""
import random
import struct
import sys

rng = random.Random(1234)
pack = lambda fmt, *args: struct.pack("<" + fmt, *args)


def string(s):
    data = s.encode()
    return pack("Q", len(data)) + data


def meta(name, value):
    if isinstance(value, str):
        data = pack("I", 8) + string(value)
    elif isinstance(value, list):
        data = pack("IIQ", 9, 8, len(value)) + b"".join(map(string, value))
    elif isinstance(value, float):
        data = pack("If", 6, value)
    else:
        data = pack("II", 4, value)
    return string(name) + data


layers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
kv = {
    "general.architecture": "qwen3",
    "general.name": "dual-test",
    "qwen3.context_length": 2048,
    "qwen3.embedding_length": 64,
    "qwen3.block_count": layers,
    "qwen3.feed_forward_length": 128,
    "qwen3.attention.head_count": 2,
    "qwen3.attention.head_count_kv": 1,
    "qwen3.attention.layer_norm_rms_epsilon": 1e-6,
    "tokenizer.ggml.model": "llama",
    "tokenizer.ggml.tokens": ["<unk>", "<s>", "</s>"] + ["<0x%02X>" % i for i in range(256)]
        + ["▁"] + [chr(i) for i in range(33, 127)],
    "tokenizer.ggml.bos_token_id": 1,
    "tokenizer.ggml.eos_token_id": 2,
}
arch = sys.argv[3] if len(sys.argv) > 3 else "qwen3"
if arch not in ("qwen3", "llama"):
    raise ValueError(arch)
kv = {k.replace("qwen3.", arch + "."): v for k, v in kv.items()}
kv["general.architecture"] = arch
nv = len(kv["tokenizer.ggml.tokens"])
shapes = {"token_embd": (64, nv), "output_norm": (64,), "output": (64, nv)}
if arch == "llama" and layers == 80:
    # 70B-style shared RoPE frequency factors, duplicated across regions.
    shapes["rope_freqs"] = (16,)
for i in range(layers):
    for name, shape in {
        "attn_norm": (64,), "attn_q": (64, 64), "attn_k": (64, 32), "attn_v": (64, 32),
        "attn_q_norm": (32,), "attn_k_norm": (32,), "attn_output": (64, 64),
        "ffn_norm": (64,), "ffn_gate": (64, 128), "ffn_up": (64, 128), "ffn_down": (128, 64),
    }.items():
        if arch == "llama" and name in ("attn_q_norm", "attn_k_norm"):
            continue
        shapes[f"blk.{i}.{name}"] = shape

header = b"GGUF" + pack("IQQ", 3, len(shapes), len(kv))
header += b"".join(meta(k, v) for k, v in kv.items())
body = bytearray()
for name, dims in shapes.items():
    header += string(name + ".weight") + pack("I", len(dims))
    header += pack("Q" * len(dims), *dims) + pack("IQ", 0, len(body))
    values = [1.] * dims[0] if len(dims) == 1 else [rng.uniform(-0.1, 0.1) for _ in range(dims[0] * dims[1])]
    if name == "rope_freqs":
        values = [1.0 + i/16 for i in range(dims[0])]
    body += pack("f" * len(values), *values)
with open(sys.argv[1], "xb") as out:
    out.write(header + bytes(-len(header) % 32) + body)
