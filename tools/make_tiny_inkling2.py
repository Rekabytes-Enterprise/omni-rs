"""Makes the small random Inkling 2 model that tests/inkling_reference.rs uses.

Runs the published model code (Hugging Face transformers, `inkling2_loop`) on
random weights, then writes the weights as a GGUF file laid out like the real
ones, with the hidden states and output that code computed.

    python tools/make_tiny_inkling2.py tests/data
"""
import struct
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import Inkling2LoopForCausalLM
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig

LAYERS, HIDDEN, VOCAB, PADDED, FF, HEADS, KV, HD, EXPERTS = 8, 32, 90, 96, 12, 4, 2, 8, 8
START, END, PASSES, RANK, BLOCK, WINDOW, EXTENT, REL, FLOOR = 2, 6, 3, 6, 2, 12, 20, 4, 16
LOCAL = [i % 4 != 3 for i in range(LAYERS)]

torch.manual_seed(7)
cfg = Inkling2LoopTextConfig(
    vocab_size=PADDED, unpadded_vocab_size=VOCAB, hidden_size=HIDDEN, num_hidden_layers=LAYERS,
    num_attention_heads=HEADS, num_key_value_heads=KV, head_dim=HD, swa_num_attention_heads=HEADS,
    swa_num_key_value_heads=KV, swa_head_dim=HD, sliding_window_size=WINDOW, d_rel=REL, rel_extent=EXTENT,
    log_scaling_n_floor=FLOOR, qk_l2_clip_threshold=3.0, rel_l2_clip_threshold=2.0, n_layers_per_attn_res_block=BLOCK,
    moe_intermediate_size=FF, n_routed_experts=EXPERTS, num_experts_per_tok=3, loop_layer_index_start=START,
    loop_layer_index_end=END, loop_num_passes=PASSES, loop_gate_rank=RANK, pad_token_id=0, eos_token_id=1,
    layer_types=["hybrid_sliding" if l else "hybrid" for l in LOCAL])
cfg._attn_implementation = "eager"
model = Inkling2LoopForCausalLM(cfg).eval().float()
with torch.no_grad():
    for name, p in [*model.named_parameters(), *model.named_buffers()]:
        if name.endswith("e_score_correction_bias"):
            p.normal_(0, 0.1)
        elif "norm" in name:
            p.normal_(1.0, 0.3)
        else:
            p.normal_(0, 1.5 / p.shape[-1] ** 0.5 if p.ndim > 1 else 0.5)

tokens = torch.randint(2, VOCAB, (1, 61))
states = []
hooks = [layer.register_forward_hook(lambda _m, _i, o: states.append(o[0] if isinstance(o, tuple) else o)) for layer in model.model.layers]
with torch.no_grad():
    logits = model(input_ids=tokens, use_cache=False).logits[0]
for h in hooks:
    h.remove()

sd = {k: v.detach().float().numpy() for k, v in model.state_dict().items()}
taken = set()


def get(name):
    taken.add(name)
    return sd[name]


out = {
    "token_embd.weight": get("model.embed_tokens.weight"), "token_embd_norm.weight": get("model.embed_tokens.embed_norm.weight"),
    "output.weight": np.concatenate([get("lm_head.weight"), np.zeros((PADDED - VOCAB, HIDDEN), "f4")]),
    "output_norm.weight": get("model.norm.weight"), "output_res_query.weight": get("model.final_input.query"),
}
messages = get("model.message_input.query")
for i, local in enumerate(LOCAL):
    s, d = f"model.layers.{i}.", f"blk.{i}."
    a = s + "self_attn."
    for x in "qkv":
        out[f"{d}attn_{x}.weight"] = get(f"{a}{x}_proj.linear.weight")
    out[d + "attn_q_clip.weight"] = get(a + "q_proj.norm.scale")
    for x in "kv":
        if local:
            out[f"{d}attn_{x}_conv.weight"] = get(f"{a}{x}_proj.sconv.conv1d.weight")[:, 0]
        else:
            # Real files store these oldest token first, like the other convolutions.
            out[f"{d}attn_{x}_conv.weight"] = get(f"{a}{x}_proj.sconv.static_weight")[::-1].T
            out[f"{d}attn_{x}_conv_proj.weight"] = get(f"{a}{x}_proj.sconv.weight_proj.weight")
    out[d + "attn_gate.weight"] = get(a + "o_proj.gate_proj.weight")
    out[d + "attn_output.weight"] = get(a + "o_proj.linear.weight")
    out[d + "attn_sink_proj.weight"] = get(a + "sink_proj.weight")
    out[d + "attn_rel.weight"] = get(a + "relative_position_bias.linear.weight")
    out[d + "attn_rel_clip.weight"] = get(a + "relative_position_bias.norm.scale")
    out[d + "attn_rel_bias.weight"] = get(a + "relative_position_bias.proj").T
    out[d + "attn_post_conv.weight"] = get(s + "post_attention_convolution.conv1d.weight")[:, 0]
    out[d + "ffn_post_conv.weight"] = get(s + "post_mlp_convolution.conv1d.weight")[:, 0]
    if local:
        out[d + "attn_norm.weight"] = get(s + "input_layernorm.weight")
    else:
        for x in "qkv":
            out[f"{d}attn_{x}_inp_norm.weight"] = get(f"{s}{x}_input_layernorm.weight")
    if i > 0:
        out[d + "attn_res_query.weight"] = get(s + "attention_input.query")
    if START <= i < END:
        out[d + "loop_msg_query.weight"] = messages[i - START]
        for x, y in (("q", "q"), ("k", "k"), ("v", "v"), ("ffn", "mlp")):
            for w, z in (("down", "down"), ("forget", "forget_gate"), ("gain", "message_gate")):
                out[f"{d}loop_{x}_ctrl_{w}.weight"] = get(f"{s}{y}_message_gate.{z}_proj.weight")
    out[d + "ffn_res_query.weight"] = get(s + "mlp_input.query")
    out[d + "ffn_norm.weight"] = get(s + "post_attention_layernorm.weight")
    out[d + "ffn_gate_inp.weight"] = get(s + "mlp.gate.weight")
    out[d + "exp_probs_b.bias"] = get(s + "mlp.gate.e_score_correction_bias")
    out[d + "ffn_gate_up_exps.weight"] = get(s + "mlp.experts.gate_up_proj")
    out[d + "ffn_down_exps.weight"] = get(s + "mlp.experts.down_proj")
assert taken == set(sd), set(sd) - taken

K = "inkling2_loop."
meta = {
    "general.architecture": "inkling2_loop", "general.name": "tiny random Inkling 2", K + "block_count": LAYERS,
    K + "context_length": 4096, K + "embedding_length": HIDDEN, K + "attention.head_count": [HEADS] * LAYERS,
    K + "attention.head_count_kv": [KV] * LAYERS, K + "attention.layer_norm_rms_epsilon": 1e-6,
    K + "expert_count": EXPERTS, K + "expert_used_count": 3, K + "expert_feed_forward_length": FF,
    K + "attention.key_length": HD, K + "attention.value_length": HD, K + "attention.key_length_swa": HD,
    K + "attention.value_length_swa": HD, K + "loop.count": PASSES, K + "loop.start": START, K + "loop.end": END,
    K + "loop.gate_rank": RANK, K + "vocab_size_unpadded": VOCAB, K + "attention.sliding_window": WINDOW,
    K + "attention.sliding_window_pattern": LOCAL, K + "shortconv.l_cache": 4, K + "expert_weights_scale": 8.0,
    K + "activation.situ_beta": 4.0, K + "activation.situ_linear_beta": 25.0, K + "attn_res.block_size": BLOCK,
    K + "final_logit_softcapping": 30.0, K + "attention.relative_length": REL, K + "attention.relative_extent": EXTENT,
    K + "attention.qk_clip": 3.0, K + "attention.relative_clip": 2.0, K + "attention.log_scale_floor": FLOOR,
    K + "attention.log_scale_alpha": 0.1,
}


def text(s):
    return struct.pack("<Q", len(s)) + s.encode()


def value(v):
    if isinstance(v, str):
        return struct.pack("<I", 8) + text(v)
    if isinstance(v, float):
        return struct.pack("<If", 6, v)
    if isinstance(v, list) and isinstance(v[0], bool):
        return struct.pack(f"<IIQ{len(v)}?", 9, 7, len(v), *v)
    if isinstance(v, list):
        return struct.pack(f"<IIQ{len(v)}I", 9, 4, len(v), *v)
    return struct.pack("<II", 4, v)


head = b"GGUF" + struct.pack("<IQQ", 3, len(out), len(meta)) + b"".join(text(k) + value(v) for k, v in meta.items())
data = b""
for name, a in out.items():
    head += text(name) + struct.pack("<I", a.ndim) + struct.pack(f"<{a.ndim}Q", *a.shape[::-1]) + struct.pack("<IQ", 0, len(data))
    data += np.ascontiguousarray(a, "<f4").tobytes()
    data += bytes(-len(data) % 32)
folder = Path(sys.argv[1])
(folder / "tiny_inkling2.gguf").write_bytes(head + bytes(-len(head) % 32) + data)

# Token ids as f32, then the hidden state after each visit of a layer, then the logits.
assert len(states) == LAYERS + (PASSES - 1) * (END - START)
parts = [tokens[0].float(), *(s[0] for s in states), logits]
(folder / "tiny_inkling2_expected.f32").write_bytes(b"".join(p.contiguous().numpy().astype("<f4").tobytes() for p in parts))
print("logits spread", float(logits.std()), "files", [(p.name, p.stat().st_size) for p in sorted(folder.iterdir())])
