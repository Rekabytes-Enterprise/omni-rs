"""Makes the small random Qwen4 model that tests/qwen4_reference.rs uses.

Runs Qwen's published model code (Hugging Face transformers, `qwen4_moe`) on
random weights, then writes the weights as a GGUF file laid out like the real
ones, with the hidden states and output that code computed.

    python tools/make_tiny_qwen4.py tests/data
"""
import struct
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import Qwen4MoeForCausalLM
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

NK, NV, D = 2, 4, 8  # DeltaNet key heads, value heads, head size
LAYERS, HIDDEN, HC, VOCAB, EOS, RANK = 4, 32, 4, 96, 5, 8

torch.manual_seed(7)
cfg = Qwen4MoeTextConfig(
    vocab_size=VOCAB, hidden_size=HIDDEN, num_hidden_layers=LAYERS, num_attention_heads=4, num_key_value_heads=2,
    head_dim=16, linear_conv_kernel_dim=4, linear_key_head_dim=D, linear_value_head_dim=D, linear_num_key_heads=NK,
    linear_num_value_heads=NV, moe_intermediate_size=12, shared_expert_intermediate_size=20, num_experts_per_tok=3,
    num_experts=8, layer_types=["linear_attention"] * 3 + ["full_attention"], eos_token_id=EOS, bos_token_id=EOS,
    hc_count=HC, hc_lowrank=RANK, ple_layer_ids=[2], ple_embed_dim=HIDDEN, ngram_size=3, heads_per_ngram=2,
    ngram_vocab_size_base=40, make_ngram_vocab_size_divisible_by=8, indexer_n_heads=2, indexer_head_dim=8,
    indexer_budget=8, indexer_compress_ratio=4, output_gate_type="sigmoid", max_position_embeddings=4096,
    rope_parameters={"rope_type": "default", "rope_theta": 1e4, "partial_rotary_factor": 0.25, "mrope_section": [1, 1, 0]},
    tie_word_embeddings=False)
cfg._attn_implementation = "eager"
model = Qwen4MoeForCausalLM(cfg).eval().float()
with torch.no_grad():
    for name, p in model.named_parameters():
        if name.endswith("A_log"):
            p.uniform_(-3, 0)
        elif "norm" in name:
            p.normal_(1.0 if name.endswith("linear_attn.norm.weight") else 0.0, 0.3)
        else:
            p.normal_(0, 1.5 / p.shape[-1] ** 0.5 if p.ndim > 1 else 0.5)

tokens = torch.randint(6, VOCAB, (1, 61))
tokens[0, [9, 23, 24]] = EOS
streams = []
hooks = [layer.register_forward_hook(lambda _m, _i, o: streams.append(o[0] if isinstance(o, tuple) else o)) for layer in model.model.layers]
with torch.no_grad():
    logits = model(input_ids=tokens, use_cache=False).logits[0]
for h in hooks:
    h.remove()

sd = {k: v.detach().float().numpy() for k, v in model.state_dict().items()}
# Real files order value heads so that head h uses key head h % NK. Qwen's code
# gives each key head NV / NK value heads in a row.
order = np.array([(h % NK) * (NV // NK) + h // NK for h in range(NV)])
vals = (order[:, None] * D + np.arange(D)).ravel()
qkv = np.concatenate([np.arange(2 * NK * D), 2 * NK * D + vals])

out = {"token_embd.weight": sd["model.embed_tokens.weight"], "output.weight": sd["lm_head.weight"]}


def residual(src, dst, inject):
    out[f"{dst}_norm.weight"] = 1 + sd[f"{src}.hc_norm.weight"]
    out[f"{dst}_up.weight"] = sd[f"{src}.input_mix_weight_up.weight"]
    down = sd[f"{src}.input_mix_weight_down.weight"]
    if inject:
        out[f"{dst}_down_inject.weight"] = np.concatenate([down, sd[f"{src}.block_inject_weight.weight"]])
    else:
        out[f"{dst}_down.weight"] = down


residual("model.hyper_connection_mixer", "output_hc", False)
for i in range(LAYERS):
    s, d = f"model.layers.{i}.", f"blk.{i}."
    residual(s + "attn_hyper_connection", d + "hc_attn", True)
    residual(s + "mlp_hyper_connection", d + "hc_ffn", True)
    if i == 3:
        a = s + "self_attn."
        for x in "qkv":
            out[f"{d}attn_{x}.weight"] = sd[f"{a}{x}_proj.weight"]
        out[d + "attn_output.weight"] = sd[a + "o_proj.weight"]
        out[d + "attn_q_norm.weight"] = 1 + sd[a + "q_norm.weight"]
        out[d + "attn_k_norm.weight"] = 1 + sd[a + "k_norm.weight"]
        qk = sd[a + "indexer.index_qk_proj.weight"]
        out[d + "indexer.q_proj.weight"], out[d + "indexer.k_proj.weight"] = qk[:16], qk[16:]
        out[d + "indexer.q_norm.weight"] = 1 + sd[a + "indexer.q_layernorm.weight"]
        out[d + "indexer.k_norm.weight"] = 1 + sd[a + "indexer.k_layernorm.weight"]
    else:
        a = s + "linear_attn."
        out[d + "attn_qkv_gate.weight"] = np.concatenate([sd[a + "in_proj_qkv.weight"][qkv], sd[a + "in_proj_z.weight"][vals]])
        out[d + "ssm_beta_alpha.weight"] = np.concatenate([sd[a + "in_proj_b.weight"][order], sd[a + "in_proj_a.weight"][order]])
        out[d + "ssm_conv1d.weight"] = sd[a + "conv1d.weight"][qkv, 0]
        out[d + "ssm_dt.bias"] = sd[a + "dt_bias"][order]
        out[d + "ssm_a"] = -np.exp(sd[a + "A_log"][order])
        out[d + "ssm_norm.weight"] = sd[a + "norm.weight"]
        out[d + "ssm_out.weight"] = sd[a + "out_proj.weight"][:, vals]
    if i == 1:
        a = s + "ple."
        out["per_layer_token_embd.weight"] = sd[a + "ple_embedding.ngram_embedding.weight"]
        for x in ("key", "value"):
            out[f"{d}ple_{x}.weight"] = sd[f"{a}{x}_proj.weight"]
        for x in ("key", "query", "conv"):
            out[f"{d}ple_norm_{x}.weight"] = 1 + sd[f"{a}norm_{x}.weight"]
        out[d + "ple_conv1d.weight"] = sd[a + "conv1d.weight"][:, 0]
    a = s + "mlp."
    out[d + "ffn_gate_inp.weight"] = sd[a + "gate.weight"]
    out[d + "ffn_gate_inp_shexp.weight"] = sd[a + "shared_expert_gate.weight"][0]
    for x in ("gate", "up", "down"):
        out[f"{d}ffn_{x}_shexp.weight"] = sd[f"{a}shared_expert.{x}_proj.weight"]
    gate_up = sd[a + "experts.gate_up_proj"]
    out[d + "ffn_gate_exps.weight"], out[d + "ffn_up_exps.weight"] = np.split(gate_up, 2, axis=1)
    out[d + "ffn_down_exps.weight"] = sd[a + "experts.down_proj"]

ple = model.model.layers[1].ple.ple_embedding
K = "qwen4exp."
meta = {
    "general.architecture": "qwen4exp", "general.name": "tiny random Qwen4", K + "block_count": LAYERS,
    K + "context_length": 4096, K + "embedding_length": HIDDEN, K + "full_attention_interval": 4,
    K + "attention.head_count": 4, K + "attention.head_count_kv": 2, K + "attention.key_length": 16,
    K + "attention.value_length": 16, K + "attention.layer_norm_rms_epsilon": 1e-6,
    K + "attention.recurrent_layers": [1, 1, 1, 0], K + "attention.compress_ratios": [0, 0, 0, 4],
    K + "attention.indexer.head_count": 2, K + "attention.indexer.key_length": 8, K + "attention.indexer.top_k": 8,
    K + "rope.freq_base": 1e4, K + "rope.dimension_count": 4, K + "rope.dimension_sections": [1, 1, 0, 0],
    K + "expert_count": 8, K + "expert_used_count": 3, K + "expert_feed_forward_length": 12,
    K + "expert_shared_feed_forward_length": 20, K + "ssm.conv_kernel": 4, K + "ssm.state_size": D,
    K + "ssm.group_count": NK, K + "ssm.time_step_rank": NV, K + "ssm.inner_size": NV * D,
    K + "hyper_connection.count": HC, K + "hyper_connection.low_rank": RANK, K + "embedding_length_per_layer_input": 8,
    K + "ple.layers": [1], K + "ple.ngram_size": 3, K + "ple.heads_per_ngram": 2, K + "ple.conv_kernel": 4,
    K + "ple.eos_token_id": EOS, K + "ple.layer_multipliers": ple.layer_multipliers.tolist(),
    K + "ple.head_offsets": ple.head_offsets, K + "ple.head_vocab_sizes": ple.head_vocab_sizes,
}


def text(s):
    return struct.pack("<Q", len(s)) + s.encode()


def value(v):
    if isinstance(v, str):
        return struct.pack("<I", 8) + text(v)
    if isinstance(v, float):
        return struct.pack("<If", 6, v)
    if isinstance(v, list):
        return struct.pack(f"<IIQ{len(v)}Q", 9, 10, len(v), *v)
    return struct.pack("<II", 4, v)


head = b"GGUF" + struct.pack("<IQQ", 3, len(out), len(meta)) + b"".join(text(k) + value(v) for k, v in meta.items())
data = b""
for name, a in out.items():
    head += text(name) + struct.pack("<I", a.ndim) + struct.pack(f"<{a.ndim}Q", *a.shape[::-1]) + struct.pack("<IQ", 0, len(data))
    data += np.ascontiguousarray(a, "<f4").tobytes()
    data += bytes(-len(data) % 32)
folder = Path(sys.argv[1])
(folder / "tiny_qwen4.gguf").write_bytes(head + bytes(-len(head) % 32) + data)

# Token ids as f32, then the residual streams after each layer, then the logits.
assert len(streams) == LAYERS
parts = [tokens[0].float(), *(s[0] for s in streams), logits]
(folder / "tiny_qwen4_expected.f32").write_bytes(b"".join(p.contiguous().numpy().astype("<f4").tobytes() for p in parts))
print("logits spread", float(logits.std()), "files", [(p.name, p.stat().st_size) for p in sorted(folder.iterdir())])
