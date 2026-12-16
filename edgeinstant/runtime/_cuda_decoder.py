"""Fused Qwen hybrid and Qwen3 speech layers adapted from the CUDA engine."""

from types import SimpleNamespace

import torch
from torch import nn
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb as speech_rope
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb as thinker_rope

from ._cuda_cache import KVArena
from ._cuda_linear import FusedProjection
from .cuda_execution import attention as sdpa


class _Layer:
    def __init__(self, layer, index, linear):
        self.index, self.linear = index, linear
        self.input_norm = layer.input_layernorm.weight
        self.post_norm = layer.post_attention_layernorm.weight
        self.gate_up = FusedProjection([layer.mlp.gate_proj, layer.mlp.up_proj])
        self.down = layer.mlp.down_proj
        if linear:
            a = layer.linear_attn
            self.project = FusedProjection([a.in_proj_qkv, a.in_proj_z, a.in_proj_b, a.in_proj_a])
            self.out = a.out_proj
            self.conv = a.conv1d.weight.reshape(a.conv_dim, -1).contiguous()
            self.a_log, self.dt_bias = a.A_log, a.dt_bias
            self.norm = a.norm.weight
            self.dims = (a.key_dim, a.value_dim, a.num_v_heads, a.head_v_dim, a.conv_dim)
        else:
            a = layer.self_attn
            self.project = FusedProjection([a.q_proj, a.k_proj, a.v_proj])
            self.out = a.o_proj
            self.q_norm, self.k_norm = a.q_norm.weight, a.k_norm.weight


class DecoderWorkspace:
    def __init__(self, decoder, capacity):
        hq, hd, dev = decoder.hq, decoder.hd, decoder.device
        self.length_tensor = torch.zeros(1, dtype=torch.long, device=dev)
        self.rotary_tensor = torch.zeros_like(self.length_tensor)
        self.q = torch.empty((hq, hd), dtype=torch.bfloat16, device=dev)
        self.gate = torch.empty(hq * hd, dtype=torch.bfloat16, device=dev) if decoder.gated else None
        chunks = (capacity + 63) // 64
        self.part = torch.empty((hq, chunks, hd), dtype=torch.float32, device=dev) if decoder.gated else None
        self.ml = torch.empty((hq, chunks, 2), dtype=torch.float32, device=dev) if decoder.gated else None


class CudaDecoder:
    def __init__(self, model, kernels, *, capacity, gated):
        cfg = model.config
        self.kernels, self.gated = kernels, gated
        self.device = model.norm.weight.device
        self.eps, self.mode = cfg.rms_norm_eps, int(not gated)
        self.hq, self.hk, self.hd = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        self.final_norm, self.rotary = model.norm.weight, model.rotary_emb
        self.apply_rotary = thinker_rope if gated else speech_rope
        self.layers, self.n_kv, self.n_gdn = [], 0, 0
        for layer in model.layers:
            linear = getattr(layer, "layer_type", None) == "linear_attention"
            self.layers.append(_Layer(layer, self.n_gdn if linear else self.n_kv, linear))
            self.n_gdn += int(linear)
            self.n_kv += int(not linear)
        self.capacity = capacity
        self.workspace = DecoderWorkspace(self, capacity)
        clock = torch.arange(capacity, device=self.device)[None]
        dummy = torch.empty((1, 1, cfg.hidden_size), device=self.device, dtype=torch.bfloat16)
        cos, sin = self.rotary(dummy, clock)
        self.cos_tab, self.sin_tab = cos[0].contiguous(), sin[0].contiguous()

    def _norm(self, row, weight, residual=None):
        result = self.kernels.rmsnorm(row.contiguous(), residual, weight, self.eps, self.mode)
        return result if residual is not None else result[0]

    def _gdn(self, layer, h, cache, length, start):
        key, value, heads, v_head, conv_width = layer.dims
        p = layer.project(h)
        conv, rec = cache.conv[layer.index], cache.recurrent[layer.index]
        ext = self.kernels
        if length == 1 and start:
            row = ext.conv4_gdn_rmsnorm_gated_step(
                p, conv, layer.conv, layer.a_log, layer.dt_bias, rec, layer.norm, heads, self.eps,
            )
            return layer.out(row)
        y = h.new_empty((length, conv_width))
        ext.conv4(p[:, :conv_width], conv, layer.conv, y, start == 0)
        offset = conv_width + value
        beta, gate = p[:, offset:offset + heads], p[:, offset + heads:]
        out = h.new_empty((length, heads, v_head))
        ext.gdn(y, key, 2 * key, gate, beta, layer.a_log, layer.dt_bias, rec, out, heads, start == 0)
        row = ext.rmsnorm_gated(out.view(length * heads, v_head), p[:, conv_width:offset],
                                heads, layer.norm, self.eps)
        return layer.out(row.reshape(length, value))

    def _attention(self, layer, h, kv, length, start, fast, cos_sin, mask):
        hq, hk, d = self.hq, self.hk, self.hd
        kws = self.workspace
        ext = self.kernels
        p = layer.project(h)
        kc, vc = kv.keys[layer.index], kv.values[layer.index]
        if fast:
            ext.qk_norm_rope_kv(
                p, layer.q_norm, layer.k_norm, self.cos_tab, self.sin_tab,
                kws.rotary_tensor, kws.length_tensor, kws.q, kws.gate, kc, vc,
                hq, hk, d, self.eps, self.mode, self.gated,
            )
            if self.capacity <= 8:
                out = ext.dattn_tiny(kws.q, kc, vc, start + 1, d ** -0.5)
            elif self.gated and start >= 1024:
                out = ext.dattn_gated(kws.q, kc, vc, kws.length_tensor, kws.gate,
                                      kws.part, kws.ml, 64, d ** -0.5)
            else:
                out = ext.dattn_single_gated(kws.q, kc, vc, kws.length_tensor, kws.gate, d ** -0.5)
            return layer.out(out.reshape(1, hq * d))
        q_width = hq * d * (2 if self.gated else 1)
        q = p[:, :q_width].reshape(length, hq, -1)
        gate = q[..., d:] if self.gated else None
        q = self._norm(q[..., :d], layer.q_norm).transpose(0, 1)[None]
        k = self._norm(p[:, q_width:q_width + hk * d].reshape(length, hk, d), layer.k_norm).transpose(0, 1)[None]
        v = p[:, q_width + hk * d:].reshape(length, hk, d).transpose(0, 1)[None]
        q, k = self.apply_rotary(q, k, *cos_sin)
        end = start + length
        kc[:, start:end].copy_(k[0])
        vc[:, start:end].copy_(v[0])
        out = sdpa(
            q, kc[None, :, :end], vc[None, :, :end], attn_mask=mask, is_causal=(start == 0),
            scale=d ** -0.5, enable_gqa=(hq != hk),
        ).transpose(1, 2).reshape(length, hq * d)
        if gate is not None:
            out = out * gate.reshape(length, hq * d).sigmoid()
        return layer.out(out)

    def append(self, rows, kv, cache, start, cursor, positions, requested=()):
        length = rows.shape[0]
        end = start + length
        if end > self.capacity or length == 0:
            raise ValueError(f"Append needs {end} KV positions with capacity {self.capacity}")
        fast = length == 1 and positions is None and cursor < self.capacity
        cos_sin = mask = None
        if fast:
            self.workspace.length_tensor.fill_(end)
            self.workspace.rotary_tensor.fill_(cursor)
        else:
            if positions is None:
                positions = torch.arange(cursor, cursor + length, device=self.device)[None]
            cos_sin = self.rotary(rows[None], positions)
            if start and length > 1:
                mask = torch.ones((length, end), dtype=torch.bool, device=self.device).tril(start)
        hidden = {0: rows} if 0 in requested else {}
        h = rows
        n = self._norm(h, self.layers[0].input_norm)
        depth = len(self.layers)
        for i, layer in enumerate(self.layers, 1):
            if layer.linear:
                a = self._gdn(layer, n, cache, length, start)
            else:
                a = self._attention(layer, n, kv, length, start, fast, cos_sin, mask)
            n, h = self._norm(a, layer.post_norm, h)
            ff = layer.down(self.kernels.silu_mul(layer.gate_up(n)))
            following = self.final_norm if i == depth else self.layers[i].input_norm
            n, h = self._norm(ff, following, h)
            if i in requested:
                hidden[i] = n if i == depth else h
        return n, hidden


class SpeechBackbone(nn.Module):
    """Qwen3Model's streaming call surface with reply-owned static KV."""

    def __init__(self, model, kernels, capacity):
        super().__init__()
        self.model = model
        self.decoder = CudaDecoder(model, kernels, capacity=capacity, gated=False)

    def forward(self, *, inputs_embeds, past_key_values=None, use_cache=True, attention_mask=None):
        decoder = self.decoder
        if not use_cache or attention_mask is not None or inputs_embeds.shape[0] != 1:
            raise ValueError("CUDA speech backbone expects one unpadded utterance with caching")
        if past_key_values is None:
            start = 0
            kv = KVArena(decoder.n_kv, decoder.hk, decoder.capacity, decoder.hd, decoder.device)
        else:
            kv, start = past_key_values
        rows, _ = decoder.append(inputs_embeds[0], kv, None, start, start, None)
        return SimpleNamespace(last_hidden_state=rows[None], past_key_values=(kv, start + len(rows)))
