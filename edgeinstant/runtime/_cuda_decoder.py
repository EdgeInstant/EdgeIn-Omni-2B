"""Fused Qwen hybrid and Qwen3 speech layers adapted from the CUDA engine."""

from types import SimpleNamespace

import torch
from torch import nn
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb as speech_rope
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb as thinker_rope

from ._cuda_cache import KVArena
from ._cuda_linear import FusedProjection, HalfStoredLinear
from .cuda_execution import attention as sdpa

# A masked prefill uses the stock kernel for speech in an ordinary conversation: up to STOCK_POSITIONS cached positions,
# and STOCK_CELLS query rows times positions. That kernel repeats the keys for every query head and holds all weights at
# once, so pictures and long histories run in blocks of ATTENTION_CELLS instead.
STOCK_POSITIONS, STOCK_CELLS = 4096, 2**18
ATTENTION_CELLS = 2**20


def _is_linear_attention(layer):
    return getattr(layer, "layer_type", None) == "linear_attention"


def _projections(layer):
    """The projections of one layer that read the same input and run as one matrix."""
    if _is_linear_attention(layer):
        a = layer.linear_attn
        attention = [a.in_proj_qkv, a.in_proj_z, a.in_proj_b, a.in_proj_a]
    else:
        a = layer.self_attn
        attention = [a.q_proj, a.k_proj, a.v_proj]
    return attention, [layer.mlp.gate_proj, layer.mlp.up_proj]


def place_projections(decoder, device):
    """Join each layer's projections on the host and put them on the GPU once, so loading leaves no holes there."""
    for layer in decoder.layers:
        for modules in _projections(layer):
            FusedProjection(modules, device)


def place_model(model, device):
    """Move a BF16 model from the host to the GPU in the layout the CUDA decoder uses.

    The audio encoder computes in float32. Its linear weights rest in BF16, which halves their memory.
    """
    place_projections(model.thinker.model.language_model, device)
    for layer in model.audio_tower.layers:
        for parent in (layer, layer.self_attn):
            for name, child in list(parent.named_children()):
                if isinstance(child, nn.Linear):
                    setattr(parent, name, HalfStoredLinear(child))
    return model.to(device)


class _Layer:
    def __init__(self, layer, index, linear):
        self.index, self.linear = index, linear
        self.input_norm = layer.input_layernorm.weight
        self.post_norm = layer.post_attention_layernorm.weight
        attention, mlp = _projections(layer)
        self.project, self.gate_up = FusedProjection(attention), FusedProjection(mlp)
        self.down = layer.mlp.down_proj
        if linear:
            a = layer.linear_attn
            self.out = a.out_proj
            self.conv = a.conv1d.weight.reshape(a.conv_dim, -1).contiguous()
            self.a_log, self.dt_bias = a.A_log.float(), a.dt_bias.float()  # The kernels read these as float32.
            self.norm = a.norm.weight
            self.dims = (a.key_dim, a.value_dim, a.num_v_heads, a.head_v_dim, a.conv_dim)
        else:
            a = layer.self_attn
            self.out = a.o_proj
            self.q_norm, self.k_norm = a.q_norm.weight, a.k_norm.weight


def grouped_attention(q, k, v, mask, scale):
    """Masked attention in float32 where several query heads share one key-value head.

    q is [query heads, rows, width], k and v are [key-value heads, positions, width]. The query heads of a group read
    the same keys as extra rows, so the keys are never repeated. Rows run in blocks to bound the weight matrix.
    """
    heads, rows, width = q.shape
    share = heads // len(k)
    keys, values = k.float().transpose(1, 2), v.float()
    out = q.new_empty(q.shape)
    block = max(1, ATTENTION_CELLS // k.shape[1])
    for at in range(0, rows, block):
        part = q[:, at:at + block]
        weights = torch.matmul(part.reshape(len(k), -1, width).float() * scale, keys)
        weights.masked_fill_(~mask[at:at + block].repeat(share, 1), -torch.inf)
        out[:, at:at + block] = torch.matmul(weights.softmax(-1), values).reshape(part.shape).to(out.dtype)
    return out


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
            linear = _is_linear_attention(layer)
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
        if mask is not None and hq != hk and (end > STOCK_POSITIONS or mask.numel() > STOCK_CELLS):
            out = grouped_attention(q[0], kc[:, :end], vc[:, :end], mask, d ** -0.5)[None]
        else:
            out = sdpa(q, kc[None, :, :end], vc[None, :, :end], attn_mask=mask, is_causal=(start == 0),
                       scale=d ** -0.5, enable_gqa=(hq != hk))
        out = out.transpose(1, 2).reshape(length, hq * d)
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


def bind_speech_backbones(talker, kernels, config):
    """Run the Talker and its residual predictor on the CUDA kernels, for BF16 and packed weights alike."""
    predictor = talker.residual_predictor
    talker.backbone = SpeechBackbone(talker.backbone, kernels, config["kv_capacity"])
    predictor.backbone = SpeechBackbone(predictor.backbone, kernels, config["residual_kv_capacity"])
