"""Resident packed weights and a workspace shared by one CUDA executor."""

import torch
from torch import nn
from torch.nn import functional as F


FOUR_BIT_GROUP_SIZE = 128
GEMV_MAX_ROWS = 8
GEMV_MIN_OUTPUTS = 8


class LinearWorkspace:
    def __init__(self, kernels):
        self.kernels = kernels
        self.buffers = {}

    def expand(self, weight, scale, bits, shape, dtype):
        rows, width = shape
        stream = torch.cuda.current_stream(weight.device)
        key = (dtype, stream)
        buf = self.buffers.get(key)
        if buf is None or buf.numel() < rows * width:
            buf = self.buffers[key] = torch.empty(rows * width, dtype=dtype, device=weight.device)
        out = buf[:rows * width].view(shape)
        if bits == 4:
            self.kernels.expand_w4(weight, scale, out)
        else:
            self.kernels.expand_w8(weight, scale, out)
        return out


class PackedLinear(nn.Module):
    """INT8 per-row or symmetric 4-bit group-128 with BF16 activations."""

    def __init__(self, weight, scale, bias, width, dtype, workspace):
        super().__init__()
        self.register_buffer("packed", weight)
        self.register_buffer("scale", scale)
        self.register_buffer("bias", bias)
        self.bits = 4 if weight.dtype == torch.uint8 else 8
        self.in_features = width
        self.out_features = weight.shape[0]
        self.register_buffer("_dtype_device", weight.new_empty(0, dtype=dtype), persistent=False)
        self.workspace = workspace

    @property
    def weight(self):
        # Modules such as the Talker input adapter use this to cast activations.
        return self._dtype_device

    def forward(self, x):
        x2 = x.reshape(-1, x.shape[-1]).to(self.weight.dtype).contiguous()
        if x2.data_ptr() % 16:
            x2 = x2.clone()
        rows = x2.shape[0]
        ext = self.workspace.kernels
        # Small skinny projections use the same expandable workspace as large
        # batches. The vectorized decode kernels require aligned input widths.
        if 0 < rows <= GEMV_MAX_ROWS and self.in_features % 32 == 0 and self.out_features >= GEMV_MIN_OUTPUTS:
            if self.bits == 4:
                wide = self.out_features >= 4096
                y = ext.gemv_w4a16(x2, self.packed, self.scale, self.bias, 4 if wide else 2, 1 if wide else 2)
            else:
                wide = self.out_features >= 8192
                y = ext.gemv_w8a16(x2, self.packed, self.scale, self.bias,
                                  4 if wide else (2 if self.in_features >= 4096 else 1),
                                  1 if wide else 2, False)
        else:
            # Use tuned cuBLAS for multirow matmul. For a large vocabulary the
            # expansion runs once per projection, regardless of prompt length.
            dense = self.workspace.expand(self.packed, self.scale, self.bits,
                                          (self.out_features, self.in_features), x2.dtype)
            y = F.linear(x2, dense, self.bias)
        return y.view(*x.shape[:-1], self.out_features)


class PackedEmbedding(nn.Module):
    def __init__(self, weight, scale, dtype, workspace):
        super().__init__()
        self.register_buffer("packed", weight)
        self.register_buffer("scale", scale)
        self.register_buffer("_dtype_device", weight.new_empty(0, dtype=dtype), persistent=False)
        self.workspace = workspace
        self.num_embeddings, self.embedding_dim = weight.shape

    @property
    def weight(self):
        return self._dtype_device

    def forward(self, ids):
        # index_select enforces index bounds, including on audio and codebook IDs.
        flat = ids.flatten()
        if ids.device != self.packed.device:
            flat = flat.to(self.packed.device)
        q = self.packed.index_select(0, flat)
        s = self.scale.index_select(0, flat)
        return (q.float() * s[:, None]).to(self.weight.dtype).reshape(*ids.shape, self.embedding_dim)


class FusedProjection(nn.Module):
    """Concatenate compatible projections and let the originals share the packed storage."""

    def __init__(self, modules):
        super().__init__()
        groups = []
        for module in modules:
            key = (module.bits, module.bias is None, module.weight.dtype)
            if not groups or groups[-1][0] != key:
                groups.append((key, []))
            groups[-1][1].append(module)
        self.parts = nn.ModuleList(self._merge(group) for _, group in groups)

    @staticmethod
    def _merge(modules):
        first = modules[0]
        if len(modules) == 1:
            return first
        weight = torch.cat([module.packed for module in modules])
        scale = torch.cat([module.scale for module in modules])
        bias = None if first.bias is None else torch.cat([module.bias for module in modules])
        merged = PackedLinear(weight, scale, bias, first.in_features, first.weight.dtype, first.workspace)
        start = 0
        for module in modules:
            end = start + module.out_features
            module.packed, module.scale = weight[start:end], scale[start:end]
            if bias is not None:
                module.bias = bias[start:end]
            start = end
        return merged

    def forward(self, x):
        if len(self.parts) == 1:
            return self.parts[0](x)
        return torch.cat([part(x) for part in self.parts], dim=-1)
