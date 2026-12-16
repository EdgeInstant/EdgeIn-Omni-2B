"""Fixed-capacity KV storage with copy-on-write for divergent saved prefixes."""

from dataclasses import dataclass
from weakref import WeakSet

import torch


class KVArena:
    def __init__(self, count, heads, capacity, width, device):
        self.keys = torch.empty((count, heads, capacity, width), device=device, dtype=torch.bfloat16)
        self.values = torch.empty_like(self.keys)
        self.snapshots = WeakSet()

    def writable(self, length):
        # Snapshots at or before this cursor still see the same prefix after an
        # append. A live snapshot on a longer branch requires a new arena.
        if not any(saved.length > length for saved in self.snapshots):
            return self
        count, heads, capacity, width = self.keys.shape
        result = KVArena(count, heads, capacity, width, self.keys.device)
        result.keys[:, :, :length].copy_(self.keys[:, :, :length])
        result.values[:, :, :length].copy_(self.values[:, :, :length])
        return result


@dataclass(frozen=True, eq=False)
class CacheSnapshot:
    owner: object
    kv: KVArena
    conv: torch.Tensor | None
    recurrent: torch.Tensor | None
    length: int
    rotary_cursor: int


class HybridCache:
    def __init__(self, cfg, depth, capacity, device):
        conv_width = cfg.linear_key_head_dim * cfg.linear_num_key_heads * 2
        conv_width += cfg.linear_value_head_dim * cfg.linear_num_value_heads
        self.kv = KVArena(len(cfg.layer_types) - depth, cfg.num_key_value_heads, capacity, cfg.head_dim, device)
        self.conv = torch.empty((depth, conv_width, cfg.linear_conv_kernel_dim), device=device, dtype=torch.bfloat16)
        self.recurrent = torch.empty(
            (depth, cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim),
            device=device, dtype=torch.float32,
        )

    def snapshot(self, owner, length, rotary_cursor):
        saved = CacheSnapshot(
            owner, self.kv, self.conv.clone() if length else None, self.recurrent.clone() if length else None,
            length, rotary_cursor,
        )
        self.kv.snapshots.add(saved)
        return saved

    def restore(self, snapshot):
        self.kv = snapshot.kv
        if snapshot.length:
            self.conv.copy_(snapshot.conv)
            self.recurrent.copy_(snapshot.recurrent)
