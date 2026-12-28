"""Fixed-capacity KV storage with copy-on-write for divergent saved prefixes."""

from dataclasses import dataclass
from weakref import WeakSet

import torch


# A conversation's cache grows in steps of this many tokens, up to the context limit.
KV_STEP = 4096


class KVArena:
    def __init__(self, count, heads, capacity, width, device, *, limit=None):
        self.limit = capacity if limit is None else limit  # The decoder's workspace covers this many positions.
        self.keys = torch.empty((count, heads, capacity, width), device=device, dtype=torch.bfloat16)
        self.values = torch.empty_like(self.keys)
        self.snapshots = WeakSet()

    def writable(self, length, end):
        """An arena with room up to `end` whose rows from `length` on may be overwritten."""
        # Snapshots at or before this cursor still see the same prefix after an
        # append. A live snapshot on a longer branch requires a new arena.
        count, heads, capacity, width = self.keys.shape
        if end <= capacity and not any(saved.length > length for saved in self.snapshots):
            return self
        room = min(-(-end // KV_STEP) * KV_STEP, self.limit)
        result = KVArena(count, heads, room, width, self.keys.device, limit=self.limit)
        result.keys[:, :, :length].copy_(self.keys[:, :, :length])
        result.values[:, :, :length].copy_(self.values[:, :, :length])
        return result


@dataclass(frozen=True, eq=False)
class CacheSnapshot:
    owner: object
    kv: KVArena | None  # None for an empty conversation, which has nothing to keep.
    conv: torch.Tensor | None
    recurrent: torch.Tensor | None
    length: int
    rotary_cursor: int


class HybridCache:
    def __init__(self, cfg, depth, capacity, device):
        conv_width = cfg.linear_key_head_dim * cfg.linear_num_key_heads * 2
        conv_width += cfg.linear_value_head_dim * cfg.linear_num_value_heads
        self.kv = KVArena(len(cfg.layer_types) - depth, cfg.num_key_value_heads, min(KV_STEP, capacity), cfg.head_dim,
                          device, limit=capacity)
        self.conv = torch.empty((depth, conv_width, cfg.linear_conv_kernel_dim), device=device, dtype=torch.bfloat16)
        self.recurrent = torch.empty(
            (depth, cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim),
            device=device, dtype=torch.float32,
        )

    def snapshot(self, owner, length, rotary_cursor):
        saved = CacheSnapshot(
            owner, self.kv if length else None, self.conv.clone() if length else None,
            self.recurrent.clone() if length else None, length, rotary_cursor,
        )
        if length:
            self.kv.snapshots.add(saved)
        return saved

    def restore(self, snapshot):
        if snapshot.length:
            self.kv = snapshot.kv
            self.conv.copy_(snapshot.conv)
            self.recurrent.copy_(snapshot.recurrent)
