"""CUDA model and acoustic execution streams, and the one attention entry point the runtime routes to."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from functools import wraps

import torch
from torch.nn import functional as F
from torch.overrides import TorchFunctionMode

from .backend import PreparedInput, Step
from .execution import ModelExecutor


def attention(query, key, value, attn_mask=None, dropout_p=0., is_causal=False, *, scale=None, enable_gqa=False):
    """Run the release's CUDA inference kernels without consulting host SDPA preferences."""
    if not query.is_cuda:
        return F.scaled_dot_product_attention(query, key, value, attn_mask, dropout_p, is_causal,
                                              scale=scale, enable_gqa=enable_gqa)
    aten = torch.ops.aten
    if (attn_mask is None and query.dtype in (torch.float16, torch.bfloat16)
            and torch.backends.cuda.is_flash_attention_available()
            and torch.cuda.get_device_capability(query.device)[0] >= 8):
        return aten._scaled_dot_product_flash_attention(query, key, value, dropout_p, is_causal, scale=scale)[0]

    # The native kernels take additive biases. Masked grouped-query attention
    # needs the math kernel because efficient attention requires equal head counts.
    bias = attn_mask
    if bias is not None and bias.dtype == torch.bool:
        bias = query.new_zeros(bias.shape).masked_fill_(~bias, -torch.inf)
    if query.size(1) != key.size(1):
        return aten._scaled_dot_product_attention_math(
            query, key, value, bias, dropout_p, is_causal, scale=scale, enable_gqa=enable_gqa,
        )[0]
    if bias is not None:
        # Efficient attention needs an eight-element aligned row stride.
        width = bias.size(-1)
        if width % 8:
            bias = F.pad(bias, (0, 8 - width % 8))[..., :width]
        bias = bias.expand(*query.shape[:3], key.size(2))
    return aten._scaled_dot_product_efficient_attention(
        query, key, value, bias, False, dropout_p, is_causal, scale=scale,
    )[0]


def allocator_settings():
    """Return torch's allocator configuration entry point. torch 2.9 renamed it."""
    return getattr(torch._C, "_accelerator_setAllocatorSettings", None) or torch.cuda.memory._set_allocator_settings


class RoutedAttention(TorchFunctionMode):
    """Send F.scaled_dot_product_attention to attention() on this thread only (sdpa_kernel is process-wide)."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is F.scaled_dot_product_attention:
            func = attention
        return func(*args, **(kwargs or {}))


def routed(forward):
    """Route one module's attention calls, for threads that do not route everything."""
    @wraps(forward)
    def call(*args, **kwargs):
        with RoutedAttention():
            return forward(*args, **kwargs)
    return call


class _CudaStream:
    """Submit through one native thread so the stream reuses its library handles."""

    def __init__(self, stream, *, route=True):
        self.stream = stream
        self.route = route
        self.thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix="edgeinstant-cuda")

    def _run(self, call, args, kwargs):
        with torch.cuda.stream(self.stream), RoutedAttention() if self.route else nullcontext():
            return call(*args, **kwargs)

    def submit(self, call, args, kwargs):
        return self.thread.submit(self._run, call, args, kwargs).result()

    def submit_with_handoff(self, call, args, kwargs):
        caller = torch.cuda.current_stream(self.stream.device)
        if caller == self.stream:
            return self.submit(call, args, kwargs)
        self.stream.wait_stream(caller)
        try:
            result = self.submit(call, args, kwargs)
            if isinstance(result, Step):
                tensors = (result.logits, *result.hidden.values())
            elif isinstance(result, PreparedInput):
                tensors = (result.token_ids, result.embeddings, result.rotary_positions)
            else:
                tensors = ()
            for value in tensors:
                if value is not None and value.is_cuda:
                    value.record_stream(caller)
            return result
        finally:
            caller.wait_stream(self.stream)


def cuda_executor(device, *, route_model=True):
    """Run model quanta on the default CUDA stream and acoustic windows on their own stream.

    The acoustic stream always routes attention; route_model=False leaves the model thread to its own routing.
    """
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("The CUDA executor requires a CUDA device")
    stream = torch.cuda.default_stream(device)
    return ModelExecutor(
        device=stream.device, finish_background=stream.synchronize,
        submit=_CudaStream(stream, route=route_model).submit_with_handoff,
        acoustic_submit=lambda: _CudaStream(torch.cuda.Stream(device=stream.device)).submit,
    )


def capture_cuda(call, inputs, *, generator=None, pool=None):
    """Warm fixed device inputs and capture their steady-state operations.

    Warm on the stream that will replay the graph. Scratch buffers are cached per stream, so a stream made only for
    warming would keep its buffers for the life of the process. Graphs may share a `pool` only when they never replay
    at the same time and each output is read before the next replay.
    """
    for _ in range(2):
        call(*inputs)
    graph = torch.cuda.CUDAGraph()
    if generator is not None:
        graph.register_generator_state(generator)
    with torch.cuda.graph(graph, pool=pool):
        output = call(*inputs)
    return graph, output
