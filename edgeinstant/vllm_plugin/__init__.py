"""Register EdgeInstant with vLLM's model and renderer registries."""

ARCHITECTURE = "EdgeInstantForVLLM"
MODE = "edgeinstant"


def register():
    from vllm import ModelRegistry
    from vllm.renderers.registry import RENDERER_REGISTRY
    from vllm.tokenizers.registry import TokenizerRegistry

    if ARCHITECTURE not in ModelRegistry.get_supported_archs():
        ModelRegistry.register_model(ARCHITECTURE, "edgeinstant.vllm_plugin.model:EdgeInstantForVLLM")
        TokenizerRegistry.register(MODE, "vllm.tokenizers.hf", "CachedHfTokenizer")
        RENDERER_REGISTRY.register(MODE, "edgeinstant.vllm_plugin.renderer", "EdgeInstantRenderer")
