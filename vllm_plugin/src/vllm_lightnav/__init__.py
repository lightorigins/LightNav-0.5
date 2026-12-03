"""vLLM general plugin for LightNav navigation models.

``register()`` runs in every vLLM process, so it only registers the architecture; the
model code is imported when vLLM resolves it.
"""

ARCHITECTURES = {"LightNavForConditionalGeneration": "vllm_lightnav.model:LightNavForConditionalGeneration"}


def register() -> None:
    from vllm import ModelRegistry

    for arch, path in ARCHITECTURES.items():
        if arch not in ModelRegistry.get_supported_archs():
            ModelRegistry.register_model(arch, path)
