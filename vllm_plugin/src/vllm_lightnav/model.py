"""LightNavForConditionalGeneration: Qwen3.5 with per-segment post-ViT pooling.

The weights are stock Qwen3.5 (action and pointing tokens are ordinary vocabulary rows);
what differs is the video path. Each segment runs through the ViT at its original grid,
then its merged tokens are average-pooled by the segment's ``video_pool_factor``, and the
M-RoPE grid of every frame is the pooled one.
"""

import torch

from vllm.config import VllmConfig
from vllm.model_executor.models.qwen3_5 import Qwen3_5ForConditionalGeneration
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalFeatureSpec

from vllm_lightnav.processing import LightNavDummyInputsBuilder, LightNavMultiModalProcessor, LightNavProcessingInfo
from vllm_lightnav.vision import mrope_positions, pool_video_embeds, pooled_llm_grid


@MULTIMODAL_REGISTRY.register_processor(
    LightNavMultiModalProcessor,
    info=LightNavProcessingInfo,
    dummy_inputs=LightNavDummyInputsBuilder,
)
class LightNavForConditionalGeneration(Qwen3_5ForConditionalGeneration):
    # Pruning drops video tokens after pooling has fixed their count and layout.
    supports_multimodal_pruning = False
    # The processor hands the ViT pixels already in [-1, 1]. With device-side
    # normalization on, vLLM would rescale and normalize them a second time with the
    # image_processor's 1/255, mean 0.5, std 0.5.
    supports_mm_device_do_normalize = False

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model"):
        # vLLM follows the config's mamba_ssm_dtype only for the stock architecture names;
        # a bf16 recurrent state runs without error but drifts from lightnav's results.
        if vllm_config.cache_config.mamba_ssm_cache_dtype != "float32":
            raise ValueError(
                "LightNav keeps the GatedDeltaNet state in float32: pass mamba_ssm_cache_dtype='float32' "
                f"(got {vllm_config.cache_config.mamba_ssm_cache_dtype!r})"
            )
        super().__init__(vllm_config=vllm_config, prefix=prefix)

    def embed_multimodal(self, **kwargs: object) -> tuple[torch.Tensor, ...] | None:
        pixel_values = kwargs.get("pixel_values_videos")
        if pixel_values is None:
            return None
        grid = kwargs["video_grid_thw"]
        embeds = self.visual(pixel_values, grid_thw=grid)
        return pool_video_embeds(
            embeds, grid.tolist(), kwargs["video_pool_factor"].tolist(), self.visual.spatial_merge_size
        )

    def get_mrope_input_positions(
        self, input_tokens: list[int], mm_features: list[MultiModalFeatureSpec]
    ) -> tuple[torch.Tensor, int]:
        merge = self.config.vision_config.spatial_merge_size
        frames = []
        for feature in sorted(mm_features, key=lambda f: f.mm_position.offset):
            t, h, w = pooled_llm_grid(
                feature.data["video_grid_thw"].data.tolist(), int(feature.data["video_pool_factor"].data), merge
            )
            frames += [(h, w)] * t
        return mrope_positions(input_tokens, self.config.video_token_id, frames)
