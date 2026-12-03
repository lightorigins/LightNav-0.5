"""vLLM multimodal processing for LightNav: video segments in, pooled placeholders out.

A request carries one video item per SlowFast segment: ``(frames, metadata)`` with
``(T, H, W, 3)`` uint8 RGB frames and metadata ``fps``, ``frames_indices`` (absolute
episode indices), ``pool_spatial`` and ``current_frame_index`` (see
``vllm_lightnav.inputs.build_request``). Per segment the processor

- resizes every frame to its native size and cuts ViT patches on the original grid,
- prompts ``<t seconds><|vision_start|>`` + one ``<|video_pad|>`` per *pooled* token +
  ``<|vision_end|>`` for each tubelet, ``t`` counted back from the current frame,
- passes ``video_pool_factor`` on to the model, which pools after the ViT.
"""

from collections.abc import Mapping, Sequence
from functools import cached_property

import numpy as np
import torch
from transformers import BatchFeature

from vllm.model_executor.models.qwen3_5 import Qwen3_5ProcessingInfo
from vllm.model_executor.models.qwen3_vl import Qwen3VLMultiModalProcessor
from vllm.multimodal.inputs import MultiModalFieldConfig, MultiModalKwargsItems
from vllm.multimodal.parse import MultiModalDataItems
from vllm.multimodal.processing import BaseDummyInputsBuilder, BaseMultiModalProcessor, PromptReplacement
from vllm.multimodal.processing.dummy_inputs import MultiModalDummyOptions
from vllm.multimodal.processing.processor import PlaceholderFeaturesInfo

from vllm_lightnav.config import LightNavConfig, load_config
from vllm_lightnav.prompt import VIDEO_PLACEHOLDER
from vllm_lightnav.slowfast import max_segment_frames
from vllm_lightnav.vision import model_frames, native_frame_size, num_video_tokens, patchify, segment_timestamps


class LightNavProcessingInfo(Qwen3_5ProcessingInfo):
    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        return {"video": None}

    @cached_property
    def lightnav(self) -> LightNavConfig:
        model_config = self.ctx.model_config
        return load_config(model_config.model, revision=model_config.revision)

    def get_mm_max_tokens_per_item(self, seq_len: int, mm_counts: Mapping[str, int]) -> Mapping[str, int]:
        # Bound, not exact: the longest tier unpooled at the per-frame pixel cap.
        cfg = self.lightnav
        tubelets = max(max_segment_frames(t) for t in cfg.slowfast_tiers) // 2
        return {"video": tubelets * (cfg.max_pixels_per_frame // (32 * 32))}


class LightNavDummyInputsBuilder(BaseDummyInputsBuilder[LightNavProcessingInfo]):
    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        return VIDEO_PLACEHOLDER * mm_counts.get("video", 0)

    def get_dummy_mm_data(
        self, seq_len: int, mm_counts: Mapping[str, int], mm_options: Mapping[str, MultiModalDummyOptions]
    ):
        """Segments of the tier with the most frames, at its pool factor, with 16:9 frames
        at the per-frame pixel cap: the ViT and the pooling run as in a real request."""
        cfg = self.info.lightnav
        tier = max(cfg.slowfast_tiers, key=max_segment_frames)
        n = max_segment_frames(tier)
        h, w = native_frame_size(1080, 1920, cfg.max_pixels_per_frame)
        metadata = {
            "fps": cfg.video_fps,
            "frames_indices": list(range(n)),
            "total_num_frames": n,
            "do_sample_frames": False,
            "pool_spatial": tier["pool_spatial"],
            "current_frame_index": n - 1,
        }
        return {
            "video": [
                (np.zeros((n, h, w, 3), dtype=np.uint8), dict(metadata)) for _ in range(mm_counts.get("video", 0))
            ]
        }


class LightNavMultiModalProcessor(BaseMultiModalProcessor[LightNavProcessingInfo]):
    def _apply_hf_processor_main(self, mm_items: MultiModalDataItems, hf_kwargs: Mapping[str, object]) -> BatchFeature:
        hf_data, hf_kwargs, passthrough = self._get_hf_mm_inputs(mm_items, hf_kwargs)
        videos = hf_data.pop("videos", [])
        if not videos:
            return self._finalize_hf_mm_data(hf_data, hf_kwargs, passthrough)
        cfg = self.info.lightnav
        vision = self.info.get_hf_config().vision_config
        pixels, grids, factors, timestamps = [], [], [], []
        for frames, metadata in videos:
            video = model_frames(np.asarray(frames), cfg.max_pixels_per_frame)
            rows, grid = patchify(video, vision.patch_size, vision.temporal_patch_size, vision.spatial_merge_size)
            reference = int(metadata["current_frame_index"]) if cfg.timestamp_relative else None
            pixels.append(rows)
            grids.append(grid)
            factors.append(int(metadata["pool_spatial"]))
            timestamps.append(
                segment_timestamps(
                    metadata["frames_indices"], float(metadata["fps"]), reference, vision.temporal_patch_size
                )
            )
        out = BatchFeature(
            {
                "pixel_values_videos": torch.cat(pixels),
                "video_grid_thw": torch.tensor(grids),
                "video_pool_factor": torch.tensor(factors),
                "timestamps": timestamps,
            }
        )
        return self._finalize_hf_mm_data(hf_data, hf_kwargs, passthrough, out)

    def _get_mm_fields_config(
        self, hf_inputs: BatchFeature, hf_processor_mm_kwargs: Mapping[str, object]
    ) -> Mapping[str, MultiModalFieldConfig]:
        grid = hf_inputs.get("video_grid_thw", torch.empty((0, 3)))
        return {
            "pixel_values_videos": MultiModalFieldConfig.flat_from_sizes("video", grid.prod(-1)),
            "video_grid_thw": MultiModalFieldConfig.batched("video", keep_on_cpu=True),
            "video_pool_factor": MultiModalFieldConfig.batched("video", keep_on_cpu=True),
            "timestamps": MultiModalFieldConfig.batched("video", keep_on_cpu=True),
        }

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, object],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptReplacement]:
        hf_config = self.info.get_hf_config()
        tokenizer = self.info.get_tokenizer()
        merge = hf_config.vision_config.spatial_merge_size

        def replacement(item_idx: int):
            item = out_mm_kwargs["video"][item_idx]
            grid = item["video_grid_thw"].data
            per_frame = num_video_tokens([1, *grid[1:].tolist()], int(item["video_pool_factor"].data), merge)
            return Qwen3VLMultiModalProcessor.get_video_repl(
                tokens_per_frame=[per_frame] * int(grid[0]),
                timestamps=item["timestamps"].data,
                tokenizer=tokenizer,
                vision_start_token_id=hf_config.vision_start_token_id,
                vision_end_token_id=hf_config.vision_end_token_id,
                video_token_id=hf_config.video_token_id,
                select_token_id=True,
            )

        target = [hf_config.vision_start_token_id, hf_config.video_token_id, hf_config.vision_end_token_id]
        return [PromptReplacement(modality="video", target=target, replacement=replacement)]

    def _apply_prompt_updates(self, token_ids: list[int], mm_prompt_updates):
        # Expand in text and tokenize once, as lightnav's processor does: the first
        # "<t seconds>" then merges with the text before it (":<" is one token), which
        # splicing token ids would not reproduce.
        new_ids, _ = self._apply_prompt_updates_via_text(token_ids, mm_prompt_updates)
        hf_config = self.info.get_hf_config()
        frames_per_video = [
            sum(1 for tok in updates[0].content.full if tok == hf_config.vision_start_token_id)
            for updates in mm_prompt_updates.get("video", [])
        ]
        return new_ids, {
            "video": video_placeholders(
                new_ids,
                frames_per_video,
                hf_config.vision_start_token_id,
                hf_config.vision_end_token_id,
                hf_config.video_token_id,
            )
        }


def video_placeholders(
    token_ids: list[int], frames_per_video: list[int], vision_start_id: int, vision_end_id: int, video_token_id: int
) -> list[PlaceholderFeaturesInfo]:
    """One placeholder per video, from its first frame's ``<|vision_start|>`` to its last
    frame's ``<|vision_end|>``; only the ``<|video_pad|>`` tokens inside take embeddings."""
    starts = [i for i, tok in enumerate(token_ids) if tok == vision_start_id]
    if len(starts) != sum(frames_per_video):
        raise ValueError(
            f"the prompt has {len(starts)} <|vision_start|> but its videos have {sum(frames_per_video)} frames"
        )
    out = []
    k = 0
    for item_idx, n in enumerate(frames_per_video):
        begin = starts[k]
        end = token_ids.index(vision_end_id, starts[k + n - 1]) + 1
        k += n
        tokens = token_ids[begin:end]
        out.append(
            PlaceholderFeaturesInfo(
                modality="video",
                item_idx=item_idx,
                start_idx=begin,
                tokens=tokens,
                is_embed=torch.tensor(tokens) == video_token_id,
            )
        )
    return out
