"""Per-session frame buffer that feeds the inference engine."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from lightnav.inference.frame_preprocessing import rgb_frame_to_model_tensor

if TYPE_CHECKING:
    from lightnav.inference.engine import VLNInferenceEngine


class NavigationPolicy:
    """
    Stateful frame buffer for online inference.

    Accumulates RGB frames in a history buffer (a ring of ``num_history_frames``
    frames, or the whole episode for SlowFast checkpoints), assigns absolute
    frame ids, and owns a per-session ViT tubelet cache. Subclasses (or callers)
    hand ``_get_video_tensor()`` / ``_history_frame_ids`` to the engine.
    """

    def __init__(
        self,
        engine: "VLNInferenceEngine",
        num_history_frames: int = 64,
        predict_horizon: int = 1,
    ):
        self.engine = engine
        self.num_history_frames = num_history_frames
        self.predict_horizon = predict_horizon
        # SlowFast keeps the FULL episode (span tier reaches frame 0), not a ring.
        self.slowfast = bool(getattr(getattr(engine, "bundle", None), "slowfast_tiers", None))
        # SlowFast: pre-allocated growing buffer (write-in-place) so _get_video_tensor
        # is an O(1) view, NOT an O(episode) torch.stack of a frame list every step.
        self._sf_buffer: torch.Tensor | None = None
        self._history_frame_ids: list[int] = []
        self._video_buffer: torch.Tensor | None = None
        self._buffer_len: int = 0
        self._write_pos: int = 0
        self._next_frame_id: int = 0
        self.instruction = ""
        self._vit_cache = engine.new_vit_cache() if hasattr(engine, "new_vit_cache") else None
        # Per-frame native checkpoints: the Model Frame size this session's camera maps to,
        # locked by its first frame, and the camera's own (min, max) pixel range (None =
        # the checkpoint default). Both are cleared on reset.
        self._model_frame_size: tuple[int, int] | None = None
        self.frame_pixels: tuple[int, int] | None = None

    def reset(self, instruction: str = ""):
        self._history_frame_ids.clear()
        self._sf_buffer = None
        self._video_buffer = None
        self._buffer_len = 0
        self._write_pos = 0
        self._next_frame_id = 0
        self.instruction = instruction
        self._model_frame_size = None
        self.frame_pixels = None
        if self._vit_cache is not None:
            self._vit_cache.clear()
        self.engine.reset_episode_state()

    def _convert_frame(self, rgb_frame) -> torch.Tensor:
        """Source frame -> model frame, via the one authoritative implementation.

        ``rgb_frame_to_model_tensor`` enforces the checkpoint's spatial contract,
        so a frame reaching the buffer below already matches ``video_size``. Do
        not resize anywhere else: a second implementation is how preprocessing
        drifts between entry points.
        """
        bundle = self.engine.bundle
        sizer = getattr(bundle, "frame_sizer", None)
        if sizer is None:
            return rgb_frame_to_model_tensor(rgb_frame, bundle.video_size)
        frame = rgb_frame_to_model_tensor(rgb_frame, self._model_frame_size, sizer, self.frame_pixels)
        self._model_frame_size = tuple(int(d) for d in frame.shape[-2:])
        return frame

    def observe(self, rgb_frame) -> None:
        """Add a frame to history without running inference."""
        # Converted first: a rejected frame must leave the buffer and the frame ids untouched.
        frame_tensor = self._convert_frame(rgb_frame)

        self._history_frame_ids.append(self._next_frame_id)
        self._next_frame_id += 1

        if self.slowfast:
            # Keep the whole episode (frame i at index i) so the span tier can
            # reach frame 0; no ring truncation. Write in place into a growing
            # pre-allocated buffer (double on overflow).
            if self._sf_buffer is None:
                self._sf_buffer = torch.zeros(64, *frame_tensor.shape, dtype=frame_tensor.dtype)
            elif self._buffer_len >= self._sf_buffer.shape[0]:
                grown = torch.zeros(
                    self._sf_buffer.shape[0] * 2, *frame_tensor.shape, dtype=frame_tensor.dtype
                )
                grown[: self._buffer_len] = self._sf_buffer[: self._buffer_len]
                self._sf_buffer = grown
            self._sf_buffer[self._buffer_len] = frame_tensor
            self._buffer_len += 1  # universal "frames observed" counter
        else:
            if self._video_buffer is None:
                self._video_buffer = torch.zeros(
                    self.num_history_frames,
                    *frame_tensor.shape,
                    dtype=frame_tensor.dtype,
                )

            if self._buffer_len < self.num_history_frames:
                self._video_buffer[self._buffer_len] = frame_tensor
                self._buffer_len += 1
            else:
                self._video_buffer[self._write_pos] = frame_tensor
                self._write_pos = (self._write_pos + 1) % self.num_history_frames

            if len(self._history_frame_ids) > self.num_history_frames:
                self._history_frame_ids = self._history_frame_ids[-self.num_history_frames :]

    def _get_video_tensor(self) -> torch.Tensor:
        """Return the current video frames in chronological order."""
        if self.slowfast:
            if self._sf_buffer is None or self._buffer_len == 0:
                raise RuntimeError("No frames observed")
            return self._sf_buffer[: self._buffer_len]  # O(1) view, full episode
        if self._video_buffer is None:
            raise RuntimeError("No frames observed")
        if self._buffer_len < self.num_history_frames:
            return self._video_buffer[: self._buffer_len]
        if self._write_pos == 0:
            return self._video_buffer
        return torch.cat(
            [
                self._video_buffer[self._write_pos :],
                self._video_buffer[: self._write_pos],
            ]
        )
