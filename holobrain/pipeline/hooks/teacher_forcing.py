# Project HoloBrain
#
# Copyright (c) 2024-2025 Horizon Robotics. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
# implied. See the License for the specific language governing
# permissions and limitations under the License.

"""Teacher-forcing scheduling hooks for training pipelines."""

from __future__ import annotations
import logging
from typing import TYPE_CHECKING, Literal

from pydantic import Field

from holobrain.pipeline.hooks.mixin import (
    HookContext,
    PipelineHookArgs,
    PipelineHooks,
    PipelineHooksConfig,
)

if TYPE_CHECKING:
    from holobrain.models.action_decoder import (
        HoloBrainTrainingConfig,
    )

__all__ = [
    "HoloBrainTeacherForcingScheduler",
    "HoloBrainTeacherForcingSchedulerConfig",
]

logger = logging.getLogger(__name__)


class HoloBrainTeacherForcingScheduler(PipelineHooks):
    """Switch teacher forcing immediately for the final training iterations.

    Iterations use the trainer's zero-based global step, including when
    gradient accumulation is enabled. The phase is derived from restored
    trainer progress rather than separately checkpointed scheduler state.

    Args:
        cfg (HoloBrainTeacherForcingSchedulerConfig): Scheduler configuration.
    """

    def __init__(self, cfg: HoloBrainTeacherForcingSchedulerConfig) -> None:
        super().__init__()
        self.final_steps = cfg.final_steps
        self._switch_step: int | None = None
        self._final_phase: bool | None = None
        self._initial_settings: list[
            tuple[
                HoloBrainTrainingConfig,
                float | None,
                Literal["uniform", "poisson", "exponential"],
            ]
        ] = []
        self.register_hook(
            "on_loop", HookContext.from_callable(before=self._on_loop_begin)
        )
        self.register_hook(
            "on_step", HookContext.from_callable(before=self._on_step_begin)
        )

    def _on_loop_begin(self, hook_args: PipelineHookArgs) -> None:
        if self.final_steps == 0:
            return
        if type(hook_args.max_step) is not int or hook_args.max_step <= 0:
            raise ValueError(
                "Teacher-forcing scheduling requires a positive integer "
                "max_step."
            )
        if self.final_steps > hook_args.max_step:
            raise ValueError("final_steps must not exceed max_step.")
        if hook_args.model is None:
            raise ValueError("Teacher-forcing scheduling requires a model.")

        from holobrain.models.action_decoder import (
            HoloBrainActionDecoder,
        )

        model = hook_args.accelerator.unwrap_model(hook_args.model)
        decoders = [
            module
            for module in model.modules()
            if isinstance(module, HoloBrainActionDecoder)
        ]
        if not decoders or any(
            decoder.training_cfg is None for decoder in decoders
        ):
            raise ValueError(
                "Teacher-forcing scheduling requires a HoloBrain action "
                "decoder with a training configuration."
            )

        self._initial_settings = [
            (
                decoder.training_cfg,
                decoder.training_cfg.teacher_forcing_rate,
                decoder.training_cfg.teancher_force_dist,
            )
            for decoder in decoders
        ]
        self._switch_step = hook_args.max_step - self.final_steps
        self._final_phase = None
        self._on_step_begin(hook_args)

    def _on_step_begin(self, hook_args: PipelineHookArgs) -> None:
        if self.final_steps == 0:
            return
        if self._switch_step is None:
            raise RuntimeError(
                "Teacher-forcing scheduler must enter on_loop before on_step."
            )

        final_phase = hook_args.global_step_id >= self._switch_step
        if final_phase == self._final_phase:
            return
        for training_cfg, initial_rate, initial_dist in self._initial_settings:
            training_cfg.teacher_forcing_rate = (
                1.0 if final_phase else initial_rate
            )
            training_cfg.teancher_force_dist = (
                "exponential" if final_phase else initial_dist
            )
        self._final_phase = final_phase
        if hook_args.accelerator.is_main_process:
            logger.info(
                "Teacher-forcing scheduler: %s phase at global step %s "
                "(switch step %s), rate/distribution=%s",
                "final" if final_phase else "initial",
                hook_args.global_step_id,
                self._switch_step,
                [
                    (cfg.teacher_forcing_rate, cfg.teancher_force_dist)
                    for cfg, _, _ in self._initial_settings
                ],
            )


class HoloBrainTeacherForcingSchedulerConfig(
    PipelineHooksConfig[HoloBrainTeacherForcingScheduler]
):
    """Configure the final teacher-forcing phase; zero disables scheduling."""

    class_type: type[HoloBrainTeacherForcingScheduler] = (
        HoloBrainTeacherForcingScheduler
    )
    final_steps: int = Field(default=0, strict=True, ge=0)
    """Number of final trainer iterations using rate 1.0 and exponential."""
