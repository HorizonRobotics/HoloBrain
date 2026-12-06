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
from __future__ import annotations
import datetime
import logging
import sys
import time
from collections import Counter, deque
from typing import Any, Iterable, Mapping, Optional

import torch
from accelerate import Accelerator
from accelerate.data_loader import DataLoaderShard

from holobrain.pipeline.hooks.mixin import (
    HookContext,
    PipelineHookArgs,
    PipelineHooks,
    PipelineHooksConfig,
)

__all__ = ["StatsMonitor", "StatsMonitorConfig"]


logger = logging.getLogger(__name__)


def _num_samples_in(batch: Any) -> Optional[int]:
    """Count the samples a collated batch holds, or None if unknowable.

    A collate function stacks each field over the batch, so the sample
    count is the leading dimension most of the fields agree on. Asking
    the majority rather than the first field is what keeps a per-batch
    constant -- a shared 3x3 intrinsic, say -- from answering for the
    whole batch. A tie means the batch does not say, and the caller
    falls back to the nominal size rather than guessing.
    """
    if isinstance(batch, torch.Tensor):
        return batch.shape[0] if batch.ndim > 0 else None
    if not isinstance(batch, Mapping):
        return None
    votes = Counter(
        length
        for length in (_leading_length(value) for value in batch.values())
        if length is not None
    )
    ranked = votes.most_common(2)
    if not ranked:
        return None
    if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
        return None
    return ranked[0][0]


def _leading_length(value: Any) -> Optional[int]:
    if isinstance(value, torch.Tensor):
        return value.shape[0] if value.ndim > 0 else None
    if isinstance(value, Mapping):
        return _num_samples_in(value)
    if isinstance(value, (list, tuple)):
        return len(value)
    return None


class StatsMonitor(PipelineHooks):
    """A hook to monitor and log training statistics.

    Including training speed, estimated time remaining, learning rate.
    """

    def __init__(self, cfg: StatsMonitorConfig):
        """Initializes the StatsMonitor hook.

        Args:
            batch_size (Optional[int]): The batch size per process, used
                only as a fallback when a batch's sample count cannot be
                read. If None, it attempts to be inferred from the
                dataloader.
            steps_per_epoch (Optional[int]): The number of steps per epoch.
                If None, it attemps to be inferred from the dataloader.
            step_log_freq (int): Frequency to log stats at the step level.
                Logs are output every `step_log_freq` steps.
            epoch_log_freq (int): Frequency to log stats at the epoch level.
                Logs are output every `epoch_log_freq` epochs.
        """
        super().__init__()
        self.batch_size = cfg.batch_size
        self.steps_per_epoch = cfg.steps_per_epoch

        self.step_log_freq = cfg.step_log_freq
        self.epoch_log_freq = cfg.epoch_log_freq

        self._data_stats_estimated = False
        self.total_batch_size = None

        self._start_time = None

        # accumulated step tiems
        self._step_times = deque(maxlen=cfg.window_size)
        self._last_step_end_time = 0.0
        # Samples this process saw, over the same window and over the
        # epoch. Counted rather than assumed: a batch sampler may hand out
        # a different size per dataset, and partial batches are shorter
        # still, so `batch_size` alone only describes a nominal rate.
        self._step_sample_counts = deque(maxlen=cfg.window_size)
        self._epoch_sample_count = 0
        self._pending_sample_count = 0

        # statistics for epoch callback
        self._epoch_start_time = None
        self._last_epoch_id = 0
        self._epoch_start_step_id = 0

        self.register_hook(
            channel="on_loop",
            hook=HookContext.from_callable(before=self._on_loop_begin),
        )
        self.register_hook(
            channel="on_step",
            hook=HookContext.from_callable(
                before=None, after=self._on_step_end
            ),
        )
        self.register_hook(
            # `on_step` args carry no batch; `on_batch` is where the
            # sample count is visible.
            channel="on_batch",
            hook=HookContext.from_callable(before=self._on_batch_begin),
        )
        self.register_hook(
            channel="on_epoch",
            hook=HookContext.from_callable(
                before=self._on_epoch_begin, after=self._on_epoch_end
            ),
        )

    def _estimate_data_stats(
        self,
        accelerator: Accelerator,
        dataloader: Iterable | None,
    ) -> None:
        """Estimates data-related statistics needed for monitoring.

        This method infers essential data statistics such as the batch size per
        process, total batch size across all processes, and the number of steps
        per epoch. These statistics are crucial for accurate logging of
        training speed and estimating the remaining training time.

        Args:
            accelerator (Accelerator): The `Accelerator` instance managing
                distributed training and hardware acceleration.
            dataloader (Iterable | None): The data loader used
                in the training loop.

        Raises:
            ValueError: If the batch size cannot be inferred from the
                dataloader and was not provided during initialization.

        Notes:
            - **Batch Size per Process**:
                - If `self.batch_size` is not provided during initialization,
                it attempts to infer it from `dataloader.batch_size`.
                - Raises a `ValueError` if the batch size cannot be inferred.
            - **Total Batch Size**:
                - Calculated as `self.batch_size * accelerator.num_processes`.
                - Represents the total number of samples processed in parallel
                across all devices.
            - **Steps per Epoch**:
                - If `self.steps_per_epoch` is not provided, it attempts to
                infer it from `len(dataloader)` if the dataloader is a
                finite iterable.
                - If the dataloader does not have a length (e.g., it is an
                infinite iterator), `steps_per_epoch` remains `None`, and
                epoch-based estimations might not be possible.
        """
        if self._data_stats_estimated:
            return

        if self.batch_size is not None:
            self.total_batch_size = self.batch_size * accelerator.num_processes
        else:
            if isinstance(dataloader, DataLoaderShard):
                self.total_batch_size = dataloader.total_batch_size
                self.batch_size = int(
                    dataloader.total_batch_size / accelerator.num_processes
                )
            elif hasattr(dataloader, "batch_size"):
                self.batch_size = dataloader.batch_size  # type: ignore
                self.total_batch_size = (
                    self.batch_size * accelerator.num_processes
                )
            else:
                raise ValueError(
                    "Cannot infer batch size from dataloader. Please provide "
                    "the batch size when initializing StatsMonitor."
                )

        if self.batch_size is None:
            raise ValueError(
                "cannot estimate batch_size from dataloader, please provide it"
            )

        if self.steps_per_epoch is None:
            try:
                self.steps_per_epoch = len(dataloader)  # type: ignore
            except TypeError:
                if accelerator.is_main_process:
                    logger.warning(
                        "Cannot estimate 'steps_per_epoch' before the first "
                        "epoch is completed when 'max_epoch' is specified. "
                        "As a result, the estimation of remaining training "
                        "time will not be possible until after the first "
                        "epoch. Please ensure that 'steps_per_epoch' is "
                        "provided or the dataloader implements '__len__'."
                    )

        self._data_stats_estimated = True

    def _estimate_remaining_time(
        self,
        avg_step_time: float,
        current_step: int,
        current_epoch: int,
        start_step: int,
        start_epoch: int,
        max_step: Optional[int],
        max_epoch: Optional[int],
        steps_per_epoch: Optional[int],
    ) -> Optional[float]:
        """Estimates the remaining time based on average step time.

        Args:
            avg_step_time (float): The average time per step, calculated from
                a smoothing window.
            current_step (int): The current global step in the
                training loop.
            current_epoch (int): The current epoch in the training loop.
            start_step (int): The starting global step in the training loop.
            start_epoch (int): The starting epoch in the training loop.
            max_step (Optional[int]): The maximum number of global
                steps in the training loop.
            max_epoch (Optional[int]): The maximum number of epochs
                in the training loop.
            steps_per_epoch (Optional[int]): The number of steps per
                epoch, if known.

        Returns:
            Optional[float]: Estimated remaining time in seconds, or None
            if estimation isn't possible.

        Raises:
            ValueError: If both `max_step` and `max_epoch` are None.
        """
        if max_step is None and max_epoch is None:
            raise ValueError(
                "At least one of `max_step` or `max_epoch` must be specified."
            )

        # Cannot estimate without steps_per_epoch if using max_epoch
        if max_epoch is not None and steps_per_epoch is None:
            return None

        total_steps = (
            float("inf") if max_step is None else max_step - start_step
        )

        if max_epoch is not None:
            total_steps = min(
                steps_per_epoch * (max_epoch - start_epoch) - start_step,  # type: ignore
                total_steps,
            )

        remain_steps = total_steps - current_step - 1
        if remain_steps <= 0:
            return 0.0

        estimated_time = remain_steps * avg_step_time
        return estimated_time

    def _on_loop_begin(self, args: PipelineHookArgs) -> None:
        """Initializes timing and total batch size at the start of training.

        Args:
            args (PipelineHookArgs): Hook arguments including accelerator
            and dataloader.
        """
        current_time = time.time()
        self._start_time = current_time
        self._estimate_data_stats(args.accelerator, args.dataloader)
        self._last_step_end_time = time.time()

    def _on_batch_begin(self, args: PipelineHookArgs) -> None:
        num_samples = _num_samples_in(args.batch)
        if num_samples is None:
            # Falling back keeps every process contributing a number to
            # the reduction below, so no rank can drop out of it.
            num_samples = self.batch_size or 0
        self._pending_sample_count += num_samples

    @staticmethod
    def _unwinding() -> bool:
        """True while an exception is propagating through the hook.

        ``after`` hooks run from a ``finally``
        (robo_orchard_core/utils/hook.py:501), so a rank that raises --
        an OOM, say, which per-dataset batch sizes make more likely to
        hit one rank and not the others -- also runs the end-of-step and
        end-of-epoch callbacks on its way out. Taking a collective there
        is a collective no other rank issues: the job stops on the NCCL
        timeout with the real traceback buried, rather than dying on the
        spot with it in hand. A missed log line is the better trade.
        """
        return sys.exc_info()[0] is not None

    @staticmethod
    def _sum_across_processes(accelerator: Accelerator, value: float) -> float:
        """Sum a per-process value, if there are other processes to ask."""
        if not torch.distributed.is_available():
            return value
        if not torch.distributed.is_initialized():
            return value
        total = torch.tensor(
            value, dtype=torch.float64, device=accelerator.device
        )
        return accelerator.reduce(total, reduction="sum").item()

    def _on_step_end(self, args: PipelineHookArgs) -> None:
        """Callback when step ends.

        Logs the training speed and estimated remaining time at the end of
        each step.

        Args:
            args (PipelineHookArgs): Hook arguments including current step
                and epoch information.
        """
        if self._unwinding():
            return

        assert (
            self._start_time is not None and self.total_batch_size is not None
        ), "Please call `on_loop_begin` first."

        current_step_end_time = time.time()
        step_duration = current_step_end_time - self._last_step_end_time
        self._last_step_end_time = current_step_end_time
        self._step_times.append(step_duration)
        self._step_sample_counts.append(self._pending_sample_count)
        self._epoch_sample_count += self._pending_sample_count
        self._pending_sample_count = 0

        if (
            self.step_log_freq <= 0
            or (args.global_step_id + 1) % self.step_log_freq != 0
        ):
            return

        # Every process reaches this on the same step, so the collective
        # below is safe. It runs once per logging window, not per step.
        window_samples = self._sum_across_processes(
            args.accelerator, sum(self._step_sample_counts)
        )

        # only log in the main process
        if not args.accelerator.is_main_process:
            return

        # logging training speed and estimated remaining time
        avg_step_time = sum(self._step_times) / len(self._step_times)
        speed = window_samples / sum(self._step_times)

        remaining_time = self._estimate_remaining_time(
            avg_step_time=avg_step_time,
            current_step=args.global_step_id,
            current_epoch=args.epoch_id,
            start_step=args.start_step,
            start_epoch=args.start_epoch,
            max_step=args.max_step,
            max_epoch=args.max_epoch,
            steps_per_epoch=self.steps_per_epoch,
        )

        if remaining_time is not None:
            remaining_time_str = str(
                datetime.timedelta(seconds=int(remaining_time))
            )
        else:
            remaining_time_str = "N/A"

        # reset states
        self._last_step_id = args.global_step_id
        self._step_start_time = time.time()

        msg = f"Epoch[{args.epoch_id}] Step[{args.step_id}] GlobalStep[{args.global_step_id}] "  # noqa: E501
        msg += f"Training Speed: {speed:.2f} samples/sec across all devices.\t"
        msg += f"Average Step Time: {avg_step_time:.2f} sec.\t"
        msg += f"Estimated Remaining Time: {remaining_time_str}.\t"

        if args.optimizer is not None:
            for idx, param in enumerate(args.optimizer.param_groups):
                msg += "Learning Rate Group {}: {:.5e}.\t".format(
                    idx, param["lr"]
                )
                args.accelerator.log(
                    {f"LR/group{idx}": param["lr"]},
                    step=args.global_step_id,
                )

        logger.info(msg)

    def _on_epoch_begin(self, args: PipelineHookArgs) -> None:
        if self._epoch_start_time is None:
            self._epoch_start_time = time.time()
            self._last_epoch_id = args.epoch_id
            self._epoch_start_step_id = args.global_step_id

    def _on_epoch_end(self, args: PipelineHookArgs) -> None:
        """Logs the average epoch time and resets the epoch start time.

        Args:
            args (PipelineHookArgs): Hook arguments including current epoch
            information.
        """
        if self._unwinding():
            return

        assert self._start_time is not None, (
            "Please call `on_loop_begin` first."
        )
        assert (
            self._epoch_start_time is not None
            and self.total_batch_size is not None
        ), "Please call `on_epoch_begin` first."

        should_log = (
            self.epoch_log_freq > 0
            and (args.epoch_id + 1) % self.epoch_log_freq == 0
        )
        if should_log:
            # Collective, so it has to run on every process -- the
            # main-process gate is below it. The counter resets in step
            # with `_epoch_start_time`, which the log branch also resets.
            epoch_samples = self._sum_across_processes(
                args.accelerator, self._epoch_sample_count
            )
            self._epoch_sample_count = 0

        # only log in the main process
        if not args.accelerator.is_main_process:
            return

        # estimate steps_per_epoch from last epoch
        if self.steps_per_epoch is None:
            self.steps_per_epoch = args.start_step + args.step_id + 1

        if should_log:
            epoch_duration = time.time() - self._epoch_start_time
            elapsed_epochs = args.epoch_id - self._last_epoch_id + 1
            avg_epoch_time = epoch_duration / elapsed_epochs
            elapsed_steps = args.global_step_id - self._epoch_start_step_id

            if elapsed_steps > 0:
                avg_step_time = epoch_duration / elapsed_steps
                avg_step_time_str = f"{avg_step_time:.2f} sec."
                speed_str = f"{epoch_samples / epoch_duration:.2f}"
            else:
                avg_step_time = None
                avg_step_time_str = "N/A"
                speed_str = "N/A"

            if len(self._step_times) > 0:
                smooth_avg_step_time = sum(self._step_times) / len(
                    self._step_times
                )
                remaining_time = self._estimate_remaining_time(
                    avg_step_time=smooth_avg_step_time,
                    current_step=args.global_step_id - 1,
                    current_epoch=args.epoch_id,
                    start_step=args.start_step,
                    start_epoch=args.start_epoch,
                    max_step=args.max_step,
                    max_epoch=args.max_epoch,
                    steps_per_epoch=self.steps_per_epoch,
                )
            else:
                remaining_time = None

            if remaining_time is not None:
                remaining_time_str = str(
                    datetime.timedelta(seconds=int(remaining_time))
                )
            else:
                remaining_time_str = "N/A"

            # reset states for next epoch log
            self._epoch_start_time = time.time()
            self._last_epoch_id = args.epoch_id
            self._epoch_start_step_id = args.global_step_id

            msg = f"Epoch[{args.epoch_id}] completed. "
            msg += f"Epoch Time: {epoch_duration:.2f} sec.\t"
            msg += f"Average Training Speed: {speed_str} samples/sec across all devices.\t"  # noqa: E501
            msg += f"Average Epoch Time: {avg_epoch_time:.2f} sec.\t"
            msg += f"Average Step Time: {avg_step_time_str}\t"
            msg += f"Estimated Remaining Time: {remaining_time_str}.\t"
            if args.optimizer is not None:
                for idx, param in enumerate(args.optimizer.param_groups):
                    msg += "Learning Rate Group {}: {:.5e}.\t".format(
                        idx, param["lr"]
                    )
            logger.info(msg)


class StatsMonitorConfig(PipelineHooksConfig[StatsMonitor]):
    """Configuration class for StatsMonitor."""

    class_type: type[StatsMonitor] = StatsMonitor

    batch_size: Optional[int] = None
    """The batch size per process, used only as a fallback when a batch's
    sample count cannot be read. If None, it attempts to be inferred
    from the dataloader."""

    steps_per_epoch: Optional[int] = None
    """The number of steps per epoch. If None, it attempts to be inferred
    from the dataloader."""

    step_log_freq: int = 512
    """Frequency to log stats at the step level. Logs are output every
    `step_log_freq` steps."""

    epoch_log_freq: int = 1
    """Frequency to log stats at the epoch level. Logs are output every
    `epoch_log_freq` epochs."""

    window_size: int = 128
    """The size of the sliding window used to smooth the step time
    calculation, making the remaining time estimate more stable."""
