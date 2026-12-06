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

import logging
import os
from inspect import signature
from typing import Any, Iterable, Literal, Mapping, Optional

import deprecated
import torch
from accelerate import Accelerator
from torch.utils.data import DataLoader

from holobrain.dataset.dataset_wrapper import SAMPLE_INDEX_KEY
from holobrain.metrics.base import MetricDict
from holobrain.pipeline.batch_processor.mixin import BatchProcessorMixin
from holobrain.pipeline.hook_based_trainer import (
    GradientClippingHookConfig as GradClipConfig,
    HookBasedTrainer,
    PipelineHookOrConfigType,
    ResumeCheckpointConfig,
)
from holobrain.pipeline.hooks.mixin import (
    PipelineHooks,
)

__all__ = ["SimpleTrainer"]


logger = logging.getLogger(__name__)


@deprecated.deprecated(
    reason="This class is deprecated. Use `HookBasedTrainer` instead.",
    version="0.2.0",
)
class SimpleTrainer(HookBasedTrainer):
    """A base trainer class that extends SimpleTrainer for training models.

    This trainer integrates with the `Accelerate` library for distributed
    training, supports custom batch processors, and provides hooks for
    monitoring and extending the training process.

    Args:
        model (torch.nn.Module): The model to be trained.
        accelerator (Accelerator): The `Accelerator` instance managing
            distributed training.
        batch_processor (BatchProcessorMixin): A processor that
            defines how to handle each batch during training.
        dataloader (Optional[DataLoader]): The data loader for feeding batches
            to the model.
        optimizer (Optional[torch.optim.Optimizer]): The optimizer used
            for training.
        lr_scheduler (Optional[torch.optim.lr_scheduler.LRScheduler]):
            The learning rate scheduler.
        lr_scheduler_step_at (str): Whether the learning rate scheduler
            steps at "epoch" or "step".
        max_step (Optional[int]): The maximum number of steps to train.
        max_epoch (Optional[int]): The maximum number of epochs to train.
        val_dataloader (Optional[DataLoader | Mapping[str, DataLoader]]): The
            data loader for validation. Heterogeneous validation datasets
            cannot share a batch, so a mapping of dataset name to data loader
            evaluates each one separately.
        metric (Optional[Any | Mapping[str, Any]]): The metric used for
            evaluation, with update, compute and reset functions. When
            `val_dataloader` is a mapping, this must be a mapping with the
            same keys, so that each dataset reports its own metric and
            datasets may use different metric classes.
        resume_from (Optional[str]): The path or URL to resume training from.
        resume_share_dir (Optional[str]): The directory to save resume files.
        grad_clip_mode (Optional[str]): The mode for gradient clipping
            ("value" or "norm").
        grad_clip_value (Optional[float]): The value for gradient clipping.
        grad_max_norm (Optional[float]): The maximum norm for gradient
            clipping.
        grad_norm_type (int): The type of norm used for gradient clipping.

    Validation data and metrics are used only by `eval()`. To evaluate
    during training, supply a `ValidationHookConfig` through `hooks`.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        accelerator: Accelerator,
        batch_processor: BatchProcessorMixin,
        dataloader: DataLoader | Iterable,
        optimizer: torch.optim.Optimizer,
        lr_scheduler: torch.optim.lr_scheduler.LRScheduler,
        lr_scheduler_step_at: Literal["step"] = "step",
        max_step: Optional[int] = None,
        max_epoch: Optional[int] = None,
        val_dataloader: Optional[
            DataLoader | Iterable | Mapping[str, DataLoader | Iterable]
        ] = None,
        metric: Any = None,
        resume_from: Optional[str] = None,
        resume_share_dir: Optional[str] = None,
        grad_clip_mode: Optional[Literal["value", "norm"]] = None,
        grad_clip_value: Optional[float] = None,
        grad_max_norm: Optional[float] = None,
        grad_norm_type: int = 2,
        hooks: PipelineHookOrConfigType
        | Iterable[PipelineHookOrConfigType]
        | None = None,
    ):
        # make sure that lr_scheduler_step_at is always "step" or "epoch"
        assert lr_scheduler_step_at in [
            "step",
        ], "lr_scheduler_step_at is deprecated. It should always be 'step'."

        # convert resume parameters to ResumeCheckpointConfig
        if resume_from is not None:
            resume_cfg = ResumeCheckpointConfig(
                resume_from=resume_from,
                cache_dir=resume_share_dir
                if resume_share_dir
                else os.path.expanduser("~/.tmp/resume_from"),
            )
        else:
            resume_cfg = None

        # convert grad_clip parameters to GradClipConfig
        if grad_clip_mode is not None:
            grad_clip_cfg = GradClipConfig(
                clip_mode=grad_clip_mode,
                clip_value=grad_clip_value,
                max_norm=grad_max_norm,
                norm_type=grad_norm_type,
            )
        else:
            grad_clip_cfg = None

        # Normalize validation data for standalone eval().
        if val_dataloader is None:
            val_dataloaders, metrics = {}, {}
        elif isinstance(val_dataloader, Mapping):
            val_dataloaders = dict(val_dataloader)
            metrics = dict(metric)
            if val_dataloaders.keys() != metrics.keys():
                raise ValueError(
                    "Every validation dataloader needs its own metric: "
                    f"{sorted(val_dataloaders)} != {sorted(metrics)}"
                )
        else:
            val_dataloaders = {"validation": val_dataloader}
            metrics = {"validation": metric}

        super().__init__(
            model=model,
            accelerator=accelerator,
            batch_processor=batch_processor,
            dataloader=dataloader,
            optimizer=optimizer,
            lr_scheduler=lr_scheduler,
            max_step=max_step,
            max_epoch=max_epoch,
            hooks=PipelineHooks.from_hooks(hooks),
            resume_from=resume_cfg,
            grad_clip=grad_clip_cfg,
        )
        # only val_dataloader and metric are required for this class,
        # as the rest of the parameters are used by the parent class!

        # Prepared after super().__init__, which prepares the training
        # dataloader: accelerate tracks dataloaders positionally and restores
        # sampler state by index.
        self.val_dataloaders = {
            name: self._prepare_val_dataloader(accelerator, loader)
            for name, loader in val_dataloaders.items()
        }
        self.metrics = metrics

        # self.resume(resume_from)

    @staticmethod
    def _prepare_val_dataloader(
        accelerator: Accelerator, dataloader: DataLoader | Iterable
    ):
        """Prepares one validation dataloader, with even shards.

        A validation dataset can be small enough to yield fewer batches
        than there are ranks. Under `even_batches=False` the trailing
        ranks then get an empty shard, which accelerate cannot iterate:
        `DataLoaderShard.__iter__` yields before binding its first batch
        and dies with `UnboundLocalError`. Evening the shards out pads
        them by repeating samples from the start of the dataset instead,
        so a metric over a dataset that short counts those samples more
        than once.
        """
        even_batches = accelerator.even_batches
        # accelerate refuses to even out a batch sampler that reports no
        # batch size, so those stay as the caller configured them.
        batch_sampler = getattr(dataloader, "batch_sampler", None)
        if getattr(batch_sampler, "batch_size", None) is not None:
            accelerator.even_batches = True
        try:
            return accelerator.prepare(dataloader)
        finally:
            accelerator.even_batches = even_batches

    @torch.no_grad()
    def eval(self) -> dict[str, Any]:
        """Evaluates the model on every validation dataset.

        Each dataset is evaluated on its own, so heterogeneous datasets
        neither share a batch nor share a metric.

        Returns:
            dict[str, Any]: What each dataset's metric computed, keyed by
                dataset name.
        """
        assert self.val_dataloaders, "val_dataloader should not be None"
        training = self.model.training
        self.model.eval()
        torch.cuda.empty_cache()
        results = {}
        # Every rank walks the datasets in the same order: compute() is a
        # collective, so a rank out of step would hang the others.
        for name, val_dataloader in self.val_dataloaders.items():
            metric = self.metrics[name]
            if self.accelerator.is_main_process:
                logger.info("\n" + "=" * 50 + f"BEGIN EVAL: {name}" + "=" * 50)
            visualize = getattr(metric, "visualizations", None)
            image_trackers = (
                [
                    tracker
                    for tracker in self.accelerator.trackers
                    if tracker.name == "tensorboard"
                ]
                if self.accelerator.is_main_process
                else []
            )
            for val_step_id, batch in enumerate(val_dataloader):
                # Kept away from the model, which was never configured to
                # expect it, and handed back for the metric to tell the
                # repeats an even shard pads with from real samples.
                sample_index = (
                    batch.pop(SAMPLE_INDEX_KEY, None)
                    if isinstance(batch, dict)
                    else None
                )
                model_outputs = self.model(batch)
                if sample_index is not None:
                    batch[SAMPLE_INDEX_KEY] = sample_index
                metric.update(batch, model_outputs)
                if visualize is not None and image_trackers:
                    images = visualize(batch)
                    for tracker in image_trackers:
                        tracker.log_images(
                            {
                                f"{name}_{metric.metric_type}/{key}": value
                                for key, value in images.items()
                            },
                            step=self.trainer_progress_state.global_step_id,
                            dataformats="NHWC",
                        )
                if (
                    val_step_id + 1
                ) % 10 == 0 and self.accelerator.is_main_process:
                    logger.info(f"eval {name}: {val_step_id + 1}")
            self.accelerator.wait_for_everyone()
            if "accelerator" in signature(metric.compute).parameters:
                results[name] = metric.compute(accelerator=self.accelerator)
            else:
                results[name] = metric.compute()
            self.accelerator.wait_for_everyone()
            self._track(name, metric, results[name])
            metric.reset()
        torch.cuda.empty_cache()
        self.model.train(training)
        return results

    def _track(self, name: str, metric: Any, result: Any) -> None:
        """Log one dataset's metrics under its configured type.

        Dataset metrics carry ``metric_type`` from their validation spec, so
        tags start with ``<dataset>_<metric_type>``. Only the outermost
        MetricDict members extend that prefix; nested members contribute their
        own ``tracked_metrics`` projection without rewriting its keys. A
        standalone metric is treated as one empty-name member. Scalar
        members are logged under the prefix itself.
        """
        if not isinstance(result, dict):
            return

        root_is_dict = isinstance(metric, MetricDict)
        members = metric.items() if root_is_dict else (("", metric),)
        tracked = {}
        for member_name, member in members:
            values = result[member_name] if root_is_dict else result
            if values is None:
                continue
            select = getattr(member, "tracked_metrics", None)
            if select is not None:
                values = select(values)
            if values is None:
                continue

            prefix = f"{name}_{metric.metric_type}"
            if member_name:
                prefix = f"{prefix}_{member_name}"
            if isinstance(values, Mapping):
                for key, value in values.items():
                    tracked[f"{prefix}/{key}"] = value
            else:
                tracked[prefix] = values

        self.accelerator.log(
            tracked,
            step=self.trainer_progress_state.global_step_id,
        )
