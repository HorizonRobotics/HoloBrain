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

import argparse
import json
import logging
import os
import weakref
from multiprocessing import set_start_method

import torch
from accelerate import Accelerator
from accelerate.state import AcceleratorState, is_initialized
from accelerate.utils import (
    DataLoaderConfiguration,
    DistributedDataParallelKwargs,
    ProjectConfiguration,
)
from torch.distributed.elastic.multiprocessing.errors import record

from holobrain.dataset.collates import collate_batch_dict
from holobrain.dataset.dataset_wrapper import (
    DistributedBatchFlagSampler,
    IndexedDataset,
)
from holobrain.distributed.fail_fast import distributed_failure_guard
from holobrain.models.pipeline import (
    HoloBrainInferencePipeline,
    HoloBrainInferencePipelineCfg,
)
from holobrain.pipeline import SimpleTrainer
from holobrain.pipeline.batch_processor import SimpleBatchProcessor
from holobrain.pipeline.hooks import (
    HoloBrainTeacherForcingSchedulerConfig,
    LossMovingAverageTrackerConfig,
    SaveCheckpointConfig,
    StatsMonitorConfig,
    ValidationHookConfig,
)
from holobrain.utils import log_basic_config
from holobrain.utils.holobrain_utils import (
    freeze_startup_heap,
    load_checkpoint,
    load_config,
    parse_kwargs,
    resolve_config,
)

logger = logging.getLogger(__name__)


class _NoBatchSizeForShard:
    """Expose the sampler to Accelerate while allowing its short batches."""

    def __init__(self, sampler):
        self.batch_sampler = sampler
        self.drop_last = sampler.drop_last

    def __iter__(self):
        return iter(self.batch_sampler)

    def __len__(self):
        return len(self.batch_sampler)

    def __getattr__(self, name):
        if name == "batch_size":
            raise AttributeError(name)
        return getattr(self.batch_sampler, name)


def shard_safe(sampler, *, uniform_batch_sizes=True):
    if uniform_batch_sizes and sampler.drop_last:
        return sampler
    return _NoBatchSizeForShard(sampler)


def _load_training_config(args):
    config_module = load_config(os.path.abspath(args.config))
    config = resolve_config(
        config_module,
        model_version=args.model_version,
        pretrain=args.pretrain,
        kwargs=parse_kwargs(args.kwargs),
    )
    return config_module, config


#: Config keys denominated in optimizer steps, rescaled to micro-batches.
#: `step_log_freq` is excluded on purpose: it is an observability knob, and
#: leaving it in micro-batches keeps the log cadence fixed in wall-clock terms.
_OPTIMIZER_STEP_KEYS = (
    "max_step",
    "warmup_step",
    "save_step_freq",
    "teacher_forcing_exponential_final_steps",
)


def rescale_steps_for_accumulation(config: dict, accum: int) -> None:
    """Restate optimizer-step config values in micro-batches, in place.

    The trainer's step counter counts micro-batches and, with
    `step_scheduler_with_optimizer=False`, the LR scheduler advances on every
    one of them, while the optimizer updates only every `accum`. Without this
    the two silently diverge by a factor of `accum`: `max_step` would buy
    `1/accum` as many updates, and warmup would end `accum` times early.
    """
    # Validate before multiplication: True or a float must not become an
    # apparently valid duration when accumulation rescales the config.
    if "teacher_forcing_exponential_final_steps" in config:
        HoloBrainTeacherForcingSchedulerConfig(
            final_steps=config["teacher_forcing_exponential_final_steps"]
        )
    if accum <= 1:
        return
    for key in _OPTIMIZER_STEP_KEYS:
        value = config.get(key)
        if value is None:
            continue
        config[key] = value * accum
        logger.info(
            "gradient_accumulation_steps=%d: %s %d optimizer steps -> "
            "%d micro-batches",
            accum,
            key,
            value,
            config[key],
        )


class MyBatchProcessor(SimpleBatchProcessor):
    def forward(self, model, batch):
        output = model(batch)
        loss = sum([y.mean() for x, y in output.items() if "loss" in x])
        return output, loss


def main(args, accelerator, config_module, config):
    config["eval_output_dir"] = os.path.abspath(args.workspace)
    if accelerator.is_main_process:
        import shutil

        shutil.copytree(
            "configs",
            os.path.join(args.workspace, "configs"),
            dirs_exist_ok=True,
        )

    build_model = config_module.build_model
    build_dataset = config_module.build_training_dataset
    build_optimizer = config_module.build_optimizer
    build_processors = config_module.build_processors
    collate_fn = getattr(config_module, "collate_fn", collate_batch_dict)

    if accelerator.is_main_process:
        logger.info("\n" + json.dumps(config, indent=4))

    # After the log above, so the config as written is on the record too.
    rescale_steps_for_accumulation(
        config, accelerator.gradient_accumulation_steps
    )

    model = build_model(config)

    # export data processors
    if accelerator.is_main_process:
        processors = build_processors(config)
        for dataset_name, processor in processors.items():
            processor.save(args.workspace, f"{dataset_name}_processor.json")
            inference_cfg = HoloBrainInferencePipelineCfg(
                class_type=HoloBrainInferencePipeline,
                model_cfg=None,
                processor=processor.cfg,
            )
            pipeline = HoloBrainInferencePipeline(inference_cfg, model)
            pipeline.save_pipeline(
                args.workspace,
                inference_prefix=f"{dataset_name}_inference",
                required_empty=False,
                save_model=False,
            )

    num_workers = config.get("num_workers", 4)
    if not args.eval_only:
        train_dataset = build_dataset(config)
        pin_memory = config.get("pin_memory", True)
        prefetch_factor = config.get("prefetch_factor", 2)
        dataset_batch_sizes = config.get("dataset_batch_sizes_by_flag")
        # Accelerate must retain batches sized for individual datasets.
        batch_sampler = shard_safe(
            DistributedBatchFlagSampler(
                train_dataset,
                config["batch_size"],
                drop_last=True,
                dataset_sample_weights=config.get(
                    "dataset_sample_weights"
                ),
                dataset_batch_sizes=dataset_batch_sizes,
            ),
            uniform_batch_sizes=not dataset_batch_sizes,
        )
        train_dataloader = torch.utils.data.DataLoader(
            train_dataset,
            num_workers=num_workers,
            pin_memory=pin_memory,
            prefetch_factor=prefetch_factor if num_workers > 0 else None,
            collate_fn=collate_fn,
            persistent_workers=num_workers > 0,
            batch_sampler=batch_sampler,
            # in_order=False,
        )
        optimizer, lr_scheduler = build_optimizer(config, model)
    else:
        train_dataloader = optimizer = lr_scheduler = None

    trainable_param = 0
    non_trainable_param = 0
    for param in model.parameters():
        if param.requires_grad:
            trainable_param += param.numel()
        else:
            non_trainable_param += param.numel()
    total_param = trainable_param + non_trainable_param
    logger.info(
        f"number of parameters: {total_param / 10**6:.2f}M, "
        f"trainable: {trainable_param / 10**6:.2f}M, "
        f"non-trainable: {non_trainable_param / 10**6:.2f}M"
    )

    accelerator.register_save_state_pre_hook(
        model.accelerator_save_state_pre_hook
    )
    load_checkpoint(model, config.get("checkpoint"), accelerator)

    # Off unless asked for: a full pass over the validation sets costs
    # real time, and every run does not need one. `--eval_only` is that
    # request in itself.
    enable_validation = (
        config.get("enable_validation", False) or args.eval_only
    )
    val_datasets = (
        config_module.build_validation_datasets(config)
        if enable_validation
        else None
    )
    if val_datasets:
        # One loader per dataset: heterogeneous datasets differ in joint
        # count and camera set, so a batch cannot straddle two of them.
        # Empty datasets are dropped here, from the specs, so that every
        # rank drops the same ones -- metric.compute() is a collective.
        val_num_workers = config.get("val_num_workers", min(4, num_workers))
        dataset_batch_sizes_by_flag = config.get("dataset_batch_sizes_by_flag")
        val_dataloader = {
            name: torch.utils.data.DataLoader(
                # Tagged with its index so the metric can drop the repeats
                # an even shard pads a short dataset with.
                IndexedDataset(dataset),
                num_workers=val_num_workers,
                shuffle=False,
                pin_memory=False,
                batch_size=(
                    dataset_batch_sizes_by_flag.get(
                        getattr(dataset, "flag", None), config["batch_size"]
                    )
                    if dataset_batch_sizes_by_flag
                    else config["batch_size"]
                ),
                collate_fn=collate_fn,
                # Workers of every validation dataset would otherwise stay
                # alive for the whole run: accelerate keeps each prepared
                # loader referenced.
                persistent_workers=False,
            )
            for name, dataset in val_datasets.items()
            if len(dataset) > 0
        }
        validation_metrics = (
            config_module.build_validation_metrics(config) or {}
        )
        metric = {
            name: metric_i
            for name, metric_i in validation_metrics.items()
            if name in val_dataloader
        }
    else:
        val_dataloader = None
        metric = None

    if accelerator.is_main_process:
        from dataset_factory import dump_resolved_data_paths

        dump_resolved_data_paths(
            os.path.join(args.workspace, "resolved_data_paths.json")
        )

    teacher_forcing_hooks = []
    if not args.eval_only:
        teacher_forcing_scheduler = HoloBrainTeacherForcingSchedulerConfig(
            final_steps=config.get(
                "teacher_forcing_exponential_final_steps", 0
            )
        )
        if teacher_forcing_scheduler.final_steps > 0:
            teacher_forcing_hooks.append(teacher_forcing_scheduler)

    trainer = SimpleTrainer(
        model=model,
        dataloader=train_dataloader,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        accelerator=accelerator,
        grad_clip_mode="norm",
        grad_max_norm=10,
        batch_processor=MyBatchProcessor(need_backward=True),
        max_step=config.get("max_step"),
        lr_scheduler_step_at="step",
        resume_from=config.get("resume_from"),
        resume_share_dir="./resume_from",
        val_dataloader=val_dataloader,
        metric=metric,
    )

    validation_hook = None
    if not args.eval_only and val_dataloader:
        # Use weakref.proxy to avoid circular reference.
        trainer_proxy = weakref.proxy(trainer)

        epoch_eval_freq = config.get("epoch_eval_freq")
        step_eval_freq = config.get("step_eval_freq")
        if step_eval_freq is None and epoch_eval_freq is None:
            step_eval_freq = config.get("save_step_freq")

        validation_hook = ValidationHookConfig(
            eval_callback=lambda _model: trainer_proxy.eval(),
            step_eval_freq=step_eval_freq,
            epoch_eval_freq=epoch_eval_freq,
        )

    # User hooks run after gradient clipping and the optimizer. Keep stats
    # last so its speed and ETA samples observe earlier hooks' work.
    user_hooks = [
        LossMovingAverageTrackerConfig(step_log_freq=config["step_log_freq"]),
        SaveCheckpointConfig(
            save_step_freq=config.get("save_step_freq"),
            save_epoch_freq=config.get("save_epoch_freq"),
        ),
        validation_hook,
        *teacher_forcing_hooks,
        StatsMonitorConfig(
            step_log_freq=config["step_log_freq"],
            # Accelerate's shard may hide batch_size for mixed batch sizes.
            batch_size=config["batch_size"],
        ),
    ]
    for hook_cfg in user_hooks:
        if hook_cfg is not None:
            trainer.hooks += hook_cfg()

    if args.eval_only:
        assert val_dataloader, (
            "The validation dataset must be specified when eval_only=True."
        )
        trainer.eval()
    else:
        with freeze_startup_heap(config.get("freeze_gc_after_init", False)):
            trainer()


@record
def run() -> None:
    """Run training and preserve rank failures in the Elastic error report."""
    with distributed_failure_guard():
        _run()


def _run() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str)
    parser.add_argument("--workspace", type=str, default="./workspace")
    parser.add_argument("--logging_dir", type=str, default=None)
    parser.add_argument("--eval_only", action="store_true")
    parser.add_argument("--kwargs", type=str, default=None)
    parser.add_argument(
        "--model_version",
        type=str,
        default=None,
        help="Name from the config's MODEL_VERSIONS. Defaults to the "
        "config's DEFAULT_MODEL_VERSION.",
    )
    parser.add_argument(
        "--pretrain",
        action="store_true",
        help="Apply the config's PRETRAIN overlay on top of the model "
        "version, overriding it where they collide. Individual keys can "
        "still be overridden with --kwargs.",
    )
    args = parser.parse_args()

    if args.logging_dir is None:
        args.logging_dir = os.path.join(args.workspace, "logs")

    os.makedirs(args.workspace, exist_ok=True)
    os.makedirs(args.logging_dir, exist_ok=True)
    config_module, config = _load_training_config(args)
    accelerator = Accelerator(
        log_with="tensorboard",
        step_scheduler_with_optimizer=False,
        gradient_accumulation_steps=int(
            config.get("gradient_accumulation_steps", 1)
        ),
        project_config=ProjectConfiguration(
            project_dir=args.workspace,
            logging_dir=args.logging_dir,
            automatic_checkpoint_naming=True,
            total_limit=3,
        ),
        dataloader_config=DataLoaderConfiguration(
            use_seedable_sampler=True,
            non_blocking=True,
            # Required when the sampler has no uniform batch size.
            even_batches=False,
        ),
        kwargs_handlers=[
            DistributedDataParallelKwargs(
                find_unused_parameters=config.get(
                    "find_unused_parameters", False
                )
            ),
        ],
    )
    accelerator.init_trackers("tensorboard")
    logger.info(f"Save config to workspace dir {args.workspace}")

    log_basic_config(
        format="%rank %(asctime)s %(levelname)s %(filename)s:%(lineno)d | %(message)s",  # noqa: E501
        level=logging.INFO,
    )
    logger.info(f"if accelerator initialized:{is_initialized()}")
    logger.info(f"accelerator state: {AcceleratorState._shared_state}")
    set_start_method("spawn", force=True)
    main(args, accelerator, config_module, config)


if __name__ == "__main__":
    run()
