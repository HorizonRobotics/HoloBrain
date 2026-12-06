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
import shutil

from holobrain.models import HoloBrainProcessor
from holobrain.models.mixin import ModelMixin
from holobrain.models.pipeline import (
    HoloBrainInferencePipeline,
    HoloBrainInferencePipelineCfg,
)
from holobrain.utils import log_basic_config
from holobrain.utils.holobrain_utils import (
    load_checkpoint,
    load_config,
    parse_kwargs,
    resolve_config,
)

logger = logging.getLogger(__file__)


def main(args):
    os.makedirs(args.workspace, exist_ok=True)
    shutil.copytree(
        "configs",
        os.path.join(args.workspace, "configs"),
        dirs_exist_ok=True,
    )

    config = load_config(os.path.abspath(args.config))
    build_model = config.build_model
    build_processors = config.build_processors
    config = resolve_config(
        config,
        model_version=args.model_version,
        kwargs=parse_kwargs(args.kwargs),
    )
    logger.info("\n" + json.dumps(config, indent=4))

    required_datasets = args.dataset_names
    if required_datasets is not None:
        required_datasets = required_datasets.split(",")

    # export data processors and reload test
    processors = build_processors(config)
    for dataset_name, processor in processors.items():
        if (
            required_datasets is not None
            and dataset_name not in required_datasets
        ):
            continue
        processor_name = f"{dataset_name}_processor.json"
        processor.save(args.workspace, processor_name)
        logger.info(f"Export {processor_name} successfully.")
        processors[dataset_name] = HoloBrainProcessor.load(
            args.workspace, processor_name
        )
        logger.info(f"Reload {processor_name} successfully.")

    # # export model and reload test
    model = build_model(config)
    if config.get("checkpoint") is None:
        logger.warning(
            "No checkpoint configured -- exporting randomly initialized "
            'weights. Pass --kwargs \'{"checkpoint": "..."}\' to export '
            "trained weights."
        )
    load_checkpoint(
        model,
        config.get("checkpoint"),
        force_download=True,
        cache_prefix="_export_",
    )
    model_path = os.path.join(args.workspace, "model")
    model.save_model(model_path, required_empty=False)
    logger.info("Export model successfully.")
    if args.reload_test:
        _model = ModelMixin.load_model(model_path, load_impl="native")
        logger.info("Reload model successfully.")

    # export inference.config.json for each dataset's pipeline
    for dataset_name, processor in processors.items():
        if (
            required_datasets is not None
            and dataset_name not in required_datasets
        ):
            continue
        inference_cfg = HoloBrainInferencePipelineCfg(
            class_type=HoloBrainInferencePipeline,
            model_cfg=None,
            processor=processor.cfg,
        )
        pipeline = HoloBrainInferencePipeline(inference_cfg, model)
        pipeline.save_pipeline(
            model_path,
            inference_prefix=f"{dataset_name}_inference",
            required_empty=False,
            save_model=False,
        )
        logger.info(f"Export {dataset_name} inference pipeline successfully.")

        if args.reload_test:
            HoloBrainInferencePipeline.load_pipeline(
                model_path,
                inference_prefix=f"{dataset_name}_inference",
                load_impl="native",
            )
            logger.info(
                f"Reload {dataset_name} inference pipeline successfully."
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str)
    parser.add_argument("--workspace", type=str, default="./workspace")
    parser.add_argument("--reload_test", action="store_true")
    parser.add_argument("--dataset_names", type=str, default=None)
    parser.add_argument("--kwargs", type=str, default=None)
    parser.add_argument(
        "--model_version",
        type=str,
        default=None,
        help="Name from the config's MODEL_VERSIONS. Must match the "
        "version the checkpoint was trained with, or the exported model "
        "architecture will not match the weights.",
    )
    args = parser.parse_args()
    log_basic_config(
        format="%(asctime)s %(levelname)s %(filename)s:%(lineno)d | %(message)s",  # noqa: E501
        level=logging.INFO,
    )

    logger.info(f"Export to workspace dir {args.workspace}")
    main(args)
