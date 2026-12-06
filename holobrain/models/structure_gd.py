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

import os

from holobrain.models.bip3d.bert import BertModel
from holobrain.models.bip3d.structure import BIP3D, BIP3DConfig
from holobrain.models.mixin import ModelMixin
from holobrain.models.resources import (
    export_pretrained_directory,
    pretrained_export_path,
    pretrained_source,
)


class HoloBrainGD(BIP3D):
    """HoloBrain GD with portable BERT resources on explicit export."""

    def __init__(self, cfg: BIP3DConfig):
        original_cfg = cfg
        cfg = cfg.model_copy(deep=True)
        if isinstance(cfg.text_encoder, dict) and "name" in cfg.text_encoder:
            cfg.text_encoder["name"] = pretrained_source(
                cfg.text_encoder["name"]
            )
        super().__init__(cfg)
        self.cfg = original_cfg

    def save_model(
        self, directory: str, model_prefix: str = "model", **kwargs
    ):
        if kwargs.get("accelerator") is not None:
            model_prefix = "model"
        ModelMixin.save_model(self, directory, model_prefix, **kwargs)
        cfg = self.cfg.model_copy(deep=True)
        if isinstance(self.text_encoder, BertModel):
            reference = pretrained_export_path(
                self.text_encoder.name, model_prefix
            )
            with export_pretrained_directory(directory, reference) as target:
                self.text_encoder.tokenizer.save_pretrained(target)
                self.text_encoder.language_backbone[0].model.save_pretrained(
                    target, safe_serialization=False
                )
            cfg.text_encoder["name"] = reference
        if callable(getattr(self.decoder, "save_metadata", None)):
            self.decoder.save_metadata(directory, model_prefix)
        with open(
            os.path.join(directory, f"{model_prefix}.config.json"), "w"
        ) as f:
            f.write(cfg.model_dump_json(indent=4))
