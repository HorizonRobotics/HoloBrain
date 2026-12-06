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


import torch

try:
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration
except ImportError as exc:
    Qwen3_5ForConditionalGeneration = Qwen3_5Config = None
    _QWEN3_5_IMPORT_ERROR = exc
else:
    _QWEN3_5_IMPORT_ERROR = None

from holobrain.models.mixin import ClassType_co
from holobrain.models.structure import (
    HoloBrain_Qwen2_5_VL,
    HoloBrain_Qwen2_5_VLConfig,
)

__all__ = [
    "HoloBrain_Qwen3_5_VL",
    "HoloBrain_Qwen3_5_VLConfig",
]


class HoloBrain_Qwen3_5_VL(HoloBrain_Qwen2_5_VL):  # noqa: N801
    cfg: "HoloBrain_Qwen3_5_VLConfig"

    def __init__(self, cfg: "HoloBrain_Qwen3_5_VLConfig"):
        self._ensure_qwen3_5_available()
        super().__init__(cfg)

    @staticmethod
    def _ensure_qwen3_5_available():
        if Qwen3_5ForConditionalGeneration is None or Qwen3_5Config is None:
            raise ImportError(
                "Building `HoloBrain_Qwen3_5_VL` requires a transformers "
                "installation with Qwen3.5 support and a compatible PyTorch "
                "version."
            ) from _QWEN3_5_IMPORT_ERROR

    def _build_vlm(self, vlm_pretrain: str):
        self._ensure_qwen3_5_available()
        if self.cfg.load_vlm_checkpoint:
            return Qwen3_5ForConditionalGeneration.from_pretrained(
                vlm_pretrain,
                dtype=torch.bfloat16,
                attn_implementation="flash_attention_2",
            )

        config = Qwen3_5Config.from_pretrained(vlm_pretrain)
        return Qwen3_5ForConditionalGeneration._from_config(
            config,
            attn_implementation="flash_attention_2",
            dtype=torch.bfloat16,
        )

    def _normalize_vlm_model_attrs(self):
        # Keep Qwen3.5 module registration matching the upstream model.
        pass

    def _configure_vlm_after_layer_selection(self, language_model):
        if not self.cfg.freeze_vlm:
            language_model.norm.requires_grad_(False)
            if len(language_model.layers) > 0:
                language_model.layers[-1].requires_grad_(False)


class HoloBrain_Qwen3_5_VLConfig(  # noqa: N801
    HoloBrain_Qwen2_5_VLConfig
):
    class_type: ClassType_co[HoloBrain_Qwen3_5_VL] = HoloBrain_Qwen3_5_VL
