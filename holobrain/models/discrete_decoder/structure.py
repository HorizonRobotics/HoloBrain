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

"""HoloBrain model wrappers around the discrete decoder.

Reuses the HoloBrain parents -- Qwen2.5-VL and Qwen3.5-VL -- for VLM
encoding, depth fusion and the deploy contract, and swaps the
diffusion action decoder for the discrete one. The VLM variants
share that swap through :class:`DiscreteDecoderMixin`; the module-level
helper carries the behaviour both use.
"""

import logging

from holobrain.models.mixin import ClassType_co
from holobrain.models.structure import (
    HoloBrain_Qwen2_5_VL,
    HoloBrain_Qwen2_5_VLConfig,
)
from holobrain.models.structure_qwen3_5 import (
    HoloBrain_Qwen3_5_VL,
    HoloBrain_Qwen3_5_VLConfig,
)

__all__ = [
    "DiscreteDecoderMixin",
    "HoloBrain_Discrete_Qwen2_5_VL",
    "HoloBrain_Discrete_Qwen2_5_VLConfig",
    "HoloBrain_Discrete_Qwen3_5_VL",
    "HoloBrain_Discrete_Qwen3_5_VLConfig",
    "settle_tokenizer_load",
]

logger = logging.getLogger(__name__)


def settle_tokenizer_load(model) -> None:
    """Record in the saved config that the tokenizer needs no second load.

    The tokenizer's weights are always saved with the policy, so a
    reload takes them from the state dict. This clears the decoder's
    ``load_tokenizer_separately`` to say so, while keeping
    ``tokenizer_checkpoint`` as the record of which stage-1 checkpoint
    the weights came from.

    ``base_cfg`` is typed when the config module built it and a plain
    dict when an exported ``model.config.json`` was reloaded, so the
    flag is written through whichever container holds it.

    Lives at the wrapper: the saved ``model.config.json`` is written
    from the wrapper's config, which ``build()`` deep-copies into the
    decoder -- the decoder never sees the container that serialization
    reads.

    Call after the parent ``__init__`` has built and loaded the
    decoder.
    """
    base_cfg = model.cfg.decoder.get("base_cfg")
    if base_cfg is None:
        return
    if isinstance(base_cfg, dict):
        base_cfg["load_tokenizer_separately"] = False
    else:
        base_cfg.load_tokenizer_separately = False


class DiscreteDecoderMixin:
    """The discrete-decoder behaviour shared by every VLM variant.

    A variant combines this mixin with its HoloBrain parent, listing
    the mixin first so its methods take precedence. The parent's
    ``__init__`` runs through ``super()`` and builds the VLM the
    parent's own hooks select; the predictor's tokenizer-loading rule
    is applied on top.

    Training loss flows through the parent's own ``loss``, which
    resolves the batch's task branches and merges the decoder's terms.

    The attributes this mixin reads -- ``cfg.decoder`` and
    ``cfg.decoder['base_cfg']`` -- are what every variant config and
    parent provide.
    """

    def __init__(self, cfg):
        super().__init__(cfg)
        settle_tokenizer_load(self)

    def load_state_dict(self, state_dict, strict=True, **kwargs):
        base_cfg = self.cfg.decoder.get("base_cfg")
        if base_cfg is not None and getattr(
            base_cfg, "load_tokenizer_separately", False
        ):
            logger.warning(
                "load_tokenizer_separately=True with a policy state "
                "dict: the tokenizer was built from "
                f"{base_cfg.tokenizer_checkpoint!r}; the policy state "
                "dict also carries tokenizer weights, and those "
                "replace the separately loaded ones."
            )
        return super().load_state_dict(state_dict, strict=strict, **kwargs)


class HoloBrain_Discrete_Qwen2_5_VL(  # noqa: N801
    DiscreteDecoderMixin, HoloBrain_Qwen2_5_VL
):
    """HoloBrain with a discrete-decoder decoder, on Qwen2.5-VL."""

    cfg: "HoloBrain_Discrete_Qwen2_5_VLConfig"


class HoloBrain_Discrete_Qwen2_5_VLConfig(HoloBrain_Qwen2_5_VLConfig):  # noqa: N801
    """Config for :class:`HoloBrain_Discrete_Qwen2_5_VL`."""

    class_type: ClassType_co[HoloBrain_Discrete_Qwen2_5_VL] = (
        HoloBrain_Discrete_Qwen2_5_VL
    )


class HoloBrain_Discrete_Qwen3_5_VL(  # noqa: N801
    DiscreteDecoderMixin, HoloBrain_Qwen3_5_VL
):
    """HoloBrain with a discrete-decoder decoder, on Qwen3.5-VL.

    The VLM swap comes from the parent's hooks; every stage-2
    behaviour is the mixin's.
    """

    cfg: "HoloBrain_Discrete_Qwen3_5_VLConfig"


class HoloBrain_Discrete_Qwen3_5_VLConfig(  # noqa: N801
    HoloBrain_Qwen3_5_VLConfig
):
    """Config for :class:`HoloBrain_Discrete_Qwen3_5_VL`."""

    class_type: ClassType_co[HoloBrain_Discrete_Qwen3_5_VL] = (
        HoloBrain_Discrete_Qwen3_5_VL
    )
