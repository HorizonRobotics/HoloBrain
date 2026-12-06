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
from contextlib import contextmanager
from copy import deepcopy
from typing import Optional

import torch
from pydantic import Field
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers import (
    AutoProcessor,
    Qwen2_5_VLConfig,
    Qwen2_5_VLForConditionalGeneration,
)

from holobrain.models.mixin import (
    ClassType_co,
    ModelMixin,
    TorchModuleCfg,
    TorchModuleCfgType_co,
)
from holobrain.models.resources import (
    export_pretrained_directory,
    link_pretrained_directory,
    pretrained_export_path,
    pretrained_source,
)
from holobrain.utils.build import (
    DelayInitDictType,
    build,
)

__all__ = [
    "TextTemplate",
    "HoloBrain_Qwen2_5_VL",
    "HoloBrain_Qwen2_5_VLConfig",
]


class _ForwardLayerLimit(nn.ModuleList):
    """Keep all layers registered while iterating over only a prefix."""

    def __init__(self, modules: nn.ModuleList, limit: int):
        super().__init__(modules)
        self.limit = limit

    def __iter__(self):
        for index, module in enumerate(super().__iter__()):
            if index >= self.limit:
                break
            yield module

    def __getitem__(self, index):
        if not isinstance(index, slice):
            return super().__getitem__(index)

        indices = list(range(len(self)))[index]
        return nn.ModuleList(
            nn.ModuleList.__getitem__(self, i)
            for i in indices
            if i < self.limit
        )


class TextTemplate(nn.Module):
    def __init__(self, with_subtask=True, image_first=True):
        super().__init__()
        self.with_subtask = with_subtask
        self.image_first = image_first
        self.image_token = "<|vision_start|><|image_pad|><|vision_end|>"
        if image_first:
            self.template = (
                "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
                "<|im_start|>user\n{image_token}\nYou are a robot. "
                "{instruction}{reference_imgs}{question}<|im_end|>\n"
                "<|im_start|>assistant\n{answer}"
            )
        else:
            self.template = (
                "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
                "<|im_start|>user\nYou are a robot. "
                "{instruction}{reference_imgs}\n{image_token}{question}<|im_end|>\n"
                "<|im_start|>assistant\n{answer}"
            )

    @staticmethod
    def _get_batch_values(data, key, batch_size, default):
        values = data.get(key)
        if values is None:
            return [default] * batch_size
        if isinstance(values, str):
            if batch_size != 1:
                raise ValueError(
                    f"`{key}` must contain {batch_size} values, got a string."
                )
            values = [values]
        if len(values) != batch_size:
            raise ValueError(
                f"`{key}` must contain {batch_size} values, got {len(values)}."
            )
        return list(values)

    def forward(self, data):
        batch_size, num_cams = data["imgs"].shape[:2]
        image_token = [self.image_token] * num_cams
        image_token = " ".join(image_token)
        instructions = self._get_batch_values(data, "text", batch_size, "")
        questions = self._get_batch_values(data, "question", batch_size, None)
        answers = self._get_batch_values(data, "answer", batch_size, None)
        prompt_instructions = [
            "" if instruction is None else str(instruction)
            for instruction in instructions
        ]

        if self.with_subtask and "subtask" in data:
            subtasks = self._get_batch_values(
                data, "subtask", batch_size, None
            )
            for i, subtask in enumerate(subtasks):
                if subtask is not None and len(subtask) > 0:
                    prompt_instructions[i] += f"Current task: {subtask}"

        if "reference_imgs" in data:
            if isinstance(data["reference_imgs"], torch.Tensor):
                num_reference_imgs = [
                    data["reference_imgs"].shape[1]
                ] * batch_size
            else:
                assert isinstance(data["reference_imgs"], list)
                num_reference_imgs = [
                    len(x) if x is not None else 0
                    for x in data["reference_imgs"]
                ]
            reference_imgs_text = [
                ("Reference images:" + f" {self.image_token}" * num)
                if num > 0
                else ""
                for num in num_reference_imgs
            ]
        else:
            reference_imgs_text = [""] * batch_size

        question_text = [
            f"\nQuestion: {question}"
            if question is not None
            and (not isinstance(question, str) or bool(question.strip()))
            else ""
            for question in questions
        ]
        answer_masks = self._get_batch_values(
            data, "answer_mask", batch_size, True
        )
        answer_supervised = [
            self.training
            and bool(mask)
            and answer is not None
            and (not isinstance(answer, str) or bool(answer.strip()))
            for answer, mask in zip(answers, answer_masks, strict=True)
        ]
        answer_text = [
            f"{answer}<|im_end|>\n" if supervised else ""
            for answer, supervised in zip(
                answers, answer_supervised, strict=True
            )
        ]

        text = [
            self.template.format(
                image_token=image_token,
                instruction=instruction,
                reference_imgs=reference_imgs,
                question=question,
                answer=answer,
            )
            for instruction, reference_imgs, question, answer in zip(
                prompt_instructions,
                reference_imgs_text,
                question_text,
                answer_text,
                strict=True,
            )
        ]

        data["instruction"] = instructions
        data["question"] = questions
        data["answer"] = answers
        data["answer_supervised"] = answer_supervised
        data["text"] = text
        data["image_first"] = self.image_first
        return data


class HoloBrain_Qwen2_5_VL(ModelMixin):  # noqa: N801
    cfg: "HoloBrain_Qwen2_5_VLConfig"

    def __init__(self, cfg: "HoloBrain_Qwen2_5_VLConfig"):
        super().__init__(cfg)
        self._init_holobrain_modules()
        self._validate_text_training_config()

        vlm_pretrain = self._get_vlm_pretrain()
        self._vlm_resource_source = vlm_pretrain
        self.vlm = self._build_vlm(vlm_pretrain)
        self._normalize_vlm_model_attrs()

        language_model = self._get_vlm_language_model()
        vision_model = self._get_vlm_vision_model()
        self._configure_vlm_freezing(language_model, vision_model)

        origin_num_layers = len(language_model.layers)
        self._select_vlm_layers(language_model)
        num_hidden_states = self._get_vlm_num_hidden_states(language_model)
        self._configure_vlm_after_layer_selection(language_model)

        self.vlm_processor = AutoProcessor.from_pretrained(
            vlm_pretrain, use_fast=True
        )
        self.vlm_processor.tokenizer.padding_side = "left"
        self._init_prompt_token_ids()
        self.action_feature_layer_indices = (
            self._resolve_action_feature_layer_indices(num_hidden_states)
        )
        if self.decoder is not None or self.spatial_enhancer is not None:
            self._init_feat_mapping(language_model)
            self._init_action_feature_weight(
                origin_num_layers, num_hidden_states
            )
        self.qwen_patch_size = self._get_qwen_patch_size()

    def _init_holobrain_modules(self):
        self.decoder = build(self.cfg.decoder)
        self.spatial_enhancer = build(self.cfg.spatial_enhancer)
        self.data_preprocessor = build(self.cfg.data_preprocessor)
        self.backbone_3d = build(self.cfg.backbone_3d)
        self.neck_3d = build(self.cfg.neck_3d)
        self.input_2d = self.cfg.input_2d
        self.input_3d = self.cfg.input_3d
        self.use_state_dict_with_vlm = self.cfg.use_state_dict_with_vlm
        if not self.use_state_dict_with_vlm:
            assert self.cfg.freeze_vlm, (
                "The VLM's state_dict must be saved when it is not frozen."
            )
        self.with_cot = self.cfg.with_cot

    def _get_vlm_pretrain(self) -> str:
        return pretrained_source(self.cfg.vlm_pretrain)

    def _build_vlm(self, vlm_pretrain: str):
        if self.cfg.load_vlm_checkpoint:
            return Qwen2_5_VLForConditionalGeneration.from_pretrained(
                vlm_pretrain,
                torch_dtype=torch.bfloat16,
                attn_implementation="flash_attention_2",
            )

        config = Qwen2_5_VLConfig.from_pretrained(vlm_pretrain)
        return Qwen2_5_VLForConditionalGeneration._from_config(
            config,
            attn_implementation="flash_attention_2",
            torch_dtype=torch.bfloat16,
        )

    def _normalize_vlm_model_attrs(self):
        if not hasattr(self.vlm, "language_model"):
            self.vlm.language_model = self.vlm.model.language_model
        if not hasattr(self.vlm.model, "get_rope_index") and hasattr(
            self.vlm, "get_rope_index"
        ):
            self.vlm.model.get_rope_index = self.vlm.get_rope_index
        if not hasattr(self.vlm, "visual"):
            self.vlm.visual = self.vlm.model.visual

    def _get_vlm_language_model(self):
        if hasattr(self.vlm, "language_model"):
            return self.vlm.language_model
        return self.vlm.model.language_model

    def _get_vlm_vision_model(self):
        if hasattr(self.vlm, "visual"):
            return self.vlm.visual
        return self.vlm.model.visual

    def _configure_vlm_freezing(self, language_model, vision_model):
        if self.cfg.freeze_vlm:
            self.vlm.eval()
            self.vlm.requires_grad_(False)
        else:
            if self.cfg.lm_with_cp:
                language_model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            if self.cfg.freeze_vision:
                vision_model.eval()
                vision_model.requires_grad_(False)
            elif self.cfg.vision_with_cp:
                vision_model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )

    def _select_vlm_layers(self, language_model):
        if (
            self.cfg.num_vlm_layers is not None
            and self.cfg.num_vlm_layers >= 0
        ):
            language_model.layers = language_model.layers[
                : self.cfg.num_vlm_layers
            ]

    def _get_vlm_num_hidden_states(self, language_model) -> int:
        return len(language_model.layers) + 1

    def _configure_vlm_after_layer_selection(self, language_model):
        pass

    def _get_feat_mapping_input_dim(self, language_model) -> int:
        return language_model.config.hidden_size

    def _get_decoder_embed_dims(self) -> int:
        if self.cfg.embed_dims is not None:
            return self.cfg.embed_dims
        elif self.decoder is not None:
            return self.decoder.embed_dims

        raise ValueError("`embed_dims` must be configured without a decoder.")

    def _init_feat_mapping(self, language_model):
        embed_dims = self._get_decoder_embed_dims()
        self.feat_mapping = torch.nn.ModuleList(
            [
                torch.nn.Linear(
                    self._get_feat_mapping_input_dim(language_model),
                    embed_dims,
                    bias=True,
                    dtype=torch.bfloat16,
                )
                for _ in self.action_feature_layer_indices
            ]
        )

    def _init_action_feature_weight(
        self, origin_num_layers: int, num_hidden_states: int
    ):
        temperature = 3
        highlighted_layer = origin_num_layers // 2  # the highlighted layer
        weight = torch.cat(
            [
                torch.linspace(0.1, 1, highlighted_layer + 1),
                torch.linspace(1, 0.1, origin_num_layers - highlighted_layer),
            ]
        )[:num_hidden_states]
        weight = weight[list(self.action_feature_layer_indices)]
        weight = weight.to(dtype=torch.bfloat16) * temperature
        self.weight = torch.nn.Parameter(weight, requires_grad=True)

    def _get_qwen_patch_size(self) -> int:
        vision_config = self.vlm.config.vision_config
        patch_size = vision_config.patch_size
        if isinstance(patch_size, (list, tuple)):
            patch_size = patch_size[-1]
        return int(patch_size) * int(vision_config.spatial_merge_size)

    def accelerator_save_state_pre_hook(self, models, weights, output_dir):
        super().accelerator_save_state_pre_hook(models, weights, output_dir)
        target = (
            output_dir
            if len(models) == 1
            else os.path.join(output_dir, f"model_{self.accelerate_model_id}")
        )
        self.vlm_processor.save_pretrained(target)
        # HF generation does not infer its stopping IDs from the tokenizer.
        generation = deepcopy(self.vlm.generation_config)
        stops = generation.eos_token_id
        if not isinstance(stops, list):
            stops = [stops]
        generation.eos_token_id = list(
            dict.fromkeys(
                token
                for token in [
                    *stops,
                    self.vlm_processor.tokenizer.eos_token_id,
                ]
                if token is not None
            )
        )
        generation.save_pretrained(target)

    def save_model(
        self, directory: str, model_prefix: str = "model", **kwargs
    ):
        if kwargs.get("accelerator") is not None:
            model_prefix = "model"
        super().save_model(directory, model_prefix, **kwargs)
        cfg = self.cfg.model_copy(deep=True)
        source = self._vlm_resource_source
        if cfg.save_model_with_vlm or os.path.isabs(source):
            cfg.vlm_pretrain = pretrained_export_path(source, model_prefix)
        if cfg.save_model_with_vlm:
            with export_pretrained_directory(
                directory, cfg.vlm_pretrain
            ) as target:
                self.vlm.save_pretrained(target)
                self.vlm_processor.save_pretrained(target)
        elif os.path.isabs(source):
            link_pretrained_directory(directory, cfg.vlm_pretrain, source)
        with open(
            os.path.join(directory, f"{model_prefix}.config.json"), "w"
        ) as f:
            f.write(cfg.model_dump_json(indent=4))

    def forward(self, inputs):
        task_branches = self._resolve_task_branches(inputs)
        if self.data_preprocessor is not None:
            device = next(self.parameters()).device
            inputs = self.data_preprocessor(inputs, device)
        inputs["_task_branches"] = task_branches
        if self.training:
            return self.loss(inputs)
        else:
            return self.predict(inputs)

    def loss(self, inputs):
        run_text, run_decoder = self._get_resolved_task_branches(inputs)
        vlm_context = self._encode_vlm(
            inputs,
            output_hidden_states=run_decoder,
            generate=False,
            run_text=run_text,
        )
        losses = {}

        if run_decoder:
            model_outs, _, text_dict, loss_depth = self._forward_decoder(
                inputs, vlm_context
            )
            if loss_depth is not None:
                losses["loss_depth"] = loss_depth

            losses.update(
                self.decoder.loss(model_outs, inputs, text_dict=text_dict)
            )

        if run_text:
            self._validate_text_supervision(inputs, vlm_context)
            losses["loss_text"] = (
                self._compute_text_loss(vlm_context)
                * self.cfg.text_loss_weight
            )

        return losses

    @torch.no_grad()
    def predict(self, inputs):
        run_text, run_decoder = self._get_resolved_task_branches(inputs)
        generate = run_text or (run_decoder and self.with_cot)
        vlm_context = self._encode_vlm(
            inputs,
            output_hidden_states=run_decoder,
            generate=generate,
            run_text=run_text,
        )
        text_results = (
            self._decode_generated_text(vlm_context) if run_text else None
        )

        if not run_decoder:
            return {"text": text_results}

        model_outs, _, text_dict, _ = self._forward_decoder(
            inputs, vlm_context
        )
        action_results = self.decoder.post_process(
            model_outs, inputs, text_dict=text_dict
        )
        if not run_text:
            return action_results
        return {"text": text_results, "action": action_results}

    def extract_feature_3d(self, inputs):
        input_3d = inputs.get(self.input_3d)
        if self.backbone_3d is not None and input_3d is not None:
            dtype = next(self.backbone_3d.parameters()).dtype
            input_3d = input_3d.to(dtype=dtype)
            if "depth" in self.input_3d and input_3d.dim() == 5:
                bs, num_cams = input_3d.shape[:2]
                input_3d = input_3d.flatten(end_dim=1)
            elif "depth" in self.input_3d:
                num_cams = 1
            feature_3d = self.backbone_3d(input_3d)
            if self.neck_3d is not None:
                feature_3d = self.neck_3d(feature_3d)
            if "depth" in self.input_3d:
                feature_3d = [
                    x.unflatten(0, (bs, num_cams)) for x in feature_3d
                ]
        else:
            feature_3d = None
        return feature_3d

    def batch_decode_ids(self, token_ids, skip_special_tokens=True):
        text = self.vlm_processor.batch_decode(
            token_ids, skip_special_tokens=skip_special_tokens
        )
        return text

    @staticmethod
    def _has_valid_text_value(inputs, key: str) -> bool:
        values = inputs.get(key)
        if values is None:
            return False
        if isinstance(values, str):
            values = [values]
        return any(
            value is not None
            and (not isinstance(value, str) or bool(value.strip()))
            for value in values
        )

    def _resolve_task_branches(self, inputs) -> tuple[bool, bool]:
        if self.training:
            run_decoder = "pred_robot_state" in inputs
            run_text = self._has_valid_text_value(inputs, "answer") or (
                not run_decoder and "answer_mask" in inputs
            )
        else:
            run_text = self._has_valid_text_value(inputs, "question")
            run_decoder = any(
                key in inputs
                for key in ("hist_robot_state", "hist_joint_state")
            )
        if not run_text and not run_decoder:
            mode = "training" if self.training else "inference"
            raise ValueError(
                f"Cannot resolve a HoloBrain {mode} branch from the batch."
            )
        return run_text, run_decoder

    def _get_resolved_task_branches(self, inputs) -> tuple[bool, bool]:
        if "_task_branches" in inputs:
            return tuple(bool(value) for value in inputs["_task_branches"])
        return self._resolve_task_branches(inputs)

    def _validate_text_training_config(self) -> None:
        if self.cfg.text_loss_weight < 0:
            raise ValueError("`text_loss_weight` must be non-negative.")
        if not 0 <= self.cfg.answer_condition_prob <= 1:
            raise ValueError("`answer_condition_prob` must be in [0, 1].")

    def _validate_text_supervision(self, inputs, vlm_context) -> None:
        if self.cfg.freeze_vlm:
            raise ValueError("Text supervision requires an unfrozen VLM.")
        if self.cfg.text_loss_weight <= 0:
            raise ValueError(
                "Text supervision requires `text_loss_weight` to be positive."
            )
        # Sparse labels may leave a whole batch unsupervised. The text loss
        # still returns a graph-connected zero for distributed training.
        if "answer_mask" in inputs and not any(inputs["answer_mask"]):
            return
        answer_token_mask = vlm_context["answer_token_mask"]
        if answer_token_mask is None:
            raise ValueError("Text supervision requires a valid answer.")
        sample_count = answer_token_mask[:, 1:].any(dim=1).sum()
        if sample_count.item() == 0:
            raise ValueError(
                "No valid answer tokens were found for text supervision."
            )

    def _init_prompt_token_ids(self) -> None:
        tokenizer = self.vlm_processor.tokenizer
        self._assistant_prefix_token_ids = tuple(
            tokenizer(
                "<|im_start|>assistant\n", add_special_tokens=False
            ).input_ids
        )
        self._im_end_token_id = tokenizer.convert_tokens_to_ids("<|im_end|>")

    def _resolve_action_feature_layer_indices(
        self, num_hidden_states: int
    ) -> tuple[int, ...]:
        """Validate and normalize hidden-state indices for action features."""
        indices = self.cfg.action_feature_layer_indices
        if indices is None:
            return tuple(range(num_hidden_states))
        if len(indices) == 0:
            raise ValueError("`action_feature_layer_indices` cannot be empty.")

        normalized = tuple(
            index if index >= 0 else num_hidden_states + index
            for index in indices
        )
        if any(
            index < 0 or index >= num_hidden_states for index in normalized
        ):
            raise ValueError(
                "`action_feature_layer_indices` contains an out-of-range "
                f"index for {num_hidden_states} hidden states: {indices}."
            )
        if len(set(normalized)) != len(normalized):
            raise ValueError(
                "`action_feature_layer_indices` cannot contain duplicates."
            )
        return normalized

    def _build_answer_token_mask(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        answer_supervised,
    ) -> torch.Tensor:
        """Build a mask over answer tokens and their terminating token."""
        batch_size, seq_len = input_ids.shape
        answer_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        prefix_ids = torch.as_tensor(
            self._assistant_prefix_token_ids,
            dtype=input_ids.dtype,
            device=input_ids.device,
        )
        prefix_len = prefix_ids.numel()
        if prefix_len == 0 or seq_len < prefix_len:
            return answer_mask

        supervised = torch.as_tensor(
            answer_supervised, dtype=torch.bool, device=input_ids.device
        )
        if supervised.numel() != batch_size:
            raise ValueError(
                "`answer_supervised` must contain one value per sample."
            )

        prefix_matches = (
            input_ids.unfold(1, prefix_len, 1).eq(prefix_ids).all(-1)
        )
        prefix_positions = torch.arange(
            prefix_matches.shape[1], device=input_ids.device
        ).expand_as(prefix_matches)
        prefix_start = torch.where(prefix_matches, prefix_positions, -1).amax(
            dim=1
        )
        prefix_end = prefix_start + prefix_len - 1

        positions = torch.arange(seq_len, device=input_ids.device)[None]
        end_candidates = torch.where(
            (input_ids == self._im_end_token_id)
            & (positions > prefix_end[:, None]),
            positions,
            seq_len,
        )
        answer_end = end_candidates.amin(dim=1)
        has_answer = supervised & (prefix_start >= 0) & (answer_end < seq_len)
        answer_mask = (
            (positions > prefix_end[:, None])
            & (positions <= answer_end[:, None])
            & has_answer[:, None]
        )
        if attention_mask is not None:
            answer_mask &= attention_mask.to(dtype=torch.bool)
        return answer_mask

    def _compute_text_loss(self, vlm_context) -> torch.Tensor:
        """Average answer-token loss per sample, then across valid samples."""
        vlm_outputs = vlm_context["outputs"]
        if isinstance(vlm_outputs, dict):
            last_hidden_state = vlm_outputs.get("last_hidden_state")
        else:
            last_hidden_state = vlm_outputs.last_hidden_state
        if last_hidden_state is None:
            raise NotImplementedError(
                f"{type(self).__name__} does not expose the final hidden "
                "state required for text loss."
            )

        input_ids = vlm_context["input_ids"]
        answer_token_mask = vlm_context["answer_token_mask"]
        if answer_token_mask is None:
            target_mask = torch.zeros_like(input_ids[:, 1:], dtype=torch.bool)
        else:
            target_mask = answer_token_mask[:, 1:]
        target_hidden = last_hidden_state[:, :-1][target_mask]
        targets = input_ids[:, 1:][target_mask]
        output_embeddings = self.vlm.get_output_embeddings()
        chunk_size = getattr(self.cfg, "text_loss_chunk_size", None)
        if chunk_size is not None and (
            type(chunk_size) is not int or chunk_size <= 0
        ):
            raise ValueError("text_loss_chunk_size must be positive or None")
        if targets.numel() == 0:
            zero_loss = last_hidden_state[..., 0].float().sum() * 0
            for parameter in output_embeddings.parameters():
                zero_loss = zero_loss + parameter.reshape(-1)[0].float() * 0
            return zero_loss

        def token_losses(hidden, labels):
            return torch.nn.functional.cross_entropy(
                output_embeddings(hidden).float(), labels, reduction="none"
            )

        if chunk_size is not None and targets.numel() > chunk_size:
            # Recompute vocabulary projections without retaining all logits.
            chunks = []
            for hidden, labels in zip(
                target_hidden.split(chunk_size),
                targets.split(chunk_size),
                strict=True,
            ):
                chunks.append(
                    checkpoint(
                        token_losses, hidden, labels, use_reentrant=False
                    )
                    if torch.is_grad_enabled()
                    else token_losses(hidden, labels)
                )
            token_loss = torch.cat(chunks)
        else:
            token_loss = token_losses(target_hidden, targets)
        batch_indices = target_mask.nonzero(as_tuple=True)[0]
        sample_loss = token_loss.new_zeros(input_ids.shape[0]).scatter_add(
            0, batch_indices, token_loss
        )
        token_count = token_loss.new_zeros(input_ids.shape[0]).scatter_add(
            0, batch_indices, torch.ones_like(token_loss)
        )
        valid_samples = token_count > 0
        return (sample_loss[valid_samples] / token_count[valid_samples]).mean()

    def foward_feat_mapping(self, x):
        if isinstance(x, (list, tuple)):
            x = [x[index] for index in self.action_feature_layer_indices]
            x = torch.stack(x, dim=0)
        weight = torch.stack(
            [layer.weight for layer in self.feat_mapping], dim=0
        )
        weight = weight[:, None]
        x = x @ weight.mT

        bias = torch.stack([layer.bias for layer in self.feat_mapping], dim=0)
        bias = bias[:, None, None]
        x = x + bias
        x = x.permute(1, 2, 3, 0)
        x = x @ torch.nn.functional.softmax(self.weight, dim=0)
        return x

    def _vlm_outputs_handler(
        self,
        vlm_outputs,
        vlm_inputs,
        inputs,
        main_img_mask=None,
        answer_token_mask=None,
    ):
        if not self.training and hasattr(vlm_outputs, "sequences"):
            vlm_input_ids = vlm_outputs.sequences[:, :-1]
        else:
            vlm_input_ids = vlm_inputs["input_ids"]

        batch_size, num_cams, _, h, w = inputs["imgs"].shape
        vlm_outputs = vlm_outputs["hidden_states"]

        vlm_outputs = checkpoint(
            self.foward_feat_mapping, vlm_outputs, use_reentrant=False
        )
        # vlm_outputs = self.foward_feat_mapping(vlm_outputs)
        vlm_outputs = vlm_outputs.to(torch.float32)

        img_token_mask = self.vlm.config.image_token_id == vlm_input_ids
        if main_img_mask is None:
            img_feature_mask = img_token_mask
        else:
            if img_token_mask.sum() != main_img_mask.numel():
                raise ValueError(
                    "Image token count does not match main image patch mask: "
                    f"tokens={int(img_token_mask.sum().item())}, "
                    f"patches={main_img_mask.numel()}."
                )
            img_feature_mask = torch.zeros_like(img_token_mask)
            img_feature_mask[img_token_mask] = main_img_mask
        h_, w_ = h // self.qwen_patch_size, w // self.qwen_patch_size

        img_feature = vlm_outputs[img_feature_mask].unflatten(
            0, (batch_size, -1)
        )
        feature_maps = [
            img_feature.reshape(batch_size, num_cams, h_, w_, -1).permute(
                0, 1, 4, 2, 3
            )
        ]

        non_main_feature_mask = ~img_feature_mask
        text_feature = vlm_outputs[non_main_feature_mask]
        text_feature = text_feature.unflatten(0, (batch_size, -1))
        not_pad_mask = (
            vlm_input_ids != self.vlm_processor.tokenizer.pad_token_id
        )
        text_feature_mask = non_main_feature_mask & not_pad_mask
        if self.training and answer_token_mask is not None:
            if answer_token_mask.shape != vlm_input_ids.shape:
                raise ValueError(
                    "Answer token mask shape does not match VLM input IDs: "
                    f"{answer_token_mask.shape} vs {vlm_input_ids.shape}."
                )
            supervised_indices = answer_token_mask.any(dim=1).nonzero(
                as_tuple=True
            )[0]
            use_answer = torch.ones(
                batch_size, dtype=torch.bool, device=vlm_input_ids.device
            )
            if supervised_indices.numel() > 0:
                use_answer[supervised_indices] = (
                    torch.rand(
                        supervised_indices.numel(),
                        device=vlm_input_ids.device,
                    )
                    < self.cfg.answer_condition_prob
                )
            # Later causal states also contain the answer, so hide the entire
            # valid suffix rather than only the supervised answer tokens.
            answer_condition_mask = answer_token_mask.cumsum(dim=1).bool()
            drop_answer_mask = answer_condition_mask & ~use_answer[:, None]
            text_feature_mask &= ~drop_answer_mask

        compressed_text_mask = text_feature_mask[non_main_feature_mask]
        compressed_text_mask = compressed_text_mask.unflatten(
            0, (batch_size, -1)
        )

        text_dict = dict(
            embedded=text_feature, text_token_mask=compressed_text_mask
        )
        return feature_maps, text_dict

    def _get_image_token_counts(self, image_grid_thw):
        image_grid_thw = image_grid_thw.to(dtype=torch.long)
        spatial_merge_size = getattr(
            self.vlm.config.vision_config, "spatial_merge_size", 1
        )
        merge_length = spatial_merge_size**2
        return image_grid_thw.prod(dim=1).div(
            merge_length, rounding_mode="floor"
        )

    def _build_main_img_mask(self, image_grid_thw, image_is_main):
        if image_grid_thw is None:
            raise ValueError(
                "`image_grid_thw` is required to split imgs and "
                "reference_imgs image tokens."
            )

        image_token_counts = self._get_image_token_counts(image_grid_thw)
        if len(image_is_main) != image_token_counts.numel():
            raise ValueError(
                "Image metadata count does not match image_grid_thw: "
                f"metadata={len(image_is_main)}, "
                f"grid_rows={image_token_counts.numel()}."
            )
        image_is_main = torch.as_tensor(
            image_is_main, dtype=torch.bool, device=image_grid_thw.device
        )
        return image_is_main.repeat_interleave(image_token_counts)

    def _split_images(self, images):
        if isinstance(images, (list, tuple)):
            return images
        return [x.squeeze(0) for x in images.split(dim=0, split_size=1)]

    def _get_image_list(self, inputs):
        batch_size, num_cams = inputs["imgs"].shape[:2]
        image_is_main = None
        if "reference_imgs" in inputs:
            image_list = []
            image_is_main = []
            reference_imgs = inputs["reference_imgs"]
            if isinstance(reference_imgs, torch.Tensor):
                assert reference_imgs.shape[0] == batch_size
                reference_imgs = self._split_images(reference_imgs)
            for bs_id in range(batch_size):
                if inputs.get("image_first", True):
                    image_list.extend(
                        self._split_images(inputs["imgs"][bs_id])
                    )
                    image_is_main.extend([True] * num_cams)
                if (
                    reference_imgs[bs_id] is not None
                    and len(reference_imgs[bs_id]) > 0
                ):
                    image_list.extend(
                        self._split_images(reference_imgs[bs_id])
                    )
                    image_is_main.extend([False] * len(reference_imgs[bs_id]))
                if not inputs.get("image_first", True):
                    image_list.extend(
                        self._split_images(inputs["imgs"][bs_id])
                    )
                    image_is_main.extend([True] * num_cams)
        else:
            image_list = self._split_images(inputs["imgs"].flatten(0, 1))
        return image_list, image_is_main

    def _encode_vlm(
        self,
        inputs,
        *,
        output_hidden_states: bool,
        generate: bool,
        run_text: bool,
    ):
        batch_size = inputs["imgs"].shape[0]
        image_list, image_is_main = self._get_image_list(inputs)
        device = next(self.parameters()).device
        text = inputs["text"]

        vlm_inputs = self.vlm_processor(
            text=text,
            images=image_list,
            padding=True,
            return_tensors="pt",
        )
        vlm_inputs = vlm_inputs.to(device)
        if image_is_main is not None:
            main_img_mask = self._build_main_img_mask(
                vlm_inputs.get("image_grid_thw"),
                image_is_main,
            )
        else:
            main_img_mask = None

        answer_supervised = inputs.get(
            "answer_supervised", [False] * batch_size
        )
        if self.training and any(answer_supervised):
            answer_token_mask = self._build_answer_token_mask(
                vlm_inputs["input_ids"],
                vlm_inputs.get("attention_mask"),
                answer_supervised,
            )
        else:
            answer_token_mask = None

        if generate:
            vlm_outputs = self._generate_vlm(
                vlm_inputs,
                output_hidden_states=output_hidden_states,
            )
        else:
            num_layers = None
            if not run_text:
                num_layers = self._get_decoder_vlm_layer_count()
            with self._limit_vlm_forward_layers(num_layers):
                vlm_outputs = self._forward_vlm(
                    **vlm_inputs,
                    output_hidden_states=output_hidden_states,
                )

        return dict(
            outputs=vlm_outputs,
            vlm_inputs=vlm_inputs,
            input_ids=vlm_inputs["input_ids"],
            main_img_mask=main_img_mask,
            answer_token_mask=answer_token_mask,
        )

    def _extract_decoder_features(self, inputs, vlm_context):
        vlm_outputs = vlm_context["outputs"]
        vlm_inputs = vlm_context["vlm_inputs"]
        feature_maps, text_dict = self._vlm_outputs_handler(
            vlm_outputs,
            vlm_inputs,
            inputs,
            vlm_context["main_img_mask"],
            vlm_context["answer_token_mask"],
        )

        feature_3d = self.extract_feature_3d(inputs)

        if self.spatial_enhancer is not None:
            feature_maps, depth_prob, loss_depth = self.spatial_enhancer(
                feature_maps=feature_maps,
                feature_3d=feature_3d,
                text_dict=text_dict,
                inputs=inputs,
            )
        else:
            depth_prob = loss_depth = None
        return feature_maps, feature_3d, text_dict, depth_prob, loss_depth

    def _forward_decoder(self, inputs, vlm_context):
        (
            feature_maps,
            feature_3d,
            text_dict,
            depth_prob,
            loss_depth,
        ) = self._extract_decoder_features(inputs, vlm_context)
        model_outs = self.decoder(
            feature_maps=feature_maps,
            feature_3d=feature_3d,
            text_dict=text_dict,
            inputs=inputs,
            depth_prob=depth_prob,
        )
        return model_outs, feature_maps, text_dict, loss_depth

    def _forward(self, inputs):
        """Run the legacy decoder-only path used by specialized subclasses."""
        vlm_context = self._encode_vlm(
            inputs,
            output_hidden_states=True,
            generate=self.with_cot and not self.training,
            run_text=False,
        )
        model_outs, feature_maps, text_dict, loss_depth = (
            self._forward_decoder(inputs, vlm_context)
        )
        if self.training:
            return model_outs, feature_maps, text_dict, loss_depth
        return model_outs, feature_maps, text_dict

    def _decode_generated_text(self, vlm_context) -> list[str]:
        outputs = vlm_context["outputs"]
        if not hasattr(outputs, "sequences"):
            raise RuntimeError(
                "VLM generation did not return token sequences."
            )
        prompt_length = vlm_context["input_ids"].shape[1]
        return self.batch_decode_ids(outputs.sequences[:, prompt_length:])

    def _get_decoder_vlm_layer_count(self) -> int:
        """Return the number of language blocks needed by the decoder."""
        return max(self.action_feature_layer_indices)

    @contextmanager
    def _limit_vlm_forward_layers(self, num_layers: Optional[int]):
        """Temporarily stop the language model at a decoder feature layer."""
        language_model = self._get_vlm_language_model()
        layers = language_model.layers
        if num_layers is None or num_layers >= len(layers):
            yield
            return

        norm = language_model.norm
        language_model.layers = _ForwardLayerLimit(layers, num_layers)
        language_model.norm = nn.Identity()
        try:
            yield
        finally:
            language_model.layers = layers
            language_model.norm = norm

    def _forward_vlm(self, output_hidden_states: bool = True, **vlm_inputs):
        input_ids = vlm_inputs.get("input_ids")
        if (
            input_ids is not None
            and "mm_token_type_ids" not in vlm_inputs
            and (
                vlm_inputs.get("image_grid_thw") is not None
                or vlm_inputs.get("video_grid_thw") is not None
            )
        ):
            mm_token_type_ids = torch.zeros_like(input_ids)
            mm_token_type_ids[input_ids == self.vlm.config.image_token_id] = 1
            video_token_id = getattr(self.vlm.config, "video_token_id", None)
            if video_token_id is not None:
                mm_token_type_ids[input_ids == video_token_id] = 2
            vlm_inputs["mm_token_type_ids"] = mm_token_type_ids

        return self.vlm.model(
            **vlm_inputs,
            output_hidden_states=output_hidden_states,
            return_dict=True,
            use_cache=False,
        )

    @torch.no_grad()
    def _generate_vlm(self, inputs, output_hidden_states: bool = True):
        language_model = self._get_vlm_language_model()
        if (
            language_model.training
            and language_model.is_gradient_checkpointing
        ):
            raise RuntimeError(
                "Cached VLM generation requires eval mode or disabled "
                "language-model gradient checkpointing."
            )
        tokenizer = self.vlm_processor.tokenizer
        eos_token_id = [self._im_end_token_id]
        if (
            tokenizer.eos_token_id is not None
            and tokenizer.eos_token_id != self._im_end_token_id
        ):
            eos_token_id.append(tokenizer.eos_token_id)
        outputs = self.vlm.generate(
            **inputs,
            max_new_tokens=self.cfg.vlm_max_new_tokens,
            do_sample=False,
            eos_token_id=eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
            output_hidden_states=output_hidden_states,
            return_dict_in_generate=True,
        )

        if not output_hidden_states:
            return outputs

        # (ar_times, num_layers + 1, batch_size, seq, hidden_size)
        hidden_states = outputs.hidden_states
        # + 1 for the input embeddings
        num_hidden_states = len(language_model.layers) + 1
        cated_hidden_states = []
        for i in range(num_hidden_states):
            hs_i = torch.cat([h[i] for h in hidden_states], dim=1)
            cated_hidden_states.append(hs_i)
        cated_hidden_states = tuple(cated_hidden_states)
        outputs.hidden_states = cated_hidden_states
        return outputs

    def state_dict(self, *args, destination=None, prefix="", keep_vars=False):
        state_dict = super().state_dict(
            *args,
            destination=destination,
            prefix=prefix,
            keep_vars=keep_vars,
        )
        if self.use_state_dict_with_vlm:
            return state_dict
        keys_to_remove = [k for k in state_dict.keys() if k.startswith("vlm.")]
        for k in keys_to_remove:
            del state_dict[k]
        return state_dict

    def load_state_dict(self, state_dict, strict=True, **kwargs):
        if self.use_state_dict_with_vlm:
            return super().load_state_dict(state_dict, strict=strict, **kwargs)
        filtered_state_dict = {
            k: v for k, v in state_dict.items() if not k.startswith("vlm.")
        }
        incompatible_keys = super().load_state_dict(
            filtered_state_dict, strict=False, **kwargs
        )
        missing_keys = []
        for key in incompatible_keys.missing_keys:
            if not key.startswith("vlm."):
                missing_keys.append(key)
        incompatible_keys = type(incompatible_keys)(
            missing_keys, incompatible_keys.unexpected_keys
        )
        if strict:
            assert (
                len(incompatible_keys.missing_keys) == 0
                and len(incompatible_keys.unexpected_keys) == 0
            ), (
                "Unexpected key(s) in state_dict: {}. Missing key(s) in state_dict: {}.".format(  # noqa: E501
                    ", ".join(
                        f'"{k}"' for k in incompatible_keys.unexpected_keys
                    ),
                    ", ".join(
                        f'"{k}"' for k in incompatible_keys.missing_keys
                    ),
                )
            )
        return incompatible_keys


MODULE_TYPE = TorchModuleCfgType_co | DelayInitDictType  # noqa: E501


class HoloBrain_Qwen2_5_VLConfig(TorchModuleCfg[HoloBrain_Qwen2_5_VL]):  # noqa: N801
    class_type: ClassType_co[HoloBrain_Qwen2_5_VL] = HoloBrain_Qwen2_5_VL
    vlm_pretrain: str
    decoder: MODULE_TYPE | None = None
    embed_dims: int | None = None
    spatial_enhancer: MODULE_TYPE | None = None
    data_preprocessor: MODULE_TYPE | None = None
    backbone_3d: MODULE_TYPE | None = None
    neck_3d: MODULE_TYPE | None = None
    input_2d: str = "imgs"
    input_3d: str = "depths"
    freeze_vlm: bool = True
    freeze_vision: bool = True
    lm_with_cp: bool = True
    vision_with_cp: bool = True
    use_state_dict_with_vlm: bool = False
    load_vlm_checkpoint: bool = True
    with_cot: bool = False
    text_loss_weight: float = 0.0
    text_loss_chunk_size: Optional[int] = None
    enable_thinking: bool = False
    vlm_max_new_tokens: int = Field(default=256, gt=0, strict=True)
    answer_condition_prob: float = 0.5
    action_feature_layer_indices: Optional[tuple[int, ...]] = None
    save_model_with_vlm: bool = False
    num_vlm_layers: Optional[int] = None
