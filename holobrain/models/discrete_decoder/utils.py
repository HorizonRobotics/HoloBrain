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

"""Model-independent helpers for the discrete decoder.

Pure functions over configs, batches and logits: config restoration,
batch completion, the two training corruptions, and token selection.
The decoder classes delegate to these; nothing here holds parameters
or reads module state beyond what its arguments carry.
"""

from typing import Optional, Sequence, Union

import torch
import torch.nn.functional as F
from robo_orchard_core.utils.config import load_config_class
from torch import nn  # noqa: F401

from holobrain.models.utils import forward_kinematics


def as_config(module_cfg):
    """Rebuild a typed sub-config that a JSON round-trip flattened.

    A deploy directory is re-validated from ``model.config.json``, and a
    typed config nested inside an untyped delay-init dict comes back as a
    plain mapping tagged ``__config_type__``. It is restored to its
    class before use, since the tag is not a constructor argument.
    Anything else passes through untouched.
    """
    if isinstance(module_cfg, dict) and "__config_type__" in module_cfg:
        # DelayInitDictType normalizes the nested tokenizer's class_type to
        # type when loading the full decoder from model.config.json.
        if "type" in module_cfg and "class_type" not in module_cfg:
            module_cfg = module_cfg.copy()
            module_cfg["class_type"] = module_cfg.pop("type")
        return load_config_class(module_cfg)
    return module_cfg


def resolve_module(root: nn.Module, name: str) -> nn.Module:
    """Walk a dotted attribute path from ``root``."""
    for part in name.split("."):
        root = getattr(root, part)
    return root


def ensure_joint_relative_pos(inputs: dict) -> dict:
    """Return ``inputs`` with ``joint_relative_pos`` populated.

    Some data configs carry the pairwise joint distances directly and
    others only the kinematics they derive from.

    Returns:
        The same dict when the key is present or when there is no
        ``kinematics`` to derive it from; otherwise a shallow copy
        carrying the derived value, cast to ``hist_robot_state``'s
        dtype and device. The caller's dict is never mutated.
    """
    if "joint_relative_pos" in inputs:
        return inputs
    kinematics = inputs.get("kinematics")
    if kinematics is None:
        return inputs
    out = inputs.copy()
    out["joint_relative_pos"] = torch.stack(
        [k.joint_relative_pos for k in kinematics]
    ).to(inputs["hist_robot_state"])
    return out


def corrupt_action_trajectory(
    inputs: dict,
    *,
    corrupt_prob: float,
    chunk_min: int,
    chunk_max: int,
    num_latent_chunks: int,
) -> None:
    """Perturb joint angles over a contiguous span of latent chunks.

    With per-sample probability ``corrupt_prob``, picks a span of
    chunks, samples one noise direction per sample (standard deviation
    0.06 rad, clipped to +-0.17 rad), and applies it per frame under a
    triangular envelope that is zero at the span boundaries and peaks in
    the middle. Only joints ``joint_mask`` marks True are perturbed, so
    grippers are left alone. Forward kinematics then rebuilds a coherent
    full state, which the subsequent tokenization consumes.

    Mutates ``inputs``: ``pred_robot_state`` is replaced for the
    selected samples, and ``_joint_noise_chunk_mask`` ``(B, T_c)`` is added,
    False over the ramp-up half of each perturbed span so the token loss
    can ignore it.

    A no-op when the probability is zero, when the FK preconditions are
    missing, or when no sample is drawn. The caller runs this only in
    training, on a batch that carries ``pred_robot_state``.
    """
    if corrupt_prob <= 0.0 or "kinematics" not in inputs:
        return

    pred_robot_state = inputs["pred_robot_state"]
    B, F_steps, J, _ = pred_robot_state.shape  # noqa: N806
    T_c = num_latent_chunks  # noqa: N806
    if T_c < chunk_min or F_steps % T_c != 0:
        return
    steps_per_chunk = F_steps // T_c
    length_min = chunk_min
    length_max = min(chunk_max, T_c)
    device = pred_robot_state.device
    dtype = pred_robot_state.dtype

    # One draw per sample decides whether it is perturbed at all;
    # unselected samples keep span 0 and their original state.
    selected = torch.rand(B, device=device) < corrupt_prob
    if not bool(selected.any()):
        return

    # Span length in chunks, then a start uniform over what fits it;
    # unselected samples are zeroed so their envelope stays empty.
    span_chunks = torch.randint(
        length_min, length_max + 1, (B,), device=device
    )
    span_chunks = torch.where(
        selected, span_chunks, torch.zeros_like(span_chunks)
    )
    start_max = (T_c - span_chunks).clamp(min=0)
    start_chunk = (
        (torch.rand(B, device=device) * (start_max + 1).to(torch.float32))
        .floor()
        .long()
        .clamp(max=start_max)
    )

    # Chunk bounds become frame bounds.
    start_frame = start_chunk * steps_per_chunk
    span_frames = span_chunks * steps_per_chunk
    frame_idx = torch.arange(F_steps, device=device)
    offset = frame_idx[None, :] - start_frame[:, None]
    in_span = (offset >= 0) & (offset < span_frames[:, None])
    # Triangular envelope over the span: rises from 0 at the span start
    # to full noise at the middle frame, back to 0 at the end, so the
    # trajectory stays continuous at both joins.
    peak = (span_frames.to(dtype) - 1.0) / 2.0
    # A zero-length span divides by zero here; `in_span` masks the
    # result only afterwards.
    peak_safe = peak.clamp(min=1e-6)
    envelope = (
        1.0 - (offset.to(dtype) - peak[:, None]).abs() / peak_safe[:, None]
    ).clamp(min=0.0)
    envelope = torch.where(in_span, envelope, torch.zeros_like(envelope))

    # One direction per sample shared across frames and joints: a
    # coherent arm motion, not per-joint jitter.
    direction = (
        torch.randn(B, 1, J, device=device, dtype=dtype) * 0.06
    ).clamp(-0.17, 0.17)
    noise = direction * envelope[:, :, None]  # (B, F, J)

    # Grippers (mask False) stay at their ground truth.
    joint_mask = inputs.get("joint_mask")
    if joint_mask is not None:
        noise = noise * joint_mask[:, None, :].to(dtype)

    # FK rebuilds the pose channels so they agree with the noisy angles
    # instead of the ground-truth ones.
    noisy_state = forward_kinematics(pred_robot_state[..., 0] + noise, inputs)
    inputs["pred_robot_state"] = torch.where(
        selected[:, None, None, None], noisy_state, pred_robot_state
    )

    # Mask the ramp-up half out of the token loss: its noise was never
    # predictable. Supervision resumes for the ramp-down half, where the
    # model must read through a decaying perturbation.
    ramp_up_chunks = (span_chunks + 1) // 2
    chunk_idx = torch.arange(T_c, device=device)[None, :]
    ramp_up = (
        (chunk_idx >= start_chunk[:, None])
        & (chunk_idx < (start_chunk + ramp_up_chunks)[:, None])
        & selected[:, None]
    )
    inputs["_joint_noise_chunk_mask"] = ~ramp_up


def corrupt_token_indices(
    indices: torch.Tensor,
    ratios: Union[float, Sequence[float]],
    num_input_stages: Optional[int],
    levels,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Replace a fraction of ground-truth token indices.

    A selected token moves to a neighbouring point on the FSQ lattice:
    one digit, chosen uniformly, steps by ``+-1`` with boundary
    reflection, so the result always differs from the input.

    Args:
        indices: Ground-truth token indices ``(B, vJ, T_c, Q)``.
        ratios: Replacement probability per quantizer stage, or one
            probability shared by every stage; a short list is padded
            with its last value.
        num_input_stages: How many leading stages the code stream
            carries; stages at or above it are never corrupted, since
            they do not reach the model's inputs. ``None`` means all.
        levels: The FSQ levels of the tokenizer the indices came from.

    Returns:
        ``(corrupted, mask)``, the mask True where a token was
        replaced.
    """
    stage_count = indices.shape[-1]
    if isinstance(ratios, (int, float)):
        ratios = [ratios]
    stage_ratios = [float(r) for r in ratios]
    while len(stage_ratios) < stage_count:
        stage_ratios.append(stage_ratios[-1] if stage_ratios else 0.0)

    # Stages the code stream never carries are never fed back.
    # Corrupting them cannot change the model's inputs, so their
    # corruption would only hide loss the model cannot learn from.
    # Zero ratios there: the mask reads False by construction.
    if len(stage_ratios) != stage_count:
        stage_ratios = stage_ratios[:stage_count]
    carried = (
        stage_count
        if num_input_stages is None
        else min(int(num_input_stages), stage_count)
    )
    stage_ratios = stage_ratios[:carried] + [0.0] * (stage_count - carried)

    no_corruption = torch.zeros(
        indices.shape, dtype=torch.bool, device=indices.device
    )
    if all(r <= 0.0 for r in stage_ratios):
        return indices, no_corruption

    # One draw per cell: the ratio per stage broadcasts across the
    # batch, joint and chunk axes, so each cell's corruption is decided
    # independently by its own stage's ratio.
    draw = torch.rand(indices.shape, device=indices.device)
    ratios_t = torch.tensor(
        stage_ratios, device=indices.device, dtype=draw.dtype
    ).view(*(1,) * (indices.ndim - 1), -1)
    mask = draw < ratios_t
    if not mask.any():
        return indices, no_corruption

    replacement = adjacent_lattice_indices(indices, levels)
    corrupted = indices.clone()
    corrupted[mask] = replacement[mask]
    return corrupted, mask


def adjacent_lattice_indices(indices: torch.Tensor, levels) -> torch.Tensor:
    """Move every index to a neighbouring point on the FSQ lattice.

    An index is a mixed-radix number over the FSQ digits, with basis
    ``cumprod([1] + levels[:-1])``; for ``levels = [8, 5, 5, 5]`` that
    is ``[1, 8, 40, 200]``, so the 8-level axis is least significant.
    One digit, chosen uniformly, moves by ``+-1``.

    Digits are uniformly spaced and monotone under
    ``preserve_symmetry``, and per-stage conditioning is a positive
    diagonal map, so a one-digit step reaches the adjacent lattice
    point. At a boundary the step reflects inward, so the result always
    differs from the input.

    Args:
        indices: Token indices, any integer dtype; the result keeps it.
        levels: FSQ levels, one per digit.
    """
    levels = torch.as_tensor(
        levels, dtype=indices.dtype, device=indices.device
    )
    assert bool((levels >= 2).all()), (
        "adjacent token corruption needs every FSQ level >= 2; a "
        f"single-valued axis has no neighbour. Got {levels.tolist()}."
    )
    # ``cumprod`` promotes integers to int64; pin back so the
    # arithmetic keeps the token stream's dtype.
    basis = torch.cumprod(
        torch.cat([levels.new_ones(1), levels[:-1]]), dim=0
    ).to(indices.dtype)

    chosen = torch.randint(
        0, int(levels.shape[0]), indices.shape, device=indices.device
    )
    chosen_level = levels[chosen]
    chosen_basis = basis[chosen]
    current = (
        torch.div(indices, chosen_basis, rounding_mode="floor") % chosen_level
    )
    step = torch.where(
        torch.rand(indices.shape, device=indices.device) < 0.5,
        -torch.ones_like(current),
        torch.ones_like(current),
    )
    moved = current + step
    moved = torch.where(moved < 0, current + 1, moved)
    moved = torch.where(moved >= chosen_level, current - 1, moved)
    return indices + (moved - current) * chosen_basis


def select_token_from_logits(
    logits: torch.Tensor,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
) -> torch.Tensor:
    """Pick token indices from ``(..., codebook_size)`` logits.

    ``temperature=0`` takes the argmax token; above 0 the logits are
    divided by it -- above 1 flattening the distribution, below 1
    sharpening it -- and one index is drawn per position: multinomial
    over the softmax, after ``top_k`` and ``top_p`` filtering.

    Args:
        logits: ``(..., codebook_size)``.
        temperature: 0 takes the argmax token.
        top_k: If above 0, keep only the k highest-probability tokens.
        top_p: If below 1, keep the smallest set whose cumulative
            probability reaches it.

    Returns:
        Indices shaped like ``logits`` without its last axis.
    """
    if temperature <= 0.0:
        return logits.argmax(dim=-1)

    original_shape = logits.shape[:-1]
    codebook_size = logits.shape[-1]
    logits = logits.reshape(-1, codebook_size)

    if temperature != 1.0:
        logits = logits / temperature

    if top_k > 0:
        top_k = min(top_k, codebook_size)
        drop = logits < torch.topk(logits, top_k, dim=-1)[0][..., -1, None]
        logits = logits.masked_fill(drop, float("-inf"))

    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(
            logits, descending=True, dim=-1
        )
        cumulative = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        # Shift right so the most likely token always survives.
        sorted_drop = cumulative > top_p
        sorted_drop[..., 1:] = sorted_drop[..., :-1].clone()
        sorted_drop[..., 0] = False
        drop = sorted_drop.scatter(
            dim=-1, index=sorted_indices, src=sorted_drop
        )
        logits = logits.masked_fill(drop, float("-inf"))

    probs = F.softmax(logits, dim=-1)
    selected = torch.multinomial(probs, num_samples=1).squeeze(-1)
    return selected.reshape(original_shape)
