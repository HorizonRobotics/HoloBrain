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

"""The rollout K/V memory of one decode loop.

One :class:`DecodeKVCache` instance holds the key/value tensors a
single decode rollout reads. It is built empty at the width the
rollout will reach and written as the loop produces tokens, so the
predictor's attention reads one pair of tensors of one shape from the
first step to the last.
"""

import torch

__all__ = ["DecodeKVCache"]


class DecodeKVCache:
    """Key/value memory for one temporal-joint attention layer.

    The buffer is pre-allocated at the rollout's final joint width
    ``M`` and left zeroed; each decode step writes its tokens' K/V into
    the slots their flat positions own. A slot that no step has written
    yet reads as zero, which the attention mask must block -- a query
    at decode step ``d`` sees only keys at steps below ``d``, all
    already written, so an unwritten slot never reaches a softmax.

    The state prefix -- the robot history's K/V, known before the loop
    starts -- is written into its trailing slots at build time and
    never touched again.

    ``k`` is ``(B, H, M, T_k, head_dim)`` and ``v`` is
    ``(B, H, M * T_k, head_dim)`` with ``T_k = 1``: the same buffer
    with the joint axis folded in, M-major, so one flat index addresses
    both -- slot ``i`` is ``k[:, :, i, 0]`` and ``v[:, :, i]``.

    One instance belongs to one layer of one rollout and is written
    only inside that rollout's loop, so writes mutate the buffer in
    place. ``__init__`` makes both buffers contiguous so ``write``'s
    flat views alias them rather than copying.
    """

    def __init__(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        prefix_len: int,
    ):
        """Build the cache around an already-written state prefix.

        Args:
            k: ``(B, H, M, 1, head_dim)`` -- zeroed, or carrying the
                state prefix in its last ``prefix_len`` slots.
            v: ``(B, H, M, head_dim)`` -- the same buffer's value view,
                the joint axis folded in.
            prefix_len: How many of the trailing slots hold the state
                prefix; steps write only into slots below it.
        """
        assert k.dim() == 5 and k.shape[3] == 1, (
            f"k must be (B, H, M, 1, head_dim); got {tuple(k.shape)}"
        )
        assert (
            v.dim() == 4
            and v.shape[0] == k.shape[0]
            and v.shape[1] == k.shape[1]
            and v.shape[2] == k.shape[2]
            and v.shape[3] == k.shape[4]
        ), (
            f"v must be (B, H, M, head_dim) matching k; got {tuple(v.shape)} "
            f"against k {tuple(k.shape)}"
        )
        self.k = k.contiguous()
        self.v = v.contiguous()
        self.prefix_len = int(prefix_len)
        self._num_joints = k.shape[2]

    @property
    def num_joints(self) -> int:
        """The key axis width ``M``, prefix included."""
        return self._num_joints

    def write(
        self,
        new_k: torch.Tensor,
        new_v: torch.Tensor,
        slot_indices: torch.Tensor,
    ) -> None:
        """Write one step's K/V into its slots.

        The write is in-place: the cache belongs to one layer of one
        rollout and nothing else reads its buffers between steps.

        Args:
            new_k: ``(B, H, n_new, 1, head_dim)`` for this step's
                tokens, RoPE already applied.
            new_v: ``(B, H, n_new, head_dim)`` -- the same tokens'
                values, the joint axis folded in to match ``v``.
            slot_indices: ``(n_new,)`` flat slot per token. Must be
                unique: ``index_copy_`` leaves the winner among
                duplicates unspecified, and a decode caller derives
                slots from flat token positions, so a duplicate means
                two tokens were assigned one position -- a layout bug
                rather than something to tolerate.
        """
        B, H, M, _, hd = self.k.shape  # noqa: N806
        n_new = new_k.shape[2]
        assert new_k.dim() == 5 and new_k.shape[3] == 1, (
            f"new_k must be (B, H, n_new, 1, head_dim); got "
            f"{tuple(new_k.shape)}"
        )
        assert (
            new_v.dim() == 4
            and new_v.shape[0] == new_k.shape[0]
            and new_v.shape[1] == new_k.shape[1]
            and new_v.shape[2] == new_k.shape[2]
            and new_v.shape[3] == new_k.shape[4]
        ), (
            f"new_v must be (B, H, n_new, head_dim) matching new_k; got "
            f"{tuple(new_v.shape)} against new_k {tuple(new_k.shape)}"
        )
        assert slot_indices.dim() == 1 and slot_indices.shape[0] == n_new, (
            "slot_indices must be a 1-D tensor with one slot per new "
            f"column; got shape {tuple(slot_indices.shape)} for "
            f"n_new={n_new}."
        )
        assert int(slot_indices.unique().numel()) == int(
            slot_indices.numel()
        ), (
            "slot_indices must contain unique slots; duplicates make "
            "index_copy nondeterministic. Got "
            f"{int(slot_indices.numel()) - int(slot_indices.unique().numel())}"
            " repeated entries."
        )
        assert int(slot_indices.max()) < M - self.prefix_len, (
            f"slot_indices max {int(slot_indices.max())} is out of range "
            f"for the {M - self.prefix_len} writable slots below the "
            f"prefix."
        )
        assert int(slot_indices.min()) >= 0, (
            "slot_indices must be non-negative, got "
            f"{int(slot_indices.min())}."
        )
        # Both buffers are contiguous by construction, so these views
        # alias them and the scatter mutates the cache in place.
        self.k.view(B, H, M, hd).index_copy_(
            2, slot_indices, new_k.reshape(B, H, n_new, hd)
        )
        self.v.index_copy_(2, slot_indices, new_v.reshape(B, H, n_new, hd))

    def read(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the buffer pair a temporal-joint ``attend`` reads."""
        return (self.k, self.v)
