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

import torch
from torch import nn

logger = logging.getLogger(__name__)


class RTCInferencePlugin(nn.Module):
    """Real-time chunking (RTC) for asynchronous inference.

    When a new action chunk is predicted, part of the previous chunk has not
    been executed yet. Those leading steps are replaced with the previous
    prediction and conditioned on ``t = 0``, so the model reads them as clean
    context rather than something to denoise, and the executed trajectory
    stays continuous across chunk boundaries.

    Requires a model trained with ``chunkwise_t_enabled``, unless
    ``max_horizon`` is set: then the previous prediction is additionally faded
    out between the delay horizon and ``max_horizon``, which is what models
    trained without the flag need to keep chunk boundaries smooth.

    ``chunk_size`` and ``num_chunk`` are not model metadata the plugin can
    recover on its own, so ``forward`` takes ``chunk_size`` and records both
    for ``chunkwise_timesteps`` to reuse. The decoder always calls ``forward``
    first, to seed the initial noise.
    """

    def __init__(self, max_horizon=32):
        super().__init__()
        self.max_horizon = max_horizon
        self.chunk_size = None
        self.num_chunk = None

    def prefix_chunks(self, remaining_actions, delay_horizon):
        """Number of leading chunks to take from ``remaining_actions``.

        Whole chunks only: a partial tail would write padding into slots the
        model reads as clean context.

        Args:
            remaining_actions (torch.Tensor): Unexecuted actions from last
                time, (B, N_r, N_j, C_rtc).
            delay_horizon (int): Leading steps to protect (system latency).
        """
        usable = (
            remaining_actions.shape[1] // self.chunk_size
        ) * self.chunk_size
        slots = int(min(int(delay_horizon), usable))
        # Round up: any slot inside the window makes the whole chunk prefix.
        prefix_chunks = (slots + self.chunk_size - 1) // self.chunk_size
        return min(prefix_chunks, self.num_chunk)

    def forward(self, pred, remaining_actions, delay_horizon, chunk_size):
        """Merge the unexecuted actions into ``pred`` over the delay horizon.

        The prefix chunks are taken from ``remaining_actions`` outright. With
        ``max_horizon`` set, the steps between the prefix and ``max_horizon``
        fade from the previous prediction to the new one instead of switching
        over in one step; beyond ``max_horizon`` ``pred`` is left alone.

        Args:
            pred (torch.Tensor): Actions to merge into, (B, N_p, N_j, C).
            remaining_actions (torch.Tensor): Unexecuted actions from last
                time, (B, N_r, N_j, C_rtc).
            delay_horizon (int): Leading steps to protect (system latency).
            chunk_size (int): Steps per chunk, from the model.
        """
        self.chunk_size = chunk_size
        self.num_chunk = pred.shape[1] // chunk_size
        slots = (
            self.prefix_chunks(remaining_actions, delay_horizon)
            * self.chunk_size
        )
        rtc_dim = remaining_actions.shape[-1]
        pred[:, :slots, :, :rtc_dim] = remaining_actions[:, :slots]

        if self.max_horizon is None:
            return pred

        stop = min(
            pred.shape[1], remaining_actions.shape[1], int(self.max_horizon)
        )
        if slots >= stop:
            logger.warning(
                "Prefix reaches %d but the fade would end at %d "
                "(remaining_actions: %d, max_horizon: %s), so nothing is "
                "faded; motion may jitter.",
                slots,
                stop,
                remaining_actions.shape[1],
                self.max_horizon,
            )
            return pred
        # Convex decay, so the new prediction takes over faster than a linear
        # ramp would.
        ci = torch.linspace(1, 0, stop - slots + 2, device=pred.device)[1:-1]
        w = (ci * (torch.exp(ci) - 1) / (torch.e - 1)).to(pred)[:, None, None]
        pred[:, slots:stop, :, :rtc_dim] = (
            w * remaining_actions[:, slots:stop]
            + (1 - w) * pred[:, slots:stop, :, :rtc_dim]
        )
        return pred

    def chunkwise_timesteps(self, t, bs, remaining_actions, delay_horizon):
        """Expand scalar ``t`` to [bs, num_chunk], ``t = 0`` on the prefix."""
        n = self.prefix_chunks(remaining_actions, delay_horizon)
        chunk_idx = torch.arange(self.num_chunk, device=t.device)
        t_per_chunk = torch.where(chunk_idx < n, torch.zeros_like(t), t)
        return t_per_chunk[None].expand(bs, -1)
