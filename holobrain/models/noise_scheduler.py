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

from types import SimpleNamespace
from typing import NamedTuple

import torch
from torch.distributions import Beta


class FlowMatchingSchedulerOutput(NamedTuple):
    """Result of one flow matching Euler step."""

    prev_sample: torch.Tensor


class FlowMatchingScheduler:
    """Linear flow matching with clean-sample prediction for HoloBrain.

    Uses ``x_t = (1 - sigma) * x_0 + sigma * noise``, where
    ``sigma = t / (num_train_timesteps - 1)``. Thus ``t = 0`` is clean
    and the largest training timestep is pure noise. Inference follows a
    uniform schedule from pure noise to the clean sample using Euler steps.

    Training timesteps are drawn from ``Beta(beta_alpha, beta_beta)`` over
    sigma, so the defaults bias sampling toward the high-noise end.

    Args:
        num_train_timesteps (int, optional): Number of training timesteps,
            at least two. Default is 1000.
        prediction_type (str, optional): Only ``"sample"`` is supported,
            matching the decoder's clean-action output. Default is "sample".
        beta_alpha (float, optional): First Beta concentration for training
            timestep sampling. Values above ``beta_beta`` favour high noise.
            Default is 1.5.
        beta_beta (float, optional): Second Beta concentration. Equal
            concentrations of 1.0 reproduce uniform sampling. Default is 1.0.
    """

    def __init__(
        self,
        num_train_timesteps: int = 1000,
        prediction_type: str = "sample",
        beta_alpha: float = 1.5,
        beta_beta: float = 1.0,
    ) -> None:
        if num_train_timesteps < 2:
            raise ValueError("num_train_timesteps must be at least 2")
        if prediction_type != "sample":
            raise ValueError('Only prediction_type="sample" is supported')
        if beta_alpha <= 0 or beta_beta <= 0:
            raise ValueError("beta_alpha and beta_beta must be positive")
        self.config = SimpleNamespace(
            num_train_timesteps=num_train_timesteps,
            prediction_type=prediction_type,
            beta_alpha=beta_alpha,
            beta_beta=beta_beta,
        )
        self.num_inference_steps: int | None = None
        self.timesteps = torch.empty(0)
        self.sigmas = torch.empty(0)

    def sample_timesteps(
        self,
        batch_size: int,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        """Draw training timesteps from the configured Beta distribution."""
        concentration1 = torch.full(
            (batch_size,), self.config.beta_alpha, device=device
        )
        concentration0 = torch.full(
            (batch_size,), self.config.beta_beta, device=device
        )
        sigma = Beta(concentration1, concentration0).sample()
        return (sigma * (self.config.num_train_timesteps - 1)).round().long()

    def add_noise(
        self,
        original_samples: torch.Tensor,
        noise: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        """Mix clean samples with noise using one timestep per batch item."""
        sigma = timesteps.to(
            device=original_samples.device, dtype=torch.float32
        ) / (self.config.num_train_timesteps - 1)
        sigma = sigma.to(original_samples.dtype)
        while sigma.ndim < original_samples.ndim:
            sigma = sigma.unsqueeze(-1)
        return torch.lerp(original_samples, noise, sigma)

    def set_timesteps(
        self,
        num_inference_steps: int,
        device: torch.device | str | None = None,
    ) -> None:
        """Set descending inference timesteps with a final clean endpoint."""
        if num_inference_steps < 1:
            raise ValueError("num_inference_steps must be positive")
        self.num_inference_steps = num_inference_steps
        self.sigmas = torch.linspace(
            1, 0, num_inference_steps + 1, device=device
        )
        self.timesteps = self.sigmas[:-1] * (
            self.config.num_train_timesteps - 1
        )

    def step(
        self,
        model_output: torch.Tensor,
        timestep: torch.Tensor | float | int,
        sample: torch.Tensor,
    ) -> FlowMatchingSchedulerOutput:
        """Advance using a clean prediction and a configured timestep.

        With velocity ``v = (sample - model_output) / sigma``, the Euler
        update is ``model_output + sigma_next / sigma * (sample -
        model_output)``. The last step therefore returns the clean prediction.
        """
        if self.num_inference_steps is None:
            raise ValueError("Call set_timesteps before step")
        step_index = (self.timesteps == timestep).nonzero().item()
        ratio = (self.sigmas[step_index + 1] / self.sigmas[step_index]).to(
            sample
        )
        prev_sample = torch.lerp(model_output.to(sample), sample, ratio)
        return FlowMatchingSchedulerOutput(prev_sample=prev_sample)
