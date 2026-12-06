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

"""Robust residual finite scalar quantization.

This module combines the per-stage residual rescaling proposed in *Robust
Residual Finite Scalar Quantization for Neural Compression* (arXiv:2508.15860)
with a hidden-space residual path.  The latter is important when FSQ uses a
small codebook dimension (for example four dimensions for levels
``[8, 5, 5, 5]``) to quantize a much wider model feature.

``residual_in_hidden`` selects where the residual chain runs.

With ``residual_in_hidden=True`` every stage gets its own projection: it
projects the current hidden-space residual into the FSQ codebook dimension,
conditions and quantizes it, projects the code back, and subtracts in hidden
space. Each stage then learns a new low-dimensional view of what remains.

With the default ``residual_in_hidden=False`` a single shared projection
carries the input into codebook dimension once and the chain runs there,
subtracting the decoded code, as
:class:`vector_quantize_pytorch.ResidualFSQ` does. Every stage refines the
same subspace.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

try:
    from vector_quantize_pytorch.finite_scalar_quantization import FSQ
except ImportError as exc:
    FSQ = None
    _FSQ_IMPORT_ERROR = exc
else:
    _FSQ_IMPORT_ERROR = None


class RobustResidualFSQ(nn.Module):
    """Residual FSQ with per-stage rescaling and hidden-space subtraction.

    Each stage divides its residual by ``levels ** -stage`` before
    quantisation and multiplies it back after, so later stages quantise
    progressively smaller corrections at full codebook resolution.

    Args:
        levels: Scalar levels whose product is each stage's codebook size.
        num_quantizers: Number of residual quantization stages.
        dim: Hidden feature dimension.
        residual_in_hidden: When true, use independent per-stage projections
            and subtract decoded contributions in ``dim``. When false, use one
            shared projection and run the residual chain in the FSQ
            dimension.
        continuous_bottleneck: Bypass FSQ discretisation while preserving the
            projection, rescaling, residual, and decoder path. Returned
            indices are dummy ``-1`` values and cannot reconstruct output.
    """

    def __init__(
        self,
        *,
        levels: list[int],
        num_quantizers: int,
        dim: int,
        residual_in_hidden: bool = False,
        continuous_bottleneck: bool = False,
    ) -> None:
        super().__init__()
        self._ensure_fsq_available()
        if num_quantizers < 1:
            raise ValueError("num_quantizers must be positive")
        self.levels = list(levels)
        self.codebook_dim = len(levels)
        # Hidden feature dimension — can be much larger than codebook_dim
        # when using per-stage projections (residual_in_hidden=True).
        self.dim = dim
        self.num_quantizers = num_quantizers
        self.residual_in_hidden = residual_in_hidden
        self.continuous_bottleneck = continuous_bottleneck

        # One FSQ stage per quantizer.  ``preserve_symmetry=True`` ensures
        # the FSQ round-to-nearest-level is symmetric around zero, which
        # matters for residual quantization where inputs can be positive
        # or negative with equal probability.
        self.layers = nn.ModuleList(
            [
                FSQ(
                    levels=levels,
                    dim=self.codebook_dim,
                    preserve_symmetry=True,
                    bound_hard_clamp=True,
                )
                for _ in range(num_quantizers)
            ]
        )
        # Safety check: if the installed FSQ version added internal
        # projections (``has_projections``), our external projections
        # would double-count the transform, so we reject that.
        if not all(not layer.has_projections for layer in self.layers):
            raise RuntimeError("internal FSQ stages must not add projections")
        self.codebook_size = self.layers[0].codebook_size

        # --- Projections between hidden dim and codebook dim ---
        # When residual_in_hidden=True, every stage has its own projection
        # pair so each stage can attend to a different subspace of the
        # hidden residual.  When False we share a single pair across all
        # stages (paper-style ablation).
        projection_count = num_quantizers if residual_in_hidden else 1
        self.project_in = nn.ModuleList(
            [
                nn.Linear(self.dim, self.codebook_dim)
                for _ in range(projection_count)
            ]
        )
        # The bias offsets the reconstruction rather than any one stage's
        # delta, so it lives on the first projection alone.
        self.project_out = nn.ModuleList(
            [
                nn.Linear(
                    self.codebook_dim,
                    self.dim,
                    bias=index == 0,
                )
                for index in range(projection_count)
            ]
        )

        # --- Input soft clamp ---
        # Input bound per codebook dimension, ``1 + 1/(levels-1)``: one
        # half grid step beyond the top code.
        levels_tensor = torch.tensor(levels, dtype=torch.float32)
        self.register_buffer(
            "soft_clamp_input_value",
            1.0 + 1.0 / (levels_tensor - 1.0),
            persistent=False,
        )

        # --- Per-stage rescaling ---
        # Deterministic per-level buffers that divide the residual by
        # ``levels^{-stage}`` before quantisation and multiply it back
        # after — a decay making later stages quantise progressively
        # smaller corrections. Not learnable. Stage 0's factor is exactly
        # 1.0, so the first stage quantises its raw residual.
        stage_scales = torch.stack(
            [levels_tensor**-stage for stage in range(num_quantizers)]
        )
        self.register_buffer("stage_scales", stage_scales, persistent=False)

        # --- Per-stage input projection scale ---
        # ``_condition`` multiplies stage ``k``'s projected residual by
        # ``levels^{stage}``, so each stage's projection is initialised at
        # the matching inverse scale to keep its input inside the FSQ's
        # hard clamp. Initialisation only; ``project_out`` is left alone.
        if residual_in_hidden:
            with torch.no_grad():
                for stage, projection in enumerate(self.project_in):
                    stage_scale = levels_tensor**-stage
                    projection.weight.mul_(stage_scale[:, None])
                    projection.bias.mul_(stage_scale)

    @staticmethod
    def _ensure_fsq_available():
        if FSQ is None:
            raise ImportError(
                "Building `RobustResidualFSQ` requires `vector_quantize_"
                "pytorch`, which ships with the `holobrain_0` extra."
            ) from _FSQ_IMPORT_ERROR

    def _soft_clamp(self, value: torch.Tensor) -> torch.Tensor:
        """Squash a codebook-space tensor into the FSQ's representable range.

        ``tanh`` towards ``±(1 + 1/(levels-1))`` per dimension, one half
        grid step beyond the top code. Values at or past the top code
        quantize to it.
        """
        bound = self.soft_clamp_input_value.to(value)
        return (value / bound).tanh() * bound

    def _condition(self, stage: int, value: torch.Tensor) -> torch.Tensor:
        """Rescale a residual into the FSQ input range **before** FSQ.

        Divides by ``levels^{-stage}``, a deterministic decay that expands
        later-stage residuals in proportion to the codebook granularity.
        """
        # stage_scales[stage] = levels^{-stage}, shape (codebook_dim,)
        return value / self.stage_scales[stage].to(value)

    def _invert_condition(
        self, stage: int, value: torch.Tensor
    ) -> torch.Tensor:
        """Undo :meth:`_condition` **after** FSQ quantisation.

        Multiplies back by ``levels^{-stage}`` so decoded codes are
        expressed in the original residual's scale.
        """
        return value * self.stage_scales[stage].to(value)

    def _projection_index(self, stage: int) -> int:
        """Index into the projection ModuleLists for a given stage.

        With per-stage projections (residual_in_hidden=True) each stage
        gets its own index.  With a shared projection (residual_in_hidden=
        False) every stage maps to index 0.
        """
        return stage if self.residual_in_hidden else 0

    def _decode_stage(self, stage: int, code: torch.Tensor) -> torch.Tensor:
        """Invert conditioning, then project a stage's FSQ code to hidden."""
        code = self._invert_condition(stage, code)
        return self._project_decoded_stage(stage, code)

    def _project_decoded_stage(
        self, stage: int, decoded_code: torch.Tensor
    ) -> torch.Tensor:
        """Project one decoded stage, adding the bias only at stage zero.

        Stages contribute deltas that sum to the reconstruction, so the
        offset belongs to the sum. Prefix reconstruction decodes partial
        sums against the same target, so every prefix carries that one
        offset.
        """
        project_out = self.project_out[self._projection_index(stage)]
        decoded_code = decoded_code.to(dtype=project_out.weight.dtype)
        bias = project_out.bias if stage == 0 else None
        return F.linear(decoded_code, project_out.weight, bias)

    def _sequence_input(
        self, value: torch.Tensor
    ) -> tuple[torch.Tensor, tuple[int, ...]]:
        """Reshape input to ``(B, N, dim)`` for the quantization loop.

        All spatial dimensions are flattened into the sequence dimension
        N, yielding ``(B, N, dim)`` — the format expected by the
        per-stage FSQ layers.
        """
        if value.shape[-1] != self.dim:
            raise ValueError(
                f"expected feature dimension {self.dim}, got {value.shape[-1]}"
            )
        original_shape = value.shape
        return value.reshape(value.shape[0], -1, self.dim), original_shape

    def _restore_output(
        self,
        quantized: torch.Tensor,
        indices: torch.Tensor,
        original_shape: tuple[int, ...],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Undo the reshape applied by :meth:`_sequence_input`.

        Unflattens the sequence dim back to the original spatial shape,
        and reshapes the already-stacked stage indices to
        ``(B, ..., num_Q)``.
        """
        quantized = quantized.reshape(original_shape)
        indices = indices.reshape(*original_shape[:-1], self.num_quantizers)
        return quantized, indices

    def get_codes_from_indices(self, indices: torch.Tensor) -> torch.Tensor:
        """Decode individual hidden-space stage contributions from indices.

        This is the fine-grained decode: it returns each stage's
        contribution **separately** as a tensor of shape
        ``(num_Q, B, ..., dim)``.  Stages whose index is ``-1`` produce a
        zero contribution.

        Supports **partial** decoding: if ``indices`` contains fewer
        stages than ``num_quantizers``, the missing stages are padded
        with ``-1``.
        """
        if indices.shape[-1] > self.num_quantizers:
            raise ValueError("indices contain more stages than this quantizer")

        index_shape = indices.shape[:-1]
        flat_indices = indices.reshape(-1, indices.shape[-1])
        # Pad missing stages with -1 so all stages can be iterated.
        if flat_indices.shape[-1] < self.num_quantizers:
            padding = flat_indices.new_full(
                (
                    flat_indices.shape[0],
                    self.num_quantizers - flat_indices.shape[-1],
                ),
                -1,
            )
            flat_indices = torch.cat([flat_indices, padding], dim=-1)

        stage_outputs = []
        for stage, layer in enumerate(self.layers):
            stage_indices = flat_indices[:, stage]
            dropped = stage_indices == -1
            # Use index 0 for dropped stages to avoid out-of-bounds,
            # then mask the result to zero.
            safe_indices = stage_indices.masked_fill(dropped, 0)
            code = layer.indices_to_codes(safe_indices)
            contribution = self._decode_stage(stage, code)
            contribution = contribution.masked_fill(dropped[:, None], 0.0)
            stage_outputs.append(contribution.reshape(*index_shape, self.dim))

        return torch.stack(stage_outputs, dim=0)

    def get_output_from_indices(self, indices: torch.Tensor) -> torch.Tensor:
        """Decode and sum all non-dropped quantizer stages.

        Convenience wrapper around :meth:`get_codes_from_indices` that
        reduces across stages. Reproduces ``forward``'s quantized output
        for the given indices, except under ``continuous_bottleneck``,
        whose ``-1`` indices decode to zero.
        """
        return self.get_codes_from_indices(indices).sum(dim=0)

    def forward(
        self,
        value: torch.Tensor,
        return_all_codes: bool = False,
    ):
        """Quantize a hidden feature and return its codes and stage indices.

        The residual quantization loop proceeds as follows for each stage:

        1. **Project** the current residual into the FSQ codebook dimension
           (only when ``residual_in_hidden=True``; otherwise the residual
           already lives in codebook dim from a shared first projection).
        2. **Rescale** the projected input to match the FSQ valid range.
        3. **Quantize** via FSQ → produces discretised codes and flat
           indices.
        4. **Invert the rescale** to return codes to the residual's
           original magnitude.
        5. **Project back** to hidden dim, producing the ``contribution``
           that will be summed into the output and subtracted from the
           residual.
        6. **Subtract** the decoded contribution (stop-gradient) from the
           residual so the next stage quantises the remaining error.

        The stop-gradient on the subtracted term keeps each stage's
        gradient out of the stages before it: without it, stage *k*'s
        reconstruction would also pull on the parameters of stages
        0…*k-1* through the residual chain.

        When ``residual_in_hidden=False`` the residual lives in FSQ dim
        and subtraction happens there (with the decoded FSQ code, not the
        projected-back hidden contribution).

        Args:
            value: Input tensor of shape ``(B, ..., dim)``.
            return_all_codes: If true, also return per-stage hidden-space
                contributions as a ``(num_Q, B, ..., dim)`` tensor.

        Returns:
            ``(quantized, indices)`` when ``return_all_codes`` is False,
            or ``(quantized, indices, all_codes)`` when True.
        """
        value, original_shape = self._sequence_input(value)

        # Initialise the residual.
        # - hidden-space mode: residual = raw input (dim-wide)
        # - shared-projection mode: residual = projected input (codebook-dim)
        residual = (
            value if self.residual_in_hidden else self.project_in[0](value)
        )

        # The clamp is defined in codebook space. In shared mode the
        # residual already lives there, so clamping it here also seeds the
        # residual chain; hidden mode clamps stage zero's projected input
        # below, since its residual is dim-wide.
        if not self.residual_in_hidden:
            residual = self._soft_clamp(residual)

        quantized_out = torch.zeros_like(value)
        all_indices = []
        all_codes = []

        for stage, layer in enumerate(self.layers):
            projection_index = self._projection_index(stage)

            # Step 1: project residual → FSQ codebook dim (if hidden mode)
            stage_input = (
                self.project_in[projection_index](residual)
                if self.residual_in_hidden
                else residual
            )
            if self.residual_in_hidden and stage == 0:
                stage_input = self._soft_clamp(stage_input)

            # Step 2: condition to match FSQ input distribution
            conditioned = self._condition(stage, stage_input)

            # Step 3: FSQ quantisation → (code, flat_index), or bypass
            # discretisation for the continuous-bottleneck upper bound.
            if self.continuous_bottleneck:
                code = conditioned
                indices = torch.full(
                    value.shape[:2],
                    -1,
                    device=value.device,
                    dtype=torch.long,
                )
            else:
                code, indices = layer(conditioned)

            # Step 4: invert conditioning on the quantised code
            decoded_code = self._invert_condition(stage, code)

            # Step 5: project decoded code back to hidden dim
            contribution = self._project_decoded_stage(stage, decoded_code)

            # Step 6: subtract from residual (with stop-gradient), so
            # this stage's gradient does not reach earlier stages
            # through the residual chain.
            residual = residual - (
                contribution.detach()
                if self.residual_in_hidden
                else decoded_code.detach()
            )

            # Accumulate this stage's reconstructed contribution.
            quantized_out = quantized_out + contribution
            all_indices.append(indices)
            if return_all_codes:
                all_codes.append(contribution)

        # Stack per-stage indices into a flat index tensor.
        indices = torch.stack(all_indices, dim=-1)
        # Restore the original spatial shape.
        quantized_out, indices = self._restore_output(
            quantized_out, indices, original_shape
        )
        result = (quantized_out, indices)
        if not return_all_codes:
            return result

        # Optional: return per-stage hidden-space codes.
        codes = torch.stack(all_codes, dim=0)
        codes = codes.reshape(self.num_quantizers, *original_shape)
        return (*result, codes)
