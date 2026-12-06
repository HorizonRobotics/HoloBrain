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

"""The discrete decoder's token-grid layout.

Every output cell ``(virtual_joint, latent_chunk, quantizer_stage)`` owns
two transformer positions: a *code* position carrying the cell's quantizer
code, and a *cue* position carrying only the cell's identity. Logits are
read from the cue alone. Code and cue share a decode step, which is
what stops a cue from reading its own answer.

The grid is ``(V, P)`` -- ``V`` virtual-joint rows of ``P`` positions --
flattened virtual-joint-major so that
``flat_index = virtual_joint * P + column``. Attention reshapes the flat
mask against a key axis that gives each virtual joint ``P`` contiguous
columns, and recovers the row as ``flat_index // P`` when writing the
decode cache.

Symbols used throughout:

- ``V``: virtual-joint count, runtime batch data;
- ``T_c``: latent action-chunk count;
- ``Q``: total quantizer-stage count;
- ``Q_in``: stages materialized on the code stream;
- ``D``: decode-step count;
- ``P = T_c * Q_in + T_c * Q``: positions per virtual joint -- the first
  term is the code positions, one per chunk and input stage, and the
  second is the cues, one per chunk and stage. Each virtual joint owns a
  row because it predicts its own token stream;
- ``L = V * P``: flattened grid length;
- ``J``: real joints; ``T_h``: state-history steps; ``C``: channels.

``H`` is reserved for attention heads, so state history is ``T_h``.
"""

from __future__ import annotations
import logging
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch

from holobrain.models.discrete_decoder.schedule import (
    DECODE_AXES,
    DecodeSchedule,
)

__all__ = [
    "TokenGridLayout",
    "TokenGridLayoutBuilder",
    "VirtualJointDelayOrder",
    "virtual_joint_delay_ordinals",
]

logger = logging.getLogger(__name__)

#: Policies for the ordinal each virtual joint takes on the ``vJ`` axis.
VirtualJointDelayOrder = (
    "virtual_joint_index",
    "chain_pos",
    "chain_pos_then_chain",
    "chain_then_chain_pos",
)


def virtual_joint_delay_ordinals(
    virtual_joint_count: int,
    device: torch.device,
    order_by: str = "virtual_joint_index",
    reverse: bool = False,
    chain_context: Optional[Tuple[Tuple[int, ...], Tuple[float, ...]]] = None,
) -> torch.Tensor:
    """Return the ``vJ``-axis coordinate of each virtual joint, shape ``(V,)``.

    Under ``"virtual_joint_index"`` this is ``arange(V)`` -- the layout row
    order, which carries no kinematic meaning. The other policies build an
    ordinal from chain membership and within-chain position, then compact
    it.

    The chain-aware policies combine chain and within-chain slot
    arithmetically, which leaves gaps when chains have unequal lengths:
    chains of size ``[1, 3]`` give raw ordinals ``[0, 1, 3, 5]`` and
    ``[0, 3, 4, 5]``, whose maxima exceed ``V - 1``. Compacting re-ranks
    them densely, keeping the joints in the same order and lowering ``D``
    by dropping steps at which no cue fires.

    Args:
        virtual_joint_count: ``V``.
        device: Device for the returned tensor.
        order_by: One of :data:`VirtualJointDelayOrder`.
        reverse: Count each chain's ordinal from the end of its link list
            rather than the start. That list order is a declaration
            convention, not a kinematic root.
        chain_context: ``(chain_index, chain_offset)``, one entry per
            virtual joint. Required by every policy but the default.

    Returns:
        Long tensor of ordinals, dense in ``[0, n_unique)``.

    Raises:
        ValueError: If ``order_by`` is unknown.
        AssertionError: If a chain-aware policy is asked for without
            ``chain_context``.
    """
    if order_by not in VirtualJointDelayOrder:
        raise ValueError(
            f"virtual_joint_delay_order_by must be one of "
            f"{list(VirtualJointDelayOrder)}; got {order_by!r}."
        )
    if order_by == "virtual_joint_index":
        return torch.arange(virtual_joint_count, device=device)

    assert chain_context is not None, (
        f"virtual_joint_delay_order_by={order_by!r} needs the batch's chain "
        "structure, but the layout was built without it."
    )
    chain_index_raw, chain_offset_raw = chain_context
    chain_index = torch.tensor(
        chain_index_raw, dtype=torch.long, device=device
    )

    # Rank of each joint along its own chain. Joints are ordered by their
    # offset along the chain; joints sharing an offset keep virtual-joint
    # index order, so the rank does not depend on sort stability.
    chain_slot = torch.zeros(
        virtual_joint_count, dtype=torch.long, device=device
    )
    chain_length = torch.zeros_like(chain_slot)
    for chain in sorted(set(chain_index_raw)):
        members = [
            i
            for i in range(virtual_joint_count)
            if chain_index_raw[i] == chain
        ]
        members.sort(key=lambda i: (chain_offset_raw[i], i))
        if reverse:
            members.reverse()
        for rank, member in enumerate(members):
            chain_slot[member] = rank
            chain_length[member] = len(members)

    chain_count = len(set(chain_index_raw))
    max_chain_length = int(chain_length.max())
    if order_by == "chain_pos":
        raw = chain_slot
    elif order_by == "chain_pos_then_chain":
        raw = chain_slot * chain_count + chain_index
    else:  # chain_then_chain_pos
        raw = chain_index * max_chain_length + chain_slot
    # The inverse index of torch.unique is each element's rank among the
    # sorted distinct values, which is the dense ordinal.
    _, dense_ordinal = torch.unique(raw, sorted=True, return_inverse=True)
    return dense_ordinal


@dataclass(frozen=True)
class TokenGridLayout:
    """Immutable token-grid geometry for one virtual-joint count.

    Built only through :meth:`TokenGridLayoutBuilder.build`, which caches
    the result. Every field is a function of the fixed geometry, the
    schedule and ``V``.
    """

    #: ``V``.
    virtual_joint_count: int
    #: Row width ``P``.
    pos_per_virtual_joint: int
    #: Flattened position count ``L = V * P``.
    total_pos_count: int
    #: Number of decode steps ``D``.
    delay_level_count: int
    #: Latent chunk of each entry, shape ``(L,)``, peaking at ``T_c - 1``.
    latent_chunk_idx: torch.Tensor
    #: Row per entry, shape ``(L,)``.
    virtual_joint_idx: torch.Tensor
    #: Stage per entry, shape ``(L,)``. Valid on both streams.
    quantizer_stage_idx: torch.Tensor
    #: Decode step per entry, shape ``(L,)``.
    delay_level: torch.Tensor
    #: True at cue positions, shape ``(L,)``.
    is_cue: torch.Tensor
    #: Column within the row, shape ``(L,)``.
    column_idx: torch.Tensor
    #: Flat index of each cell's cue, shape ``(T_c, V, Q)``. Total,
    #: since every cell has a cue.
    cue_grid_to_flat_idx: torch.Tensor
    #: Flat index of each cell's code position, shape ``(T_c, V, Q)``,
    #: ``-1`` at stages ``>= Q_in``.
    code_grid_to_flat_idx: torch.Tensor
    #: ``(L, L)`` boolean, True meaning blocked. The diagonal stays
    #: open so no query is fully masked.
    blocked_attn_mask: torch.Tensor

    # ------------------------------------------------------------------
    # The flattened key axis
    # ------------------------------------------------------------------

    def action_and_state_key_layout(
        self,
        batch_size: int,
        real_joint_count: int,
        hist_steps: int,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Describe the key axis shared by training and decode.

        The keys are one axis of ``V*P + J*T_h`` columns: the action grid
        in virtual-joint-major order, then the robot-state prefix in
        joint-major order. A virtual joint spans ``P`` positions and a
        real joint ``T_h``, so the joint x time product is laid out flat,
        one time step per column.

        Args:
            batch_size: ``B``.
            real_joint_count: ``J``.
            hist_steps: ``T_h``.
            device: Device for the returned tensors.

        Returns:
            ``(columns_per_joint, key_pos)``. ``columns_per_joint`` is
            ``(V + J,)``: how many columns each joint owns, so a compact
            ``(B, N, V+J)`` gate widens onto the flat axis. ``key_pos`` is
            ``(B, M, 1)`` temporal positions -- action columns carry the
            column schedule shifted past the history, state columns carry
            their history step. RoPE is relative, so the shift leaves
            every query-key offset unchanged.
        """
        p = self.pos_per_virtual_joint
        columns_per_joint = torch.cat(
            [
                torch.full(
                    (self.virtual_joint_count,),
                    p,
                    dtype=torch.long,
                    device=device,
                ),
                torch.full(
                    (real_joint_count,),
                    hist_steps,
                    dtype=torch.long,
                    device=device,
                ),
            ]
        )
        action_pos = (
            (self.latent_chunk_idx[:p] + hist_steps)
            .to(device)
            .repeat(self.virtual_joint_count)
        )  # (V*P,)
        state_pos = torch.arange(
            hist_steps, dtype=torch.long, device=device
        ).repeat(real_joint_count)  # (J*T_h,)
        key_pos = torch.cat([action_pos, state_pos])[None, :, None].expand(
            batch_size, -1, -1
        )
        return columns_per_joint, key_pos

    def query_positions(self, hist_steps: int) -> torch.Tensor:
        """Return the ``(P,)`` query positions, shifted past the history.

        Row-independent by construction, which is what lets the full
        grid be attended as a ``(B, V, P, C)`` block.
        """
        return self.latent_chunk_idx[: self.pos_per_virtual_joint] + hist_steps

    def cache_write_indices(self, flat_indices: torch.Tensor) -> torch.Tensor:
        """Map flat grid positions to structured-cache key slots.

        Cache columns use the same virtual-joint-major ordering as the
        grid, so the slot is the flat position itself. State columns
        follow the grid ones and are never targeted.
        """
        p = self.pos_per_virtual_joint
        row = torch.div(flat_indices, p, rounding_mode="floor")
        return row * p + self.column_idx[flat_indices]

    def joint_distances(
        self,
        hop_distances: Optional[Tuple[torch.Tensor, torch.Tensor]],
        batch_size: int,
        real_joint_count: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Resolve the compact per-joint gate, defaulting to all-zeros.

        Args:
            hop_distances: ``(virtual_to_virtual, virtual_to_real)`` hop
                blocks, or None when gating is off. An all-zero gate makes
                every row's gate identical, which is the ungated
                behaviour.
            batch_size: ``B``.
            real_joint_count: ``J``.
            device: Device for the returned tensor.

        Returns:
            ``(B, V, V + J)`` -- for each virtual-joint row, its hop
            distance to every virtual joint and then to every real joint.
            One value per key *joint*, not per key column; attention
            widens it onto the flattened key axis.
        """
        v = self.virtual_joint_count
        if hop_distances is None:
            return torch.zeros(
                batch_size,
                v,
                v + real_joint_count,
                dtype=torch.float32,
                device=device,
            )
        virtual_block, real_block = hop_distances
        assert tuple(virtual_block.shape) == (batch_size, v, v), (
            f"virtual-to-virtual hop block must be (B={batch_size}, V={v}, "
            f"V={v}), got {tuple(virtual_block.shape)}."
        )
        assert tuple(real_block.shape) == (
            batch_size,
            v,
            real_joint_count,
        ), (
            f"virtual-to-real hop block must be (B={batch_size}, V={v}, "
            f"J={real_joint_count}), got {tuple(real_block.shape)}."
        )
        return torch.cat([virtual_block, real_block], dim=2)

    # ------------------------------------------------------------------
    # Attention masks against the flattened key axis
    # ------------------------------------------------------------------

    def action_and_state_mask_full(
        self,
        real_joint_count: int,
        hist_steps: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Build the ``(V, P, V*P + J*T_h, 1)`` training mask.

        The flat ``(L, L)`` mask already encodes every
        ``(query_row, query_column) -> (key_row, key_column)`` edge, so its
        action part is that mask viewed against the flattened key axis;
        the reshape lifts its diagonal guard into row/column product space
        with no separate ``eye`` term. State columns are visible to every
        query.
        """
        v, p = self.virtual_joint_count, self.pos_per_virtual_joint
        action = self.blocked_attn_mask.reshape(v, p, v * p, 1).to(device)
        state = action.new_zeros(v, p, real_joint_count * hist_steps, 1)
        return torch.cat([action, state], dim=2)

    def action_and_state_mask_incremental(
        self,
        new_flat_indices: torch.Tensor,
        real_joint_count: int,
        hist_steps: int,
    ) -> torch.Tensor:
        """Build the ``(n_new, 1, V*P + J*T_h, 1)`` decode mask for one step.

        Sequence columns come straight from the global mask, already in
        the flattened key order; state columns are visible to every token.
        """
        v, p = self.virtual_joint_count, self.pos_per_virtual_joint
        n_new = int(new_flat_indices.shape[0])
        action = self.blocked_attn_mask[new_flat_indices].reshape(
            n_new, 1, v * p, 1
        )
        state = action.new_zeros(n_new, 1, real_joint_count * hist_steps, 1)
        return torch.cat([action, state], dim=2)

    # ------------------------------------------------------------------
    # Decode-step membership
    # ------------------------------------------------------------------

    def cues_at(self, delay_level: int) -> torch.Tensor:
        """Flat indices of the cues scheduled at ``delay_level``, ascending."""
        return (
            (self.is_cue & (self.delay_level == delay_level))
            .nonzero()
            .flatten()
        )

    def code_settled_at(self, delay_level: int) -> torch.Tensor:
        """Flat indices of code positions settled at ``delay_level``.

        Ascending, and empty for a negative level -- the first decode step
        has nothing to feed back.
        """
        if delay_level < 0:
            return torch.empty(
                0, dtype=torch.long, device=self.delay_level.device
            )
        return (
            (~self.is_cue & (self.delay_level == delay_level))
            .nonzero()
            .flatten()
        )


class TokenGridLayoutBuilder:
    """Builds and caches a :class:`TokenGridLayout` per virtual-joint count.

    Holds the geometry a config fixes -- chunk and stage counts, the
    decode schedule, the causal axes and the cue-to-cue rule -- and turns
    a runtime ``V`` into a layout. Layouts are pure functions of that
    geometry plus the cache key, so they are built once and reused; ``V``
    takes few distinct values in practice, one per embodiment family.

    The cache is keyed by device as well as ``V`` so a fetch never has to
    move tensors, and by the batch's chain structure where the ordering
    policy reads it: two embodiments can share a virtual-joint count and
    differ in chain layout, and a cache keyed on ``V`` alone would serve
    the first one's schedule to the second.
    """

    def __init__(
        self,
        latent_chunk_count: int,
        quantizer_stage_count: int,
        input_quantizer_stage_count: int,
        schedule: DecodeSchedule,
        *,
        causal_along_latent_chunk: bool = False,
        causal_along_virtual_joint: bool = False,
        causal_along_quantizer_stage: bool = False,
        virtual_joint_delay_order_by: str = "virtual_joint_index",
        virtual_joint_delay_reverse: bool = False,
    ):
        if not 1 <= input_quantizer_stage_count <= quantizer_stage_count:
            raise ValueError(
                "num_input_quantizer_stages must satisfy 1 <= Q_in <= "
                f"num_quantizers ({quantizer_stage_count}), got "
                f"{input_quantizer_stage_count}."
            )
        if virtual_joint_delay_order_by not in VirtualJointDelayOrder:
            raise ValueError(
                "virtual_joint_delay_order_by must be one of "
                f"{list(VirtualJointDelayOrder)}; got "
                f"{virtual_joint_delay_order_by!r}."
            )
        if schedule.mode_of("vJ") == "parallel" and (
            virtual_joint_delay_order_by != "virtual_joint_index"
            or virtual_joint_delay_reverse
        ):
            raise ValueError(
                "virtual_joint_delay_order_by / virtual_joint_delay_reverse "
                "order the virtual-joint axis of the decode schedule, but "
                f"the configured schedule {schedule.name!r} leaves that axis "
                "parallel, so they would have no effect."
            )

        self.latent_chunk_count = int(latent_chunk_count)
        self.quantizer_stage_count = int(quantizer_stage_count)
        self.input_quantizer_stage_count = int(input_quantizer_stage_count)
        self.schedule = schedule
        self.causal_along_latent_chunk = bool(causal_along_latent_chunk)
        self.causal_along_virtual_joint = bool(causal_along_virtual_joint)
        self.causal_along_quantizer_stage = bool(causal_along_quantizer_stage)
        self.virtual_joint_delay_order_by = virtual_joint_delay_order_by
        self.virtual_joint_delay_reverse = bool(virtual_joint_delay_reverse)
        self._cache: Dict[tuple, TokenGridLayout] = {}

    @property
    def needs_chain_context(self) -> bool:
        """Whether the ordering policy reads the batch's chain structure."""
        return self.virtual_joint_delay_order_by != "virtual_joint_index"

    @property
    def max_position(self) -> int:
        """The largest RoPE index any layout will use.

        Both streams carry the cell's latent-chunk index, so this depends
        on neither ``V`` nor the schedule and can be checked against the
        rotary tables once, at construction.
        """
        return self.latent_chunk_count - 1

    def build(
        self,
        virtual_joint_count: int,
        device: torch.device,
        chain_context: Optional[
            Tuple[Tuple[int, ...], Tuple[float, ...]]
        ] = None,
    ) -> TokenGridLayout:
        """Return the layout for ``virtual_joint_count`` on ``device``."""
        key = (int(virtual_joint_count), torch.device(device), chain_context)
        layout = self._cache.get(key)
        if layout is None:
            layout = self._build(
                int(virtual_joint_count), key[1], chain_context
            )
            self._cache[key] = layout
        return layout

    def _build(
        self,
        virtual_joint_count: int,
        device: torch.device,
        chain_context: Optional[Tuple[Tuple[int, ...], Tuple[float, ...]]],
    ) -> TokenGridLayout:
        assert virtual_joint_count > 0, (
            f"the discrete decoder needs V > 0, got {virtual_joint_count}."
        )
        t_c = self.latent_chunk_count
        q_total = self.quantizer_stage_count
        q_in = self.input_quantizer_stage_count

        delay_ordinal = virtual_joint_delay_ordinals(
            virtual_joint_count,
            device,
            order_by=self.virtual_joint_delay_order_by,
            reverse=self.virtual_joint_delay_reverse,
            chain_context=chain_context,
        )
        spans = {
            "Tc": t_c - 1,
            "vJ": int(delay_ordinal.max()),
            "Q": q_total - 1,
        }
        coefficients = self.schedule.coefficients(spans)
        logger.info(
            "decode schedule %s -> coefficients %s (V=%d)",
            self.schedule.name,
            {axis: coefficients[axis] for axis in DECODE_AXES},
            virtual_joint_count,
        )

        code_width = t_c * q_in
        cue_width = t_c * q_total
        p = code_width + cue_width
        total = virtual_joint_count * p

        # Column axis: (t_c, q) row-major within each block.
        column_t = torch.cat(
            [
                torch.arange(t_c, device=device).repeat_interleave(q_in),
                torch.arange(t_c, device=device).repeat_interleave(q_total),
            ]
        )  # (P,)
        column_q = torch.cat(
            [
                torch.arange(q_in, device=device).repeat(t_c),
                torch.arange(q_total, device=device).repeat(t_c),
            ]
        )  # (P,)
        column_is_cue = torch.cat(
            [
                torch.zeros(code_width, dtype=torch.bool, device=device),
                torch.ones(cue_width, dtype=torch.bool, device=device),
            ]
        )  # (P,)

        def broadcast_rows(column: torch.Tensor) -> torch.Tensor:
            # (P,) -> (V, P) -> (L,)
            return column[None].expand(virtual_joint_count, p).reshape(-1)

        latent_chunk_idx = broadcast_rows(column_t)
        quantizer_stage_idx = broadcast_rows(column_q)
        is_cue = broadcast_rows(column_is_cue)
        virtual_joint_idx = (
            torch.arange(virtual_joint_count, device=device)[:, None]
            .expand(virtual_joint_count, p)
            .reshape(-1)
        )

        # A cell's decode step is the coefficient-weighted sum of its
        # coordinates. Code and cue share it, which is exactly what
        # stops a cue from reading its own answer.
        delay_level = (
            coefficients["Tc"] * column_t[None, :]
            + coefficients["vJ"] * delay_ordinal[:, None]
            + coefficients["Q"] * column_q[None, :]
        ).reshape(-1)  # (V, P) -> (L,)

        row_base = torch.arange(virtual_joint_count, device=device) * p  # (V,)
        grid_t = torch.arange(t_c, device=device)[:, None, None]
        grid_v = torch.arange(virtual_joint_count, device=device)[
            None, :, None
        ]
        grid_q = torch.arange(q_total, device=device)[None, None, :]
        cue_grid = (
            row_base[None, :, None] + code_width + grid_t * q_total + grid_q
        ).expand(t_c, virtual_joint_count, q_total)
        code_grid = torch.where(
            grid_q < q_in,
            row_base[None, :, None] + grid_t * q_in + grid_q,
            torch.full_like(grid_v, -1),
        ).expand(t_c, virtual_joint_count, q_total)

        blocked = self._build_blocked_attention_mask(
            delay_level=delay_level,
            is_cue=is_cue,
            latent_chunk_idx=latent_chunk_idx,
            virtual_joint_idx=virtual_joint_idx,
            quantizer_stage_idx=quantizer_stage_idx,
        )
        assert not bool(blocked.all(dim=1).any()), (
            "some query has every key blocked; softmax over an empty row "
            "returns NaN"
        )

        return TokenGridLayout(
            virtual_joint_count=virtual_joint_count,
            pos_per_virtual_joint=p,
            total_pos_count=total,
            delay_level_count=int(delay_level.max()) + 1,
            latent_chunk_idx=latent_chunk_idx.contiguous(),
            virtual_joint_idx=virtual_joint_idx.contiguous(),
            quantizer_stage_idx=quantizer_stage_idx.contiguous(),
            delay_level=delay_level.contiguous(),
            is_cue=is_cue.contiguous(),
            column_idx=torch.arange(total, device=device) % p,
            cue_grid_to_flat_idx=cue_grid.contiguous(),
            code_grid_to_flat_idx=code_grid.contiguous(),
            blocked_attn_mask=blocked,
        )

    def _build_blocked_attention_mask(
        self,
        *,
        delay_level: torch.Tensor,
        is_cue: torch.Tensor,
        latent_chunk_idx: torch.Tensor,
        virtual_joint_idx: torch.Tensor,
        quantizer_stage_idx: torch.Tensor,
    ) -> torch.Tensor:
        """Return the ``(L, L)`` mask, True where a query may not read a key.

        Built in permit form and inverted once at the end, so it composes
        as two homogeneous layers::

            visible = (readable & axes_allow) | self_edge

        ``readable`` is a disjunction of the key kinds some rule hands
        over:

        - a code token at a strictly lower decode step, i.e. one
          the schedule has already settled;
        - a cue at the query's own step. Cues at one step are produced
          in a single decode pass, so the schedule does not order them
          and cue privacy does not hide them from each other.

        ``axes_allow`` is a conjunction over the enabled ``causal_along_*``
        axes, each admitting keys at or before the query's coordinate on
        that axis. It is ANDed with ``readable``, so an enabled axis
        closes an edge the same-step cue rule opens. Causal axes and
        the decode schedule are configured independently.

        ``self_edge`` is added last and unconditionally, so every row has
        at least one open key and no softmax returns NaN.

        Args:
            delay_level: Decode step per position, ``(L,)``.
            is_cue: True at cue positions, ``(L,)``.
            latent_chunk_idx: Latent chunk per position, ``(L,)``.
            virtual_joint_idx: Row per position, ``(L,)``.
            quantizer_stage_idx: Stage per position, ``(L,)``.
        """

        def strictly_before(coordinate: torch.Tensor) -> torch.Tensor:
            return coordinate[None, :] < coordinate[:, None]

        def at_or_before(coordinate: torch.Tensor) -> torch.Tensor:
            return coordinate[None, :] <= coordinate[:, None]

        count = int(delay_level.shape[0])

        # A code token whose decode step has already run. Strict: a key
        # at the query's own step is not settled yet.
        readable = strictly_before(delay_level) & ~is_cue[None, :]
        same_step = delay_level[None, :] == delay_level[:, None]
        readable = readable | (is_cue[:, None] & is_cue[None, :] & same_step)

        axes_allow = torch.ones(
            (count, count), dtype=torch.bool, device=delay_level.device
        )
        for enabled, coordinate in (
            (self.causal_along_latent_chunk, latent_chunk_idx),
            (self.causal_along_virtual_joint, virtual_joint_idx),
            (self.causal_along_quantizer_stage, quantizer_stage_idx),
        ):
            if enabled:
                axes_allow = axes_allow & at_or_before(coordinate)

        self_edge = torch.eye(
            count, dtype=torch.bool, device=delay_level.device
        )
        return ~((readable & axes_allow) | self_edge)


def resolve_chain_context(
    inputs: dict, virtual_joint_count: int
) -> Tuple[Tuple[int, ...], Tuple[float, ...]]:
    """Read the batch's chain structure as a hashable cache key.

    Chain structure is a property of the embodiment, not of a sample, so
    every row of the collated ``(B, V)`` tensors must agree. A batch that
    mixed embodiments would otherwise silently take row 0's schedule for
    all of them.

    Args:
        inputs: Batch dict carrying ``virtual_joint_chain_index`` and
            ``virtual_joint_chain_offset``.
        virtual_joint_count: ``V``, as implied by the hop matrix.

    Returns:
        ``(chain_index, chain_offset)`` as tuples, which both key the
        layout cache and drive the ordering.
    """
    chain_index = inputs.get("virtual_joint_chain_index")
    chain_offset = inputs.get("virtual_joint_chain_offset")
    assert chain_index is not None and chain_offset is not None, (
        "a chain-aware virtual_joint_delay_order_by needs "
        "'virtual_joint_chain_index' and 'virtual_joint_chain_offset', "
        "check the dataset's virtual_joint_ratio and ItemSelection list, "
        "or use virtual_joint_delay_order_by='virtual_joint_index'."
    )
    if chain_index.dim() == 1:
        chain_index = chain_index[None]
        chain_offset = chain_offset[None]
    assert bool((chain_index == chain_index[0]).all()), (
        "virtual_joint_chain_index differs across the batch; chain "
        "structure is per embodiment and batches must not mix them."
    )
    assert bool(
        torch.allclose(chain_offset, chain_offset[0][None], atol=1e-6)
    ), (
        "virtual_joint_chain_offset differs across the batch; chain "
        "structure is per embodiment and batches must not mix them."
    )
    assert int(chain_index.shape[-1]) == virtual_joint_count, (
        f"virtual_joint_chain_index has {int(chain_index.shape[-1])} "
        f"entries but virtual_joint_relative_pos implies "
        f"V={virtual_joint_count}."
    )
    return (
        tuple(int(v) for v in chain_index[0].tolist()),
        tuple(round(float(v), 6) for v in chain_offset[0].tolist()),
    )


def virtual_joint_hop_distances(
    inputs: dict,
    real_joint_count: int,
    virtual_joint_count: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract the virtual-joint rows of the batch's hop matrix.

    ``virtual_joint_relative_pos`` is ``(B, J+V, J+V)`` over real joints
    followed by virtual ones. The virtual rows split into the two blocks
    that gate the two key blocks of the flattened key axis:

    - ``(B, V, V)`` virtual-to-virtual, gating the action keys;
    - ``(B, V, J)`` virtual-to-real, gating the state keys. This block is
      fully populated: the graph is subdivided so virtual joints sit on
      kinematic edges, and the shortest-path distances to real joints are
      real, often half-integer, values.

    Args:
        inputs: Batch dict.
        real_joint_count: ``J``.
        virtual_joint_count: ``V`` the layout was built for.
        device: Device for the returned tensors.

    Returns:
        ``(virtual_to_virtual, virtual_to_real)``, both float32.
    """
    hop = inputs.get("virtual_joint_relative_pos")
    assert hop is not None, (
        "the discrete decoder gates virtual joints by hop distance and "
        "requires 'virtual_joint_relative_pos'. Enable virtual joints "
        "in the dataset config (virtual_joint_ratio > 0)."
    )
    assert hop.shape[-1] == hop.shape[-2], (
        f"virtual_joint_relative_pos must be square, got {tuple(hop.shape)}."
    )
    inferred = int(hop.shape[-1]) - real_joint_count
    assert inferred == virtual_joint_count, (
        f"virtual_joint_relative_pos implies V={inferred} (shape "
        f"{tuple(hop.shape)} minus real_joint_count={real_joint_count}) but "
        f"the token-grid layout in use was built for V={virtual_joint_count}."
    )
    return (
        hop[:, real_joint_count:, real_joint_count:].to(
            device=device, dtype=torch.float32
        ),
        hop[:, real_joint_count:, :real_joint_count].to(
            device=device, dtype=torch.float32
        ),
    )


def infer_virtual_joint_count(inputs: dict, real_joint_count: int) -> int:
    """Read the batch's virtual-joint count ``V``.

    ``virtual_joint_relative_pos`` is a square hop matrix over real joints
    followed by virtual ones, so ``V`` is its width beyond
    ``real_joint_count``. This is the derivation the tokenizer uses.
    ``action_tokens`` must carry the same ``V``; inference batches have
    none and are not checked.

    Batches are homogeneous in ``V``: the layout and mask are shared by
    the whole batch.
    """
    hop = inputs.get("virtual_joint_relative_pos")
    assert hop is not None, (
        "the discrete decoder needs 'virtual_joint_relative_pos'. "
        "Enable virtual_joint_ratio > 0 in the dataset config."
    )
    assert hop.shape[-1] == hop.shape[-2], (
        f"virtual_joint_relative_pos must be square, got {tuple(hop.shape)}."
    )
    count = int(hop.shape[-1]) - int(real_joint_count)
    assert count > 0, (
        "virtual_joint_relative_pos must include at least one virtual "
        f"joint slot; got shape {tuple(hop.shape)} for "
        f"real_joint_count={real_joint_count}."
    )
    return count


def assert_token_grid_matches(
    inputs: dict, virtual_joint_count: int, latent_chunk_count: int
) -> None:
    """Refuse tokens whose grid disagrees with the batch's own geometry."""
    tokens = inputs.get("action_tokens")
    if tokens is None:
        return
    expected = (virtual_joint_count, latent_chunk_count)
    assert tuple(tokens.shape[1:3]) == expected, (
        f"action_tokens is {tuple(tokens.shape)} but "
        f"virtual_joint_relative_pos implies V={virtual_joint_count} and "
        f"the predictor has T_c={latent_chunk_count}, so it should be "
        f"(B, {virtual_joint_count}, {latent_chunk_count}, Q). The batch "
        "mixes embodiments, or its tokens came from a tokenizer with a "
        "different V."
    )
