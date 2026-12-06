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

"""Symmetric virtual-joint placement on a robot kinematic graph.

Given the physical joint chains of an articulated system, choose
``num_virtual`` extra "virtual joints": coarse anatomical anchors, fewer
than the physical joints, roughly evenly distributed across the
kinematic tree, and — where the robot declares bilateral symmetry —
arranged in a mirror-invariant layout.

``place_virtual_joints(...)`` is the entry point and returns a
``VirtualJointPlan``. The intermediate NetworkX graph, edge subdivision,
farthest-point sampling and orbit refinement are internal.

Algorithm outline:

    1. Build a kinematic graph where each physical unit-length edge is
       replaced by ``subdivisions`` sub-edges of weight
       ``1 / subdivisions`` through ``subdivisions - 1`` interior
       "virtual" nodes, so a placement can sit at a fractional position
       along an edge and not only at a joint.
    2. Enumerate mirror-invariant subsets of size ``num_virtual`` from
       the coarse candidate set (mirror pairs + fixed points +
       mirror-plane-crossing midpoint fixed points). Pick the best under
       a lex objective ``(covering_radius, mean_covering_distance,
       -min_selected_distance)`` evaluated over the physical joints
       only. Falls back to a symmetric greedy FPS when exhaustive
       enumeration would blow up.
    3. Refine with orbit-based coordinate descent (line-search along
       incident edges; moves happen at the orbit level, so mirror
       symmetry is preserved). A joint-move sweep breaks saddles where
       only a synchronized shift of several orbits improves the
       objective.
    4. Emit a ``VirtualJointPlan``: the ``num_virtual`` placements plus
       the graph state needed to answer
       ``.relative_pos(physical_joint_relative_pos)``, an
       ``(num_joint + V, num_joint + V)`` distance matrix in
       physical-hop units.

Single-arm shortcut. With ``num_arms == 1`` the lex objective is
under-constrained: layouts differing by which chain end carries the
physical anchor tie, and the descent settles on either one. A single-arm
result must match one side of the equivalent dual-arm layout, so
``num_arms == 1`` routes through
``_place_virtual_joints_single_arm_via_twin``: build a synthetic
mirror-twin chain (prefix ``"__twin__"``), solve at ``2V`` with the
symmetric solver, then project the chain-0 placements back out.
Multi-arm inputs are unaffected.

``subdivisions`` defaults to 2 (endpoints and midpoints). Larger even
values give a finer search grid. Refinement uses the same grid as the
graph, including fixed-orbit saddle escape. The saddle-escape order and
float tolerance ``_OBJ_EPS`` remain internal constants.
"""

from __future__ import annotations
from dataclasses import dataclass
from itertools import combinations, islice
from typing import Literal, Sequence

import networkx as nx
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

__all__ = [
    "VirtualJointPlacement",
    "VirtualJointPlan",
    "place_virtual_joints",
]


# --------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------- #

# How many sub-edges each unit-length physical edge is subdivided into
# for the placement search. Selected points therefore live on a
# 1/_DEFAULT_SUBDIVISIONS grid along each edge. Endpoints and midpoints reduce
# graph and refinement costs.
_DEFAULT_SUBDIVISIONS = 2

# Refinement line-search step (fraction of a physical edge). Keep it in
# sync with the graph so all refinement paths visit the same positions.
_DEFAULT_REFINE_GRID_STEP = 1 / _DEFAULT_SUBDIVISIONS

# Saddle-escape sweep: try simultaneous moves of up to this many orbits.
# Raising it grows the search combinatorially in k.
_MAX_JOINT_K = 2

# Above this count of exhaustive Stage-1 candidates, fall back to
# symmetric greedy FPS. The candidate count grows combinatorially in
# num_virtual, and Stage 2 refines either seed.
_STAGE1_EXHAUSTIVE_LIMIT = 2_000_000

# Bound the temporary (batch, physical-target) distance arrays.
_STAGE1_BATCH_SIZE = 2048
_STAGE1_BATCH_BYTES = 16 * 1024 * 1024

# Float tolerance for lex-tuple comparisons. Edge weights of
# 1/_DEFAULT_SUBDIVISIONS do not sum exactly in IEEE 754, so selections
# that are mathematically tied compare unequal without it.
_OBJ_EPS = 1e-9

# Prefix stamped onto every chain-1 node name in the single-arm twin
# construction. Must not occur in any real link name; twin-side nodes
# are identified with ``startswith`` and discarded, never renamed.
_TWIN_PREFIX = "__twin__"


# --------------------------------------------------------------------- #
# Public dataclasses
# --------------------------------------------------------------------- #


@dataclass(frozen=True)
class VirtualJointPlacement:
    """One virtual joint's location on the kinematic graph.

    A placement is either "physical" (sitting on an existing joint or
    finger node) or "edge" (sitting a fraction ``t`` along a physical
    edge between two named nodes).
    """

    kind: Literal["physical", "edge"]
    """``"physical"`` if the virtual joint coincides with a physical
    graph node, ``"edge"`` if it sits at an interior point of an edge.
    """

    node: str | None = None
    """Name of the physical node — set only when ``kind == "physical"``;
    ``None`` otherwise.
    """

    edge: tuple[str, str] | None = None
    """``(u, v)`` in canonical lexicographic order — set only when
    ``kind == "edge"``; ``None`` otherwise.
    """

    t: float | None = None
    """Fractional position along ``edge`` from ``u`` (``t=0``) to ``v``
    (``t=1``) — set only when ``kind == "edge"``; ``None`` otherwise.
    """

    def describe(self) -> str:
        """Return a short human-readable label for this placement."""
        if self.kind == "physical":
            return str(self.node)
        return f"{self.edge[0]}--{self.edge[1]} @ {self.t:.2f}"


@dataclass(frozen=True)
class VirtualJointPlan:
    """Result of ``place_virtual_joints``.

    Holds the ``V`` chosen placements plus enough internal graph state
    to compute the ``(num_joint + V, num_joint + V)`` distance matrix.

    Callers should treat every attribute except ``placements`` as
    opaque. The stable public surface is:

        plan.placements                        — the V placements
        plan.relative_pos(physical_relpos)     — full distance matrix
        plan.chain_index()                    — owning chain per joint
        plan.chain_offset()                   — position along that chain
    """

    placements: tuple[VirtualJointPlacement, ...]
    # Everything below is intentionally implementation detail; consumers
    # cross this seam only through `.relative_pos()` and the two chain
    # accessors below.
    _graph: nx.Graph
    _selected_node_keys: tuple[str, ...]
    _physical_joint_names: tuple[str, ...]

    @property
    def num_virtual(self) -> int:
        """Number of virtual joints in this plan (``V``)."""
        return len(self.placements)

    @property
    def num_physical(self) -> int:
        """Number of real joint rows expected by ``relative_pos``."""
        return len(self._physical_joint_names)

    def chain_index(self) -> tuple[int, ...]:
        """Owning chain of each virtual joint, 0-based into ``arm_link_keys``.

        A virtual joint sitting on a link, a finger, or an edge interior
        to one chain belongs to that chain. One sitting on an
        *inter*-chain edge belongs to neither, and is assigned to the
        lower-indexed of its two endpoints' chains so that the answer
        is total and stable.

        Ordered to match ``placements``, and therefore to match the
        virtual rows of ``relative_pos``.
        """
        return tuple(
            self._owning_chain(key) for key in self._selected_node_keys
        )

    def chain_offset(self) -> tuple[float, ...]:
        """Position of each virtual joint along its own chain.

        Measured in link-index units from ``arm_link_keys[chain][0]``:
        link ``i`` sits at ``i``, the ``k``-th finger at
        ``len(arm_link_keys[chain]) + k``, and an edge interior linearly
        between its endpoints.
        """
        return tuple(
            self._chain_offset(key) for key in self._selected_node_keys
        )

    def _owning_chain(self, key: str) -> int:
        attrs = self._graph.nodes[key]
        group = attrs.get("group")
        if group is not None:
            return int(group)
        # An inter-chain edge interior: `group` is None by construction.
        u, v = attrs["parent_edge"]
        return min(
            int(self._graph.nodes[u]["group"]),
            int(self._graph.nodes[v]["group"]),
        )

    def _chain_offset(self, key: str) -> float:
        attrs = self._graph.nodes[key]
        if attrs.get("kind") != "virtual":
            return float(attrs["chain_pos"])

        # `parent_edge` is in canonical lexicographic order, so `u` is
        # the alphabetically-first endpoint, not the chain-earlier one.
        # Reading both endpoints' positions and interpolating gets the
        # direction right without caring which is which.
        u, v = attrs["parent_edge"]
        t = float(attrs["t"])
        u_group = int(self._graph.nodes[u]["group"])
        v_group = int(self._graph.nodes[v]["group"])
        if u_group == v_group:
            u_pos = float(self._graph.nodes[u]["chain_pos"])
            v_pos = float(self._graph.nodes[v]["chain_pos"])
            return u_pos + t * (v_pos - u_pos)

        # Inter-chain: the far endpoint's position belongs to a different
        # chain and cannot be interpolated against. Measure the fraction
        # travelled away from the owning endpoint instead.
        if u_group <= v_group:
            return float(self._graph.nodes[u]["chain_pos"]) + t
        return float(self._graph.nodes[v]["chain_pos"]) + (1.0 - t)

    def relative_pos(
        self,
        physical_joint_relative_pos: np.ndarray,
    ) -> np.ndarray:
        """Assemble the augmented ``(N + V, N + V)`` distance matrix.

        The top-left ``N x N`` block is exactly the physical block passed
        in (kept as authoritative — the graph model in this file uses
        unit-hop edges, but callers may pass in a matrix computed with a
        different metric on the same joint layout).

        Off-diagonal blocks (``physical <-> virtual``) and the bottom-right
        ``V x V`` block are graph shortest-path distances measured on the
        subdivided kinematic graph. Each sub-edge weighs
        ``1 / subdivisions``, so a physical edge sums to ``1.0`` and every
        block is already commensurate in physical-hop units.

        Args:
            physical_joint_relative_pos: An ``(N, N)`` shortest-path
                matrix over the physical joints, in physical-hop units.
                Its row order must be the concatenation of
                ``arm_link_keys[i]`` plus (if present) a single gripper
                slot per arm, in arm-major order.

        Returns:
            ``(N + V, N + V)`` ``np.ndarray`` of shortest-path
            distances in physical-hop units. Virtual joints occupy
            indices ``[N, N + V)`` in the placement order.
        """
        physical = np.asarray(physical_joint_relative_pos, dtype=float)
        num_physical = physical.shape[0]
        if physical.shape != (num_physical, num_physical):
            raise ValueError(
                "physical_joint_relative_pos must be square, got "
                f"shape {physical.shape}"
            )
        if num_physical != len(self._physical_joint_names):
            raise ValueError(
                f"physical_joint_relative_pos has {num_physical} rows but "
                f"the plan was built for "
                f"{len(self._physical_joint_names)} physical joints."
            )

        num_virtual = self.num_virtual
        out = np.zeros(
            (num_physical + num_virtual, num_physical + num_virtual),
            dtype=float,
        )
        out[:num_physical, :num_physical] = physical

        # Cross- and virtual-virtual blocks come from the subdivided
        # graph.
        anchors = list(self._physical_joint_names) + list(
            self._selected_node_keys
        )
        anchor_idx = _anchor_indices(self._graph, anchors)
        node_index = {n: i for i, n in enumerate(self._graph.nodes())}
        csr = _graph_csr(self._graph, node_index)
        rows = dijkstra(csr, directed=False, indices=anchor_idx)
        rows = np.asarray(rows, dtype=float)
        # anchor rows are already in the order [physical..., virtual...].
        col_idx = anchor_idx
        block = rows[:, col_idx]
        # Fill only the blocks not already copied from `physical`.
        # Physical<->Virtual and Virtual<->Virtual come from `block`.
        out[:num_physical, num_physical:] = block[:num_physical, num_physical:]
        out[num_physical:, :num_physical] = block[num_physical:, :num_physical]
        out[num_physical:, num_physical:] = block[num_physical:, num_physical:]
        return out


# --------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------- #


def place_virtual_joints(
    arm_link_keys: Sequence[Sequence[str]],
    finger_keys: Sequence[Sequence[str]],
    arm_connection_joint_indices: Sequence[Sequence[int | None]],
    num_virtual: int,
    *,
    symmetric_groups: Sequence[tuple[int, int]] = (),
    subdivisions: int = _DEFAULT_SUBDIVISIONS,
) -> VirtualJointPlan:
    """Choose ``V`` virtual joints on the given kinematic graph.

    Args:
        arm_link_keys: One list of physical link names per chain,
            defining the intra-chain link order.
        finger_keys: One list of finger/gripper leaf names per chain
            (may be empty). Each finger is attached to the last link of
            its chain by a unit edge.
        arm_connection_joint_indices: Same shape ``MultiArmKinematics``
            accepts — ``None``, a 1D ``list[int]``, or a 2D
            ``list[list[int|None]]``. Entry ``[i][j]`` (after
            normalization) is the 0-indexed link within chain ``i``
            where chain ``j`` attaches (with the sentinel value
            ``len(arm_link_keys[i])`` meaning "past the last link" — the
            gripper interface). Both ``[i][j]`` and ``[j][i]`` must be
            defined for a real connection; ``None`` on both sides means
            no edge.
        num_virtual: Number of virtual joints ``V`` to place. Must be
            ``>= 1`` and at least achievable given the mirror structure
            (``V > 2 * n_pairs + n_fixed`` is infeasible).
        symmetric_groups: Bilateral chain pairs, two indices each.
            ``(i, j)`` means chain ``i`` and chain ``j`` are mirror
            images at the
            link level, position-by-position. Unpaired chains are
            treated as self-symmetric (every one of their nodes is a
            fixed point of the mirror involution — the right behavior
            for a midline torso or spine). Empty means "no symmetry
            constraints": every node becomes its own fixed-point orbit
            and the solver runs unconstrained (Stage-1 enumeration
            plus Stage-2 orbit descent still applies).
        subdivisions: Positive even number of segments per physical edge.
            Defaults to 2 (endpoints and midpoints). Larger values give a
            finer graph and refinement grid. Even counts retain the
            midpoint needed for mirror-plane anchors.

    Returns:
        A ``VirtualJointPlan``. Placement order matches the algorithm's
        internal orbit iteration; do not rely on a specific ordering
        beyond "same inputs produce the same order".
    """
    if num_virtual < 1:
        raise ValueError(f"num_virtual must be >= 1, got {num_virtual}")
    if (
        not isinstance(subdivisions, (int, np.integer))
        or subdivisions < 2
        or subdivisions % 2
    ):
        raise ValueError("subdivisions must be a positive even integer")
    subdivisions = int(subdivisions)

    # Single-arm shortcut: the raw solver has no mirror partner to
    # anchor it against, so multiple lex-tied layouts exist and the
    # descent path picks one that doesn't necessarily match one side
    # of the equivalent dual-arm layout for the same topology. Route
    # through the twin construction, which reuses the symmetric solver
    # on a mirrored 2-chain graph and projects the result back onto
    # chain 0. See module docstring for the full rationale.
    if len(arm_link_keys) == 1:
        return _place_virtual_joints_single_arm_via_twin(
            arm_link_keys=arm_link_keys,
            finger_keys=finger_keys,
            arm_connection_joint_indices=arm_connection_joint_indices,
            num_virtual=num_virtual,
            subdivisions=subdivisions,
        )

    arm_connection_joint_indices = _normalize_connection_indices(
        arm_connection_joint_indices, num_arms=len(arm_link_keys)
    )

    graph = _build_graph(
        arm_link_keys,
        finger_keys,
        arm_connection_joint_indices,
        subdivisions=subdivisions,
    )

    physical_joint_names = _physical_joint_order(arm_link_keys, finger_keys)

    # An empty ``symmetric_groups`` degenerates the mirror map to the
    # identity (every node is its own fixed-point orbit), so the symmetric
    # solver reduces to unconstrained selection while still running its
    # Stage-2 orbit descent and k-orbit saddle escape.
    mirror = _build_mirror_map(
        arm_link_keys, finger_keys, symmetric_groups, graph
    )
    selected = _spread_points_symmetric(
        graph, num_virtual, mirror, grid_step=1 / subdivisions
    )

    placements = tuple(
        _placement_from_node_key(graph, key) for key in selected
    )

    return VirtualJointPlan(
        placements=placements,
        _graph=graph,
        _selected_node_keys=tuple(selected),
        _physical_joint_names=tuple(physical_joint_names),
    )


# --------------------------------------------------------------------- #
# Single-arm shortcut via synthetic mirror twin
# --------------------------------------------------------------------- #


def _place_virtual_joints_single_arm_via_twin(
    *,
    arm_link_keys,
    finger_keys,
    arm_connection_joint_indices,
    num_virtual,
    subdivisions,
):
    """Compute a single-arm placement by solving the mirrored twin.

    Builds a synthetic 2-chain graph whose chain 1 is chain 0 with a
    ``_TWIN_PREFIX``-stamped copy of every arm-link and finger name,
    declares ``symmetric_groups = [(0, 1)]``, and connects the two
    chains at the gripper end (matching the convention every real
    dual-arm dataset in this repo uses). The existing symmetric solver
    then picks ``2 * num_virtual`` mirror-symmetric placements; we
    project the ``num_virtual`` on chain 0 back out.

    Assumes and asserts that no chosen placement crosses the mirror
    plane (i.e. no edge with one endpoint on each chain and no
    physical placement on a chain-1 node paired with itself). This
    never fires on any current dataset; if it does in the future, the
    caller must decide semantically how to project a mirror-plane
    anchor onto a single arm.
    """
    if len(arm_link_keys) != 1:
        raise AssertionError(
            "twin shortcut invoked with num_arms="
            f"{len(arm_link_keys)}, expected 1"
        )
    if arm_connection_joint_indices is not None:
        # The single-arm case has no inter-arm edges. Reject any
        # non-trivial input up front rather than silently ignoring it.
        norm = _normalize_connection_indices(
            arm_connection_joint_indices, num_arms=1
        )
        if any(x is not None for row in norm for x in row):
            raise ValueError(
                "arm_connection_joint_indices must be None (or all-None) "
                f"for num_arms=1, got {arm_connection_joint_indices}"
            )

    chain0 = list(arm_link_keys[0])
    fingers0 = list(finger_keys[0])
    num_links = len(chain0)

    twin_chain = [_TWIN_PREFIX + n for n in chain0]
    twin_fingers = [_TWIN_PREFIX + n for n in fingers0]

    # Sanity: the prefix must not already appear in real names, else
    # projection cannot distinguish sides.
    for n in chain0 + fingers0:
        if n.startswith(_TWIN_PREFIX):
            raise ValueError(
                "input names must not start with "
                f"{_TWIN_PREFIX!r} (reserved for the single-arm twin "
                f"construction). Offending name: {n!r}"
            )

    # Attach the two chains at the gripper end — sentinel index
    # ``num_links`` resolves through the finger leaf when a finger
    # exists, and through the last arm link otherwise (see
    # ``_attachment_node``).
    # This matches every real dual-arm config in this repo.
    twin_plan = place_virtual_joints(
        arm_link_keys=[chain0, twin_chain],
        finger_keys=[fingers0, twin_fingers],
        arm_connection_joint_indices=[[None, num_links], [num_links, None]],
        num_virtual=2 * num_virtual,
        symmetric_groups=[(0, 1)],
        subdivisions=subdivisions,
    )

    real_placements = _project_twin_placements_to_chain0(
        twin_plan.placements, num_virtual=num_virtual
    )

    # The returned plan gets its own single-arm graph; the twin graph
    # carries ``__twin__``-prefixed nodes.
    single_graph = _build_graph(
        [chain0],
        [fingers0],
        _normalize_connection_indices(None, num_arms=1),
        subdivisions=subdivisions,
    )
    physical_joint_names = _physical_joint_order([chain0], [fingers0])
    selected_keys = tuple(
        _node_key_for_placement(single_graph, p) for p in real_placements
    )

    return VirtualJointPlan(
        placements=tuple(real_placements),
        _graph=single_graph,
        _selected_node_keys=selected_keys,
        _physical_joint_names=tuple(physical_joint_names),
    )


def _project_twin_placements_to_chain0(placements, *, num_virtual):
    """Keep chain-0 placements from a twin solve; assert no mirror-plane.

    Assumes twin chain-1 nodes carry the ``_TWIN_PREFIX``. Returns the
    ``num_virtual`` chain-0 placements in the order the twin solver
    produced them.
    """
    kept = []
    for p in placements:
        if p.kind == "physical":
            on_twin = p.node.startswith(_TWIN_PREFIX)
            if on_twin:
                continue
            kept.append(p)
        else:
            u, v = p.edge
            u_on_twin = u.startswith(_TWIN_PREFIX)
            v_on_twin = v.startswith(_TWIN_PREFIX)
            if u_on_twin and v_on_twin:
                continue
            if u_on_twin != v_on_twin:
                raise AssertionError(
                    "twin solver placed a mirror-plane-crossing virtual "
                    f"joint at edge {p.edge!r} — cannot project onto a "
                    "single arm. This shouldn't happen at V per arm <= "
                    "2 on any current embodiment; the twin construction "
                    "needs a semantic decision for this case."
                )
            kept.append(p)
    if len(kept) != num_virtual:
        raise AssertionError(
            f"projection kept {len(kept)} placements, expected "
            f"{num_virtual}. Twin solver output was not chain-balanced."
        )
    return kept


def _node_key_for_placement(graph, placement) -> str:
    """Resolve a projected placement to a node key in a single-arm graph.

    The twin plan's ``_selected_node_keys`` reference the twin graph;
    the equivalent keys in the freshly-built single-arm graph are what
    ``.relative_pos()`` needs to index into ``plan._graph``.
    """
    if placement.kind == "physical":
        if placement.node not in graph.nodes:
            raise KeyError(
                f"projected node {placement.node!r} missing from "
                "single-arm graph"
            )
        return placement.node
    u_s, v_s = placement.edge
    return _resolve_position(graph, u_s, v_s, placement.t)


# --------------------------------------------------------------------- #
# Physical-joint order (matches MultiArmKinematics.get_joint_relative_pos)
# --------------------------------------------------------------------- #


def _normalize_connection_indices(indices, *, num_arms):
    """Normalize the ``arm_connection_joint_indices`` argument.

    ``MultiArmKinematics`` accepts three shapes: ``None``, a 1D
    ``list[int]`` of length ``num_arms``, or a 2D ``list[list[int|None]]``
    of shape ``(num_arms, num_arms)``. This helper folds them all to
    the 2D form that ``_build_graph`` expects, matching the semantics
    in ``MultiArmKinematics._get_arm_connection_matrix``.
    """
    if indices is None:
        indices = [0] * num_arms

    if len(indices) != num_arms:
        raise ValueError(
            "arm_connection_joint_indices length must equal "
            f"num_arms={num_arms}, got {len(indices)}."
        )

    # 1D → symmetric 2D fan-out to every other arm.
    if all(not isinstance(x, (list, tuple)) for x in indices):
        return [
            [None if i == j else indices[i] for j in range(num_arms)]
            for i in range(num_arms)
        ]

    if not all(isinstance(x, (list, tuple)) for x in indices):
        raise TypeError(
            "arm_connection_joint_indices must be a uniform 1D or "
            "2D list, not a mixed structure."
        )
    return [list(row) for row in indices]


def _physical_joint_order(arm_link_keys, finger_keys):
    """Flat list of physical joint names in ``MultiArmKinematics`` order.

    That order is: for each arm, all ``arm_link_keys[i]`` followed by
    one "gripper" slot iff ``finger_keys[i]`` is non-empty.
    ``MultiArmKinematics`` also reserves that slot when
    ``ee_to_gripper[i]`` is set, which this does not, so a chain relying
    on it would yield one row too few. The first finger name labels that
    gripper slot; the kinematics layer never inspects these labels, they
    exist for debugging.
    """
    names = []
    for links, fingers in zip(arm_link_keys, finger_keys, strict=True):
        names.extend(links)
        if fingers:
            names.append(fingers[0])
    return names


def _placement_from_node_key(graph, key) -> VirtualJointPlacement:
    attrs = graph.nodes[key]
    if attrs.get("kind") == "virtual":
        return VirtualJointPlacement(
            kind="edge",
            edge=attrs["parent_edge"],
            t=float(attrs["t"]),
        )
    return VirtualJointPlacement(kind="physical", node=key)


# --------------------------------------------------------------------- #
# Graph construction
# --------------------------------------------------------------------- #


def _attachment_node(chain, joint_idx, finger_chain=None):
    """Convert a connection index into the adjacent graph node.

    Index convention: ``0..N-1`` are 0-indexed link indices; ``N``
    (the "past the last link" sentinel) resolves to the finger leaf if
    the chain has one, otherwise to the last link.
    """
    if joint_idx is None:
        return None
    if not 0 <= joint_idx <= len(chain):
        raise ValueError(
            f"joint_idx={joint_idx}, but chain has {len(chain)} links"
        )
    if joint_idx == len(chain):
        if finger_chain:
            return finger_chain[0]
        return chain[-1]
    return chain[joint_idx]


def _canonical_edge(u, v):
    """Return ``(a, b)`` with ``a <= b`` lexicographically."""
    return (u, v) if u <= v else (v, u)


def _virtual_key(u_sorted, v_sorted, t):
    """String key for a virtual (interior) node on a canonical edge."""
    # Normalize mirror arithmetic roundoff without rounding a fine grid
    # to hundredths and merging distinct interior nodes.
    return f"edge({u_sorted}|{v_sorted}|{t:.12f})"


def _subdivide_edge(graph, u, v, subdivisions, edge_kind, virtual_group):
    """Replace edge ``(u, v)`` with ``subdivisions`` sub-edges.

    Each sub-edge carries weight ``1 / subdivisions``, so a whole
    physical edge still sums to 1.0.

    Populates ``graph.graph["by_parent_edge"]`` and
    ``graph.graph["incident_edges"]`` caches so downstream orbit descent
    can look up "which physical edges touch this node?" in O(1).
    """
    if subdivisions < 1:
        raise ValueError(f"subdivisions must be >= 1, got {subdivisions}")

    u_s, v_s = _canonical_edge(u, v)
    positions = [(0.0, u_s)]

    if subdivisions == 1:
        graph.add_edge(u, v, weight=1.0, kind=edge_kind)
        positions.append((1.0, v_s))
        _record_edge_indices(graph, u_s, v_s, positions)
        return

    step_weight = 1.0 / subdivisions
    prev = u_s
    for i in range(1, subdivisions):
        t = i / subdivisions
        key = _virtual_key(u_s, v_s, t)

        if key in graph.nodes and graph.nodes[key].get("parent_edge") != (
            u_s,
            v_s,
        ):
            raise ValueError(
                f"virtual node key collision at subdivisions="
                f"{subdivisions}: {key!r} already "
                "exists for a different edge."
            )

        graph.add_node(
            key,
            kind="virtual",
            t=t,
            parent_edge=(u_s, v_s),
            parent_kind=edge_kind,
            group=virtual_group,
        )
        graph.add_edge(prev, key, weight=step_weight, kind=edge_kind)
        positions.append((t, key))
        prev = key

    graph.add_edge(prev, v_s, weight=step_weight, kind=edge_kind)
    positions.append((1.0, v_s))
    _record_edge_indices(graph, u_s, v_s, positions)


def _record_edge_indices(graph, u_s, v_s, positions):
    by_parent_edge = graph.graph.setdefault("by_parent_edge", {})
    incident_edges = graph.graph.setdefault("incident_edges", {})
    by_parent_edge[(u_s, v_s)] = positions
    incident_edges.setdefault(u_s, set()).add((u_s, v_s))
    incident_edges.setdefault(v_s, set()).add((u_s, v_s))


def _build_graph(
    arm_link_keys,
    finger_keys,
    arm_connection_joint_indices,
    subdivisions=_DEFAULT_SUBDIVISIONS,
):
    """Build the kinematic graph with subdivided edges."""
    graph = nx.Graph()
    num_groups = len(arm_link_keys)

    for group_idx, chain in enumerate(arm_link_keys):
        for chain_pos, node in enumerate(chain):
            graph.add_node(
                node, group=group_idx, kind="link", chain_pos=chain_pos
            )
        for u, v in zip(chain[:-1], chain[1:], strict=False):
            _subdivide_edge(
                graph,
                u,
                v,
                subdivisions=subdivisions,
                edge_kind="intra",
                virtual_group=group_idx,
            )
        for finger_ordinal, finger in enumerate(finger_keys[group_idx]):
            # Fingers continue the chain past its last link, so their
            # positions carry on from `len(chain)`. Several fingers on
            # one chain therefore sort by declaration order.
            graph.add_node(
                finger,
                group=group_idx,
                kind="finger",
                chain_pos=len(chain) + finger_ordinal,
            )
            _subdivide_edge(
                graph,
                chain[-1],
                finger,
                subdivisions=subdivisions,
                edge_kind="finger",
                virtual_group=group_idx,
            )

    connections = arm_connection_joint_indices
    for i in range(num_groups):
        for j in range(i + 1, num_groups):
            idx_i = connections[i][j]
            idx_j = connections[j][i]
            if idx_i is None and idx_j is None:
                continue
            if idx_i is None or idx_j is None:
                raise ValueError(
                    f"Asymmetric connection between groups {i} and {j}: "
                    f"{idx_i}, {idx_j}"
                )
            u = _attachment_node(
                arm_link_keys[i], idx_i, finger_chain=finger_keys[i]
            )
            v = _attachment_node(
                arm_link_keys[j], idx_j, finger_chain=finger_keys[j]
            )
            _subdivide_edge(
                graph,
                u,
                v,
                subdivisions=subdivisions,
                edge_kind="inter",
                virtual_group=None,
            )

    if not nx.is_connected(graph):
        components = [sorted(c) for c in nx.connected_components(graph)]
        raise ValueError(
            "Kinematic graph is disconnected — every chain must be "
            f"reachable from every other. Components: {components}"
        )

    return graph


def _graph_csr(graph, node_index):
    """Symmetric CSR representation of ``graph`` for scipy dijkstra."""
    num_nodes = len(node_index)
    rows, cols, weights = [], [], []
    for u, v, data in graph.edges(data=True):
        w = data.get("weight", 1.0)
        rows.append(node_index[u])
        cols.append(node_index[v])
        weights.append(w)
    rows_full = rows + cols
    cols_full = cols + rows
    weights_full = weights + weights
    return csr_matrix(
        (weights_full, (rows_full, cols_full)), shape=(num_nodes, num_nodes)
    )


def _anchor_indices(graph, anchors):
    """Row indices in ``G.nodes()`` order for the given anchor names."""
    node_index = {n: i for i, n in enumerate(graph.nodes())}
    return [node_index[a] for a in anchors]


def _all_pair_distances(graph):
    """Full all-pairs shortest-paths and physical-target mask."""
    nodes = list(graph.nodes())
    node_index = {n: i for i, n in enumerate(nodes)}
    csr = _graph_csr(graph, node_index)
    dist_matrix = np.asarray(dijkstra(csr, directed=False), dtype=float)
    is_target = np.array(
        [graph.nodes[n].get("kind") in ("link", "finger") for n in nodes],
        dtype=bool,
    )
    return nodes, dist_matrix, is_target


# --------------------------------------------------------------------- #
# Objective plumbing
# --------------------------------------------------------------------- #


def _obj_lt(a, b):
    """Strictly-better lex compare with float tolerance."""
    for x, y in zip(a, b, strict=False):
        if abs(x - y) <= _OBJ_EPS:
            continue
        return x < y
    return False


def _obj_eq(a, b):
    return all(abs(x - y) <= _OBJ_EPS for x, y in zip(a, b, strict=False))


def _lex_objective(nearest_dist, is_target, dist_matrix, sel_idx, num_virtual):
    physical_nearest = nearest_dist[is_target]
    covering_radius = float(physical_nearest.max())
    mean_covering_distance = float(physical_nearest.mean())
    if num_virtual > 1:
        sub = dist_matrix[np.ix_(sel_idx, sel_idx)]
        min_selected_distance = float(
            sub[np.triu_indices(num_virtual, k=1)].min()
        )
    else:
        min_selected_distance = float("inf")
    return (
        (covering_radius, mean_covering_distance, -min_selected_distance),
        covering_radius,
        mean_covering_distance,
        min_selected_distance,
    )


def _score_selection(dist_matrix, is_target, sel_idx, num_virtual):
    nearest = dist_matrix[sel_idx].min(axis=0)
    obj, _, _, min_sel = _lex_objective(
        nearest, is_target, dist_matrix, sel_idx, num_virtual
    )
    return obj, nearest, min_sel


# --------------------------------------------------------------------- #
# Mirror map + orbits
# --------------------------------------------------------------------- #


def _build_mirror_map(arm_link_keys, finger_keys, symmetric_groups, graph):
    """Involution on graph nodes induced by paired-chain declarations."""
    mirror = {}
    paired = set()

    for i, j in symmetric_groups:
        if len(arm_link_keys[i]) != len(arm_link_keys[j]):
            raise ValueError(
                f"Groups {i} and {j} have different link counts: "
                f"{len(arm_link_keys[i])} vs {len(arm_link_keys[j])}"
            )
        if len(finger_keys[i]) != len(finger_keys[j]):
            raise ValueError(
                f"Groups {i} and {j} have different finger counts: "
                f"{len(finger_keys[i])} vs {len(finger_keys[j])}"
            )
        for a, b in zip(arm_link_keys[i], arm_link_keys[j], strict=False):
            mirror[a] = b
            mirror[b] = a
        for a, b in zip(finger_keys[i], finger_keys[j], strict=False):
            mirror[a] = b
            mirror[b] = a
        paired.update((i, j))

    for g, chain in enumerate(arm_link_keys):
        if g in paired:
            continue
        for n in chain:
            mirror.setdefault(n, n)
        for n in finger_keys[g]:
            mirror.setdefault(n, n)

    # Extend to virtual (interior) nodes.
    for node, attrs in graph.nodes(data=True):
        if attrs.get("kind") != "virtual":
            continue
        u_s, v_s = attrs["parent_edge"]
        t = attrs["t"]
        mu = mirror.get(u_s, u_s)
        mv = mirror.get(v_s, v_s)
        mu_s, mv_s = _canonical_edge(mu, mv)
        flip = (mu_s, mv_s) != (mu, mv)
        mt = 1.0 - t if flip else t
        mirror_key = _virtual_key(mu_s, mv_s, mt)
        if mirror_key not in graph.nodes:
            raise ValueError(
                f"virtual mirror image not found in graph: {node!r} "
                f"-> {mirror_key!r}"
            )
        mirror[node] = mirror_key

    return mirror


def _symmetric_orbits(nodes, mirror):
    pairs, fixed, seen = [], [], set()
    for n in nodes:
        if n in seen:
            continue
        m = mirror.get(n, n)
        if m == n:
            fixed.append(n)
            seen.add(n)
        else:
            pairs.append((n, m))
            seen.update((n, m))
    return pairs, fixed


def _orbit_of(node, mirror):
    m = mirror.get(node, node)
    if m == node:
        return (node,)
    return (node, m)


# --------------------------------------------------------------------- #
# Edge / position helpers used by the orbit descent
# --------------------------------------------------------------------- #


def _incident_edges_at_node(graph, node):
    if graph.nodes[node].get("kind") == "virtual":
        return [graph.nodes[node]["parent_edge"]]
    incident = graph.graph.get("incident_edges", {})
    if node in incident:
        return sorted(incident[node])
    edges = set()
    for nbr in graph.neighbors(node):
        if graph.nodes[nbr].get("kind") == "virtual":
            edges.add(graph.nodes[nbr]["parent_edge"])
        else:
            edges.add(_canonical_edge(node, nbr))
    return sorted(edges)


def _edge_positions(graph, u_s, v_s):
    by_parent_edge = graph.graph.get("by_parent_edge", {})
    if (u_s, v_s) in by_parent_edge:
        return by_parent_edge[(u_s, v_s)]
    # Fallback: rebuild by scanning virtual nodes.
    positions = [(0.0, u_s)]
    interior = []
    for node, attrs in graph.nodes(data=True):
        if attrs.get("kind") != "virtual":
            continue
        if attrs.get("parent_edge") != (u_s, v_s):
            continue
        interior.append((attrs["t"], node))
    interior.sort()
    positions.extend(interior)
    positions.append((1.0, v_s))
    return positions


def _mirrored_edge(u_s, v_s, mirror):
    mu = mirror.get(u_s, u_s)
    mv = mirror.get(v_s, v_s)
    mu_s, mv_s = _canonical_edge(mu, mv)
    flip = (mu_s, mv_s) != (mu, mv)
    return mu_s, mv_s, flip


def _resolve_position(graph, u_s, v_s, t):
    if t <= 0.0:
        return u_s
    if t >= 1.0:
        return v_s
    key = _virtual_key(u_s, v_s, t)
    if key not in graph.nodes:
        raise KeyError(f"no subdivision at t={t:.4f} on edge ({u_s}, {v_s})")
    return key


def _mirror_plane_crossing_virtual_fixed(graph, mirror):
    keys = []
    by_parent_edge = graph.graph.get("by_parent_edge", {})
    for (u_s, v_s), positions in by_parent_edge.items():
        if u_s == v_s:
            continue
        if not (mirror.get(u_s) == v_s and mirror.get(v_s) == u_s):
            continue
        for t, node in positions:
            if t == 0.5:
                keys.append(node)
                break
    return keys


# --------------------------------------------------------------------- #
# Stage 2: orbit-based coordinate descent + saddle escape
# --------------------------------------------------------------------- #


def _refine_selection(
    graph,
    dist_matrix,
    is_target,
    idx_of,
    initial_selected,
    mirror,
    num_virtual,
    max_sweeps=50,
    grid_step=_DEFAULT_REFINE_GRID_STEP,
):
    """Orbit-based coordinate descent on a mirror-invariant selection."""
    orbit_reps = []
    seen = set()
    for n in initial_selected:
        if n in seen:
            continue
        orbit = _orbit_of(n, mirror)
        if len(orbit) == 1:
            orbit_reps.append(("fixed", n))
            seen.add(n)
        else:
            a, b = sorted(orbit)
            orbit_reps.append(("pair", a, b))
            seen.update(orbit)

    def score_of(sel_list):
        sel_idx = [idx_of[n] for n in sel_list]
        obj, _, _ = _score_selection(
            dist_matrix, is_target, sel_idx, num_virtual
        )
        return obj

    current = list(initial_selected)
    current_obj = score_of(current)
    step_count = int(round(1.0 / grid_step))

    for _ in range(max_sweeps):
        improved_this_sweep = False

        for orbit in orbit_reps:
            if orbit[0] == "fixed":
                rep = orbit[1]
                pair_partner = None
            else:
                _, rep, pair_partner = orbit

            current_rep_pos = current.index(rep)
            if pair_partner is not None:
                current_partner_pos = current.index(pair_partner)

            best_obj = current_obj
            best_move = None

            edges = _incident_edges_at_node(graph, rep)
            for u_s, v_s in edges:
                mu_s, mv_s, flip = _mirrored_edge(u_s, v_s, mirror)
                edge_is_self_mirror = (mu_s, mv_s) == (u_s, v_s)
                if orbit[0] == "fixed" and not edge_is_self_mirror:
                    continue

                for step in range(step_count + 1):
                    t = step / step_count
                    try:
                        new_rep = _resolve_position(graph, u_s, v_s, t)
                    except KeyError:
                        continue

                    if orbit[0] == "fixed":
                        if mirror.get(new_rep, new_rep) != new_rep:
                            continue
                        new_partner = None
                        candidate = list(current)
                        candidate[current_rep_pos] = new_rep
                    else:
                        t_partner = 1.0 - t if flip else t
                        try:
                            new_partner = _resolve_position(
                                graph, mu_s, mv_s, t_partner
                            )
                        except KeyError:
                            continue
                        if new_rep == new_partner:
                            continue
                        candidate = list(current)
                        candidate[current_rep_pos] = new_rep
                        candidate[current_partner_pos] = new_partner

                    if len(set(candidate)) != len(candidate):
                        continue

                    obj = score_of(candidate)
                    if _obj_lt(obj, best_obj):
                        best_obj = obj
                        best_move = (new_rep, new_partner)
                    elif _obj_eq(obj, best_obj) and best_move is not None:
                        keeping_current = new_rep == rep and (
                            pair_partner is None or new_partner == pair_partner
                        )
                        cur_prev_rep, cur_prev_partner = best_move
                        prev_keeping_current = cur_prev_rep == rep and (
                            pair_partner is None
                            or cur_prev_partner == pair_partner
                        )
                        if keeping_current and not prev_keeping_current:
                            best_move = (new_rep, new_partner)
                        elif not prev_keeping_current:

                            def endpointish(n):
                                return graph.nodes[n].get("kind") != "virtual"

                            new_endpointish = endpointish(new_rep) and (
                                new_partner is None or endpointish(new_partner)
                            )
                            prev_endpointish = endpointish(cur_prev_rep) and (
                                cur_prev_partner is None
                                or endpointish(cur_prev_partner)
                            )
                            if new_endpointish and not prev_endpointish:
                                best_move = (new_rep, new_partner)

            if best_move is not None and _obj_lt(best_obj, current_obj):
                new_rep, new_partner = best_move
                current[current_rep_pos] = new_rep
                if pair_partner is not None:
                    current[current_partner_pos] = new_partner
                if orbit[0] == "fixed":
                    orbit_reps[orbit_reps.index(orbit)] = ("fixed", new_rep)
                else:
                    a, b = sorted([new_rep, new_partner])
                    orbit_reps[orbit_reps.index(orbit)] = ("pair", a, b)
                current_obj = best_obj
                improved_this_sweep = True

        if not improved_this_sweep:
            break

    return current


def _fixed_orbit_candidate_positions(graph, mirror, rep):
    positions = []
    for u_s, v_s in _incident_edges_at_node(graph, rep):
        mu_s, mv_s, _flip = _mirrored_edge(u_s, v_s, mirror)
        if (mu_s, mv_s) != (u_s, v_s):
            continue
        endpoints_self_map = (
            mirror.get(u_s, u_s) == u_s and mirror.get(v_s, v_s) == v_s
        )
        for t, node in _edge_positions(graph, u_s, v_s):
            if endpoints_self_map:
                positions.append(node)
            elif t == 0.5:
                positions.append(node)
    seen, out = set(), []
    for p in positions:
        if p in seen:
            continue
        seen.add(p)
        out.append(p)
    return out


def _pair_orbit_candidate_moves(
    graph, mirror, rep, grid_step=_DEFAULT_REFINE_GRID_STEP
):
    step_count = int(round(1.0 / grid_step))
    moves = []
    for u_s, v_s in _incident_edges_at_node(graph, rep):
        mu_s, mv_s, flip = _mirrored_edge(u_s, v_s, mirror)
        for step in range(step_count + 1):
            t = step / step_count
            try:
                new_rep = _resolve_position(graph, u_s, v_s, t)
            except KeyError:
                continue
            t_partner = 1.0 - t if flip else t
            try:
                new_partner = _resolve_position(graph, mu_s, mv_s, t_partner)
            except KeyError:
                continue
            if new_rep == new_partner:
                continue
            moves.append((new_rep, new_partner))
    seen, out = set(), []
    for r, p in moves:
        if (r, p) in seen:
            continue
        seen.add((r, p))
        out.append((r, p))
    return out


def _cross_product(lists):
    if not lists:
        yield ()
        return
    head, *tail = lists
    for item in head:
        for rest in _cross_product(tail):
            yield (item,) + rest


def _refine_with_joint_escape(
    graph,
    dist_matrix,
    is_target,
    idx_of,
    initial_selected,
    mirror,
    num_virtual,
    max_outer=10,
    grid_step=_DEFAULT_REFINE_GRID_STEP,
    max_joint_k=_MAX_JOINT_K,
):
    """Alternate orbit descent and multi-orbit joint-move sweeps."""
    current = _refine_selection(
        graph,
        dist_matrix,
        is_target,
        idx_of,
        initial_selected,
        mirror,
        num_virtual,
        grid_step=grid_step,
    )

    def score_of(sel_list):
        sel_idx = [idx_of[n] for n in sel_list]
        obj, _, _ = _score_selection(
            dist_matrix, is_target, sel_idx, num_virtual
        )
        return obj

    current_obj = score_of(current)

    for _ in range(max_outer):
        orbits = []
        seen = set()
        for n in current:
            if n in seen:
                continue
            m = mirror.get(n, n)
            if m == n:
                orbits.append(("fixed", n))
                seen.add(n)
            else:
                orbits.append(("pair", n, m))
                seen.update((n, m))

        orbit_placements = []
        for orb in orbits:
            if orb[0] == "fixed":
                rep = orb[1]
                slot = current.index(rep)
                placements = []
                for cand in _fixed_orbit_candidate_positions(
                    graph, mirror, rep
                ):
                    placements.append(((slot, cand),))
                orbit_placements.append(placements)
            else:
                _, rep, partner = orb
                rep_slot = current.index(rep)
                partner_slot = current.index(partner)
                placements = []
                for new_rep, new_partner in _pair_orbit_candidate_moves(
                    graph, mirror, rep, grid_step=grid_step
                ):
                    placements.append(
                        (
                            (rep_slot, new_rep),
                            (partner_slot, new_partner),
                        )
                    )
                orbit_placements.append(placements)

        improved = False
        for k in range(1, min(max_joint_k, len(orbits)) + 1):
            for combo in combinations(range(len(orbits)), k):
                for placement_tuple in _cross_product(
                    [orbit_placements[oi] for oi in combo]
                ):
                    trial = list(current)
                    for placement in placement_tuple:
                        for slot, new_node in placement:
                            trial[slot] = new_node
                    if trial == current:
                        continue
                    if len(set(trial)) != len(trial):
                        continue

                    raw_obj = score_of(trial)
                    if _obj_lt(current_obj, raw_obj) and not _obj_eq(
                        raw_obj, current_obj
                    ):
                        continue

                    relaxed = _refine_selection(
                        graph,
                        dist_matrix,
                        is_target,
                        idx_of,
                        trial,
                        mirror,
                        num_virtual,
                        grid_step=grid_step,
                    )
                    relaxed_obj = score_of(relaxed)
                    if _obj_lt(relaxed_obj, current_obj):
                        current = relaxed
                        current_obj = relaxed_obj
                        improved = True
                        break
                if improved:
                    break
            if improved:
                break

        if not improved:
            break

    return current


# --------------------------------------------------------------------- #
# Stage 1: symmetric enumeration / greedy fallback
# --------------------------------------------------------------------- #


def _count_stage1_candidates(pairs, fixed, num_virtual):
    total = 0
    n_pairs, n_fixed = len(pairs), len(fixed)
    for k in range(num_virtual // 2 + 1):
        f = num_virtual - 2 * k
        if f < 0 or f > n_fixed or k > n_pairs:
            continue
        c_pairs, c_fixed = 1, 1
        for i in range(k):
            c_pairs = c_pairs * (n_pairs - i) // (i + 1)
        for i in range(f):
            c_fixed = c_fixed * (n_fixed - i) // (i + 1)
        total += c_pairs * c_fixed
        if total > 10 * _STAGE1_EXHAUSTIVE_LIMIT:
            return total
    return total


def _greedy_symmetric_seed(
    dist_matrix, is_target, idx_of, pairs, fixed, num_virtual
):
    """Symmetric-greedy Stage 1 fallback for large orbit counts."""
    num_nodes = dist_matrix.shape[0]
    target_idx = np.flatnonzero(is_target)
    nearest_dist = np.full(num_nodes, np.inf)

    selected_nodes = []
    used_pair_ids = set()
    used_fixed_ids = set()

    def _apply_orbit(nd, orbit_indices):
        out = nd.copy()
        for i in orbit_indices:
            np.minimum(out, dist_matrix[i], out=out)
        return out

    while len(selected_nodes) < num_virtual:
        remaining = num_virtual - len(selected_nodes)
        best_obj = None
        best_choice = None
        best_nd = None

        if remaining >= 2:
            for pid, (a, b) in enumerate(pairs):
                if pid in used_pair_ids:
                    continue
                ia, ib = idx_of[a], idx_of[b]
                if ia == ib:
                    continue
                nd = _apply_orbit(nearest_dist, (ia, ib))
                cov_max = float(nd[target_idx].max())
                cov_mean = float(nd[target_idx].mean())
                obj = (cov_max, cov_mean, 0.0)
                if best_obj is None or _obj_lt(obj, best_obj):
                    best_obj = obj
                    best_choice = ("pair", pid, [a, b])
                    best_nd = nd

        for fid, node in enumerate(fixed):
            if fid in used_fixed_ids:
                continue
            i = idx_of[node]
            nd = _apply_orbit(nearest_dist, (i,))
            cov_max = float(nd[target_idx].max())
            cov_mean = float(nd[target_idx].mean())
            obj = (cov_max, cov_mean, 0.0)
            if best_obj is None or _obj_lt(obj, best_obj):
                best_obj = obj
                best_choice = ("fixed", fid, [node])
                best_nd = nd

        if best_choice is None:
            raise ValueError(
                f"Symmetric greedy exhausted orbits at "
                f"{len(selected_nodes)} < V={num_virtual}. Not enough mirror "
                "pairs and fixed points to build a symmetric selection."
            )

        if best_choice[0] == "pair":
            used_pair_ids.add(best_choice[1])
        else:
            used_fixed_ids.add(best_choice[1])
        selected_nodes.extend(best_choice[2])
        nearest_dist = best_nd

    return selected_nodes


def _exhaustive_symmetric_seed(
    dist_matrix, is_target, idx_of, pairs, fixed, num_virtual
):
    """Score compact mirror orbits, retaining sequential tolerant ties."""
    orbits = [tuple(idx_of[n] for n in pair) for pair in pairs]
    orbits += [(idx_of[n],) for n in fixed]
    target_dist = dist_matrix[:, is_target]
    coverage = np.asarray(
        [target_dist[list(orbit)].min(axis=0) for orbit in orbits]
    )
    best_obj = best_indices = None
    for num_pairs in range(num_virtual // 2 + 1):
        num_fixed = num_virtual - 2 * num_pairs
        if num_fixed < 0 or num_fixed > len(fixed) or num_pairs > len(pairs):
            continue
        # Preserve pair-count, pair-combination, fixed-combination order.
        if num_fixed == 0:
            candidates = combinations(range(len(pairs)), num_pairs)
        elif num_pairs == 0:
            candidates = combinations(
                range(len(pairs), len(orbits)), num_fixed
            )
        else:
            candidates = (
                pair_combo + fixed_combo
                for pair_combo in combinations(range(len(pairs)), num_pairs)
                for fixed_combo in combinations(
                    range(len(pairs), len(orbits)), num_fixed
                )
            )
        # Only nearest and one gathered orbit need a (batch, targets)
        # buffer; avoid the (batch, selected, targets) temporary entirely.
        bytes_per_candidate = 2 * coverage.shape[1] * coverage.dtype.itemsize
        batch_size = max(
            1,
            min(
                _STAGE1_BATCH_SIZE, _STAGE1_BATCH_BYTES // bytes_per_candidate
            ),
        )
        while batch := list(islice(candidates, batch_size)):
            indices = np.asarray(batch, dtype=np.intp)
            nearest = coverage[indices[:, 0]]
            for column in range(1, num_pairs + num_fixed):
                np.minimum(nearest, coverage[indices[:, column]], out=nearest)
            radius = nearest.max(axis=1)
            mean = nearest.mean(axis=1)
            cursor = 0
            while cursor < len(batch):
                if best_obj is None:
                    candidate_rows = [cursor]
                else:
                    candidate_radius, candidate_mean = (
                        radius[cursor:],
                        mean[cursor:],
                    )
                    tied_radius = (
                        np.abs(candidate_radius - best_obj[0]) <= _OBJ_EPS
                    )
                    worse_radius = (~tied_radius) & (
                        best_obj[0] < candidate_radius
                    )
                    worse_mean = (
                        tied_radius
                        & (np.abs(candidate_mean - best_obj[1]) > _OBJ_EPS)
                        & (best_obj[1] < candidate_mean)
                    )
                    candidate_rows = (
                        np.flatnonzero(~(worse_radius | worse_mean)) + cursor
                    )
                for row in candidate_rows:
                    selection = [
                        i for orbit in batch[row] for i in orbits[orbit]
                    ]
                    obj, _, _ = _score_selection(
                        dist_matrix, is_target, selection, num_virtual
                    )
                    if best_obj is None or _obj_lt(obj, best_obj):
                        best_obj, best_indices = obj, selection
                        cursor = row + 1
                        # Tolerant comparison is nontransitive. Refilter
                        # after EVERY update, including radius/mean ties
                        # whose selected-node spacing improves.
                        break
                else:
                    break

    if best_indices is None:
        raise ValueError(
            f"No mirror-symmetric subset of size V={num_virtual} exists "
            f"(graph has {len(pairs)} mirror pairs and {len(fixed)} "
            "fixed points)."
        )
    names_by_index = {index: name for name, index in idx_of.items()}
    return [names_by_index[index] for index in best_indices]


def _spread_points_symmetric(
    graph, num_virtual, mirror, *, grid_step=_DEFAULT_REFINE_GRID_STEP
):
    """Two-stage optimizer: exhaustive/greedy seed + orbit descent."""
    nodes, dist_matrix, is_target = _all_pair_distances(graph)
    idx_of = {n: i for i, n in enumerate(nodes)}

    physical_nodes = [n for n in nodes if graph.nodes[n]["kind"] != "virtual"]
    pairs, fixed = _symmetric_orbits(physical_nodes, mirror)
    fixed = fixed + _mirror_plane_crossing_virtual_fixed(graph, mirror)

    stage1_candidates = _count_stage1_candidates(pairs, fixed, num_virtual)
    use_greedy = stage1_candidates > _STAGE1_EXHAUSTIVE_LIMIT

    if use_greedy:
        selected = _greedy_symmetric_seed(
            dist_matrix, is_target, idx_of, pairs, fixed, num_virtual
        )
    else:
        selected = _exhaustive_symmetric_seed(
            dist_matrix, is_target, idx_of, pairs, fixed, num_virtual
        )

    refined = _refine_with_joint_escape(
        graph,
        dist_matrix,
        is_target,
        idx_of,
        selected,
        mirror,
        num_virtual,
        grid_step=grid_step,
    )
    return refined
