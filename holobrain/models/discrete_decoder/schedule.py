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

"""The decode schedule of a discrete decoder.

The token grid has three axes -- latent chunk (``Tc``), virtual joint
(``vJ``) and quantizer stage (``Q``). A schedule gives each axis a role,
and the roles resolve to one integer coefficient per axis. A cell's
decode step is then the coefficient-weighted sum of its coordinates::

    step(t, v, q) = a_Tc * t + a_vJ * v + a_Q * q

Everything downstream reads only those coefficients: the attention rule
is ``step(key) < step(query)``, and the number of autoregressive passes
is the number of distinct steps. Two spellings that resolve to equal
coefficients therefore name one schedule and behave identically.

The three roles:

- ``"ar"`` -- the axis owns an autoregressive level, nested strictly
  below every ``"ar"`` axis ranked above it. Step counts multiply.
- ``"delay"`` -- the axis rides the single shared wavefront, which sits
  at the priority of its highest-ranked member. Spans add.
- ``"parallel"`` -- the axis does not order decoding at all, and takes
  coefficient zero.

A schedule is an ordered partition of a subset of the three axes.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Mapping, Sequence

__all__ = ["DECODE_AXES", "DECODE_MODES", "DecodeSchedule"]

#: Grid axis names, in the order coefficients are reported.
DECODE_AXES = ("Tc", "vJ", "Q")

#: Roles an axis may take in a schedule.
DECODE_MODES = ("ar", "delay", "parallel")


@dataclass(frozen=True)
class DecodeSchedule:
    """A decode order over the token grid's three axes.

    Raises:
        ValueError: If ``order`` is not a permutation of the three axes,
            if ``mode`` has a different length or an unknown role, or if
            exactly one axis is marked ``"delay"``. A lone axis on the
            wavefront decodes exactly as ``"ar"``.
    """

    #: The three axis names in decode priority, most major first. Must
    #: be a permutation of :data:`DECODE_AXES`.
    order: Sequence[str]
    #: The role of each axis, positionally aligned with ``order``. Each
    #: entry is one of :data:`DECODE_MODES`.
    mode: Sequence[str]

    def __post_init__(self):
        object.__setattr__(self, "order", tuple(self.order))
        object.__setattr__(self, "mode", tuple(self.mode))

        if sorted(self.order) != sorted(DECODE_AXES):
            raise ValueError(
                "decode order must list each of "
                f"{list(DECODE_AXES)} exactly once; got {list(self.order)}."
            )
        if len(self.mode) != len(self.order):
            raise ValueError(
                "decode order and mode are positionally paired, so they "
                f"must be the same length; got {len(self.order)} axes and "
                f"{len(self.mode)} roles."
            )
        unknown = sorted({m for m in self.mode if m not in DECODE_MODES})
        if unknown:
            raise ValueError(
                f"decode mode values must be one of {list(DECODE_MODES)}; "
                f"got {unknown}."
            )
        delayed = self.axes_with_mode("delay")
        if len(delayed) == 1:
            raise ValueError(
                f"decode mode puts only {delayed[0]!r} on the delay "
                "wavefront, which decodes exactly as 'ar'. Use 'ar', or "
                "delay a second axis with it."
            )

    @classmethod
    def from_config(
        cls, order: List[str], mode: Mapping[str, str]
    ) -> "DecodeSchedule":
        """Build from the config's list-and-dict spelling.

        Args:
            order: Axis names in decode priority, most major first.
            mode: Role per axis, keyed by axis name. Must give a role to
                every axis in :data:`DECODE_AXES`.

        Returns:
            The schedule those two keys name.

        Raises:
            ValueError: If ``mode``'s keys are not exactly the three
                axes, or if the resulting schedule is invalid.
        """
        if sorted(mode) != sorted(DECODE_AXES):
            raise ValueError(
                "decode mode must give a role to each of "
                f"{list(DECODE_AXES)}; got keys {sorted(mode)}."
            )
        return cls(order=tuple(order), mode=tuple(mode[a] for a in order))

    def mode_of(self, axis: str) -> str:
        """Return the role of ``axis``."""
        return dict(zip(self.order, self.mode, strict=True))[axis]

    def axes_with_mode(self, mode: str) -> List[str]:
        """Return the axes holding ``mode``, in decode priority order."""
        return [
            a for a, m in zip(self.order, self.mode, strict=True) if m == mode
        ]

    @property
    def name(self) -> str:
        """A stable one-line spelling, e.g. ``"Tc:delay vJ:delay Q:ar"``."""
        return " ".join(
            f"{a}:{m}" for a, m in zip(self.order, self.mode, strict=True)
        )

    def coefficients(self, spans: Mapping[str, int]) -> Dict[str, int]:
        """Resolve the per-axis coefficient of the decode step.

        Groups the ordering axes into decode levels, most major first:
        each ``"ar"`` axis is its own level, and every ``"delay"`` axis
        shares one level placed at the highest-ranked delayed axis.
        Working from the least major level outwards, each level's
        coefficient is the product of the step counts of everything
        nested below it -- so ``"ar"`` axes multiply while axes sharing
        a wavefront add.

        Args:
            spans: The largest coordinate on each axis, keyed by axis
                name. This is ``size - 1`` for a plain axis, but for
                ``vJ`` it is the largest delay *ordinal*, which ties
                under a chain ordering and is then below ``V - 1``.

        Returns:
            One non-negative coefficient per axis of :data:`DECODE_AXES`.
            A ``"parallel"`` axis takes zero.

        Example:
            At ``T_c=4, V=2, Q=2`` -- spans ``{Tc: 3, vJ: 1, Q: 1}``::

                Tc:ar    vJ:ar        Q:ar  ->  Tc=4, vJ=2, Q=1
                Tc:delay vJ:delay     Q:ar  ->  Tc=2, vJ=2, Q=1
                Tc:ar    vJ:parallel  Q:ar  ->  Tc=2, vJ=0, Q=1

            Three ``"ar"`` axes nest, so each coefficient is the product
            of the sizes below it. Delaying ``Tc`` and ``vJ`` puts them
            on one wavefront at a shared coefficient. A ``"parallel"``
            axis drops out, and the axis above it strides by what
            remains.
        """
        wavefront = self.axes_with_mode("delay")
        levels: List[List[str]] = []
        wavefront_placed = False
        for axis in self.order:
            role = self.mode_of(axis)
            if role == "parallel":
                continue
            if role == "ar":
                levels.append([axis])
            elif not wavefront_placed:
                levels.append(list(wavefront))
                wavefront_placed = True

        coefficients = dict.fromkeys(DECODE_AXES, 0)
        stride = 1
        for level in reversed(levels):
            for axis in level:
                coefficients[axis] = stride
            stride *= sum(spans[axis] for axis in level) + 1
        return coefficients

    def step_count(self, spans: Mapping[str, int]) -> int:
        """Return the number of autoregressive passes this schedule needs.

        Args:
            spans: As for :meth:`coefficients`.

        Returns:
            One more than the largest reachable decode step. Every step
            in ``[0, step_count)`` is reachable.

        Example:
            For the three schedules of :meth:`coefficients` at
            ``T_c=4, V=2, Q=2``, this returns ``16``, ``10`` and ``8``.
            Sixteen is one pass per cell; ten shares passes between
            ``Tc`` and ``vJ``; eight decodes every virtual joint at once.
        """
        coefficients = self.coefficients(spans)
        return sum(coefficients[a] * spans[a] for a in DECODE_AXES) + 1
