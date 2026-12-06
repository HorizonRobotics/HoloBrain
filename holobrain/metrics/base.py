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

from collections.abc import Mapping
from typing import Any, Protocol, runtime_checkable

from robo_orchard_core.utils.config import ClassConfig
from typing_extensions import TypeVar

__all__ = ["MetricProtocol", "MetricDict", "MetricConfig", "MetricDictConfig"]


@runtime_checkable
class MetricProtocol(Protocol):
    """Protocol for metric functions used in policy evaluation."""

    def reset(self, **kwargs: Any):
        """Resets the metric state to its default value."""
        ...

    def compute(self, accelerator=None) -> Any:
        """Compute using the runtime context required by the member."""
        ...

    def update(self, *args: Any, **kwargs: Any):
        """Updates the metric state with new data."""
        ...


class _TrackerKeyCollisionError(ValueError):
    """Conflicting qualified keys in a tracker projection."""


class MetricDict(dict[str, MetricProtocol]):
    """Share updates and resets among named metrics.

    Compute returns ``{name: member_result}``, including scalar or nested
    results. Members accept the ``accelerator`` keyword, including None
    for local computation. Context-dependent members require an actual
    accelerator. Device transfer is forwarded to members that provide ``to``.

    Tracker projection delegates member filtering and qualifies dictionary
    keys as ``<name>/<metric_key>``; an empty name leaves keys unchanged.
    Other values retain their member name, and None values are omitted.

    Distributed members compute on every rank in the same order. Duplicate
    tracker keys are checked after all members finish and reported on all
    ranks. Only the main rank returns distributed results.
    """

    def __init__(self, *args, **kwargs):
        super().__init__()
        for name, metric in dict(*args, **kwargs).items():
            self[name] = metric

    def __setitem__(self, key: str, value: MetricProtocol) -> None:
        if not isinstance(value, MetricProtocol):
            raise ValueError(
                f"The value for key '{key}' must follow the MetricProtocol."
            )
        super().__setitem__(key, value)

    def to(self, *args: Any, **kwds: Any) -> None:
        for metric in self.values():
            move = getattr(metric, "to", None)
            if move is not None:
                move(*args, **kwds)

    def update(self, *args: Any, **kwds: Any) -> None:
        for metric in self.values():
            metric.update(*args, **kwds)

    def reset(self, **kwargs: Any) -> None:
        for metric in self.values():
            metric.reset(**kwargs)

    def compute(self, accelerator=None) -> dict[str, Any] | None:
        result = {
            name: metric.compute(accelerator=accelerator)
            for name, metric in self.items()
        }
        if accelerator is None:
            return result

        from accelerate.utils import gather_object

        # Preflight after member collectives; empty ranks join the exchange.
        errors = []
        try:
            self.tracked_metrics(result)
        except _TrackerKeyCollisionError as error:
            errors.append(str(error))
        errors = gather_object(errors)
        if errors:
            raise _TrackerKeyCollisionError("; ".join(errors))
        return result if accelerator.is_main_process else None

    def tracked_metrics(self, result):
        """Project nested member results to qualified tracker values."""
        tracked = {}
        for namespace, metric in self.items():
            values = result[namespace]
            select = getattr(metric, "tracked_metrics", None)
            if values is not None and select is not None:
                values = select(values)
            if values is None:
                continue
            if isinstance(values, Mapping):
                prefix = "" if namespace == "" else f"{namespace}/"
                entries = (
                    (f"{prefix}{name}", value)
                    for name, value in values.items()
                )
            else:
                entries = ((str(namespace), values),)
            for key, value in entries:
                if key in tracked:
                    raise _TrackerKeyCollisionError(
                        f"Duplicate validation metric: {key}"
                    )
                tracked[key] = value
        return tracked


T = TypeVar("T")


class MetricConfig(ClassConfig[T]):
    def __call__(self) -> T:
        return self.class_type(self)  # type: ignore


class MetricDictConfig(dict):
    """A dictionary that holds MetricConfig instances."""

    def __call__(self) -> MetricDict:
        return MetricDict({name: cfg() for name, cfg in self.items()})
