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

"""Streaming open-loop action validation metrics."""

import logging
from typing import Optional

__all__ = ["ActionMetric"]

logger = logging.getLogger(__name__)


def _drop_repeated_samples(results):
    """Keeps one entry per sample, preferring the lowest rank that has it.

    An evenly sharded validation dataloader pads the tail by repeating
    samples from the start of the dataset, and the repeats can land on a
    different rank than the original, so this has to be decided across
    ranks rather than locally.

    Args:
        results: `(rank, {sample key: metrics})` pairs, one per rank.

    Returns:
        The set of sample keys this rank should contribute.
    """
    owner = {}
    for rank, samples in results:
        for key in samples:
            if key not in owner or rank < owner[key]:
                owner[key] = rank
    return owner


class ActionMetric:
    """Open-loop action error and smoothness, reduced as samples arrive.

    ``average_joint`` and ``final_joint`` use absolute error in scalar
    state channel 0. ``average_xyz`` and ``final_xyz`` use per-timestep
    Euclidean XYZ distance. ``average_quat`` and ``final_quat`` use the
    sign-invariant angle between normalized quaternions, in radians.
    Within each horizon prefix, ``average_*`` averages valid timesteps;
    ``final_*`` uses the last valid timestep.

    ``jerk`` and ``jerk_xyz`` average third finite differences of the
    predictions over windows of four consecutive valid frames. ``jerk``
    takes the absolute scalar difference; ``jerk_xyz`` takes its XYZ
    Euclidean norm. Neither subtracts ground truth or applies
    timestep-duration scaling.

    Keys are ``<metric>@<joint_idx>@<K>@<horizon>``. Numeric ``joint_idx``
    values identify physical action rows; ``mean`` averages all physical
    rows, including grippers; ``ee`` averages the physical gripper rows
    selected by ``joint_mask=False``. Masks may be shared as ``(J,)`` or
    supplied per sample as ``(B, J)``. Missing and all-True masks produce
    no EE scores. Every metric above supports these groups.

    For each metric, group rows are averaged within each trajectory
    before selecting the lowest score among the first K trajectories.
    Contributing samples have equal weight; samples without valid
    timesteps or jerk windows are excluded from the corresponding
    horizon's score. Empty aggregates report NaN. Computed results and
    console tables include group and per-row scores; trackers such as
    TensorBoard receive only ``mean`` and ``ee`` scores.

    ``prediction_key`` selects the trajectory entry in each model output,
    defaulting to ``pred_actions``. Targets come from the batch's
    ``pred_robot_state`` for both policy and reconstruction scores.

    Every metric is a mean over samples of a per-sample value, so a
    sample can be reduced to those values in `update` and its predictions
    dropped. Keeping the raw predictions instead costs memory linear in
    the validation set, and gathering them at the end moves all of it
    through the GPU: `all_gather_object` pickles its argument onto the
    current CUDA device, whatever device the tensors themselves are on.
    """

    METRIC_NAMES = (
        "average_joint",
        "final_joint",
        "average_xyz",
        "final_xyz",
        "average_quat",
        "final_quat",
        "jerk",
        "jerk_xyz",
    )

    def __init__(
        self,
        num_modes: int | list[int] = 1,
        eval_horizons: Optional[int | list[int]] = None,
        prediction_key: str = "pred_actions",
    ):
        from holobrain.utils import as_sequence

        self.num_modes = as_sequence(num_modes)
        self.prediction_key = prediction_key
        self.eval_horizons = (
            as_sequence(eval_horizons) if eval_horizons is not None else None
        )
        self.reset()

    def reset(self):
        self.results = {}
        self.metric_names = None
        self.bucket_names = None
        self.metric_buckets = None
        self.num_joint = None
        self.horizons = None
        self._unkeyed = 0
        self._error = None

    def update(self, batch, model_outputs):
        import torch

        from holobrain.dataset.dataset_wrapper import SAMPLE_INDEX_KEY

        sample_index = batch.get(SAMPLE_INDEX_KEY)
        pred_mask = batch.get("pred_mask")
        joint_mask = batch.get("joint_mask")
        if joint_mask is not None:
            joint_mask = torch.as_tensor(
                joint_mask, dtype=torch.bool, device="cpu"
            )
        for i, output in enumerate(model_outputs):
            mask = None if pred_mask is None else pred_mask[i].cpu()
            if mask is not None and not mask.any():
                # No observed future target: exclude this sample from the
                # aggregate rather than counting it as a perfect prediction.
                continue
            if sample_index is None:
                # Nothing identifies the sample, so it cannot be recognised
                # as a repeat either. Tupled so that it can never collide
                # with an index, nor with another rank's unkeyed samples --
                # a shared key would hand them all to one rank and drop the
                # rest.
                key = ("unkeyed", self._unkeyed)
                self._unkeyed += 1
            else:
                key = int(sample_index[i])
            try:
                values = self._sample_values(
                    output[self.prediction_key].cpu(),
                    batch["pred_robot_state"][i].cpu(),
                    mask,
                    joint_mask=(
                        joint_mask[i]
                        if joint_mask is not None and joint_mask.ndim == 2
                        else joint_mask
                    ),
                )
            except (KeyError, ValueError, AssertionError) as exc:
                # Raising here would take down this rank alone and leave the
                # others blocked in `compute`'s collectives, which reads as a
                # hang rather than as this error. Held until every rank is
                # there to raise it together.
                if self._error is None:
                    self._error = f"{type(exc).__name__}: {exc}"
                continue
            self.results[key] = values

    def _sample_values(
        self, pred_actions, gt_actions, pred_mask=None, joint_mask=None
    ):
        """One sample's metrics and its per-bucket weights, as flat tensors.

        A dict per sample would cost an order of magnitude more host
        memory than the numbers in it, and there is one per sample of the
        validation set. The weights are one per `(horizon, kind)` bucket
        rather than one per metric, which keeps them a handful of numbers
        instead of doubling the per-sample cost.
        """
        import torch

        metrics, buckets = self._sample_metrics(
            pred_actions, gt_actions, pred_mask, joint_mask
        )
        if self.metric_names is None:
            self.metric_names = list(metrics)
            self.bucket_names = list(buckets)
            self.metric_buckets = [
                self.bucket_names.index(self._bucket_of(name))
                for name in self.metric_names
            ]
        elif list(metrics) != self.metric_names:
            # Summed positionally, so a different key order or a different
            # set of keys would add unrelated numbers together.
            raise ValueError(
                "Validation samples of one dataset must yield the same "
                "metrics. Got "
                f"{sorted(set(metrics) ^ set(self.metric_names))} as the "
                "difference, which a varying joint count or prediction "
                "horizon would explain."
            )
        return (
            torch.tensor(
                [metrics[name] for name in self.metric_names],
                dtype=torch.float32,
            ),
            torch.tensor(
                [buckets[name] for name in self.bucket_names],
                dtype=torch.float32,
            ),
        )

    @staticmethod
    def _bucket_of(metric_name):
        """The `(horizon, kind)` denominator a metric entry is averaged over.

        Whether a sample has anything to say at a horizon depends only on
        that horizon and on whether the metric needs a jerk window, never
        on the joint or the mode, so all of those share one denominator.
        """
        name, _, _, horizon = metric_name.split("@")
        kind = "jerk" if name.startswith("jerk") else "value"
        return f"{kind}@{horizon}"

    def _sample_metrics(
        self, pred_actions, gt_actions, pred_mask=None, joint_mask=None
    ):
        """Every metric this sample contributes, keyed as in `compute`."""
        horizons = (
            self.eval_horizons if self.eval_horizons is not None else [None]
        )
        metrics, buckets = {}, {}
        for horizon in horizons:
            metrics_at, buckets_at = self._sample_metrics_at(
                pred_actions, gt_actions, pred_mask, horizon, joint_mask
            )
            metrics.update(metrics_at)
            buckets.update(buckets_at)
        return metrics, buckets

    def _sample_metrics_at(
        self, pred, gt, pred_mask=None, horizon=None, joint_mask=None
    ):
        import torch

        A, XYZ, ROT = (0,), (1, 2, 3), (4, 5, 6, 7)  # noqa: N806

        if horizon is not None:
            pred = pred[:, :horizon]
            gt = gt[:horizon]
        if pred_mask is None:
            valid = torch.ones(pred.shape[1], dtype=torch.bool)
        else:
            valid = pred_mask.to(dtype=torch.bool).reshape(-1)[: pred.shape[1]]
            if valid.numel() < pred.shape[1]:
                valid = torch.nn.functional.pad(
                    valid, (0, pred.shape[1] - valid.numel())
                )

        valid_f = valid.to(dtype=pred.dtype)
        valid_count = valid_f.sum().clamp_min(1)
        error = torch.abs(pred - gt)
        average_error = (error * valid_f[None, :, None, None]).sum(dim=1)
        average_error = average_error / valid_count
        xyz_error = torch.linalg.vector_norm(error[..., XYZ], dim=-1)
        average_xyz_error = (xyz_error * valid_f[None, :, None]).sum(
            dim=1
        ) / valid_count
        if valid.any():
            last_index = torch.arange(valid.numel())[valid].max().item()
            final_error = error[:, last_index]
        else:
            final_error = torch.zeros_like(error[:, 0])
        pred_quat = pred[..., ROT]
        gt_quat = gt[..., ROT]
        pred_quat = pred_quat / torch.linalg.vector_norm(
            pred_quat, dim=-1, keepdim=True
        ).clamp_min(torch.finfo(pred_quat.dtype).eps)
        gt_quat = gt_quat / torch.linalg.vector_norm(
            gt_quat, dim=-1, keepdim=True
        ).clamp_min(torch.finfo(gt_quat.dtype).eps)
        quat_dot = (pred_quat * gt_quat).sum(dim=-1).abs().clamp(max=1.0)
        quat_error = 2 * torch.acos(quat_dot)
        average_quat_error = (quat_error * valid_f[None, :, None]).sum(
            dim=1
        ) / valid_count
        if valid.any():
            final_quat_error = quat_error[:, last_index]
        else:
            final_quat_error = torch.zeros_like(quat_error[:, 0])
        jerk_windows = self._jerk_windows(valid)
        # A sample with nothing observed inside this horizon has no error to
        # report here, even though it does at a longer one. Its zeros are
        # kept out of both the sum and the count rather than being averaged
        # in as a perfect prediction.
        weights = {
            "value": float(bool(valid.any())),
            "jerk": float(bool(jerk_windows.any())),
        }
        # Each one is (num_modes, num_joint).
        values = dict(
            average_joint=average_error[..., A].squeeze(-1),
            final_joint=final_error[..., A].squeeze(-1),
            average_xyz=average_xyz_error,
            final_xyz=torch.norm(final_error[..., XYZ], dim=-1),
            average_quat=average_quat_error,
            final_quat=final_quat_error,
            jerk=self._masked_jerk(pred[..., A], jerk_windows),
            jerk_xyz=self._masked_jerk(
                pred[..., XYZ], jerk_windows, vector=True
            ),
        )
        num_joint = values["average_joint"].shape[1]
        ee_rows = None
        if joint_mask is not None:
            if joint_mask.shape != (num_joint,):
                raise ValueError(
                    "joint_mask must have one entry per physical action "
                    f"row; got {tuple(joint_mask.shape)} for {num_joint} rows"
                )
            if (~joint_mask).any():
                ee_rows = ~joint_mask
        if self.num_joint is None:
            self.num_joint = num_joint
        if horizon is None:
            horizon = pred.shape[1]
        if self.horizons is None:
            self.horizons = [
                str(h) for h in (self.eval_horizons or [pred.shape[1]])
            ]

        metrics = {}
        for num_mode in self.num_modes:
            for name, value in values.items():
                assert num_mode <= value.shape[0]
                weight = weights[
                    "jerk" if name.startswith("jerk") else "value"
                ]
                # The best mode is picked per sample, then averaged over
                # samples, so the pick has to happen here.
                metrics[f"{name}@mean@{num_mode}@{horizon}"] = (
                    float(value[:num_mode].mean(dim=1).min(dim=0)[0]) * weight
                )
                if ee_rows is not None:
                    metrics[f"{name}@ee@{num_mode}@{horizon}"] = (
                        float(value[:num_mode, ee_rows].mean(dim=1).min())
                        * weight
                    )
                for i in range(num_joint):
                    metrics[f"{name}@{i}@{num_mode}@{horizon}"] = (
                        float(value[:num_mode, i].min(dim=0)[0]) * weight
                    )
        buckets = {
            f"{kind}@{horizon}": weight for kind, weight in weights.items()
        }
        return metrics, buckets

    @staticmethod
    def _jerk_windows(valid):
        """The windows of four consecutive valid frames that jerk needs."""
        if valid.numel() < 4:
            return valid.new_zeros(0)
        return valid[:-3] & valid[1:-2] & valid[2:-1] & valid[3:]

    @staticmethod
    def _masked_jerk(pred, windows, vector=False):
        """Compute jerk over windows whose four frames are valid."""
        import torch

        jerk = pred.diff(n=3, dim=1)
        if vector:
            values = jerk.norm(dim=-1)
        else:
            values = jerk.abs().mean(dim=-1)
        if windows.numel() == 0 or not windows.any():
            return torch.zeros(
                values.shape[0],
                values.shape[2],
                dtype=values.dtype,
                device=values.device,
            )
        weights = windows.to(dtype=values.dtype)
        return (values * weights[None, :, None]).sum(dim=1) / weights.sum()

    def compute(self, accelerator):
        import torch
        from accelerate.utils import gather_object

        rank = accelerator.state.process_index
        # Held back from `update` so that every rank raises together: one
        # rank raising alone leaves the others blocked in the collectives
        # below, which reads as a hang rather than as the error it is.
        errors = [
            f"rank {other}: {error}"
            for other, error in gather_object([(rank, self._error)])
            if error
        ]
        if errors:
            raise ValueError(
                "Validation samples could not be reduced to metrics:\n"
                + "\n".join(errors)
            )
        # Only the sample keys travel, not the samples: a few ints per
        # sample against the predictions this used to gather. Unkeyed
        # samples are rank-local by construction, so they skip the vote
        # and stay with the rank that produced them.
        indexed = [key for key in self.results if not isinstance(key, tuple)]
        owner = _drop_repeated_samples(gather_object([(rank, indexed)]))
        # A rank that saw no sample knows neither the key order nor the
        # joint count, so it takes them from one that did.
        shapes = [
            shape
            for shape in gather_object(
                [
                    (
                        self.metric_names,
                        self.num_joint,
                        self.horizons,
                        self.bucket_names,
                        self.metric_buckets,
                    )
                ]
            )
            if shape[0]
        ]
        if not shapes:
            logger.warning("No validation results to compute metrics from.")
            return {} if accelerator.is_main_process else None
        (
            metric_names,
            num_joint,
            horizons,
            bucket_names,
            metric_buckets,
        ) = shapes[0]
        if any(shape[0] != metric_names for shape in shapes):
            # The per-rank sums are added positionally.
            raise ValueError(
                "Ranks disagree on what this dataset's metrics are, so "
                "their sums cannot be added together."
            )

        mine = [
            key
            for key in self.results
            if isinstance(key, tuple) or owner[key] == rank
        ]
        if mine:
            sums = torch.stack([self.results[key][0] for key in mine]).sum(
                dim=0, dtype=torch.float64
            )
            counts = torch.stack([self.results[key][1] for key in mine]).sum(
                dim=0, dtype=torch.float64
            )
        else:
            sums = torch.zeros(len(metric_names), dtype=torch.float64)
            counts = torch.zeros(len(bucket_names), dtype=torch.float64)
        # One extra number per `(horizon, kind)` bucket, against one per
        # metric: the denominators stay a rounding error on what already
        # crosses the wire here.
        totals = torch.cat([sums, counts])
        totals = accelerator.reduce(
            totals.to(accelerator.device), reduction="sum"
        )
        if not accelerator.is_main_process:
            return None

        sums, counts = totals[: len(metric_names)], totals[len(metric_names) :]
        bucket_counts = dict(zip(bucket_names, counts.tolist(), strict=True))
        for name, count in bucket_counts.items():
            logger.info("Computed %s metrics over %d samples.", name, count)
        empty = [name for name, count in bucket_counts.items() if not count]
        if empty:
            # nan rather than a number: no sample reached this horizon, and
            # reporting 0 would read as a perfect prediction.
            logger.warning(
                "No validation sample contributed to %s; reported as nan.",
                ", ".join(empty),
            )
        metrics = {
            name: (sums[i] / counts[metric_buckets[i]]).item()
            if counts[metric_buckets[i]]
            else float("nan")
            for i, name in enumerate(metric_names)
        }
        self._log_metrics(metrics, num_joint, horizons)
        return metrics

    def tracked_metrics(self, metrics):
        """Select mean and EE group scores for trackers."""
        return {
            name: value
            for name, value in metrics.items()
            if name.split("@")[1] in {"mean", "ee"}
        }

    def _log_metrics(self, metrics, num_joint, horizons):
        table_rows = [["metric", "joint_idx", "mode"] + horizons]
        mean_table_rows = [["metric", "joint_idx", "mode"] + horizons]
        joints = ["mean"] + [str(x) for x in range(num_joint)]
        if any(name.split("@")[1] == "ee" for name in metrics):
            joints.append("ee")

        for metric in self.METRIC_NAMES:
            for mode in self.num_modes:
                for joint in joints:
                    values = []
                    for horizon in horizons:
                        values.append(
                            "{:.6f}".format(
                                metrics[f"{metric}@{joint}@{mode}@{horizon}"]
                            )
                        )
                    row = [metric, joint, mode] + values
                    table_rows.append(row)
                    if joint in {"mean", "ee"}:
                        mean_table_rows.append(row)
            table_rows.append([])

        for rows in [table_rows, mean_table_rows]:
            from terminaltables import AsciiTable

            table = AsciiTable(rows)
            logger.info("\n" + table.table)
