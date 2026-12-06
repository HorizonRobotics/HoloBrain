# Project HoloBrain
#
# Copyright (c) 2024-2026 Horizon Robotics. All Rights Reserved.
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

"""Discrete validation diagnostics, without model or tracker ownership."""

import math

import torch

from holobrain.metrics.action import _drop_repeated_samples


def _token_validity(batch, index, shape, chunk_size):
    """Validity in token space: only fully observed chunks contribute."""
    token_joints, chunks, _ = shape
    valid = torch.ones(token_joints, chunks, dtype=torch.bool)
    if batch.get("pred_mask") is not None:
        frames = batch["pred_mask"][index].detach().cpu().to(torch.bool)
        if frames.shape != (chunks * chunk_size,):
            raise ValueError(
                f"pred_mask shape {tuple(frames.shape)} does not match "
                f"{chunks} chunks of {chunk_size} frames"
            )
        valid &= frames.reshape(chunks, chunk_size).all(dim=-1)[None]
    if batch.get("token_pred_mask") is not None:
        token_mask = batch["token_pred_mask"][index].detach().cpu().bool()
        if token_mask.shape != valid.shape:
            raise ValueError(
                f"token_pred_mask shape {tuple(token_mask.shape)} does not "
                f"match token-joint/chunk axes {tuple(valid.shape)}"
            )
        valid &= token_mask
    return valid.unsqueeze(-1).expand(shape)


class _IndexedMetric:
    """Accumulate sample records and select one contributing rank per ID.

    Subclasses implement ``_sample_value`` and aggregate records selected
    by ``_owned_keys``. Repeated IDs replace local records; the lowest rank
    holding an ID contributes it across ranks. Samples without IDs count
    as distinct observations.

    Sample KeyError/ValueError exceptions from ``_sample_value`` are
    recorded until ``_owned_keys`` reports them on all ranks. These errors
    fail the evaluation; unexpected exceptions propagate to the caller.
    """

    def reset(self):
        self.results = {}
        self._unkeyed = 0
        self._error = None

    def update(self, batch, model_outputs):
        from holobrain.dataset.dataset_wrapper import SAMPLE_INDEX_KEY

        sample_ids = batch.get(SAMPLE_INDEX_KEY)
        if sample_ids is not None:
            sample_ids = torch.as_tensor(sample_ids).cpu().tolist()
        for index, output in enumerate(model_outputs):
            if sample_ids is None:
                key = ("unkeyed", self._unkeyed)
                self._unkeyed += 1
            else:
                key = sample_ids[index]
            try:
                self.results[key] = self._sample_value(batch, index, output)
            except (KeyError, ValueError) as exc:
                # Defer expected contract errors until every rank reaches
                # compute, so one failing shard cannot strand its peers.
                if self._error is None:
                    self._error = f"sample {key}: {type(exc).__name__}: {exc}"

    def _owned_keys(self, accelerator):
        from accelerate.utils import gather_object

        rank = accelerator.state.process_index
        errors = [
            f"rank {other}: {error}"
            for other, error in gather_object([(rank, self._error)])
            if error
        ]
        if errors:
            raise ValueError(
                "Invalid discrete validation inputs: " + "; ".join(errors)
            )
        indexed = [key for key in self.results if not isinstance(key, tuple)]
        owner = _drop_repeated_samples(gather_object([(rank, indexed)]))
        return [
            key
            for key in self.results
            if isinstance(key, tuple) or owner[key] == rank
        ]


class CodebookUsageMetric(_IndexedMetric):
    """Dataset-wide empirical codebook usage per quantizer stage.

    Between resets, pool valid token counts across batches and ranks for
    one validation dataset, after removing sample-ID repeats. Every token
    observation has equal weight; samples with more valid tokens
    contribute more counts. Samples without IDs count as distinct.

    Each sample supplies ``indices`` with shape (token_joints, chunks,
    quantizer_stages). A chunk contributes only when all its frames are
    valid in ``pred_mask``; ``token_pred_mask`` optionally restricts
    token-joint/chunk cells further. Negative indices denote absent codes.
    Without masks, all nonnegative codes contribute, so callers must
    retain masks that mark ignored temporal padding. Token joints follow
    tokenizer indexing: real joints or compressed virtual joints, with an
    extra mobile entry when enabled.

    ``valid_tokens/stage_i`` counts contributing code assignments.
    ``utilization/stage_i`` divides the number of observed vocabulary
    entries by ``codebook_size``. ``effective_codes/stage_i`` is
    ``exp(-sum(p * log(p)))`` for empirical frequencies pooled in that
    stage: one for a single active code and N for N equally frequent codes.
    This is code-usage perplexity, independent of predictive NLL.

    ``utilization`` and ``effective_codes`` are arithmetic means over
    nonempty stages; they do not measure joint residual-code combinations.
    Empty stages report zero counts and NaN usage scores. If every stage
    is empty, the two aggregate keys are omitted.

    Per-stage occupancy cannot decrease when valid token observations are
    added without replacing existing ones. Empirical entropy also depends
    on sample size and distribution. Compare checkpoints on a fixed
    selection and mask protocol, alongside stage token counts and
    reconstruction errors. Code usage alone does not measure reconstruction
    quality.
    """

    def __init__(self, codebook_size, num_quantizers, chunk_size):
        if min(codebook_size, num_quantizers, chunk_size) <= 0:
            raise ValueError(
                "Codebook size, stages and chunk size must be positive"
            )
        self.codebook_size = codebook_size
        self.num_quantizers = num_quantizers
        self.chunk_size = chunk_size
        self.reset()

    def _sample_value(self, batch, index, output):
        indices = output["indices"].detach().cpu().long()
        if indices.ndim != 3 or indices.shape[-1] != self.num_quantizers:
            raise ValueError(
                "indices must have shape (token_joints, chunks, "
                f"{self.num_quantizers}); got {tuple(indices.shape)}"
            )
        valid = _token_validity(batch, index, indices.shape, self.chunk_size)
        if ((indices >= self.codebook_size) & valid).any():
            raise ValueError(
                "Codebook indices exceed the configured vocabulary"
            )
        return indices.masked_fill(~valid, -1).to(torch.int32)

    def compute(self, accelerator):
        owned = self._owned_keys(accelerator)
        counts = torch.zeros(
            self.num_quantizers, self.codebook_size, dtype=torch.float64
        )
        if owned:
            indices = torch.cat(
                [
                    self.results[key].reshape(-1, self.num_quantizers)
                    for key in owned
                ]
            ).long()
            offsets = torch.arange(self.num_quantizers) * self.codebook_size
            flattened = (indices + offsets)[indices >= 0]
            counts = (
                torch.bincount(flattened, minlength=counts.numel())
                .reshape(counts.shape)
                .to(torch.float64)
            )
        counts = accelerator.reduce(
            counts.to(accelerator.device), reduction="sum"
        ).cpu()
        if not accelerator.is_main_process:
            return None
        result, usages, effective_sizes = {}, [], []
        for stage, histogram in enumerate(counts):
            total = histogram.sum().item()
            result[f"valid_tokens/stage_{stage}"] = total
            utilization = effective = float("nan")
            if total:
                utilization = (histogram > 0).sum().item() / self.codebook_size
                probabilities = histogram[histogram > 0] / total
                effective = math.exp(
                    -(probabilities * probabilities.log()).sum().item()
                )
                usages.append(utilization)
                effective_sizes.append(effective)
            result[f"utilization/stage_{stage}"] = utilization
            result[f"effective_codes/stage_{stage}"] = effective
        if usages:
            result["utilization"] = sum(usages) / len(usages)
            result["effective_codes"] = sum(effective_sizes) / len(
                effective_sizes
            )
        return result


class DiscreteTokenMetric(_IndexedMetric):
    """Dataset-wide autoregressive token accuracy and predictive NLL.

    Each sample supplies ``indices`` and ``target_indices`` with shape
    (token_joints, chunks, quantizer_stages), plus ``logits`` with a
    trailing vocabulary axis. Token joints follow the tokenizer's real or
    virtual joint indexing, including any extra mobile entry.

    Frame validity in ``pred_mask`` is collapsed to fully observed chunks;
    optional ``token_pred_mask`` further selects token-joint/chunk cells.
    Targets equal to ``ignore_index`` and stages selected by
    ``forced_token_mask`` are excluded. Forced stages represent supplied
    context, such as an RTC prefix, rather than predictions to score.

    ``sampled_accuracy`` compares emitted codes with targets.
    ``top{k}_accuracy`` checks whether the target occurs among the K
    highest logits; K values exceeding the vocabulary size are omitted.
    Defaults report Top-1, Top-3 and Top-5. Top-1 is always included;
    emitted-code accuracy can differ under sampling or tied logits.
    ``cell_exact_match`` requires every stage of a fully valid
    token-joint/chunk cell to match, not a whole trajectory.

    Between resets, pool numerators and valid counts across batches and
    ranks for one dataset, after removing sample-ID repeats. Each valid
    token-stage assignment has equal weight; samples with more valid
    assignments contribute more. ``nll`` is mean unsmoothed target
    cross-entropy in nats from the supplied logits.
    ``predictive_perplexity`` is exp(pooled mean NLL).
    Stage scores use their own valid counts. Overall NLL weights stages
    by their valid counts, applying exp only after pooling.

    Policy evaluation supplies raw logits conditioned on previously
    generated or forced codes. Its NLL and perplexity score ground-truth
    targets along that rollout, rather than a teacher-forced target
    sequence. Sampling settings can change this history; temperature and
    sampling filters are not applied to the metric's probability scores.
    Validity masks select scores without removing codes from model context.

    Metrics with no contributing stages or cells report NaN. An evaluation
    with no samples yields an empty result. Global per-stage scores and
    per-token-joint (``token_joint_i``) and per-chunk sampled accuracy are
    included. ``breakdowns`` additionally splits each positional accuracy
    by stage.
    Retained sample records contain only sums and counts, without logits
    or graphs.
    """

    def __init__(
        self,
        chunk_size,
        num_quantizers,
        codebook_size,
        top_k=(1, 3, 5),
        ignore_index=-100,
        breakdowns=False,
    ):
        if min(chunk_size, num_quantizers, codebook_size) <= 0:
            raise ValueError("Token geometry must be positive")
        if any(k <= 0 for k in top_k):
            raise ValueError("Top-K values must be positive")
        self.chunk_size = chunk_size
        self.num_quantizers = num_quantizers
        self.codebook_size = codebook_size
        self.top_k = sorted({1, *(k for k in top_k if k <= codebook_size)})
        self.ignore_index = ignore_index
        self.breakdowns = breakdowns
        self.reset()

    def reset(self):
        super().reset()
        self.names = None

    def _sample_value(self, batch, index, output):
        from torch.nn import functional as F

        target = output["target_indices"].detach().long()
        pred = output["indices"].detach()
        logits = output["logits"].detach().float()
        if (
            target.ndim != 3
            or target.shape[-1] != self.num_quantizers
            or pred.shape != target.shape
            or logits.shape != (*target.shape, self.codebook_size)
        ):
            raise ValueError(
                "Token predictions, targets and logits have incompatible "
                "geometry"
            )
        valid = (
            _token_validity(batch, index, target.shape, self.chunk_size)
            .to(target.device)
            .clone()
        )
        valid &= target != self.ignore_index
        if (((target < 0) | (target >= self.codebook_size)) & valid).any():
            raise ValueError(
                "Target token is outside the configured vocabulary"
            )
        if (((pred < 0) | (pred >= self.codebook_size)) & valid).any():
            raise ValueError(
                "Predicted token is outside the configured vocabulary"
            )
        forced = output.get("forced_token_mask")
        if forced is not None:
            if forced.shape != target.shape:
                raise ValueError("forced_token_mask must match token targets")
            valid &= ~forced.to(device=target.device, dtype=torch.bool)

        records = {}

        def add(name, values, mask):
            records[name] = (
                values.masked_fill(~mask, 0).sum(dtype=torch.float64),
                mask.sum(dtype=torch.float64),
            )

        def add_stages(name, values):
            add(name, values, valid)
            for stage in range(self.num_quantizers):
                add(
                    f"{name}/stage_{stage}",
                    values[..., stage],
                    valid[..., stage],
                )

        correct = pred == target
        add_stages("sampled_accuracy", correct)
        add("cell_exact_match", correct.all(dim=-1), valid.all(dim=-1))
        top = logits.topk(max(self.top_k), dim=-1).indices
        for k in self.top_k:
            add_stages(
                f"top{k}_accuracy", (top[..., :k] == target[..., None]).any(-1)
            )
        safe_targets = target.masked_fill(~valid, 0)
        nll = F.cross_entropy(
            logits.reshape(-1, self.codebook_size),
            safe_targets.reshape(-1),
            reduction="none",
        ).reshape(target.shape)
        add_stages("nll", nll)
        for axis, label in ((0, "token_joint"), (1, "chunk")):
            for position in range(target.shape[axis]):
                values = correct.select(axis, position)
                mask = valid.select(axis, position)
                add(f"sampled_accuracy/{label}_{position}", values, mask)
                if self.breakdowns:
                    for stage in range(self.num_quantizers):
                        add(
                            f"sampled_accuracy/{label}_{position}/stage_{stage}",
                            values[..., stage],
                            mask[..., stage],
                        )
        names = list(records)
        if self.names is None:
            self.names = names
        elif self.names != names:
            raise ValueError(
                "One dataset must have a consistent token metric layout"
            )
        return torch.stack(
            [
                torch.stack([pair[0] for pair in records.values()]),
                torch.stack([pair[1] for pair in records.values()]),
            ]
        ).cpu()

    def compute(self, accelerator):
        from accelerate.utils import gather_object

        owned = self._owned_keys(accelerator)
        schemas = [names for names in gather_object([self.names]) if names]
        if not schemas:
            return {} if accelerator.is_main_process else None
        names = schemas[0]
        if any(other != names for other in schemas):
            raise ValueError("Ranks disagree on the token metric layout")
        totals = (
            torch.stack([self.results[key] for key in owned]).sum(dim=0)
            if owned
            else torch.zeros(2, len(names), dtype=torch.float64)
        )
        totals = accelerator.reduce(
            totals.to(accelerator.device), reduction="sum"
        ).cpu()
        if not accelerator.is_main_process:
            return None
        result = {}
        for name, numerator, count in zip(
            names, totals[0], totals[1], strict=True
        ):
            value = (numerator / count).item() if count else float("nan")
            result[name] = value
            if name == "nll" or name.startswith("nll/"):
                # Extreme but finite NLL can exceed the float64 exponent
                # range. Infinity faithfully reports unbounded perplexity.
                try:
                    perplexity = math.exp(value)
                except OverflowError:
                    perplexity = float("inf")
                result[name.replace("nll", "predictive_perplexity", 1)] = (
                    perplexity
                )
        return result
