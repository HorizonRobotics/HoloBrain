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

import numpy as np
from accelerate.logging import get_logger
from torch.utils.data.dataset import ConcatDataset, Dataset
from torch.utils.data.sampler import Sampler

from holobrain.distributed.utils import get_dist_info

logger = get_logger(__name__)

SAMPLE_INDEX_KEY = "_sample_index"


class IndexedDataset(Dataset):
    """Tags every item with the dataset index it came from.

    Evaluation shards are padded by repeating samples from the start of
    the dataset, so without this a metric cannot tell a repeat from a
    distinct sample that happens to look alike.
    """

    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        item = self.dataset[index]
        item[SAMPLE_INDEX_KEY] = index
        return item


class ConcatDatasetWithFlag(ConcatDataset):
    """Concatenation that serves ``flags`` from a per-dataset table."""

    def __init__(self, datasets, mode="concat_flag"):
        super().__init__(datasets)
        self.generate_flag()

    def generate_flag(self):
        flags = []
        for i, dataset in enumerate(self.datasets):
            flag = getattr(dataset, "flag", None)
            if flag is None:
                flag = i
            else:
                assert isinstance(flag, int) and flag >= len(self.datasets), (
                    "Please use a larger integer as the flag "
                    "(currently set to {x}) to avoid conflicts with the "
                    "default value, which may cause unexpected issues."
                )
            flags.append(flag)
        self._dataset_flags = np.asarray(flags)

    @property
    def flags(self):
        """Per-frame flags, read-only.

        Reads return int64 scalars or arrays. Assignment is
        unsupported: a sample's flag is decided by the dataset it
        belongs to.
        """
        return _VirtualFlagArray(self._dataset_flags, self.cumulative_sizes)


class _VirtualFlagArray:
    """Read-only int64 flag view backed by the per-dataset table.

    Supports the array reads callers use: scalar, vector and slice
    indexing, ``len``, equality against an ndarray, and conversion via
    ``np.asarray``. ``materialise`` expands to one entry per frame.
    """

    def __init__(self, dataset_flags, cumulative_sizes):
        self._dataset_flags = dataset_flags
        # Start offset of every dataset followed by the total length:
        # the table form ``searchsorted(..., side="right") - 1`` indexes.
        # ``cumulative_sizes`` holds end offsets, so the 0 is prepended.
        self._offsets = np.concatenate(([0], np.asarray(cumulative_sizes)))

    def _lookup(self, indices):
        positions = np.searchsorted(self._offsets, indices, side="right") - 1
        return self._dataset_flags[positions]

    def __len__(self):
        return int(self._offsets[-1])

    def __getitem__(self, index):
        if isinstance(index, slice):
            stop = len(self) if index.stop is None else index.stop
            start = 0 if index.start is None else index.start
            if start < 0:
                start += len(self)
            if stop < 0:
                stop += len(self)
            step = 1 if index.step is None else index.step
            return self._lookup(np.arange(start, stop, step))
        scalar = np.asarray(index)
        if scalar.ndim == 0:
            if int(scalar) < 0:
                scalar = scalar + len(self)
            return self._lookup(scalar)[()]
        scalar = np.where(scalar < 0, scalar + len(self), scalar)
        return self._lookup(scalar)

    def __eq__(self, other):
        if isinstance(other, _VirtualFlagArray):
            other = other.materialise()
        if isinstance(other, np.ndarray):
            return self.materialise() == other
        return NotImplemented

    def __array__(self, dtype=None, copy=None):
        arr = self.materialise()
        return arr.astype(dtype) if dtype is not None else arr

    def materialise(self):
        """Expand the table back into one entry per frame."""
        return np.repeat(
            np.asarray(self._dataset_flags, dtype=np.int64),
            np.diff(self._offsets),
        )


class DistributedBatchFlagSampler(Sampler[list[int]]):
    def __init__(
        self,
        data_source,
        batch_size,
        drop_last=False,
        seed=0,
        dataset_sample_weights=None,
        dataset_batch_sizes=None,
    ):
        dist_info = get_dist_info()
        self.rank = dist_info.rank

        self.data_source = data_source
        self.batch_size = batch_size
        self.drop_last = drop_last
        self.flags = data_source.flags
        assert len(self.flags) == len(self.data_source)
        self.groups_length = {}
        dataset_flags = []
        for i, dataset in enumerate(self.data_source.datasets):
            flag = getattr(dataset, "flag", None)
            if flag is None:
                flag = i
            dataset_flags.append(flag)
            self.groups_length[flag] = self.groups_length.get(flag, 0) + len(
                dataset
            )
        unique_flags = np.unique(dataset_flags)
        self.seed = seed + self.rank
        self.dataset_batch_sizes = self._resolve_dataset_batch_sizes(
            dataset_batch_sizes, unique_flags
        )
        logger.info(
            f"dataset length: {len(self.data_source)}, "
            f"number of batches: {self.__len__()}, "
            f"dataset flags: {unique_flags}, "
            f"per-flag batch sizes: {self.dataset_batch_sizes} "
            f"(default {self.batch_size})",
            main_process_only=True,
        )
        self._epoch = 0
        if dataset_sample_weights is not None:
            assert len(dataset_sample_weights) == len(
                self.data_source.datasets
            )
            for i, dataset in enumerate(self.data_source.datasets):
                if len(dataset) == 0:
                    dataset_sample_weights[i] = 0
                    logger.warning(
                        "Dataset %s has 0 samples, forcing sample weight to 0.",  # noqa: E501
                        getattr(dataset, "dataset_name", "unnamed"),
                        main_process_only=True,
                    )
            sum_weights = sum(dataset_sample_weights)
            dataset_sample_weights = [
                x / sum_weights for x in dataset_sample_weights
            ]
        sample_ratio_width = len("sample_ratio")
        frame_ratio_width = len("frame_ratio")
        length_width = len("length")
        log_info = (
            "\ndataset sample weights: "
            f"\n{'datasetname': >32}: sample_ratio [frame_ratio] [length]"
        )
        for i, dataset in enumerate(self.data_source.datasets):
            frame_ratio = f"{len(dataset) / len(self.flags) * 100:.2f}%"
            if dataset_sample_weights is not None:
                sample_ratio = f"{dataset_sample_weights[i] * 100:.2f}%"
            else:
                sample_ratio = frame_ratio

            log_info += (
                f"\n├-{getattr(dataset, 'dataset_name', 'unnamed'):->30}"
                f": {sample_ratio:>{sample_ratio_width}}"
                f" [{frame_ratio:>{frame_ratio_width}}]"
                f" [{len(dataset):>{length_width}}]"
            )
        log_info += (
            f"\n└-{'total':->30}: {f'{100:.2f}%':>{sample_ratio_width}}"
            f" [{f'{100:.2f}%':>{frame_ratio_width}}]"
            f" [{len(self.flags):>{length_width}}]"
        )
        logger.info(log_info, main_process_only=True)
        self.dataset_sample_weights = dataset_sample_weights
        self.reset()

    def reset(self):
        self._epoch += 1
        self.num_batches = 0
        self.batches = {}

    def _resolve_dataset_batch_sizes(self, dataset_batch_sizes, unique_flags):
        if not dataset_batch_sizes:
            return {}
        known_flags = {int(flag) for flag in unique_flags}
        resolved = {}
        for flag, batch_size in dataset_batch_sizes.items():
            flag = int(flag)
            if flag not in known_flags:
                logger.warning(
                    "dataset_batch_sizes has no matching dataset for flag "
                    "%s, so it has no effect. Known flags: %s",
                    flag,
                    sorted(known_flags),
                    main_process_only=True,
                )
                continue
            if int(batch_size) != batch_size or int(batch_size) <= 0:
                raise ValueError(
                    "dataset_batch_sizes must be positive whole numbers, got "
                    f"{batch_size!r} for flag {flag}."
                )
            resolved[flag] = int(batch_size)
            if self.drop_last and self.groups_length[flag] < batch_size:
                logger.warning(
                    "Flag %s holds %s samples but asks for batches of %s, "
                    "so with drop_last it contributes no batch at all.",
                    flag,
                    self.groups_length[flag],
                    int(batch_size),
                    main_process_only=True,
                )
        return resolved

    def _batch_size_of(self, flag):
        return self.dataset_batch_sizes.get(int(flag), self.batch_size)

    def set_epoch(self, epoch):
        self._epoch = epoch

    def _indices_generator(self):
        if self.dataset_sample_weights is None:
            n = len(self.data_source)
            generator = np.random.default_rng(seed=self.seed + self._epoch)
            yield from generator.permutation(n)
        else:
            lengths = [len(dataset) for dataset in self.data_source.datasets]
            num_dataset = len(lengths)
            prefix_length = np.cumsum([0] + lengths)

            def make_queue(i):
                """Yield one dataset's indices, reshuffled on exhaustion.

                Building the returned generator is free; the permutation
                exists from the first ``next()`` until it is exhausted.
                """
                dataset_epoch = 0
                while True:
                    seed = self.seed * num_dataset + dataset_epoch + i
                    yield from (
                        np.random.default_rng(seed).permutation(lengths[i])
                        + prefix_length[i]
                    )
                    dataset_epoch += 1

            dataset_indices_queues = [
                make_queue(i) for i in range(num_dataset)
            ]
            dataset_rng = np.random.default_rng(seed=self.seed)
            while True:
                d_idx = dataset_rng.choice(
                    num_dataset,
                    p=self.dataset_sample_weights,
                )
                yield next(dataset_indices_queues[d_idx])

    def __iter__(self):
        generator = self._indices_generator()
        # Bound locally: this loop runs once per frame, hundreds of
        # millions of them on the full mix. A numpy flag hashes like the
        # int it equals, so the raw value indexes the table directly.
        batch_sizes = self.dataset_batch_sizes
        default_batch_size = self.batch_size
        while True:
            try:
                i = next(generator).item()
            except StopIteration:
                if self.drop_last:
                    self.reset()
                    return
                flags = list(self.batches.keys())
                for flag in flags:
                    batch = self.batches.pop(flag)
                    if len(batch) == 0:
                        continue
                    batch_size = self._batch_size_of(flag)
                    while len(batch) < batch_size:
                        batch.extend(batch)
                    self.num_batches += 1
                    yield batch[:batch_size]
                self.reset()
                return

            flag = self.flags[i]
            if flag not in self.batches:
                self.batches[flag] = []
            self.batches[flag].append(i)

            if len(self.batches[flag]) == batch_sizes.get(
                flag, default_batch_size
            ):
                output = self.batches[flag]
                self.batches[flag] = []
                self.num_batches += 1
                yield output

    def __len__(self):
        ret = 0
        for flag, group_len in self.groups_length.items():
            batch_size = self._batch_size_of(flag)
            if self.drop_last:
                ret += group_len // batch_size
            else:
                ret += (group_len + batch_size - 1) // batch_size
        return ret


class DistributedMixedBatchFlagSampler(Sampler[list[int]]):
    def __init__(
        self,
        data_source,
        batch_size,
        *,
        dataset_batch_ratios: dict[str, float],
        drop_last=True,
        seed=0,
    ):
        dist_info = get_dist_info()
        self.rank = dist_info.rank

        self.data_source = data_source
        self.batch_size = batch_size
        self.drop_last = drop_last
        self.seed = seed + self.rank
        self._epoch = 0
        self.dataset_names = [
            getattr(dataset, "dataset_name", f"dataset_{i}")
            for i, dataset in enumerate(self.data_source.datasets)
        ]
        self.dataset_offsets = np.cumsum(
            [0] + [len(dataset) for dataset in self.data_source.datasets]
        )
        self.dataset_batch_sizes = self._compute_dataset_batch_sizes(
            dataset_batch_ratios
        )
        logger.info(
            f"dataset length: {len(self.data_source)}, "
            f"number of mixed batches: {self.__len__()}, "
            f"dataset batch sizes: {self.dataset_batch_sizes}"
        )

    def _compute_dataset_batch_sizes(
        self, dataset_batch_ratios: dict[str, float]
    ) -> dict[int, int]:
        unknown_names = set(dataset_batch_ratios) - set(self.dataset_names)
        if unknown_names:
            raise ValueError(
                "Unknown dataset names in dataset_batch_ratios: "
                f"{sorted(unknown_names)}. Available datasets: "
                f"{self.dataset_names}"
            )

        dataset_indices = []
        weights = []
        for dataset_idx, dataset_name in enumerate(self.dataset_names):
            weight = dataset_batch_ratios.get(dataset_name, 0)
            if weight <= 0:
                continue
            dataset_indices.append(dataset_idx)
            weights.append(weight)
        if not weights:
            raise ValueError("dataset_batch_ratios has no positive weights.")

        weights = np.asarray(weights, dtype=np.float64)
        weights = weights / weights.sum()
        raw_sizes = weights * self.batch_size
        sizes = np.floor(raw_sizes).astype(np.int64)

        remainder = self.batch_size - int(sizes.sum())
        fractional_order = np.argsort(-(raw_sizes - sizes))
        for idx in fractional_order[:remainder]:
            sizes[idx] += 1

        batch_sizes = {}
        for idx, size in enumerate(sizes):
            if size > 0:
                batch_sizes[dataset_indices[idx]] = int(size)
        return batch_sizes

    def set_epoch(self, epoch):
        self._epoch = epoch

    def _dataset_permutation(self, dataset_idx: int) -> np.ndarray:
        length = len(self.data_source.datasets[dataset_idx])
        rng = np.random.default_rng(
            self.seed + self._epoch * 100_000 + dataset_idx
        )
        return rng.permutation(length) + self.dataset_offsets[dataset_idx]

    def __iter__(self):
        dataset_permutations = {
            dataset_idx: self._dataset_permutation(dataset_idx)
            for dataset_idx in self.dataset_batch_sizes
        }
        cursors = {dataset_idx: 0 for dataset_idx in self.dataset_batch_sizes}
        batch_rng = np.random.default_rng(self.seed + self._epoch)

        for _ in range(len(self)):
            batch = []
            for (
                dataset_idx,
                per_batch_count,
            ) in self.dataset_batch_sizes.items():
                start = cursors[dataset_idx]
                end = start + per_batch_count
                batch.extend(dataset_permutations[dataset_idx][start:end])
                cursors[dataset_idx] = end
            batch = [int(idx) for idx in batch]
            batch_rng.shuffle(batch)
            yield batch
        self._epoch += 1

    def __len__(self):
        num_batches = []
        for dataset_idx, per_batch_count in self.dataset_batch_sizes.items():
            dataset_len = len(self.data_source.datasets[dataset_idx])
            if self.drop_last:
                num_batches.append(dataset_len // per_batch_count)
            else:
                num_batches.append(
                    (dataset_len + per_batch_count - 1) // per_batch_count
                )
        return min(num_batches)
