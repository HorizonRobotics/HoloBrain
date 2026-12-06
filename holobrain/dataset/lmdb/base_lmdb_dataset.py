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

import bisect
import logging
import os
from collections import deque
from typing import Callable, ClassVar, List, Optional, Tuple, Union

import numpy as np
from pydantic import AliasChoices, BaseModel, ConfigDict, Field
from torch.utils.data import Dataset

from holobrain.dataset.lmdb.lmdb_wrapper import Lmdb
from holobrain.distributed.utils import get_dist_info
from holobrain.utils.build import build
from holobrain.utils.misc import as_sequence

logger = logging.getLogger(__name__)


MAX_VIRTUAL_MEM = 1024**3 * 64  # 64 TB


def get_virtual_mem():
    with open(f"/proc/{os.getpid()}/statm", "r") as f:
        statm = f.read().split()
    return int(statm[0]) * 4


class BaseIndexData(BaseModel):
    """Base data structure for indexing simulation or task-related information."""  # noqa: E501

    uuid: str
    episode_md5: Optional[str] = None
    num_steps: int
    task_name: str = Field(
        validation_alias=AliasChoices("task_name", "task"), default=None
    )
    user: Optional[str] = None
    embodiment: Optional[str] = None
    date: Optional[str] = None
    simulation: bool = False
    error: bool = False

    model_config = ConfigDict(extra="allow")


StepLabel = Union[str, List[Union[str, Tuple[str, ...], dict]]]


class StepLevelLabels(BaseModel):
    """Base data structure for step level labels, such as subtask and skill.

    The data is a list of (end_step, label) tuples, where:

    - end_step: The last step index covered by this label segment (inclusive)
    - label: A text label, a list of interchangeable text variants, or a list
      of structured items such as (question, answer) pairs

    Data Structure Examples:
        [(100, "Grasp the red block."), (200, "Place the red block.")]
        [(100, ["Grasp the red block.", "Pick up the red block."])]
        [(100, "Pick"), (200, "Place")]
        [(100, [(q1, a1), (q2, a2)]), (200, [(q3, a3)])]
    """

    data: List[Tuple[int, StepLabel]]
    BLANK_VALUES: ClassVar[frozenset[str]] = frozenset(
        ["none", "null", "None", ""]
    )

    def get_step_label(
        self, step_index: int
    ) -> Optional[Tuple[StepLabel, int]]:
        """Look up the label segment covering ``step_index``.

        Args:
            step_index: The step index to query.

        Returns:
            A (label, end_index) tuple, or None if no segment covers the step
            or the label is blank. Blank filtering only applies to text
            entries; structured items are passed through untouched.
        """
        end_steps = [end_step for end_step, _ in self.data]
        idx = bisect.bisect_left(end_steps, step_index)
        if idx >= len(self.data):
            return None
        end_index = self.data[idx][0]
        label = self.data[idx][1]
        if isinstance(label, str):
            if label in self.BLANK_VALUES:
                return None
            return label, end_index

        label = [
            item
            for item in label
            if not (isinstance(item, str) and item in self.BLANK_VALUES)
        ]
        if len(label) == 0:
            return None
        return label, end_index


class LmdbLabelReader:
    """A reader for label data stored in LMDB format.

    This class provides efficient read-only access to task level, episode level
    and step level label data stored across multiple LMDB databases. Labels are
    addressed by a ``{prefix}/{key}`` pair, where the prefix identifies the
    task or episode and the key identifies the label kind. Databases are probed
    in order and the first hit wins, so a database listed earlier can override
    the labels of the ones after it.

    Data Structure Example:
        Key: "{task_name}/instruction" or "{uuid}/instruction"
        Value: "Pick up the pen cap and the pen with both arms."

        Key: "{uuid}/subtask"
        Value: [(100, "Grasp the red block."), (200, "Place the red block.")]

        Key: "{uuid}/question_answer"
        Value: [(100, [(q1, a1), (q2, a2)]), (200, [(q3, a3)])]

    Args:
        paths: A single path or list of paths to LMDB databases.
        encoding_mode: Character encoding for the data. Default: "utf-8".
    """

    def __init__(self, paths: List[str] | str, encoding_mode: str = "utf-8"):
        if not isinstance(paths, (list, tuple)):
            paths = [paths]
        self.paths = paths
        self.encoding_mode = encoding_mode
        self.initialized = False

    def init_lmdb(self):
        if self.initialized:
            return
        self.lmdbs = [
            Lmdb(
                uri=path,
                writable=False,
                encoding_mode=self.encoding_mode,
            )
            for path in self.paths
        ]
        self.initialized = True

    def get(
        self, prefix: str, key: str, step_index: Optional[int] = None
    ) -> dict:
        """Retrieve the label stored under ``{prefix}/{key}``.

        Three retrieval modes:

        1. Task level label: `prefix` = task_name, `step_index` = None
        2. Episode level label: `prefix` = uuid, `step_index` = None
        3. Step level label: `prefix` = uuid, `step_index` = step index

        Args:
            prefix: task_name (mode 1) or episode uuid (modes 2-3).
            key: The label kind, e.g. "instruction", "subtask".
            step_index: Step index for step level retrieval (mode 3 only). When
                given, the stored value is interpreted as `StepLevelLabels` and
                only the segment covering this step is returned.

        Returns:
            A dict holding the label under `key`, which is None when the label
            is missing or blank. In mode 3 it also holds the last step covered
            by the matched segment (inclusive) under `{key}_end_index`.
        """
        if not self.initialized:
            self.init_lmdb()

        data = None
        for lmdb in self.lmdbs:
            data = lmdb[f"{prefix}/{key}"]
            if data is not None:
                break

        if step_index is None:
            return {key: data}

        end_index = None
        if data is not None:
            data_info = StepLevelLabels(data=data).get_step_label(step_index)
            if data_info is None:
                data = None
            else:
                data, end_index = data_info
        return {key: data, f"{key}_end_index": end_index}


class BaseLmdbManipulationDataset(Dataset):
    """A dataset class for manipulation tasks stored in LMDB format.

    The dataset is structured into four fundamental components:
    `index`, `meta`, `depth`, and `image`.

    .. note::

        **index** and **meta** are organized by episode as the basic unit.

        **depth** and **image** are stored by step as the basic unit.

    An example:

    .. code-block:: text

        - index:
            - `episode_id`: `BaseIndexData`.
        - meta:
            - `{uuid}/meta_data`: General metadata about the task.
            - `{uuid}/camera_names`: List of camera names used in the task.
            - `{uuid}/observation/joint_positions`: [num_steps * num_joint]
        - image:
            - `{uuid}/{cam_name}/{step_idx}`: image_buffer
        - depth:
            - `{uuid}/{cam_name}/{step_idx}`: depth_buffer

    Args:
        paths (Union[str, List[str]]): Path(s) to the LMDB database(s). Can be
            a single path or a list of paths.
        transforms (Optional[List[Callable]]): A function/transform to apply to
            the data samples. Can also be a sequence of transforms.
            Default: None.
        interval (Optional[int]): Interval between steps to sample.
            Default: None
        load_image (bool): Whether to load image data. Default: True.
        load_depth (bool): Whether to load depth data. Default: True.
        task_names (Optional[Union[str, List[str]]]): List of task names to
            filter by. Default: None.
        num_episode_per_task (Optional[int]): Maximum num of episodes per task.
            Default: None.
        lazy_init (bool): If True, initialization is deferred until first
            access. Default: False.
        encoding_mode (str): Encoding mode of keys from LMDB.
            Default: "utf-8".
        lru_queue_length (Optional[int]): The length of the queue that tracks
            recently accessed LMDB indexes. This queue is used to close the
            least recently accessed LMDB to prevent virtual memory from
            exceeding the limit. Default: None.
        instruction_reader (Optional[LmdbLabelReader]): Reader of task, episode
            and step level labels (instruction, subtask, ...) stored in
            separate LMDBs, used to override or supplement the labels packed in
            `meta`. Default: None.
        qc_source (Optional[str]): "catalog" enables online MD5 filtering.
            Any other value disables loading and filtering. Default: None.
    """

    def __init__(
        self,
        paths: Union[str, List[str]],
        transforms: Optional[List[Callable]] = None,
        interval: Optional[int] = None,
        load_image: bool = True,
        load_depth: bool = True,
        task_names: Optional[Union[str, List[str]]] = None,
        num_episode_per_task: Optional[int] = None,
        lazy_init: bool = False,
        encoding_mode: str = "utf-8",
        dataset_name: str = "",
        reset_step: int = 10000,
        lmdb_kwargs: Optional[dict] = None,
        flag: Optional[int] = None,
        lru_queue_length: Optional[int] = None,
        instruction_reader: Optional[LmdbLabelReader] = None,
        pred_steps: Optional[int] = None,
        hist_steps: Optional[int] = None,
        qc_source: Optional[str] = None,
    ):
        if not isinstance(paths, (list, tuple)):
            paths = [paths]
        self.paths = paths
        self.transforms = [build(x) for x in as_sequence(transforms)]
        self.interval = interval
        self.load_image = load_image
        self.load_depth = load_depth
        self.task_names = task_names
        self.num_episode_per_task = num_episode_per_task
        self.encoding_mode = encoding_mode
        self.dataset_name = dataset_name
        self.reset_step = reset_step
        self.lmdb_kwargs = lmdb_kwargs if lmdb_kwargs is not None else {}
        self.flag = flag
        self.lru_queue_length = lru_queue_length
        self.instruction_reader = instruction_reader
        self.pred_steps = pred_steps
        self.hist_steps = hist_steps
        self.qc_source = qc_source
        if qc_source == "catalog":
            raise ValueError("Catalog QC is unavailable in the public release")
        self.invalid_md5s = frozenset()
        self.initialized = False
        if not lazy_init:
            self._init_lmdb()

    def _check_valid(self, index_data):
        if index_data.error:
            return False
        if index_data.episode_md5 in self.invalid_md5s:
            return False
        if (self.task_names is not None) and (
            index_data.task_name not in self.task_names
        ):
            return False
        return True

    def _get_task_name(self, index_data):
        return str(index_data.task_name)

    def _init_lmdb(self):
        if self.initialized:
            return
        if self.instruction_reader is not None:
            self.instruction_reader.init_lmdb()
        self.meta_lmdbs = [None for path in self.paths]
        self.img_lmdbs = [None for path in self.paths]
        self.depth_lmdbs = [None for path in self.paths]
        self.read_times = [0 for _ in self.paths]
        if self.lru_queue_length is not None:
            self.lru_queue = deque()
        self.idx_lmdbs = [
            Lmdb(
                uri=os.path.join(path, "index"),
                writable=False,
                encoding_mode=self.encoding_mode,
            )
            for path in self.paths
        ]

        lmdb_indices = []
        episode_indices = []
        num_steps = []
        task_names = []
        task_statistics = {
            "num_episode": {},
            "num_steps": {},
        }
        current_num_episode = 0
        qc_invalid_matched = 0
        for i, idx_lmdb in enumerate(self.idx_lmdbs):
            for episode_idx in idx_lmdb.keys():
                if episode_idx == "__len__":
                    continue
                data = BaseIndexData.model_validate(idx_lmdb.get(episode_idx))
                task_name = self._get_task_name(data)
                qc_invalid_matched += data.episode_md5 in self.invalid_md5s

                if (self._check_valid(data)) and (
                    self.num_episode_per_task is None
                    or task_statistics["num_episode"].get(task_name, 0)
                    < self.num_episode_per_task
                ):
                    lmdb_indices.append(i)
                    episode_indices.append(episode_idx)
                    num_steps.append(data.num_steps)
                    task_names.append(task_name)
                    current_num_episode += 1

                    if task_name not in task_statistics["num_episode"]:
                        task_statistics["num_episode"][task_name] = 0
                        task_statistics["num_steps"][task_name] = 0
                    task_statistics["num_episode"][task_name] += 1
                    task_statistics["num_steps"][task_name] += data.num_steps

        (task_names, lmdb_indices, episode_indices, num_steps) = map(
            list,
            zip(
                *sorted(
                    zip(
                        task_names,
                        lmdb_indices,
                        episode_indices,
                        num_steps,
                        strict=True,
                    ),
                    key=lambda x: x[0],
                ),
                strict=True,
            ),
        )

        self.lmdb_indices = lmdb_indices
        self.episode_indices = episode_indices
        self.num_steps = np.array(num_steps)
        self.cumsum_steps = np.cumsum(num_steps)
        self.num_episode = len(num_steps)
        self.task_statistics = task_statistics
        self.initialized = True
        dist_info = get_dist_info()
        if dist_info.rank == 0:
            if self.qc_source == "catalog":
                logger.info(
                    "[QC] APPLIED source=%s invalid_loaded=%d "
                    "invalid_matched=%d",
                    self.qc_source,
                    len(self.invalid_md5s),
                    qc_invalid_matched,
                )
            else:
                logger.info("[QC] DISABLED qc_source=%s", self.qc_source)
            logger.info(
                f"{self.dataset_name} dataset length: {self.__len__()}, "
                f"number of episode: {self.num_episode}, "
                f"task_statistics: {self.task_statistics}"
            )

    def __len__(self):
        if not self.initialized:
            self._init_lmdb()
        if len(self.cumsum_steps) == 0:
            return 0
        if self.interval is None:
            return self.cumsum_steps[-1]
        else:
            return self.cumsum_steps[-1] // self.interval

    def _mem_manager(self, lmdb_index):
        self.read_times[lmdb_index] += 1
        if self.lru_queue_length is not None:
            while self.lru_queue_length <= len(self.lru_queue):
                earliest_index = self.lru_queue.pop()
                self.read_times[earliest_index] -= 1
            self.lru_queue.append(lmdb_index)

        for lmdb_index_to_close in np.argsort(self.read_times):
            if get_virtual_mem() < MAX_VIRTUAL_MEM:
                break
            if (
                self.load_image
                and self.img_lmdbs[lmdb_index_to_close] is not None
            ):
                self.img_lmdbs[lmdb_index_to_close].close()
            if (
                self.load_depth
                and self.depth_lmdbs[lmdb_index_to_close] is not None
            ):
                self.depth_lmdbs[lmdb_index_to_close].close()

    def _get_indices(self, index):
        if not self.initialized:
            self._init_lmdb()

        if self.interval is not None:
            index *= self.interval
        episode_index = np.searchsorted(self.cumsum_steps, index, side="right")
        lmdb_index = self.lmdb_indices[episode_index]
        if episode_index == 0:
            step_index = index
        else:
            step_index = index - self.cumsum_steps[episode_index - 1]
        episode_index = self.episode_indices[episode_index]

        self._mem_manager(lmdb_index)
        if self.meta_lmdbs[lmdb_index] is None:
            self.meta_lmdbs[lmdb_index] = Lmdb(
                uri=os.path.join(self.paths[lmdb_index], "meta"),
                writable=False,
                encoding_mode=self.encoding_mode,
                reset_step=-1,
                **self.lmdb_kwargs,
            )
            if self.load_image:
                self.img_lmdbs[lmdb_index] = Lmdb(
                    uri=os.path.join(self.paths[lmdb_index], "image"),
                    writable=False,
                    encoding_mode=self.encoding_mode,
                    reset_step=self.reset_step,
                    **self.lmdb_kwargs,
                )
            if self.load_depth:
                self.depth_lmdbs[lmdb_index] = Lmdb(
                    uri=os.path.join(self.paths[lmdb_index], "depth"),
                    writable=False,
                    encoding_mode=self.encoding_mode,
                    reset_step=self.reset_step,
                    **self.lmdb_kwargs,
                )
        return lmdb_index, episode_index, step_index

    def _concat_shards(self, *shards):
        shards = [x for x in shards if x is not None]
        if len(shards) == 0:
            return None
        elif isinstance(shards[0], np.ndarray):
            return np.concatenate(shards, axis=0)
        elif isinstance(shards[0], list):
            results = []
            for x in shards:
                results.extend(x)
        elif isinstance(shards[0], dict):
            keys = set(shards[0])
            if any(set(x) != keys for x in shards[1:]):
                raise ValueError("All dict shards must contain the same keys.")
            results = {}
            for key in shards[0].keys():
                results[key] = self._concat_shards(*(x[key] for x in shards))
        return results

    def _get_step_index_in_shard(
        self, step_index, num_steps_per_shard=None, retrival_index=None
    ):
        if num_steps_per_shard is None:
            return step_index
        self._require_shard_steps()
        shard_index = step_index // num_steps_per_shard
        step_index_in_shard = step_index % num_steps_per_shard
        if (
            self.hist_steps is not None
            and step_index_in_shard < self.hist_steps - 1
            and shard_index != 0
        ):
            step_index_in_shard += num_steps_per_shard
        if retrival_index is not None:
            step_index_in_shard += retrival_index - step_index
        return step_index_in_shard

    def _require_shard_steps(self):
        if self.hist_steps is None or self.pred_steps is None:
            raise ValueError(
                "hist_steps and pred_steps must be specified when reading "
                "sharded LMDB metadata."
            )

    def _get_meta(
        self, lmdb_index, uuid, key, step_index=None, num_steps_per_shard=None
    ):
        if num_steps_per_shard is None:
            return self.meta_lmdbs[lmdb_index][f"{uuid}/{key}"]

        self._require_shard_steps()
        shard_index = step_index // num_steps_per_shard
        current_shard = self.meta_lmdbs[lmdb_index][
            f"{uuid}/{shard_index}/{key}"
        ]
        step_index_in_shard = step_index % num_steps_per_shard
        if (
            self.hist_steps is not None
            and step_index_in_shard < self.hist_steps - 1
            and shard_index != 0
        ):
            pre_shard = self.meta_lmdbs[lmdb_index][
                f"{uuid}/{shard_index - 1}/{key}"
            ]
        else:
            pre_shard = None

        if (
            self.pred_steps is not None
            and num_steps_per_shard - step_index_in_shard <= self.pred_steps
        ):
            next_shard = self.meta_lmdbs[lmdb_index][
                f"{uuid}/{shard_index + 1}/{key}"
            ]
        else:
            next_shard = None
        data = self._concat_shards(pre_shard, current_shard, next_shard)
        return data

    def get_frame_identity(self, index: int) -> tuple[str, int]:
        """Read identity from the LMDB index without decoding frame payloads.

        Args:
            index (int): Dataset index after interval and episode filtering.

        Returns:
            tuple[str, int]: Episode UUID and episode-global raw step index.
        """
        lmdb_index, episode_index, step_index = self._get_indices(index)
        info = BaseIndexData.model_validate(
            self.idx_lmdbs[lmdb_index][episode_index]
        )
        return info.uuid, int(step_index)

    def _apply_transforms(
        self, data: dict, *, step_index: int | None = None
    ) -> dict:
        """Preserve frame identity after transforms.

        Args:
            data (dict): Frame data, possibly with a shard-local step cursor.
            step_index (int | None, optional): Episode-global step to expose
                after transforms. Defaults to the step in data.

        Returns:
            dict: Transformed frame with its original UUID and raw step.
        """
        identity = (
            {}
            if getattr(self, "stream_episode_mode", None) == "singleton"
            else {key: data[key] for key in ("uuid", "step_index")}
        )
        if identity:
            identity["step_index"] = int(
                data["step_index"] if step_index is None else step_index
            )
        for transform in self.transforms:
            if transform is not None:
                data = transform(data)
        data.update(identity)
        return data

    def __getitem__(self, index):
        """Get data dict by index.

        Obtain the hierarchical indices (lmdb_index, episode_index, step_index)
        by first calling:
            lmdb_index, episode_index, step_index = self._get_indices(index)
        """
        raise NotImplementedError

    def get_episode_range(self, ep_idx: int) -> tuple[int, int]:
        end = int(self.cumsum_steps[ep_idx])
        start = int(self.cumsum_steps[ep_idx - 1]) if ep_idx > 0 else 0
        return start, end

    def visualize(self, episode_index, output_path="./vis_data"):
        raise NotImplementedError


class BaseLmdbManipulationDataPacker(object):
    def __init__(self, input_path, output_path, commit_step=500, **kwargs):
        self.input_path = input_path
        self.output_path = output_path
        self.commit_step = commit_step
        self.lmdb_kwargs = kwargs

    def _init_lmdbs(self):
        for f in ["index", "meta", "image", "depth"]:
            uri = os.path.join(self.output_path, f)
            if not os.path.exists(uri):
                os.makedirs(uri)
            setattr(
                self,
                f"{f}_pack_file",
                Lmdb(
                    uri=uri,
                    writable=True,
                    commit_step=self.commit_step,
                    **self.lmdb_kwargs,
                ),
            )

    def close(self):
        self.index_pack_file.close()
        self.meta_pack_file.close()
        self.image_pack_file.close()
        self.depth_pack_file.close()

    def write_index(self, index: Union[int, str], index_data: dict):
        self.index_pack_file.write(
            index, BaseIndexData.model_validate(index_data).model_dump()
        )

    def __call__(self):
        self._init_lmdbs()
        self._pack()

    def _pack(self):
        raise NotImplementedError
