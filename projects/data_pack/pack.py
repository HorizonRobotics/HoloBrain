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

"""Pack benchmark episodes exported as NPZ into the LMDB reader format.

Each NPZ contains one episode. See the README in this directory for the
required arrays and coordinate conventions. All episodes are validated
before the destination is opened.
"""

import argparse
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np

from holobrain.dataset.lmdb.base_lmdb_dataset import (
    BaseLmdbManipulationDataPacker,
)

CAMERAS = {
    "robotwin": ("front_camera", "left_camera", "right_camera", "head_camera"),
    "robotwin_ur5_wsg": ("left_camera", "right_camera", "head_camera"),
    "libero": ("eye_in_hand", "agentview"),
}


def _episode(path, benchmark):
    with np.load(path, allow_pickle=False) as archive:
        episode = {key: archive[key] for key in archive.files}
    required = (
        {"joint_positions", "cartesian_position"}
        if benchmark.startswith("robotwin")
        else {"ee_state", "gripper_state", "action", "base_intrinsic"}
    )
    cameras = CAMERAS[benchmark]
    required.update(
        f"{kind}_{cam}"
        for cam in cameras
        for kind in ("image", "depth", "extrinsic", "intrinsic")
    )
    missing = sorted(required - episode.keys())
    if missing:
        raise ValueError(f"{path}: missing fields: {', '.join(missing)}")
    first = episode[f"image_{cameras[0]}"]
    steps = len(first)
    if not steps:
        raise ValueError(f"{path}: no frames")
    for key, value in episode.items():
        if key.startswith(("image_", "depth_")) or key in (
            "joint_positions",
            "cartesian_position",
            "ee_state",
            "gripper_state",
            "action",
            "base_intrinsic",
        ):
            if len(value) != steps:
                raise ValueError(
                    f"{path}: {key} has {len(value)} frames, expected {steps}"
                )
    for cam in cameras:
        images, depths = episode[f"image_{cam}"], episode[f"depth_{cam}"]
        if (
            images.ndim != 4
            or images.shape[-1] != 3
            or images.dtype != np.uint8
        ):
            raise ValueError(
                f"{path}: image_{cam} must be uint8 [T,H,W,3] BGR"
            )
        if depths.shape != images.shape[:3]:
            raise ValueError(f"{path}: depth_{cam} must be [T,H,W] in metres")
        if not np.isfinite(depths).all() or np.any(depths < 0):
            raise ValueError(
                f"{path}: depth_{cam} must be finite and nonnegative"
            )
        if benchmark.startswith("robotwin") and np.any(depths > 65.535):
            raise ValueError(f"{path}: depth exceeds uint16 millimetres")
        extrinsic = episode[f"extrinsic_{cam}"]
        intrinsic = episode[f"intrinsic_{cam}"]
        expected_extrinsic = (steps, 4, 4) if benchmark == "libero" else (4, 4)
        expected_intrinsic = (steps, 3, 3) if benchmark == "libero" else (3, 3)
        if (
            extrinsic.shape != expected_extrinsic
            or intrinsic.shape != expected_intrinsic
        ):
            raise ValueError(
                f"{path}: {cam} calibration must have shapes "
                f"{expected_extrinsic}, {expected_intrinsic}"
            )
    if benchmark.startswith("robotwin"):
        if episode["joint_positions"].ndim != 2:
            raise ValueError(f"{path}: joint_positions must be [T,J]")
        if episode["cartesian_position"].shape != (steps, 2, 7):
            raise ValueError(f"{path}: cartesian_position must be [T,2,7]")
    if benchmark == "libero":
        if episode["ee_state"].shape != (steps, 6):
            raise ValueError(
                f"{path}: ee_state must be [T,6] (xyz, axis angle)"
            )
        if episode["gripper_state"].shape != (steps, 2):
            raise ValueError(f"{path}: gripper_state must be [T,2]")
        if episode["action"].shape != (steps, 7):
            raise ValueError(f"{path}: action must be [T,7]")
        if episode["base_intrinsic"].shape != (steps, 4, 4):
            raise ValueError(f"{path}: base_intrinsic must be [T,4,4]")
    return episode, steps


class BenchmarkPacker(BaseLmdbManipulationDataPacker):
    """Write a set of checked episodes into one benchmark LMDB."""

    def __init__(self, episodes, output_path, benchmark):
        super().__init__(None, str(output_path))
        self.episodes = episodes
        self.benchmark = benchmark

    def _pack(self):
        try:
            for index, (path, episode, steps, task, instruction) in enumerate(
                self.episodes
            ):
                uuid = f"{task}/{path.stem}"
                self.write_index(
                    index,
                    dict(
                        uuid=uuid,
                        task_name=task,
                        num_steps=steps,
                        simulation=True,
                    ),
                )
                meta = self.meta_pack_file
                meta.write(
                    f"{uuid}/camera_names", list(CAMERAS[self.benchmark])
                )
                meta.write(f"{uuid}/instructions", instruction)
                meta.write(f"{uuid}/meta_data", {"instruction": instruction})
                meta.write(
                    f"{uuid}/extrinsic",
                    {
                        cam: episode[f"extrinsic_{cam}"]
                        for cam in CAMERAS[self.benchmark]
                    },
                )
                meta.write(
                    f"{uuid}/intrinsic",
                    {
                        cam: episode[f"intrinsic_{cam}"]
                        for cam in CAMERAS[self.benchmark]
                    },
                )
                if self.benchmark.startswith("robotwin"):
                    meta.write(
                        f"{uuid}/observation/robot_state/joint_positions",
                        episode["joint_positions"],
                    )
                    meta.write(
                        f"{uuid}/observation/robot_state/cartesian_position",
                        episode["cartesian_position"],
                    )
                else:
                    for field in ("ee_state", "gripper_state"):
                        meta.write(
                            f"{uuid}/observation/{field}", episode[field]
                        )
                    meta.write(f"{uuid}/action", episode["action"])
                    meta.write(
                        f"{uuid}/base_intrinsic", episode["base_intrinsic"]
                    )
                for cam in CAMERAS[self.benchmark]:
                    for frame in range(steps):
                        image = episode[f"image_{cam}"][frame]
                        depth = episode[f"depth_{cam}"][frame]
                        ok, encoded = cv2.imencode(".png", image)
                        if not ok:
                            raise ValueError(
                                f"{path}: cannot encode image {cam}/{frame}"
                            )
                        self.image_pack_file.write(
                            f"{uuid}/{cam}/{frame}", encoded.tobytes()
                        )
                        if self.benchmark.startswith("robotwin"):
                            depth = np.rint(depth * 1000).astype(np.uint16)
                            ok, encoded = cv2.imencode(".png", depth)
                            if not ok:
                                raise ValueError(
                                    f"Depth encoding failed: {cam}/{frame}"
                                )
                            depth = encoded.tobytes()
                        else:
                            depth = depth.astype(np.float32)[..., None]
                        self.depth_pack_file.write(
                            f"{uuid}/{cam}/{frame}", depth
                        )
        finally:
            self.close()


def pack(benchmark, input_dir, output_dir, *, task=None, instruction=None):
    """Check episodes and reject existing output directories."""
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    paths = sorted(input_dir.glob("*.npz"))
    if not paths:
        raise ValueError(f"No NPZ episodes in {input_dir}")
    if benchmark not in CAMERAS:
        raise ValueError(f"Unknown benchmark: {benchmark}")
    if output_dir.exists():
        raise FileExistsError(f"Destination already exists: {output_dir}")
    if not task or not instruction:
        raise ValueError("--task and --instruction are required")
    episodes = [
        (path, *_episode(path, benchmark), task, instruction) for path in paths
    ]
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{output_dir.name}-", dir=output_dir.parent
    ) as staging:
        BenchmarkPacker(episodes, Path(staging) / "lmdb", benchmark)()
        if output_dir.exists():
            raise FileExistsError(f"Destination already exists: {output_dir}")
        os.replace(Path(staging) / "lmdb", output_dir)
    return output_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=CAMERAS)
    parser.add_argument(
        "--input", required=True, help="Directory of episode NPZ files"
    )
    parser.add_argument(
        "--output", required=True, help="LMDB output directory"
    )
    parser.add_argument("--task", required=True, help="Benchmark task name")
    parser.add_argument(
        "--instruction", required=True, help="Task instruction"
    )
    args = parser.parse_args()
    pack(
        args.benchmark,
        args.input,
        args.output,
        task=args.task,
        instruction=args.instruction,
    )
