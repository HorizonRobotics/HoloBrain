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

"""Check public recipe resolution and LMDB compatibility end to end."""

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "projects/v0.5"
DATA_PACK = ROOT / "projects/data_pack"
CONFIGS = PROJECT / "configs"


@pytest.fixture
def public_modules(monkeypatch):
    monkeypatch.syspath_prepend(str(DATA_PACK))
    monkeypatch.syspath_prepend(str(PROJECT))
    monkeypatch.syspath_prepend(str(CONFIGS))
    for name in ("dataset_specs", "data_configs", "dataset_factory"):
        sys.modules.pop(name, None)
    yield importlib.import_module("pack")
    for name in ("dataset_specs", "data_configs", "dataset_factory"):
        sys.modules.pop(name, None)


@pytest.mark.parametrize(
    "benchmark", ["robotwin", "robotwin_ur5_wsg", "libero"]
)
def test_pack_and_read_benchmark(public_modules, tmp_path, benchmark):
    from holobrain.dataset.libero.libero_lmdb_dataset import LiberoLmdbDataset
    from holobrain.dataset.robotwin.robotwin_lmdb_dataset import (
        RoboTwinLmdbDataset,
    )

    inputs = tmp_path / "inputs"
    inputs.mkdir()
    steps = 2
    payload = {}
    for cam in public_modules.CAMERAS[benchmark]:
        payload[f"image_{cam}"] = np.full((steps, 8, 8, 3), 128, np.uint8)
        payload[f"depth_{cam}"] = np.full((steps, 8, 8), 0.6, np.float32)
        payload[f"extrinsic_{cam}"] = (
            np.broadcast_to(np.eye(4), (steps, 4, 4)).copy()
            if benchmark == "libero"
            else np.eye(4)
        )
        payload[f"intrinsic_{cam}"] = (
            np.broadcast_to(np.eye(3), (steps, 3, 3)).copy()
            if benchmark == "libero"
            else np.eye(3)
        )
    if benchmark.startswith("robotwin"):
        payload["joint_positions"] = np.zeros((steps, 14), np.float32)
        payload["cartesian_position"] = np.zeros((steps, 2, 7), np.float32)
    else:
        payload["ee_state"] = np.zeros((steps, 6), np.float32)
        payload["gripper_state"] = np.zeros((steps, 2), np.float32)
        payload["action"] = np.zeros((steps, 7), np.float32)
        payload["base_intrinsic"] = np.broadcast_to(
            np.eye(4), (steps, 4, 4)
        ).copy()
    np.savez(inputs / "episode.npz", **payload)
    output = tmp_path / "lmdb"
    public_modules.pack(
        benchmark, inputs, output, task="demo", instruction="Move it."
    )
    from holobrain.dataset.lmdb.lmdb_wrapper import Lmdb

    uuid = "demo/episode"
    stores = {
        name: Lmdb(str(output / name), writable=False)
        for name in ("index", "meta", "image", "depth")
    }
    try:
        episode = stores["index"][0]
        assert episode["uuid"] == uuid
        assert episode["task_name"] == "demo"
        assert episode["num_steps"] == steps
        assert episode["simulation"] is True
        assert stores["meta"][f"{uuid}/camera_names"] == list(
            public_modules.CAMERAS[benchmark]
        )
        assert stores["meta"][f"{uuid}/instructions"] == "Move it."
        assert stores["meta"][f"{uuid}/meta_data"] == {
            "instruction": "Move it."
        }
        cam = public_modules.CAMERAS[benchmark][0]
        np.testing.assert_array_equal(
            stores["meta"][f"{uuid}/extrinsic"][cam],
            payload[f"extrinsic_{cam}"],
        )
        np.testing.assert_array_equal(
            stores["meta"][f"{uuid}/intrinsic"][cam],
            payload[f"intrinsic_{cam}"],
        )
        image = stores["image"][f"{uuid}/{cam}/0"]
        assert isinstance(image, bytes) and image.startswith(b"\x89PNG")
        depth = stores["depth"][f"{uuid}/{cam}/0"]
        if benchmark.startswith("robotwin"):
            assert isinstance(depth, bytes) and depth.startswith(b"\x89PNG")
            np.testing.assert_array_equal(
                stores["meta"][
                    f"{uuid}/observation/robot_state/joint_positions"
                ],
                payload["joint_positions"],
            )
            np.testing.assert_array_equal(
                stores["meta"][
                    f"{uuid}/observation/robot_state/cartesian_position"
                ],
                payload["cartesian_position"],
            )
        else:
            assert depth.dtype == np.float32
            assert depth.shape == (8, 8, 1)
            np.testing.assert_allclose(depth, 0.6)
            for key in ("ee_state", "gripper_state"):
                np.testing.assert_array_equal(
                    stores["meta"][f"{uuid}/observation/{key}"],
                    payload[key],
                )
            for key in ("action", "base_intrinsic"):
                np.testing.assert_array_equal(
                    stores["meta"][f"{uuid}/{key}"], payload[key]
                )
    finally:
        for store in stores.values():
            store.close()

    reader = (
        RoboTwinLmdbDataset
        if benchmark.startswith("robotwin")
        else LiberoLmdbDataset
    )
    dataset = reader(paths=str(output), load_image=True, load_depth=True)
    assert len(dataset) == steps
    sample = dataset[0]
    assert sample["text"] == "Move it."
    assert sample["imgs"].shape == (
        len(public_modules.CAMERAS[benchmark]),
        8,
        8,
        3,
    )
    np.testing.assert_allclose(sample["depths"], 0.6, atol=0.001)
    with pytest.raises(FileExistsError):
        public_modules.pack(
            benchmark, inputs, output, task="demo", instruction="Move it."
        )


def test_recipes_and_dataset_registration(
    public_modules, tmp_path, monkeypatch
):
    from holobrain.utils.holobrain_utils import resolve_config

    monkeypatch.setenv("HOLOBRAIN_DATA_BASE", str(tmp_path))
    specs = importlib.import_module("dataset_specs")
    assert {x["dataset_name"] for x in specs.training_datasets} == {
        "robotwin2_0",
        "robotwin2_0_ur5_wsg",
        "libero_goal",
        "libero_object",
        "libero_spatial",
        "libero_10",
    }
    for name, expected in (
        ("config_holobrain_common", "holobrain-0.5-continuous"),
        ("config_holobrain_discrete_common", "holobrain-0.5-discrete"),
        ("config_action_tokenizer", "holobrain-0.5-tokenizer"),
    ):
        config_module = importlib.import_module(name)
        cfg = resolve_config(config_module)
        assert cfg["model_version"] == expected
        assert cfg["dataset_specs"] == "dataset_specs"
        assert not any(
            name in cfg
            for name in (
                "episode_stream_sampler",
                "slot_stream_sampler",
                "grounding_loss_weight",
                "qa_max_images",
            )
        )
        assert (
            not cfg.get("checkpoint") or "huggingface.co" in cfg["checkpoint"]
        )
    discrete = importlib.import_module("config_holobrain_discrete_common")
    cfg = resolve_config(discrete)
    tokenizer = discrete._tokenizer_cfg_from_module(
        cfg["tokenizer_config_name"], cfg["tokenizer_model_version"]
    )
    discrete._check_token_grid(cfg, tokenizer)
    assert tokenizer.base_cfg.use_mask_token
    assert tokenizer.base_cfg.robot_encoder is not None
    assert cfg["mtp_num_future_chunks"] == 2
    assert cfg["mtp_head_mode"] == "shared_output"
    assert cfg["token_corrupt_ratio"] == [0.2, 0.5, 0.7]
    assert cfg["joint_noise_corrupt_prob"] == 0.0
    assert cfg["joint_relative_range"] == 60
    assert cfg["action_feature_layer_indices"] == (0, 1, 2, 3, 4)
    assert cfg["num_vlm_layers"] is None
    assert cfg["checkpoint"] == (
        "https://huggingface.co/HorizonRobotics/"
        "HoloBrain-v0.5-Discrete/resolve/main/model.safetensors"
    )
    assert cfg["tokenizer_checkpoint"] == (
        "https://huggingface.co/HorizonRobotics/"
        "HoloBrain-v0.5-Discrete/resolve/main/tokenizer/model.safetensors"
    )
    assert (
        resolve_config(discrete, pretrain=True)["tokenizer_checkpoint"]
        == cfg["tokenizer_checkpoint"]
    )
    assert resolve_config(discrete, pretrain=True)["checkpoint"] is None
    assert (
        resolve_config(discrete, kwargs={"checkpoint": None})["checkpoint"]
        is None
    )
    assert cfg["with_reference_imgs"]
    tokenizer_cfg = resolve_config(
        importlib.import_module("config_action_tokenizer")
    )
    assert tokenizer_cfg["checkpoint"] == cfg["tokenizer_checkpoint"]
    assert tokenizer_cfg["use_causal_head"]
    assert tokenizer_cfg["use_mask_token"]
    assert tokenizer_cfg["joint_relative_range"] == 60


def test_depth_visualization_preserves_color_and_mask():
    from holobrain.data_visualize.visualizer import HolobrainVideoVisualizer

    depth = np.array([[[0.0, 0.01, 0.6, 1.2, 5.0]]], np.float32)
    rendered = HolobrainVideoVisualizer.depth_visualize(depth)
    assert rendered.shape == (1, 1, 5, 3)
    np.testing.assert_array_equal(
        rendered[0, 0],
        [
            [0, 0, 0],
            [255, 0, 0],
            [255, 252, 252],
            [0, 0, 255],
            [0, 0, 255],
        ],
    )


def test_action_branch_without_removed_supervision():
    from holobrain.models.structure import HoloBrain_Qwen2_5_VL

    stub = SimpleNamespace(
        training=True,
        _has_valid_text_value=HoloBrain_Qwen2_5_VL._has_valid_text_value,
    )
    resolve = HoloBrain_Qwen2_5_VL._resolve_task_branches
    assert resolve(stub, {"pred_robot_state": object()}) == (False, True)
    with pytest.raises(ValueError, match="Cannot resolve"):
        resolve(stub, {"qa": [{"question": "unused"}]})


def test_published_checkpoint_class_names():
    from holobrain.legacy import migrate_config

    names = {
        "__config_type__": (
            "robo_orchard_lab.models.holobrain_0_5.structure:"
            "HoloBrain_Qwen3_5_VLConfig"
        ),
        "class_type": (
            "robo_orchard_lab.models.holobrain_0_5.structure:"
            "HoloBrain_Qwen3_5_VL"
        ),
    }
    config = migrate_config(names)
    assert config["__config_type__"] == (
        "holobrain.models.structure_qwen3_5:HoloBrain_Qwen3_5_VLConfig"
    )
    assert config["class_type"] == (
        "holobrain.models.structure_qwen3_5:HoloBrain_Qwen3_5_VL"
    )
    processor_names = {
        "type": "projects.holobrain_0_5.configs.transforms:MultiArmKinematics"
    }
    assert migrate_config(processor_names)["type"] == (
        "holobrain.dataset.horizon_manipulation.transforms:MultiArmKinematics"
    )


def test_discrete_tokenizer_in_exported_decoder(public_modules):
    from holobrain.models.discrete_decoder import (
        HoloBrain_Discrete_Qwen3_5_VLConfig,
        HoloBrainDiscreteDecoder,
    )
    from holobrain.models.discrete_decoder.utils import as_config
    from holobrain.utils.holobrain_utils import resolve_config

    recipe = importlib.import_module("config_action_tokenizer")
    tokenizer = recipe.build_model_cfg(resolve_config(recipe))
    cfg = HoloBrain_Discrete_Qwen3_5_VLConfig(
        vlm_pretrain="ckpt/Qwen3.5-2B",
        decoder=dict(type=HoloBrainDiscreteDecoder, tokenizer=tokenizer),
    )
    restored = type(cfg).model_validate_json(cfg.model_dump_json())
    nested = restored.decoder["tokenizer"]
    assert as_config(nested).model_dump() == tokenizer.model_dump()
