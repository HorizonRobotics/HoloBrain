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

import importlib
import logging
import os

import numpy as np

from holobrain.models.processor import MultiArmManipulationInput
from holobrain.policies.base import BaseHoloBrainPolicy

current_file_path = os.path.abspath(__file__)
parent_directory = os.path.dirname(current_file_path)

logger = logging.getLogger(__file__)


def load_config(config_file):
    assert config_file.endswith(".py")
    module_name = os.path.split(config_file)[-1][:-3]
    spec = importlib.util.spec_from_file_location(module_name, config_file)
    config = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(config)
    return config


class HoloBrainPolicy(BaseHoloBrainPolicy):
    def __init__(
        self,
        config,
        processor=None,
        vlm_ckpt_dir=None,
        urdf_dir=None,
        model_prefix="model",
        load_impl="native",
        clip_action_len: int | None = 32,
        **policy_kwargs,
    ):
        super().__init__(
            config,
            processor_name=processor or "processor",
            model_prefix=model_prefix,
            clip_action_len=clip_action_len,
            vlm_ckpt_dir=vlm_ckpt_dir,
            urdf_dir=urdf_dir,
            load_impl=load_impl,
            **policy_kwargs,
        )
        self.take_action_cnt = 0

    def _data_preprocess(self, obs, instruction):
        images = {}
        depths = {}
        t_world2cam = {}
        intrinsic = {}
        for cam_name, camera_data in obs["observation"].items():
            images[cam_name] = [camera_data["rgb"]]
            depths[cam_name] = [camera_data["depth"] / 1000]

            _tmp = np.eye(4)
            _tmp[:3] = camera_data["extrinsic_cv"]
            t_world2cam[cam_name] = _tmp

            _tmp = np.eye(4)
            _tmp[:3, :3] = camera_data["intrinsic_cv"]
            intrinsic[cam_name] = _tmp

        joint_state = []
        joint_action = obs["joint_action"]
        joint_action = (
            joint_action["left_arm"]
            + [joint_action["left_gripper"]]
            + joint_action["right_arm"]
            + [joint_action["right_gripper"]]
        )
        joint_state.append(joint_action)

        data = MultiArmManipulationInput(
            image=images,
            depth=depths,
            intrinsic=intrinsic,
            t_world2cam=t_world2cam,
            history_joint_state=joint_state,
            instruction=instruction,
        )
        return data

    def _data_postprocess(self, output, data, model_input, obs, instruction):
        actions = output.action
        actions = actions.cpu().numpy()
        return actions

    def get_action(self, observation, instruction):
        return self.forward(observation, instruction)


def get_model(usr_args):  # from your deploy_policy.yml
    policy = HoloBrainPolicy(
        usr_args["model_config"],
        usr_args["model_processor"],
        usr_args["vlm_ckpt_dir"],
        usr_args["urdf_dir"],
        usr_args["model_prefix"],
        usr_args.get("load_impl", "native"),
        clip_action_len=usr_args.get("clip_action_len", 32),
        sample_temperature=usr_args.get("sample_temperature"),
        sample_top_k=usr_args.get("sample_top_k"),
        sample_top_p=usr_args.get("sample_top_p"),
    )
    return policy


def eval(task_env, model, observation):
    instruction = task_env.get_instruction()
    actions = model.get_action(observation, instruction)

    for action in actions:  # Execute each step of the action
        observation = task_env.get_obs()
        task_env.take_action(action)


def reset_model(model):
    model.reset()
