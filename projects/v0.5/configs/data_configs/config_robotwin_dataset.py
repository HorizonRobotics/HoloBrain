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

from dataset_factory import (
    processor_register,
    train_dataset_register,
    validation_dataset_register,
)
from robot_specs import get_robot_spec

DATA_TYPE = "robotwin"


dataset_config = dict(
    aloha_v1=dict(
        robot_type="robotwin_aloha",
        T_base2world=[
            [0, -1, 0, 0],
            [1, 0, 0, -0.65],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ],
        scale_shift=[
            [1.12735104, -0.11648428],
            [1.45046443, 1.35436516],
            [1.5324732, 1.45750941],
            [1.80842297, -0.01855904],
            [1.46318083, 0.16631192],
            [2.79637467, 0.24332368],
            [0.0325, 0.0125],
            [1.12735104, -0.11648428],
            [1.45046443, 1.35436516],
            [1.5324732, 1.45750941],
            [1.80842297, -0.01855904],
            [1.46318083, 0.16631192],
            [2.79637467, 0.24332368],
            [0.0325, 0.0125],
        ],
        cam_names=[
            "front_camera",
            "left_camera",
            "right_camera",
            "head_camera",
        ],
    ),
    aloha_v2=dict(
        robot_type="robotwin_aloha",
        T_base2world=[
            [0, -1, 0, 0],
            [1, 0, 0, -0.65],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ],
        scale_shift=[
            [1.12735104, -0.11648428],
            [1.45046443, 1.35436516],
            [1.5324732, 1.45750941],
            [1.80842297, -0.01855904],
            [1.46318083, 0.16631192],
            [2.79637467, 0.24332368],
            [0.5, 0.5],
            [1.12735104, -0.11648428],
            [1.45046443, 1.35436516],
            [1.5324732, 1.45750941],
            [1.80842297, -0.01855904],
            [1.46318083, 0.16631192],
            [2.79637467, 0.24332368],
            [0.5, 0.5],
        ],
        cam_names=[
            "front_camera",
            "left_camera",
            "right_camera",
            "head_camera",
        ],
    ),
    ur5_wsg=dict(
        robot_type="robotwin_ur5_wsg",
        T_base2world=[
            [1, 0, 0, 0],
            [0, 1, 0, -0.65],
            [0, 0, 1, 0.65],
            [0, 0, 0, 1],
        ],
        scale_shift=[
            [2.400281548500061, -0.1310516595840454],
            [1.445511817932129, -1.445511817932129],
            [2.16847026348114, -0.23492777347564697],
            [1.7424615025520325, -0.007538259029388428],
            [2.8101450204849243, 0.15472495555877686],
            [2.9653799533843994, 0.02583003044128418],
            [0.5, 0.5],
            [2.400281548500061, -0.1310516595840454],
            [1.445511817932129, -1.445511817932129],
            [2.16847026348114, -0.23492777347564697],
            [1.7424615025520325, -0.007538259029388428],
            [2.8101450204849243, 0.15472495555877686],
            [2.9653799533843994, 0.02583003044128418],
            [0.5, 0.5],
        ],
        cam_names=["left_camera", "right_camera", "head_camera"],
    ),
    arx_x5a=dict(
        robot_type="robotwin_arx_x5a",
        T_base2world=[
            [0, -1, 0, 0],
            [1, 0, 0, -0.35],
            [0, 0, 1, 0.784],
            [0, 0, 0, 1],
        ],
        scale_shift=[
            [1.593699038028717, -0.07424229383468628],
            [1.5048249727115035, 1.4888149732723832],
            [1.5240914672613144, 1.392913356423378],
            [2.3121931552886963, -0.11049866676330566],
            [1.8181148767471313, -0.006529808044433594],
            [2.981711745262146, -0.015958189964294434],
            [0.5, 0.5],
            [1.593699038028717, -0.07424229383468628],
            [1.5048249727115035, 1.4888149732723832],
            [1.5240914672613144, 1.392913356423378],
            [2.3121931552886963, -0.11049866676330566],
            [1.8181148767471313, -0.006529808044433594],
            [2.981711745262146, -0.015958189964294434],
            [0.5, 0.5],
        ],
        cam_names=["left_camera", "right_camera", "head_camera"],
    ),
    franka_panda=dict(
        robot_type="robotwin_franka_panda",
        T_base2world=[
            [0, -1, 0, 0],
            [1, 0, 0, -0.65],
            [0, 0, 1, 0.75],
            [0, 0, 0, 1],
        ],
        scale_shift=[
            [2.6311211585998535, 0.1413583755493164],
            [1.761036455631256, 0.0017635226249694824],
            [2.374313175678253, -0.4328884482383728],
            [1.2648795694112778, -1.4153200536966324],
            [2.89715313911438, -0.0001468658447265625],
            [1.1023293435573578, 1.897346407175064],
            [2.8941593170166016, 0.002657175064086914],
            [0.5, 0.5],
            [2.6311211585998535, 0.1413583755493164],
            [1.761036455631256, 0.0017635226249694824],
            [2.374313175678253, -0.4328884482383728],
            [1.2648795694112778, -1.4153200536966324],
            [2.89715313911438, -0.0001468658447265625],
            [1.1023293435573578, 1.897346407175064],
            [2.8941593170166016, 0.002657175064086914],
            [0.5, 0.5],
        ],
        cam_names=["left_camera", "right_camera", "head_camera"],
    ),
    piper=dict(
        robot_type="robotwin_piper",
        T_base2world=[
            [0, -1, 0, 0],
            [1, 0, 0, -0.45],
            [0, 0, 1, 0.75],
            [0, 0, 0, 1],
        ],
        scale_shift=[
            [1.2148041427135468, -0.5527651607990265],
            [1.5329843759536743, 1.5329843759536743],
            [1.351477067451924, -1.3455229592509568],
            [1.8320000171661377, 0.0],
            [1.2200000286102295, 0.0],
            [3.1352850198745728, 0.00451505184173584],
            [0.5, 0.5],
            [1.257849007844925, 0.5348821580410004],
            [1.5490366220474243, 1.5490366220474243],
            [1.355304169934243, -1.341695856768638],
            [1.8296949863433838, -0.0023050308227539062],
            [1.2200000286102295, 0.0],
            [3.130632758140564, 0.00936734676361084],
            [0.5, 0.5],
        ],
        cam_names=["left_camera", "right_camera", "head_camera"],
    ),
)


def build_transforms(
    config,
    mode,
    setting_type,
    *,
    reference_img_path=None,
):
    import numpy as np

    from holobrain.dataset.horizon_manipulation.transforms import (
        AddVirtualJoints,
        ColorJitter,
        MultiArmKinematics,
    )
    from holobrain.dataset.robotwin.transforms import (
        AddItems,
        AddScaleShift,
        ConvertDataType,
        GetProjectionMat,
        IdentityTransform,
        ImageChannelFlip,
        ItemSelection,
        JointStateNoise,
        LoadReferenceImages,
        MoveEgoToCam,
        Resize,
        SimpleResize,
        SimpleStateSampling,
        ToTensor,
        UnsqueezeBatch,
    )
    from holobrain.transforms import ValueSampling

    value_sampling = (
        dict(
            type=ValueSampling,
            norm_mode=config["value_norm_mode"],
            task_max_step=None,
        )
        if config.get("value_model_training", False)
        else None
    )

    with_reference_imgs = reference_img_path is not None and config.get(
        "with_reference_imgs", False
    )
    if with_reference_imgs:
        load_reference_img = dict(
            type=LoadReferenceImages, path=reference_img_path
        )
        reference_img_dst_wh = config.get("reference_img_dst_wh", (224, 224))
        resize_reference_img = dict(
            type=SimpleResize,
            keys="reference_imgs",
            dst_wh=reference_img_dst_wh,
        )
    else:
        load_reference_img = resize_reference_img = dict(
            type=IdentityTransform
        )

    setting = dataset_config[setting_type]
    t_base2world = setting["T_base2world"]
    scale_shift = setting["scale_shift"]

    spec = get_robot_spec(setting["robot_type"])
    urdf = spec["urdf"]
    num_joint = spec["num_joint"]
    joint_mask = spec["joint_mask"]
    kinematics_config = dict(spec["kinematics"], urdf=urdf)

    num_joint_per_arm = num_joint // 2 - 1
    joint_state_loss_weights = [1, 1, 1, 1, 0.1, 0.1, 0.1, 0.1]
    ee_state_loss_weights = [1, 2, 2, 2, 0.2, 0.2, 0.2, 0.2]
    loss_weights = np.array(
        [
            [joint_state_loss_weights] * num_joint_per_arm
            + [ee_state_loss_weights]
            + [joint_state_loss_weights] * num_joint_per_arm
            + [ee_state_loss_weights]
        ]
    ).tolist()

    if mode == "training":
        add_data_relative_items = dict(
            type=AddItems,
            T_base2world=t_base2world,
            state_loss_weights=loss_weights,
            fk_loss_weight=loss_weights,
            joint_mask=joint_mask,
            arm_length=spec["arm_length"],
        )
    else:
        add_data_relative_items = dict(
            type=AddItems,
            T_base2world=t_base2world,
            joint_mask=joint_mask,
            arm_length=spec["arm_length"],
        )

    state_sampling = dict(
        type=SimpleStateSampling,
        hist_steps=config["hist_steps"],
        pred_steps=config["pred_steps"],
    )
    if mode == "deploy":
        load_image = True
        load_depth = config["with_depth"]
    else:
        load_image = config.get("load_image", True)
        load_depth = config.get("load_depth", True)
    resize = dict(
        type=Resize,
        dst_wh=config.get("dst_wh", (308, 252)),
        strict_image=load_image,
        strict_depth=load_depth,
    )
    img_channel_flip = dict(
        type=ImageChannelFlip,
        output_channel=[2, 1, 0],
        strict_image=load_image,
    )
    to_tensor = dict(type=ToTensor)
    ego_to_cam = dict(type=MoveEgoToCam)
    projection_mat = dict(type=GetProjectionMat, target_coordinate="ego")
    convert_dtype = dict(
        type=ConvertDataType,
        convert_map=dict(
            arm_length="float32",
            imgs="float32",
            depths="float32",
            image_wh="float32",
            projection_mat="float32",
            embodiment_mat="float32",
        ),
    )

    kinematics = dict(type=MultiArmKinematics, **kinematics_config)

    virtual_joints = None
    if config.get("virtual_joint_ratio", 0) > 0:
        virtual_joints = dict(
            type=AddVirtualJoints,
            mode="spread_on_graph",
            virtual_joint_ratio=config["virtual_joint_ratio"],
            arm_link_keys=kinematics_config["arm_link_keys"],
            finger_keys=kinematics_config["finger_keys"],
            arm_connection_joint_indices=kinematics_config.get(
                "arm_connection_joint_indices"
            ),
            symmetric_groups=spec["symmetric_groups"],
        )

    scale_shift = dict(type=AddScaleShift, scale_shift=scale_shift)

    if mode == "training":
        item_selection = dict(
            type=ItemSelection,
            keys=[
                "imgs",
                "depths",
                "image_wh",
                "projection_mat",
                "embodiment_mat",
                "hist_robot_state",
                "pred_robot_state",
                "joint_scale_shift",
                "kinematics",
                "virtual_joint_relative_pos",
                "virtual_joint_chain_index",
                "virtual_joint_chain_offset",
                "arm_length",
                "fk_loss_weight",
                "state_loss_weights",
                "text",
                "uuid",
                "joint_mask",
                "value",
                *(["reference_imgs"] if with_reference_imgs else []),
            ],
        )
        joint_state_noise = dict(
            type=JointStateNoise,
            noise_range=([[-0.02, 0.02]] * num_joint_per_arm + [[0.0, 0.0]])
            * 2,
        )
        color_jitter = None
        if config.get("with_color_jitter", False):
            color_jitter = dict(
                type=ColorJitter, keys=("imgs", "reference_imgs")
            )
        transforms = [
            add_data_relative_items,
            load_reference_img,
            resize_reference_img,
            value_sampling,
            state_sampling,
            color_jitter,
            resize,
            img_channel_flip,
            to_tensor,
            ego_to_cam,
            projection_mat,
            scale_shift,
            joint_state_noise,
            convert_dtype,
            kinematics,
            virtual_joints,
            item_selection,
        ]
    elif mode == "validation":
        item_selection = dict(
            type=ItemSelection,
            keys=[
                "imgs",
                "depths",
                "image_wh",
                "projection_mat",
                "embodiment_mat",
                "hist_robot_state",
                "pred_robot_state",
                "joint_scale_shift",
                "kinematics",
                "virtual_joint_relative_pos",
                "virtual_joint_chain_index",
                "virtual_joint_chain_offset",
                "arm_length",
                "text",
                "uuid",
                "joint_mask",
                "value",
                *(["reference_imgs"] if with_reference_imgs else []),
            ],
        )
        transforms = [
            add_data_relative_items,
            load_reference_img,
            resize_reference_img,
            value_sampling,
            state_sampling,
            resize,
            img_channel_flip,
            to_tensor,
            ego_to_cam,
            projection_mat,
            scale_shift,
            convert_dtype,
            kinematics,
            virtual_joints,
            item_selection,
        ]
    elif mode == "deploy":
        item_selection = dict(
            type=ItemSelection,
            keys=[
                "imgs",
                "depths",
                "image_wh",
                "projection_mat",
                "embodiment_mat",
                "hist_robot_state",
                "joint_scale_shift",
                "kinematics",
                "virtual_joint_relative_pos",
                "virtual_joint_chain_index",
                "virtual_joint_chain_offset",
                "arm_length",
                "text",
                "joint_mask",
                *(["reference_imgs"] if with_reference_imgs else []),
            ],
        )
        unsqueeze_batch = dict(type=UnsqueezeBatch)
        transforms = [
            add_data_relative_items,
            load_reference_img,
            resize_reference_img,
            state_sampling,
            resize,
            img_channel_flip,
            to_tensor,
            ego_to_cam,
            projection_mat,
            scale_shift,
            convert_dtype,
            kinematics,
            virtual_joints,
            item_selection,
            unsqueeze_batch,
        ]
    return [x for x in transforms if x is not None]


@train_dataset_register(DATA_TYPE)
@validation_dataset_register(DATA_TYPE)
def build_datasets(
    config,
    dataset_name,
    data_paths,
    setting_type,
    mode="training",
    lazy_init=True,
    reference_img_path=None,
    interval=None,
):
    from holobrain.dataset.robotwin.robotwin_lmdb_dataset import (
        RoboTwinLmdbDataset,
    )

    transforms = build_transforms(
        config,
        mode,
        setting_type,
        reference_img_path=reference_img_path,
    )
    return RoboTwinLmdbDataset(
        paths=data_paths,
        task_names=config.get("task_names"),
        lazy_init=lazy_init or mode != "training",
        transforms=transforms,
        interval=interval,
        dataset_name=dataset_name,
        load_image=config.get("load_image", True),
        load_depth=config.get("load_depth", True),
        cam_names=dataset_config[setting_type]["cam_names"],
        reset_step=1000,
    )


def _build_processor(config, setting_type):
    from holobrain.models import (
        HoloBrainProcessor,
        HoloBrainProcessorCfg,
    )

    transforms = build_transforms(config, "deploy", setting_type)
    return HoloBrainProcessor(
        HoloBrainProcessorCfg(
            load_image=True,
            load_depth=config["with_depth"],
            transforms=transforms,
            cam_names=dataset_config[setting_type]["cam_names"],
        )
    )


@processor_register(DATA_TYPE)
def build_processors(
    config,
    dataset_name,
    setting_type,
):
    return _build_processor(config, setting_type=setting_type)
