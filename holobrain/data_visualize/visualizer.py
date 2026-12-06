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

"""Frame and episode visualization for HoloBrain datasets."""

from __future__ import annotations
import logging
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class HolobrainDataFeature:
    uuid: str
    imgs: np.ndarray  # (N_cams, H, W, 3) uint8
    depths: Optional[np.ndarray] = None  # (N_cams, H, W) float
    projection_mat: Optional[np.ndarray] = None  # (N_cams, 4, 4)
    hist_robot_state: Optional[list] = None  # list of (N_joints, 8)
    pred_robot_state: Optional[list] = None  # list of (N_joints, 8)
    mobile_traj: Optional[np.ndarray] = (
        None  # (T, 7), future ego in current ego
    )
    pred_mask: Optional[np.ndarray] = None  # (T,), excludes padded steps

    camera_uv: Optional[np.ndarray] = None  # (N_cams, N_features, 2)
    camera_uv_valid: Optional[np.ndarray] = None  # (N_cams, N_features, 1)
    camera_uv_shapes: Optional[np.ndarray] = None  # (N_levels, 2), H/W

    def __post_init__(self):
        import torch

        for attr in (
            "imgs",
            "depths",
            "projection_mat",
        ):
            val = getattr(self, attr)
            if isinstance(val, torch.Tensor):
                setattr(self, attr, val.cpu().numpy())
        for attr in ("hist_robot_state", "pred_robot_state"):
            val = getattr(self, attr)
            if val is not None:
                setattr(
                    self,
                    attr,
                    [
                        s.cpu().numpy() if isinstance(s, torch.Tensor) else s
                        for s in val
                    ],
                )
        import numpy as np

        for attr in (
            "mobile_traj",
            "pred_mask",
            "camera_uv",
            "camera_uv_valid",
            "camera_uv_shapes",
        ):
            val = getattr(self, attr)
            if isinstance(val, torch.Tensor):
                val = val.detach().cpu().numpy()
            if val is not None:
                setattr(self, attr, np.asarray(val))

    @classmethod
    def from_dict(cls, raw: dict) -> "HolobrainDataFeature":
        return cls(
            uuid=raw["uuid"],
            imgs=raw["imgs"],
            depths=raw.get("depths"),
            projection_mat=raw.get("projection_mat"),
            hist_robot_state=raw.get("hist_robot_state"),
            pred_robot_state=raw.get("pred_robot_state"),
            mobile_traj=raw.get("mobile_traj"),
            pred_mask=raw.get("pred_mask"),
            camera_uv=raw.get("camera_uv"),
            camera_uv_valid=raw.get("camera_uv_valid"),
            camera_uv_shapes=raw.get("camera_uv_shapes"),
        )


class HolobrainVideoVisualizer:
    """Visualizer for robot episodes in Holobrain Data Feature format.

    Supports any dataset with ``episode_num``, ``__getitem__`` returning
    a :class:`HolobrainDataFeature`-compatible dict, and
    ``get_episode_range(ep_idx)`` returning ``(start, end)`` frame indices.
    """

    def __init__(self, dataset):
        self.dataset = dataset

    def __call__(self, episode_index, output_dir, vis_mode="auto", **kwargs):
        if vis_mode == "dataset":
            self.dataset.visualize(episode_index, output_dir, **kwargs)
        elif vis_mode == "holobrain":
            self.visualize(episode_index, output_dir, **kwargs)
        else:  # auto
            try:
                self.dataset.visualize(episode_index, output_dir, **kwargs)
            except (NotImplementedError, AttributeError):
                self.visualize(episode_index, output_dir, **kwargs)

    def visualize(
        self,
        episode_index,
        output_dir,
        ee_indices=(6, 13),
        fps=25,
        interval=1,
        project_pred_robot_state=False,
        project_mobile_traj=False,
    ):
        """Visualizes a complete episode and saves it as an MP4 video file.

        Args:
            episode_index: Global index of the episode within the dataset.
            output_dir: Directory where the rendered video will be stored.
            ee_indices: Indices of joints to be highlighted as end-effectors.
            fps: Frames per second for the output video.
            interval: Step size for frame sampling (stride).
            project_pred_robot_state: Whether to project future predicted
                end-effector trajectory on RGB images.
            project_mobile_traj: Whether to project mobile ego origins on RGB.
        """
        import imageio

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        start, end = self.dataset.get_episode_range(episode_index)
        logger.info(f"episode start_idx: {start}, end_idx: {end}")

        first_frame = HolobrainDataFeature.from_dict(self.dataset[start])
        uuid = first_frame.uuid
        out_name = uuid.replace("/", "-").replace(" ", "-")
        save_path = output_dir / f"{out_name}.mp4"
        logger.info(f"video save path: {save_path.absolute()}")

        frames = []
        from tqdm import tqdm

        for idx in tqdm(range(start, end, interval)):
            frame_data = HolobrainDataFeature.from_dict(self.dataset[idx])
            frame = self._render_frame(
                frame_data,
                ee_indices,
                project_pred_robot_state=project_pred_robot_state,
                project_mobile_traj=project_mobile_traj,
            )
            frames.append(frame)

        imageio.mimwrite(str(save_path), frames, fps=fps)

    def _render_frame(
        self,
        data: HolobrainDataFeature,
        ee_indices,
        project_pred_robot_state: bool = False,
        project_mobile_traj: bool = False,
    ) -> np.ndarray:
        """Renders a single frame combining multi-view RGB and depth.

        Args:
            data: A :class:`HolobrainDataFeature` from ``dataset[idx]``.
            ee_indices: Joint indices to highlight with larger axes.
            project_pred_robot_state: Whether to project predicted future
                end-effector trajectory on RGB images.
            project_mobile_traj: Whether to project future ego origins on RGB.

        Returns:
            np.ndarray: Combined image array (uint8) with RGB and Depth rows.
        """
        import numpy as np

        robot_state = (
            data.hist_robot_state[-1]
            if data.hist_robot_state is not None
            else None
        )

        vis_imgs = self.get_vis_imgs(
            data.imgs,
            data.projection_mat,
            robot_state,
            ee_indices=ee_indices,
            pred_robot_states=(
                data.pred_robot_state if project_pred_robot_state else None
            ),
            mobile_traj=data.mobile_traj if project_mobile_traj else None,
            pred_mask=data.pred_mask,
            camera_uv=data.camera_uv,
            camera_uv_valid=data.camera_uv_valid,
            camera_uv_shapes=data.camera_uv_shapes,
        )
        if data.depths is None:
            return vis_imgs
        vis_depths = self.depth_visualize(data.depths)
        vis_depths = np.reshape(
            vis_depths.transpose(1, 0, 2, 3), vis_imgs.shape
        )

        return np.concatenate([vis_imgs, vis_depths], axis=0)

    @staticmethod
    def get_vis_imgs(
        imgs,
        projection_mat,
        robot_state,
        ee_indices,
        pred_robot_states=None,
        mobile_traj=None,
        pred_mask=None,
        camera_uv=None,
        camera_uv_valid=None,
        camera_uv_shapes=None,
    ):
        """Projects 3D robot joint frames onto 2D camera images.

        Args:
            imgs: Input images array of shape (Num_Cameras, H, W, 3).
            projection_mat: Camera projection matrices [P = K * [R|t]].
            robot_state: Joint value with joint states (pos + quat). (N, 8).
            ee_indices: Indices of joints to render with enhanced axis length.
            pred_robot_states: Optional future joint states. Only
                ``ee_indices`` are projected, without value labels.
            mobile_traj: Optional future ego poses in current ego coordinates,
                shape [T, 7]. Legacy xy/xy-yaw arrays use zero z.
            pred_mask: Optional mobile trajectory validity mask, shape [T].
            camera_uv: Optional pinhole-equivalent UVs at image feature pixels,
                shape [Num_Cameras, N_features, 2] or a dense [V, H, W, 2].
            camera_uv_valid: Optional validity mask for UVs.
            camera_uv_shapes: Feature level [H, W] pairs in flattened UV order.
                Required for flattened camera_uv. Projection is interpolated
                inside valid feature cells; points outside are omitted.

        Returns:
            np.ndarray: Horizontally concatenated images from all camera views.
        """
        import numpy as np

        if imgs.ndim == 3:
            imgs = imgs[None]

        vis_list = []
        for cam_idx in range(imgs.shape[0]):
            img = imgs[cam_idx].copy()
            pixel_transform = None
            if camera_uv is not None:
                pixel_transform = (
                    HolobrainVideoVisualizer._get_camera_uv_projector(
                        camera_uv[cam_idx],
                        img.shape[1::-1],
                        None
                        if camera_uv_valid is None
                        else camera_uv_valid[cam_idx],
                        camera_uv_shapes,
                    )
                )

            # Draw order (bottom -> top):
            #   1. Real EE + intermediate joint frames (crisp).
            #   2. Predicted future EE frames (semi-transparent).
            # A single BGR<->RGB flip runs at the end so all overlays
            # share the same color convention (RGB=XYZ on-screen).
            if projection_mat is not None and robot_state is not None:
                joints = HolobrainVideoVisualizer._project_joints_to_2d(
                    robot_state,
                    projection_mat[cam_idx],
                    ee_indices,
                    pixel_transform=pixel_transform,
                )
                for pts2d, j in joints:
                    HolobrainVideoVisualizer._draw_joint_overlay(
                        img, pts2d, j, robot_state, ee_indices
                    )
            if projection_mat is not None and pred_robot_states is not None:
                HolobrainVideoVisualizer._draw_pred_robot_state_overlay(
                    img,
                    pred_robot_states,
                    projection_mat[cam_idx],
                    ee_indices,
                    pixel_transform=pixel_transform,
                )
            if projection_mat is not None and mobile_traj is not None:
                HolobrainVideoVisualizer._draw_mobile_trajectory_overlay(
                    img,
                    mobile_traj,
                    projection_mat[cam_idx],
                    pred_mask,
                    pixel_transform=pixel_transform,
                )
            img = img[:, :, ::-1]

            vis_list.append(img)

        return np.uint8(np.concatenate(vis_list, axis=1))

    @staticmethod
    def _get_camera_uv_projector(
        camera_uv: np.ndarray,
        image_wh: tuple[int, int],
        camera_uv_valid: np.ndarray | None = None,
        camera_uv_shapes: np.ndarray | None = None,
    ) -> Callable[[np.ndarray], np.ndarray]:
        """Invert feature UVs for visualization on distorted images."""
        import numpy as np

        uv = np.asarray(camera_uv, dtype=np.float64)
        if uv.ndim == 3 and uv.shape[-1] == 2:
            shapes = (uv.shape[:2],)
        elif uv.ndim == 2 and uv.shape[-1] == 2:
            if camera_uv_shapes is None:
                raise ValueError(
                    "Flattened camera_uv requires camera_uv_shapes"
                )
            shapes_array = np.asarray(camera_uv_shapes)
            if (
                shapes_array.ndim != 2
                or shapes_array.shape[1] != 2
                or not len(shapes_array)
                or not np.isfinite(shapes_array).all()
                or (shapes_array < 1).any()
                or (shapes_array != np.floor(shapes_array)).any()
            ):
                raise ValueError("camera_uv_shapes must contain positive H/W")
            shapes = tuple(tuple(map(int, shape)) for shape in shapes_array)
        else:
            raise ValueError("camera_uv must have shape (N, 2) or (H, W, 2)")
        uv = uv.reshape(-1, 2)
        if sum(h * w for h, w in shapes) != len(uv):
            raise ValueError("camera_uv_shapes must match camera_uv count")
        valid = np.isfinite(uv).all(axis=-1)
        if camera_uv_valid is not None:
            mask = np.asarray(camera_uv_valid)
            if mask.shape not in (
                np.asarray(camera_uv).shape[:-1],
                (*np.asarray(camera_uv).shape[:-1], 1),
            ):
                raise ValueError("camera_uv_valid must match camera_uv")
            valid &= mask.reshape(-1).astype(bool)
        return HolobrainVideoVisualizer._cached_camera_uv_projector(
            tuple(image_wh), shapes, uv.tobytes(), valid.tobytes()
        )

    @staticmethod
    @lru_cache(maxsize=16)
    def _cached_camera_uv_projector(
        image_wh: tuple[int, int],
        shapes: tuple[tuple[int, int], ...],
        uv_bytes: bytes,
        valid_bytes: bytes,
    ) -> Callable[[np.ndarray], np.ndarray]:
        """Cache inverse interpolation on the finest level's original grid.

        Preserve grid connectivity: a global UV triangulation fills concave
        borders and maps those extra triangles to a single image row/column.
        Invalid triangles and points outside the grid have no projection.
        """
        import numpy as np
        from matplotlib.tri import LinearTriInterpolator, Triangulation

        uv = np.frombuffer(uv_bytes, dtype=np.float64).reshape(-1, 2)
        valid = np.frombuffer(valid_bytes, dtype=bool)
        level = max(range(len(shapes)), key=lambda i: np.prod(shapes[i]))
        offset = sum(h * w for h, w in shapes[:level])
        height, width = shapes[level]
        uv = uv[offset : offset + height * width]
        valid = valid[offset : offset + height * width]
        interpolate = None
        if height > 1 and width > 1:
            nodes = np.arange(height * width).reshape(height, width)
            top_left = nodes[:-1, :-1].reshape(-1)
            triangles = np.concatenate(
                [
                    np.stack(
                        [top_left, top_left + 1, top_left + width + 1], -1
                    ),
                    np.stack(
                        [top_left, top_left + width + 1, top_left + width], -1
                    ),
                ]
            )
            triangles = triangles[valid[triangles].all(axis=-1)]
            edges = uv[triangles[:, 1:]] - uv[triangles[:, :1]]
            area = (
                edges[:, 0, 0] * edges[:, 1, 1]
                - edges[:, 0, 1] * edges[:, 1, 0]
            )
            scale = np.linalg.norm(edges[:, 0], axis=-1) * np.linalg.norm(
                edges[:, 1], axis=-1
            )
            keep = np.abs(area) > 1e-12 * scale
            triangles = triangles[keep]
            # The mesh finder requires anticlockwise, nondegenerate faces.
            clockwise = area[keep] < 0
            triangles[clockwise] = triangles[clockwise][:, [0, 2, 1]]
            stride = image_wh[0] / width
            if len(triangles) and image_wh[1] != stride:
                x, y = np.meshgrid(
                    np.linspace(0, image_wh[0] - stride, width),
                    np.linspace(0, image_wh[1] - stride, height),
                )
                pixels = np.stack([x, y], axis=-1).reshape(-1, 2)
                indices = np.full(len(uv), -1)
                indices[valid] = np.arange(valid.sum())
                mesh = Triangulation(
                    uv[valid, 0], uv[valid, 1], indices[triangles]
                )
                interpolate = (
                    LinearTriInterpolator(mesh, pixels[valid, 0]),
                    LinearTriInterpolator(mesh, pixels[valid, 1]),
                )

        def project(pixels: np.ndarray) -> np.ndarray:
            pixels = np.asarray(pixels, dtype=np.float64)
            output = np.full_like(pixels, np.nan)
            if interpolate is None or not pixels.size:
                return output
            finite = np.isfinite(pixels).all(axis=-1)
            x, y = pixels[finite].T
            output[finite] = np.stack(
                [component(x, y).filled(np.nan) for component in interpolate],
                axis=-1,
            )
            return output

        return project

    @staticmethod
    def _draw_mobile_trajectory_overlay(
        img, mobile_traj, proj_matrix, mask, pixel_transform=None
    ):
        """Project ego origins with gaps and clipped visible segments."""
        import cv2
        import numpy as np

        trajectory = np.asarray(mobile_traj, dtype=np.float64)
        if trajectory.ndim != 2 or trajectory.shape[1] not in (2, 3, 7):
            raise ValueError(
                "mobile_traj must have shape [T, 2], [T, 3] or [T, 7]"
            )
        valid = np.isfinite(trajectory).all(axis=-1)
        if mask is not None:
            mask = np.asarray(mask)
            if mask.shape not in ((len(trajectory),), (len(trajectory), 1)):
                raise ValueError("pred_mask must match mobile_traj steps")
            valid &= mask.reshape(-1).astype(bool)
        xyz = np.zeros((len(trajectory), 3), dtype=np.float64)
        xyz[:, :2] = trajectory[:, :2]
        if trajectory.shape[1] == 7:
            xyz[:, 2] = trajectory[:, 2]
        with np.errstate(over="ignore", invalid="ignore"):
            projected = xyz @ proj_matrix[:3, :3].T + proj_matrix[:3, 3]
        valid &= np.isfinite(projected).all(axis=-1) & (
            projected[:, 2] >= 0.02
        )
        pixels = np.zeros((len(trajectory), 2), dtype=np.float64)
        with np.errstate(over="ignore", invalid="ignore"):
            pixels[valid] = projected[valid, :2] / projected[valid, 2, None]
        if pixel_transform is not None:
            pixels[valid] = pixel_transform(pixels[valid])
        valid &= np.isfinite(pixels).all(axis=-1)
        height, width = img.shape[:2]
        for index in range(1, len(pixels)):
            if not (valid[index - 1] and valid[index]):
                continue
            segment = HolobrainVideoVisualizer._clip_image_segment(
                pixels[index - 1], pixels[index], width, height
            )
            if segment is not None:
                cv2.line(img, *segment, (255, 255, 0), 2, cv2.LINE_AA)
        visible = np.flatnonzero(
            valid
            & (pixels[:, 0] >= 0)
            & (pixels[:, 0] <= width - 1)
            & (pixels[:, 1] >= 0)
            & (pixels[:, 1] <= height - 1)
        )
        for index in visible:
            center = tuple(np.rint(pixels[index]).astype(int))
            cv2.circle(img, center, 2, (255, 255, 0), -1, cv2.LINE_AA)
        if len(visible):
            for index, color in (
                (visible[0], (0, 255, 0)),
                (visible[-1], (255, 0, 255)),
            ):
                center = tuple(np.rint(pixels[index]).astype(int))
                cv2.circle(img, center, 4, color, -1, cv2.LINE_AA)

    @staticmethod
    def _clip_image_segment(start, end, width, height):
        """Clip in floating point before conversion to pixel integers."""
        import numpy as np

        with np.errstate(over="ignore", invalid="ignore"):
            delta = end - start
        if not np.isfinite(delta).all():
            return None
        lower, upper = 0.0, 1.0
        for axis, bound in ((0, width - 1), (1, height - 1)):
            if delta[axis] == 0:
                if not 0 <= start[axis] <= bound:
                    return None
                continue
            enters = -start[axis] / delta[axis]
            exits = (bound - start[axis]) / delta[axis]
            lower = max(lower, min(enters, exits))
            upper = min(upper, max(enters, exits))
            if lower > upper:
                return None
        bounds = np.array([width - 1, height - 1])
        return tuple(
            tuple(
                np.rint(np.clip(start + fraction * delta, 0, bounds)).astype(
                    int
                )
            )
            for fraction in (lower, upper)
        )

    @staticmethod
    def depth_visualize(depth, min_depth=0.01, max_depth=1.2, mode="bwr"):
        """Colorizes a depth map using a matplotlib colormap.

        Args:
            depth: Raw depth map array.
            min_depth: Minimum depth value for colormap scaling.
            max_depth: Maximum depth value for colormap scaling.
            mode: Colormap name (e.g., 'plasma', 'bwr').

        Returns:
            np.ndarray: Colorized uint8 image.
        """
        import cv2
        import matplotlib.pyplot as plt
        import numpy as np

        mask = depth > 0
        cmap = plt.cm.get_cmap(mode, 256)
        cmap = np.array([cmap(i) for i in range(256)])[:, :3] * 255
        cmap = cmap[::-1]

        depth_shape = depth.shape
        if max_depth is None:
            max_depth = depth.max()
        if min_depth is None:
            min_depth = depth.min()

        depth = (depth - min_depth) / (max_depth - min_depth)
        index = np.clip(depth * 255, a_min=0, a_max=255).astype(np.uint8)
        # OpenCV's LUT handles frame-sized depth arrays without the costly
        # multidimensional NumPy advanced indexing used by cmap[index].
        depth_color = cv2.applyColorMap(
            index.reshape(-1, depth_shape[-1]),
            cmap.astype(np.uint8).reshape(256, 1, 3),
        ).reshape(*depth_shape, 3)
        depth_color = np.where(mask[..., None], depth_color, 0)
        depth_color = np.uint8(depth_color)

        return depth_color

    @staticmethod
    def _project_joints_to_2d(
        robot_state,
        proj_matrix,
        ee_indices,
        joint_indices=None,
        pixel_transform=None,
    ):
        """Projects 3D robot joint frames to 2D points for a single camera.

        Returns:
            list of (pts2d, joint_idx) tuples for joints with valid depth.
        """
        import numpy as np
        from scipy.spatial.transform import Rotation

        results = []
        if joint_indices is None:
            joint_indices = range(robot_state.shape[0])
        for j in joint_indices:
            if j < 0 or j >= robot_state.shape[0]:
                continue
            rot = Rotation.from_quat(
                robot_state[j, 4:], scalar_first=True
            ).as_matrix()
            trans = robot_state[j, 1:4]
            axis_len = 0.1 if j in ee_indices else 0.03
            points = np.float32(
                [
                    [axis_len, 0, 0],
                    [0, axis_len, 0],
                    [0, 0, axis_len],
                    [0, 0, 0],
                ]
            )
            points = points @ rot.T + trans
            pts3 = points @ proj_matrix[:3, :3].T + proj_matrix[:3, 3]
            depth = pts3[:, 2]
            valid = np.isfinite(pts3).all(axis=-1) & (depth >= 0.02)
            if not valid[3]:
                continue
            pts2d = np.full((4, 2), np.nan)
            pts2d[valid] = pts3[valid, :2] / depth[valid, None]
            if pixel_transform is not None:
                pts2d = pixel_transform(pts2d)
            if not np.isfinite(pts2d[3]).all():
                continue
            results.append((pts2d, j))
        return results

    @staticmethod
    def _draw_pred_robot_state_overlay(
        img, pred_robot_states, proj_matrix, ee_indices, pixel_transform=None
    ):
        """Draws future predicted end-effector poses with transparent style."""
        import cv2
        import numpy as np

        overlay = img.copy()
        for robot_state in pred_robot_states:
            robot_state = np.asarray(robot_state)
            joints = HolobrainVideoVisualizer._project_joints_to_2d(
                robot_state,
                proj_matrix,
                ee_indices,
                joint_indices=ee_indices,
                pixel_transform=pixel_transform,
            )
            for pts2d, joint_idx in joints:
                HolobrainVideoVisualizer._draw_joint_overlay(
                    overlay,
                    pts2d,
                    joint_idx,
                    robot_state,
                    ee_indices,
                    draw_text=False,
                    axis_colors=((255, 191, 0), (255, 191, 0), (255, 191, 0)),
                    tip_color=(255, 255, 255),
                    line_width=2,
                    tip_radius=3,
                )
        cv2.addWeighted(overlay, 0.45, img, 0.55, 0, dst=img)

    @staticmethod
    def _draw_joint_overlay(
        img,
        pts2d,
        joint_idx,
        robot_state,
        ee_indices,
        draw_text=True,
        axis_colors=None,
        tip_color=(0, 0, 255),
        line_width=3,
        tip_radius=5,
    ):
        """Draws axis lines, tips, and gripper value for one joint."""
        import cv2
        import numpy as np

        valid = np.isfinite(pts2d).all(axis=-1)
        if not valid[3]:
            return
        pts2d = np.where(valid[:, None], pts2d, 0).clip(-1e6, 1e6)
        pts2d = pts2d.astype(np.int32)
        for ax in range(3):
            if not valid[ax]:
                continue
            if axis_colors is None:
                # RGB=XYZ on-screen after the final BGR->RGB flip in
                # get_vis_imgs: ax=0 (X) -> red channel post-flip, ax=1 (Y)
                # -> green, ax=2 (Z) -> blue. Setting index (2 - ax) here
                # is what puts the channel in the correct slot regardless
                # of the upstream image's original channel order.
                color = [0, 0, 0]
                color[2 - ax] = 255
            else:
                color = axis_colors[ax]
            cv2.line(
                img,
                tuple(pts2d[3]),
                tuple(pts2d[ax]),
                tuple(color),
                line_width,
            )

        for ax in range(3):
            if valid[ax]:
                cv2.circle(img, tuple(pts2d[ax]), tip_radius, tip_color, -1)

        if draw_text and joint_idx in ee_indices:
            gripper_value = robot_state[joint_idx, 0]
            x, y = int(pts2d[3][0]) + 5, int(pts2d[3][1]) - 5
            if 0 <= x < img.shape[1] and 0 <= y < img.shape[0]:
                cv2.putText(
                    img,
                    f"G<{joint_idx}>: {gripper_value:.2f}",
                    (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 0, 255),
                    2,
                )
