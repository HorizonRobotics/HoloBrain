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

"""Render camera views and text predictions as image panels."""

import os


class TextVisualizer:
    """Save text prediction panels alongside their camera views."""

    def __init__(
        self,
        vis_dir: str,
        vis_image_height: int = 256,
        font_size: int = 15,
        bgr2rgb: bool = True,
    ):
        self.vis_dir = vis_dir
        self.vis_image_height = vis_image_height
        self.font_size = font_size
        self.bgr2rgb = bgr2rgb

    def __call__(self, batch, index, result):
        imgs = self._to_uint8_imgs(batch.get("imgs"), index)
        if imgs is None:
            return
        if self.bgr2rgb:
            imgs = imgs[..., ::-1]
        panel = self._render_panel(
            imgs,
            [
                f"[instruction] {result['instruction']}",
                f"[question] {result['question']}",
                f"[gt] {result['gt']}",
                f"[pred] {result['pred']}",
            ],
        )
        os.makedirs(self.vis_dir, exist_ok=True)
        name = f"{result['uuid']}_{result['step_index']}".replace("/", "_")
        panel.save(os.path.join(self.vis_dir, f"{name}.jpg"), quality=90)

    @staticmethod
    def _to_uint8_imgs(imgs, index):
        """Take one sample out of a batch as (N_cams, H, W, 3) uint8."""
        import numpy as np
        import torch

        if imgs is None:
            return None
        if isinstance(imgs, (list, tuple)):
            imgs = imgs[index]
            if isinstance(imgs, torch.Tensor):
                imgs = imgs.detach().cpu().numpy()
        else:
            if isinstance(imgs, torch.Tensor):
                imgs = imgs.detach().cpu().numpy()
            imgs = imgs[index]
        imgs = np.asarray(imgs)
        if imgs.ndim == 3:
            imgs = imgs[None]
        if imgs.shape[1] in (1, 3) and imgs.shape[-1] not in (1, 3):
            imgs = imgs.transpose(0, 2, 3, 1)  # CHW -> HWC
        if imgs.dtype != np.uint8:
            imgs = imgs.astype(np.float32)
            if imgs.max() <= 1.0:
                imgs = imgs * 255.0
            imgs = np.clip(imgs, 0, 255).astype(np.uint8)
        if imgs.shape[-1] == 1:
            imgs = np.repeat(imgs, 3, axis=-1)
        return imgs

    def _render_panel(self, imgs, lines):
        """Concat camera views and draw the text block below them."""
        import textwrap

        from PIL import Image, ImageDraw, ImageFont

        views = []
        for img in imgs:
            view = Image.fromarray(img)
            scale = self.vis_image_height / view.height
            views.append(
                view.resize(
                    (max(1, int(view.width * scale)), self.vis_image_height)
                )
            )
        img_width = sum(view.width for view in views)
        image_row = Image.new("RGB", (img_width, self.vis_image_height))
        offset = 0
        for view in views:
            image_row.paste(view, (offset, 0))
            offset += view.width

        try:
            font = ImageFont.load_default(size=self.font_size)
        except TypeError:  # Pillow<10 has no size argument
            font = ImageFont.load_default()

        wrap_width = max(20, img_width // max(1, self.font_size // 2))
        wrapped = []
        for line in lines:
            wrapped += textwrap.wrap(line, width=wrap_width) or [""]
        line_height = self.font_size + 6
        text_height = line_height * len(wrapped) + 16

        panel = Image.new(
            "RGB", (img_width, self.vis_image_height + text_height), "white"
        )
        panel.paste(image_row, (0, 0))
        draw = ImageDraw.Draw(panel)
        y = self.vis_image_height + 8
        for line in wrapped:
            draw.text((8, y), line, fill="black", font=font)
            y += line_height
        return panel
