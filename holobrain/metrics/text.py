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

"""Validation metrics for text predictions."""

import json
import logging
import os
from typing import Optional

__all__ = ["TextMetric"]

logger = logging.getLogger(__name__)


class TextMetric:
    """Metric for the text (VQA) branch with optional visualization.

    Shares the ``reset``/``update``/``compute`` interface with
    :class:`ActionMetric`, so it can be passed to ``SimpleTrainer`` directly.

    Args:
        vis_dir: Directory for visualization panels and ``results.jsonl``.
            Visualization is skipped when it is None.
        vis_freq: Render one panel every ``vis_freq`` samples per process.
        vis_image_height: Height each camera view is resized to in a panel.
        font_size: Font size of the rendered text block.
        bgr2rgb: Whether the raw batch images follow the BGR convention.
    """

    def __init__(
        self,
        vis_dir: Optional[str] = None,
        vis_freq: int = 20,
        vis_image_height: int = 256,
        font_size: int = 15,
        bgr2rgb: bool = True,
    ):
        self.vis_dir = vis_dir
        self.vis_freq = vis_freq
        self.vis_image_height = vis_image_height
        self.font_size = font_size
        self.bgr2rgb = bgr2rgb
        self.reset()

    def reset(self):
        self.results = []

    def update(self, batch, model_outputs):
        predictions = self._get_predictions(model_outputs)
        if predictions is None:
            return

        batch_size = len(predictions)
        questions = self._get_batch_field(batch, "question", batch_size)
        answers = self._get_batch_field(batch, "answer", batch_size)
        instructions = self._get_batch_field(batch, "text", batch_size)
        uuids = self._get_batch_field(batch, "uuid", batch_size)
        step_indices = self._get_batch_field(batch, "step_index", batch_size)

        for i in range(batch_size):
            result = dict(
                uuid=uuids[i],
                step_index=step_indices[i],
                instruction=instructions[i],
                question=questions[i],
                gt=answers[i],
                pred=predictions[i],
            )
            if (
                self.vis_dir is not None
                and len(self.results) % self.vis_freq == 0
            ):
                from holobrain.data_visualize.text import TextVisualizer

                TextVisualizer(
                    self.vis_dir,
                    self.vis_image_height,
                    self.font_size,
                    self.bgr2rgb,
                )(batch, i, result)
            self.results.append(result)

    def compute(self, accelerator):
        results = accelerator.gather_for_metrics(
            self.results, use_gather_object=True
        )
        if not accelerator.is_main_process:
            return None

        if self.vis_dir is not None:
            os.makedirs(self.vis_dir, exist_ok=True)
            with open(os.path.join(self.vis_dir, "results.jsonl"), "w") as f:
                for result in results:
                    f.write(json.dumps(result, ensure_ascii=False) + "\n")

        metrics = self.compute_metrics(results)
        logger.info(f"num text samples: {len(results)}")
        if metrics:
            from terminaltables import AsciiTable

            rows = [["metric", "value"]]
            rows += [[k, f"{v:.6f}"] for k, v in metrics.items()]
            logger.info("\n" + AsciiTable(rows).table)
        return metrics

    def compute_metrics(self, results):
        """Compute text metrics over the gathered samples.

        Each element of ``results`` is a dict with ``instruction``,
        ``question``, ``gt`` and ``pred``.

        TODO: implement the scoring, e.g. exact match, BLEU/ROUGE,
        embedding similarity or LLM-as-a-judge.
        """
        return {}

    @staticmethod
    def _get_predictions(model_outputs):
        if not isinstance(model_outputs, dict):
            return None
        predictions = model_outputs.get("text")
        if predictions is None:
            return None
        return [
            "" if pred is None else str(pred).strip() for pred in predictions
        ]

    @staticmethod
    def _get_batch_field(batch, key, batch_size):
        import torch

        values = batch.get(key)
        if values is None:
            return [""] * batch_size
        if isinstance(values, torch.Tensor):
            values = values.tolist()
        elif isinstance(values, str):
            values = [values]
        values = list(values)[:batch_size]
        values += [""] * (batch_size - len(values))
        return ["" if value is None else str(value) for value in values]
