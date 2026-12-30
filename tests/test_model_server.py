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

"""Check standalone model serving without binding a port or loading weights."""

import importlib
import json
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from holobrain.models.mixin import ModelMixin
from holobrain.models.processor import HoloBrainProcessorCfg


@pytest.fixture
def model_server(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "projects/deploy")
    )
    return importlib.import_module("model_server")


def test_processor_selection(model_server, tmp_path):
    for name in (
        "model.config.json",
        "config.json",
        "arm_inference.config.json",
    ):
        (tmp_path / name).touch()
    with pytest.raises(ValueError, match="no processor"):
        model_server.resolve_model_processor(tmp_path, None)

    (tmp_path / "arm_processor.json").touch()
    resolve = model_server.resolve_model_processor
    assert resolve(tmp_path, None) == "arm_processor.json"
    (tmp_path / "second.json").touch()
    with pytest.raises(ValueError, match="multiple processor"):
        resolve(tmp_path, None)
    for name in ("arm_processor", "arm_processor.json"):
        assert resolve(tmp_path, name) == "arm_processor.json"


def _upload(array):
    stream = BytesIO()
    np.save(stream, array)
    stream.seek(0)
    return stream, "array.npy"


def test_serve_robot_request(model_server, tmp_path, monkeypatch):
    from gevent import pywsgi

    cfg = HoloBrainProcessorCfg(
        cam_names=["head"], joint_names=["a", "b", "c"], transforms=[]
    )
    (tmp_path / "arm_processor.json").write_text(cfg.model_dump_json())

    model = torch.nn.Module()
    model.forward = Mock(
        return_value=[
            {"pred_actions": torch.tensor([[[[1.0], [2.0], [3.0]]]])}
        ]
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(ModelMixin, "load_model", Mock(return_value=model))
    monkeypatch.setattr(model_server, "listen_for_reset", lambda event: None)
    server = Mock()
    monkeypatch.setattr(pywsgi, "WSGIServer", server)
    model_server.main(
        [
            "--model_dir",
            str(tmp_path),
            "--port",
            "6080",
            "--server_name",
            "robot",
            "--interpolation",
            "1",
        ]
    )
    server.return_value.serve_forever.assert_called_once_with()
    address, app = server.call_args.args
    assert address == ("", 6080)
    assert [rule.rule for rule in app.url_map.iter_rules()] == ["/robot"]
    client = app.test_client()
    invalid = client.post("/robot", data={"instruction": "pick"})
    assert invalid.status_code == 400
    assert invalid.get_json() == {"error": "Missing key: head_color"}
    model.forward.assert_not_called()

    timestamp = 1794997143123456789
    response = client.post(
        "/robot",
        data={
            "instruction": "pick",
            "timestamp_ns": str(timestamp),
            "head_color": _upload(np.zeros((2, 2, 3), np.uint8)),
            "head_depth": _upload(np.full((2, 2), 750, np.uint16)),
            "head_intrinsic": _upload(np.eye(3, 4)),
            "arm_state": json.dumps({"name": ["c", "a"], "position": [6, 4]}),
            "hand": json.dumps({"name": ["b"], "position": [5]}),
        },
    )
    assert response.status_code == 200, response.get_json()
    assert response.get_json() == {
        "arm_actions": [[3, 1]],
        "hand_actions": [[2]],
        "timestamp_ns": timestamp,
    }
    batch = model.forward.call_args.args[0]
    assert batch["text"] == "pick"
    np.testing.assert_array_equal(batch["joint_state"], [[4, 5, 6]])
    np.testing.assert_allclose(batch["depths"][0], 0.75)
    np.testing.assert_array_equal(batch["intrinsic"][0], np.eye(4))
