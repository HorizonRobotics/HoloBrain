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

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def robotwin_eval_module():
    repo_root = Path(__file__).resolve().parents[1]
    common_dir = repo_root / "projects/v0.5"
    for path in [repo_root, common_dir]:
        sys.path.insert(0, str(path))
    sys.modules.pop("robotwin_eval", None)
    try:
        yield importlib.import_module("robotwin_eval")
    finally:
        sys.modules.pop("robotwin_eval", None)
        for path in [repo_root, common_dir]:
            sys.path.remove(str(path))


def _run_eval_tasks(
    module,
    tmp_path,
    monkeypatch,
    summary_line="Success rate: 1 / 2 => 50.0%",
    **arg_overrides,
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("CLUSTER", raising=False)
    robotwin_root = tmp_path / "robotwin"
    (robotwin_root / "script").mkdir(parents=True)
    (robotwin_root / "script/eval_policy.py").write_text(
        "",
        encoding="utf-8",
    )
    policy_config_path = tmp_path / "holobrain/policies/robotwin/deploy.yml"
    policy_config_path.parent.mkdir(parents=True)
    policy_config_path.write_text("", encoding="utf-8")
    captured = {}

    def fake_run(command, env, cwd, stdout, stderr):
        captured["command"] = command
        captured["env"] = env
        captured["cwd"] = cwd
        stdout.write(f"{summary_line}\n")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    arg_values = dict(
        task_config="demo_clean",
        task_names="place_empty_cup",
        model_config="/tmp/model",
        model_processor="robotwin2_0_processor",
        model_prefix="model",
        vlm_ckpt_dir="/tmp/ckpt",
        urdf_dir="/tmp/urdf",
        test_num=2,
        robotwin_root=str(robotwin_root),
        policy_config_path=str(policy_config_path),
    )
    arg_values.update(arg_overrides)

    results = module.eval_tasks(
        1, ["place_empty_cup"], SimpleNamespace(**arg_values)
    )
    return results, captured, robotwin_root, policy_config_path


def test_robotwin_eval_runs_subprocess_from_robotwin_root(
    robotwin_eval_module,
    tmp_path,
    monkeypatch,
):
    results, captured, robotwin_root, policy_config_path = _run_eval_tasks(
        robotwin_eval_module,
        tmp_path,
        monkeypatch,
    )

    command = captured["command"]
    assert results == {
        "place_empty_cup": {
            "success_rate": 50.0,
            "num_success": 1,
            "num_tested": 2,
        }
    }
    assert captured["cwd"] == str(robotwin_root.resolve())
    assert captured["env"]["CUDA_VISIBLE_DEVICES"] == "1"
    assert command[:4] == [
        "python3",
        str((robotwin_root / "script/eval_policy.py").resolve()),
        "--config",
        str(policy_config_path.resolve()),
    ]
    assert command[command.index("--vlm_ckpt_dir") + 1] == "/tmp/ckpt"
    assert command[command.index("--urdf_dir") + 1] == "/tmp/urdf"


@pytest.mark.parametrize(
    "summary_line",
    [
        # Patched eval_policy.py in the eval-suite image.
        "Success rate: 1/2 => 50.0%, current seed: 7",
        # Upstream RoboTwin, which colourises the numbers.
        "Success rate: \x1b[96m1/2\x1b[0m => \x1b[95m50.0%\x1b[0m, "
        "current seed: \x1b[90m7\x1b[0m",
    ],
    ids=["plain", "ansi"],
)
def test_robotwin_eval_parses_success_rate_with_or_without_ansi(
    robotwin_eval_module,
    tmp_path,
    monkeypatch,
    summary_line,
):
    results, _, _, _ = _run_eval_tasks(
        robotwin_eval_module,
        tmp_path,
        monkeypatch,
        summary_line=summary_line,
    )

    assert results == {
        "place_empty_cup": {
            "success_rate": 50.0,
            "num_success": 1,
            "num_tested": 2,
        }
    }


def test_robotwin_eval_omits_unset_overrides(
    robotwin_eval_module,
    tmp_path,
    monkeypatch,
):
    _, captured, _, _ = _run_eval_tasks(
        robotwin_eval_module,
        tmp_path,
        monkeypatch,
        vlm_ckpt_dir=None,
        urdf_dir=None,
    )

    command = captured["command"]
    assert None not in command
    assert "--vlm_ckpt_dir" not in command
    assert "--urdf_dir" not in command
    assert not any(token.startswith("--sample_") for token in command)


def test_robotwin_eval_lists_tasks_from_robotwin_root(
    robotwin_eval_module,
    tmp_path,
):
    env_dir = tmp_path / "robotwin/envs"
    env_dir.mkdir(parents=True)
    (env_dir / "place_empty_cup.py").write_text("", encoding="utf-8")
    (env_dir / "_base_task.py").write_text("", encoding="utf-8")
    (env_dir / "README.md").write_text("", encoding="utf-8")

    assert robotwin_eval_module._list_robotwin_tasks(
        tmp_path / "robotwin"
    ) == ["place_empty_cup"]


def test_robotwin_eval_leaves_checkpoint_environment_to_model_loader(
    robotwin_eval_module, tmp_path, monkeypatch
):
    monkeypatch.setenv("HOLOBRAIN_CKPT_BASE", "checkpoint-source")
    _, captured, _, _ = _run_eval_tasks(
        robotwin_eval_module, tmp_path, monkeypatch, vlm_ckpt_dir=None
    )
    assert "--vlm_ckpt_dir" not in captured["command"]


def test_robotwin_eval_forwards_sampling(
    robotwin_eval_module, tmp_path, monkeypatch
):
    _, captured, _, _ = _run_eval_tasks(
        robotwin_eval_module,
        tmp_path,
        monkeypatch,
        sample_temperature=0.0,
        sample_top_k=0,
        sample_top_p=0.95,
    )
    command = captured["command"]
    overrides_index = command.index("--overrides")
    for option, value in (
        ("temperature", "0.0"),
        ("top_k", "0"),
        ("top_p", "0.95"),
    ):
        option_index = command.index(f"--sample_{option}")
        assert option_index > overrides_index
        assert command[option_index + 1] == value


@pytest.mark.parametrize(
    "sampling", [False, True], ids=["omitted", "explicit"]
)
def test_robotwin_policy_factory_forwards_sampling(monkeypatch, sampling):
    from holobrain.policies.robotwin import deploy_policy

    # Nondefault loaded fields distinguish preservation from forced defaults.
    decoder = SimpleNamespace(temperature=0.7, top_k=23, top_p=0.8)
    pipeline = SimpleNamespace(
        model=SimpleNamespace(decoder=decoder, eval=lambda: None)
    )
    policy_type = deploy_policy.HoloBrainPolicy
    monkeypatch.setattr(
        deploy_policy,
        "HoloBrainPolicy",
        lambda *args, **kwargs: policy_type(
            *args, pipeline=pipeline, **kwargs
        ),
    )
    overrides = (
        dict(sample_temperature=0.0, sample_top_k=0, sample_top_p=0.95)
        if sampling
        else {}
    )
    deploy_policy.get_model(
        {
            "model_config": "/unused",
            "model_processor": "robotwin2_0_processor",
            "vlm_ckpt_dir": None,
            "urdf_dir": None,
            "model_prefix": "model",
            "load_impl": "native",
            **overrides,
        }
    )

    assert (decoder.temperature, decoder.top_k, decoder.top_p) == (
        (0.0, 0, 0.95) if sampling else (0.7, 23, 0.8)
    )
