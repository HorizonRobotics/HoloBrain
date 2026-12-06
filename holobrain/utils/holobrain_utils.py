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

import fcntl
import gc
import importlib
import json
import logging
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from holobrain.utils.download import download_file

logger = logging.getLogger(__file__)


@contextmanager
def freeze_startup_heap(enabled: bool = False) -> Iterator[None]:
    """Exclude prepared model/dataset objects from cyclic GC during training.

    Enter after preparation and before creating a DataLoader iterator or
    autograd graph. New objects retain normal GC; frozen cycles remain alive
    until exit. Do not change the process GC policy concurrently.

    Args:
        enabled (bool, optional): Freeze until context exit. Default is False.
    """
    if not enabled:
        yield
        return
    if not gc.isenabled() or gc.get_freeze_count():
        raise RuntimeError("GC freeze requires an enabled, unfrozen heap")
    gc.collect()
    gc.freeze()
    try:
        yield
    finally:
        gc.unfreeze()


def load_config(config_file):
    assert config_file.endswith(".py")
    config_dir, module_name = os.path.split(config_file)
    sys.path.insert(0, config_dir)
    module_name = module_name[:-3]
    spec = importlib.util.spec_from_file_location(module_name, config_file)
    config = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(config)
    return config


def parse_kwargs(raw):
    """Read a --kwargs value, either a JSON file path or a JSON string."""
    if raw is None:
        return {}
    if os.path.isfile(raw):
        with open(raw, "r") as f:
            return json.load(f)
    return json.loads(raw)


def resolve_config(
    config_module, model_version=None, pretrain=False, kwargs=None
):
    """Flatten a config module into the dict the build_* functions take.

    Merge order is fixed and independent of how the flags were passed:
    base config, then the MODEL_VERSIONS entry, then the PRETRAIN overlay,
    then `kwargs`. So pretraining always wins over the model version --
    notably `checkpoint`, which a version pins to its finetuned weights and
    pretraining has to clear -- and an explicit --kwargs wins over both.

    `model_version` also accepts the same name inside `kwargs`, so a
    cluster job can select it through --kwargs alone; the explicit argument
    wins. It is recorded on the returned config by this function alone, so
    what it reports is always what it applied. A module that defines
    neither MODEL_VERSIONS nor DEFAULT_MODEL_VERSION is merged exactly as
    before.
    """
    config = dict(config_module.config)
    kwargs = dict(kwargs or {})

    # Popped before the `or`, never inside it: short-circuiting would leave
    # a stale copy in kwargs to overwrite what was actually applied.
    kwargs_model_version = kwargs.pop("model_version", None)
    model_version = model_version or kwargs_model_version

    versions = getattr(config_module, "MODEL_VERSIONS", {})
    if model_version is None:
        model_version = getattr(config_module, "DEFAULT_MODEL_VERSION", None)
    if model_version is not None:
        if model_version not in versions:
            raise KeyError(
                f"Unknown model version {model_version!r}. "
                f"Available: {sorted(versions)}"
            )
        config.update(versions[model_version])

    if pretrain:
        overlay = getattr(config_module, "PRETRAIN", None)
        if overlay is None:
            raise KeyError(
                f"{config_module.__name__} defines no PRETRAIN overlay."
            )
        config.update(overlay)
    # Written after every overlay, so it cannot disagree with what was
    # actually applied.
    if model_version is not None:
        config["model_version"] = model_version

    config.update(kwargs)
    return config


def link_checkpoint_dir(
    model_dir: str | os.PathLike,
    source: str | os.PathLike | None = None,
    *,
    default: str | None = None,
    model_prefix: str = "model",
) -> None:
    """Link checkpoints, retaining bundles and repairing stale links."""
    resolved = source or default
    if resolved is None:
        return
    model_dir = Path(model_dir)
    config_file = model_dir / f"{model_prefix}.config.json"
    if model_prefix != "model" and config_file.is_file():
        with config_file.open() as f:
            config = json.load(f)
        reference = config.get("vlm_pretrain") or (
            config.get("text_encoder") or {}
        ).get("name", "")
        if reference.startswith(f"{model_prefix}/ckpt/"):
            model_dir /= model_prefix
    target = model_dir / "ckpt"
    if target.is_dir() and (
        target.is_symlink()
        or all(not p.is_symlink() or p.exists() for p in target.iterdir())
    ):
        return
    root = Path(resolved).expanduser().absolute()
    if not root.is_dir() and source is None:
        return  # The legacy ./ckpt fallback is optional.
    model_dir.mkdir(parents=True, exist_ok=True)
    # Several evaluation workers may prepare the same cache concurrently.
    with (model_dir / ".ckpt.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if target.is_symlink() and target.is_dir():
            return
        links = (
            {
                p: root / p.name
                for p in target.iterdir()
                if p.is_symlink() and not p.exists()
            }
            if target.is_dir()
            else {target: root}
        )
        for link, resource in links.items():
            if not resource.is_dir():
                raise FileNotFoundError(
                    f"Cannot repair checkpoint link {link}: "
                    f"resource directory does not exist: {resource}"
                )
        for link, resource in links.items():
            if link.is_symlink():
                link.unlink()
            link.symlink_to(resource, target_is_directory=True)


def collect_urdf_paths(node, found):
    """Collect the `urdf` values of a processor/inference config tree."""
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "urdf" and isinstance(value, str):
                found.add(value)
            else:
                collect_urdf_paths(value, found)
    elif isinstance(node, list):
        for value in node:
            collect_urdf_paths(value, found)


def load_checkpoint(
    model,
    checkpoint=None,
    accelerator=None,
    *,
    force_download: bool = False,
    cache_prefix: str = "_",
    **kwargs,
):
    """Load weights with optional remote refresh and cache-name isolation."""
    import torch

    if checkpoint is None:
        return

    logger.info(f"load checkpoint: {checkpoint}")
    if checkpoint.startswith("http"):
        file_name = cache_prefix + checkpoint.split("/")[-1]
        download_file(checkpoint, file_name, force_download=force_download)
        checkpoint = file_name

    if checkpoint.endswith(".safetensors"):
        from safetensors.torch import load_model

        missing_keys, unexpected_keys = load_model(
            model, checkpoint, strict=False, **kwargs
        )
    else:
        state_dict = torch.load(checkpoint, weights_only=True)
        if "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]
        missing_keys, unexpected_keys = model.load_state_dict(
            state_dict, strict=False, **kwargs
        )
    if accelerator is None or accelerator.is_main_process:
        logger.info(
            f"num of missing_keys: {len(missing_keys)},"
            f"num of unexpected_keys: {len(unexpected_keys)}"
        )
        logger.info(
            f"missing_keys:\n {missing_keys}\n"
            f"unexpected_keys:\n {unexpected_keys}"
        )
