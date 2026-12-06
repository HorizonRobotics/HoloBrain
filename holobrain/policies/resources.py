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

"""Shared checkpoint downloads and resource links for deployment policies."""

import hashlib
import json
import logging
import os
import shutil
import tempfile
from contextlib import ExitStack
from pathlib import Path

from filelock import FileLock

from holobrain.utils.download import download_file
from holobrain.utils.holobrain_utils import (
    collect_urdf_paths,
    link_checkpoint_dir,
)

logger = logging.getLogger(__name__)
DEFAULT_MODEL_CACHE_DIR = "./holobrain_eval_model"


def download_job_ckpt_processor(
    ckpt_url: str,
    processor_name: str,
    output_dir: str,
    model_prefix: str = "model",
) -> None:
    os.makedirs(output_dir, exist_ok=True)

    ckpt_url = ckpt_url.rstrip("/")
    model_url = f"{ckpt_url}/model.safetensors"
    model_config_url = f"{ckpt_url}/{model_prefix}.config.json"
    processor_url = "/".join(
        ckpt_url.split("/")[:-2] + [f"{processor_name}.json"]
    )
    logger.info(
        "model_ckpt: %s\nmodel_config: %s\nprocessor: %s",
        model_url,
        model_config_url,
        processor_url,
    )
    for url in [model_url, model_config_url, processor_url]:
        filename = (
            f"{model_prefix}.safetensors"
            if url == model_url
            else url.split("/")[-1]
        )
        file_name = os.path.join(output_dir, filename)
        download_file(url, file_name)


def download_job_urdf(
    ckpt_url: str,
    config_file: str,
    output_dir: str,
) -> None:
    """Cache referenced URDFs, preserving usable files from legacy links."""
    base_url = "/".join(ckpt_url.rstrip("/").split("/")[:-2])
    found: set[str] = set()
    with open(config_file) as f:
        collect_urdf_paths(json.load(f), found)

    urdf_paths = []
    for urdf_path in sorted(found):
        urdf_path = os.path.normpath(urdf_path)
        if os.path.isabs(urdf_path) or urdf_path.startswith(".."):
            logger.warning("Skip urdf outside of model dir: %s", urdf_path)
            continue
        urdf_paths.append(urdf_path)

    os.makedirs(output_dir, exist_ok=True)
    urdf_cache_dir = os.path.join(output_dir, "urdf")
    with (
        FileLock(os.path.join(output_dir, ".urdf.lock")),
        ExitStack() as stack,
    ):
        staging_dir = None
        if os.path.islink(urdf_cache_dir) and any(
            path.startswith("urdf" + os.sep) for path in urdf_paths
        ):
            staging_dir = stack.enter_context(
                tempfile.TemporaryDirectory(prefix=".urdf-", dir=output_dir)
            )

        for urdf_path in urdf_paths:
            cached = os.path.join(output_dir, urdf_path)
            target = cached
            if staging_dir is not None and urdf_path.startswith(
                "urdf" + os.sep
            ):
                target = os.path.join(staging_dir, urdf_path)
                if os.path.isfile(cached):
                    os.makedirs(os.path.dirname(target), exist_ok=True)
                    shutil.copyfile(cached, target)
            if os.path.isfile(target):
                continue
            download_file(f"{base_url}/{urdf_path}", target)
            if not os.path.isfile(target):
                raise FileNotFoundError(
                    f"Required URDF was not downloaded: {target}"
                )

        # Keep the old link usable until all referenced files are ready.
        if staging_dir is not None:
            previous_target = os.readlink(urdf_cache_dir)
            os.unlink(urdf_cache_dir)
            try:
                os.replace(os.path.join(staging_dir, "urdf"), urdf_cache_dir)
            except OSError:
                os.symlink(previous_target, urdf_cache_dir)
                raise


def link_model_resources(
    model_dir: str,
    vlm_ckpt_dir: str | None = None,
    urdf_dir: str | None = None,
    model_prefix: str = "model",
    *,
    default_ckpt_dir: str | None = None,
) -> None:
    """Prepare resource links while preserving bundled directories."""
    link_checkpoint_dir(
        model_dir,
        vlm_ckpt_dir,
        default=default_ckpt_dir,
        model_prefix=model_prefix,
    )
    if urdf_dir is None:
        return
    source = Path(urdf_dir).expanduser().resolve()
    if not source.is_dir():
        raise FileNotFoundError(
            f"URDF resource directory does not exist: {source}"
        )
    target = Path(model_dir) / "urdf"
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink():
        target.unlink()
    try:
        target.symlink_to(source, target_is_directory=True)
    except FileExistsError:
        if not target.is_dir():
            raise


def prepare_model_dir(
    model_dir: str,
    processor_name: str = "processor",
    model_prefix: str = "model",
    output_dir: str = DEFAULT_MODEL_CACHE_DIR,
    *,
    model_url: str | None = None,
    with_urdf: bool = True,
    vlm_ckpt_dir: str | None = None,
    urdf_dir: str | None = None,
    default_ckpt_dir: str | None = None,
) -> str:
    """Resolve a local export or cache a remote training checkpoint.

    An optional model_url fills missing assets in an explicit local directory.
    Remote model_dir caches are isolated by URL and resource options.
    The preparation lock covers downloads and links so concurrent policies see
    a complete bundle. Individual downloads are atomic and reuse cached files.
    """
    model_dir = os.fspath(model_dir)
    remote = model_dir.startswith(("http://", "https://"))
    if remote:
        if model_url is not None:
            raise ValueError("model_url requires a local model_dir.")
        model_url = model_dir.rstrip("/")
        identity = [model_url, processor_name, model_prefix, with_urdf]
        identity.extend(
            str(Path(source).expanduser().resolve()) if source else None
            for source in (vlm_ckpt_dir, urdf_dir, default_ckpt_dir)
        )
        cache_key = hashlib.sha256(
            json.dumps(identity).encode("utf-8")
        ).hexdigest()[:16]
        cache_root = Path(output_dir).expanduser()
        cache_root.mkdir(parents=True, exist_ok=True)
        model_dir = str(cache_root / cache_key)
        lock_path = cache_root / f".holobrain-model-{cache_key}.lock"
    else:
        lock_path = Path(model_dir) / ".holobrain-model.lock"

    if model_url is not None:
        if not model_url.startswith(("http://", "https://")):
            raise ValueError("model_url must be an HTTP(S) checkpoint URL.")
        Path(model_dir).mkdir(parents=True, exist_ok=True)
        with FileLock(str(lock_path)):
            download_job_ckpt_processor(
                model_url, processor_name, model_dir, model_prefix
            )
            link_model_resources(
                model_dir,
                vlm_ckpt_dir,
                urdf_dir,
                model_prefix,
                default_ckpt_dir=default_ckpt_dir,
            )
            if with_urdf and urdf_dir is None:
                download_job_urdf(
                    model_url,
                    str(Path(model_dir) / f"{processor_name}.json"),
                    model_dir,
                )
    else:
        link_model_resources(
            model_dir,
            vlm_ckpt_dir,
            urdf_dir,
            model_prefix,
            default_ckpt_dir=default_ckpt_dir,
        )
    return model_dir
