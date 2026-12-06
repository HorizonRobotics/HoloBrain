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

"""Lossless namespace migration for bundles exported before the repo rename.

Migration happens before deserialization, independently of the weight loader.
Only names change; architecture settings and tensor payload bytes do not.
The source bundle is never modified. Unchanged resources are linked into an
atomic, locked cache so relative checkpoint and URDF paths keep working.
"""

from __future__ import annotations
import argparse
import fcntl
import hashlib
import json
import logging
import os
import shutil
import struct
import tempfile
from pathlib import Path
from typing import Any, Sequence

logger = logging.getLogger(__name__)

# Longest/specific prefixes must precede the generic package rename.
_MODULE_RENAMES = (
    (
        "projects.holobrain_0_5.configs.transforms",
        "holobrain.dataset.horizon_manipulation.transforms",
    ),
    (
        "robo_orchard_lab.models.holobrain_0_5.layers:ActionFFN",
        "holobrain.models.layers.transformer_layers:FFN",
    ),
    (
        "robo_orchard_lab.models.holobrain_0_5.structure:HoloBrain_Qwen3_5_VLConfig",
        "holobrain.models.structure_qwen3_5:HoloBrain_Qwen3_5_VLConfig",
    ),
    (
        "robo_orchard_lab.models.holobrain_0_5.structure:HoloBrain_Qwen3_5_VL",
        "holobrain.models.structure_qwen3_5:HoloBrain_Qwen3_5_VL",
    ),
    (
        "robo_orchard_lab.models.holobrain_0_5.structure:TextTemplate",
        "holobrain.models.structure:TextTemplate",
    ),
    ("robo_orchard_lab.models.holobrain_0_5", "holobrain.models"),
    (
        "robo_orchard_lab.models.holobrain.layers",
        "holobrain.models.layers.holobrain",
    ),
    ("robo_orchard_lab.models.holobrain", "holobrain.models"),
    ("robo_orchard_lab.models.mixin", "holobrain.models.torch_model"),
    ("robo_orchard_lab", "holobrain"),
)
_DATA_RENAMES = {"embodiedment_mat": "embodiment_mat"}


def rename_identifier(value: str) -> str:
    """Rename a serialized module reference, preserving resource paths."""
    for old, new in _MODULE_RENAMES:
        if value == old or value.startswith((old + ".", old + ":")):
            return new + value[len(old) :]
    return _DATA_RENAMES.get(value, value)


def _rename_tree(value: Any) -> Any:
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            renamed = rename_identifier(key)
            if renamed in result:
                raise ValueError(
                    f"Legacy rename collision: {key!r} -> {renamed!r}"
                )
            result[renamed] = _rename_tree(item)
        return result
    if isinstance(value, list):
        return [_rename_tree(item) for item in value]
    if isinstance(value, str):
        return rename_identifier(value)
    return value


def _has_old_namespace(value: Any) -> bool:
    if isinstance(value, str):
        return value == "robo_orchard_lab" or value.startswith(
            (
                "robo_orchard_lab.",
                "robo_orchard_lab:",
                "projects.holobrain_0_5.",
                "projects.holobrain_0_5:",
            )
        )
    if isinstance(value, dict):
        return any(
            _has_old_namespace(k) or _has_old_namespace(v)
            for k, v in value.items()
        )
    if isinstance(value, list):
        return any(_has_old_namespace(item) for item in value)
    return False


def migrate_config(config: dict) -> dict:
    """Apply known renames only when the config contains the old namespace.

    No fields, layers, defaults, tensor shapes or numerical settings are
    removed or inferred to make a different architecture accept a checkpoint.
    """
    return _rename_tree(config) if _has_old_namespace(config) else config


def migrate_safetensors(source: Path, destination: Path) -> None:
    """Rename header keys/alias metadata and copy tensor bytes unchanged.

    Typical PyTorch keys (e.g. ``decoder.layers.0.weight``) contain no Python
    package names and stay identical. A no-op checkpoint is linked as-is.
    Renaming collisions are errors, including in safetensors alias metadata.
    """
    with source.open("rb") as stream:
        header_size = struct.unpack("<Q", stream.read(8))[0]
        header = json.loads(stream.read(header_size))
        # Tensor descriptors contain dtype/shape/offsets, not identifiers.
        renamed = {}
        for key, descriptor in header.items():
            name = rename_identifier(key)
            if name in renamed:
                raise ValueError(
                    f"Legacy checkpoint rename collision: {key!r} -> {name!r}"
                )
            renamed[name] = (
                _rename_tree(descriptor)
                if key == "__metadata__"
                else descriptor
            )
        if renamed == header:
            destination.symlink_to(source)
            return
        encoded = json.dumps(
            renamed, separators=(",", ":"), ensure_ascii=False
        ).encode()
        encoded += b" " * (-len(encoded) % 8)
        with destination.open("wb") as output:
            output.write(struct.pack("<Q", len(encoded)))
            output.write(encoded)
            shutil.copyfileobj(stream, output, length=8 * 1024 * 1024)


def restore_persistent_buffers(
    model: Any, checkpoint: str | os.PathLike
) -> None:
    """Make formerly persisted ScalarEmbedder frequencies load normally.

    Older exports saved this buffer. Do not discard it or regenerate it from
    current defaults: preserve its recorded values and future save/reloads.
    The normal loader still validates its shape and reports all other keys.
    """
    from safetensors import safe_open

    from holobrain.models.layers.holobrain import ScalarEmbedder

    with safe_open(checkpoint, framework="pt", device="cpu") as weights:
        keys = set(weights.keys())
    for name, module in model.named_modules():
        key = f"{name}.freqs" if name else "freqs"
        if isinstance(module, ScalarEmbedder) and key in keys:
            module._non_persistent_buffers_set.discard("freqs")


def prepare_legacy_bundle(
    directory: str | os.PathLike,
    *,
    config_names: Sequence[str] | None = None,
    cache_root: str | os.PathLike | None = None,
) -> str:
    """Return a migrated local bundle, or the original path for native configs.

    Loaders pass the config filenames they are about to deserialize. If any
    of those contains the old namespace, all legacy JSON files and top-level
    safetensors checkpoints are renamed together. Resources remain at the
    same relative paths. Cache identity includes config contents and source
    file identity/size/timestamps, and concurrent readers share a file lock.

    Unsupported legacy pickle/sharded weights are rejected explicitly rather
    than silently loading an unconverted checkpoint.
    """
    source = Path(directory).absolute()
    configs = {}
    content = {}
    for path in sorted(source.glob("*.json")):
        raw = path.read_bytes()
        content[path.name] = raw
        if b"robo_orchard_lab" in raw or b"projects.holobrain_0_5" in raw:
            parsed = json.loads(raw)
            if _has_old_namespace(parsed):
                configs[path.name] = migrate_config(parsed)
    requested = configs if config_names is None else config_names
    if not any(name in configs for name in requested):
        return os.fspath(directory)

    entries = sorted(source.iterdir())
    if any(p.name.endswith(".index.json") for p in entries):
        raise ValueError(
            "Legacy migration requires an unsharded safetensors checkpoint"
        )
    if any(p.suffix in (".bin", ".pt", ".pth") for p in entries) and not any(
        p.suffix == ".safetensors" for p in entries
    ):
        raise ValueError("Legacy migration requires a safetensors checkpoint")

    digest = hashlib.sha256(b"holobrain-namespace-migration-v1\0")
    digest.update(os.fsencode(source))
    for name, raw in content.items():
        digest.update(name.encode() + b"\0" + raw)
    for entry in entries:
        stat = entry.lstat()
        digest.update(
            repr(
                (
                    entry.name,
                    stat.st_ino,
                    stat.st_size,
                    stat.st_mtime_ns,
                    stat.st_ctime_ns,
                )
            ).encode()
        )
        if entry.is_symlink():
            digest.update(os.fsencode(entry.resolve()))
            if entry.exists():
                digest.update(repr(entry.stat()).encode())

    root = (
        Path(
            cache_root
            or os.environ.get(
                "HOLOBRAIN_LEGACY_CACHE", "~/.cache/holobrain/legacy"
            )
        )
        .expanduser()
        .absolute()
    )
    root.mkdir(parents=True, exist_ok=True)
    target = root / digest.hexdigest()
    with (root / f"{target.name}.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not target.is_dir():
            staging = Path(tempfile.mkdtemp(prefix=".migrate-", dir=root))
            try:
                for entry in entries:
                    output = staging / entry.name
                    if entry.name in configs:
                        output.write_text(
                            json.dumps(configs[entry.name], indent=4) + "\n"
                        )
                    elif entry.suffix == ".safetensors" and entry.is_file():
                        migrate_safetensors(entry, output)
                    else:
                        output.symlink_to(
                            entry, target_is_directory=entry.is_dir()
                        )
                staging.rename(target)
            finally:
                if staging.exists():
                    shutil.rmtree(staging)
            logger.info(
                "Migrated legacy names from %s to %s; tensor values unchanged",
                source,
                target,
            )
    return str(target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", help="Local model/processor bundle")
    parser.add_argument("--cache-root")
    args = parser.parse_args()
    print(prepare_legacy_bundle(args.directory, cache_root=args.cache_root))


if __name__ == "__main__":
    main()
