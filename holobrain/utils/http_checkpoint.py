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

"""Stage HTTP directory checkpoints for Accelerate's local state loader."""

import logging
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import torch.distributed as dist
from accelerate import Accelerator
from accelerate.utils import broadcast_object_list, gather_object
from torch.distributed.distributed_c10d import _get_default_store

from holobrain.utils.download import (
    download_http_directory as download_http_checkpoint,
)

logger = logging.getLogger(__name__)


def load_http_checkpoint(
    accelerator: Accelerator, input_dir: str, cache_dir: str, **kwargs
) -> None:
    """Download once per node and load only after every download succeeds."""
    staging = None
    error = None
    store = None
    if dist.is_initialized() and dist.get_world_size() > 1:
        # Rendezvous before any node starts downloading. Reuse the process
        # group's store (including file-based rendezvous), without another
        # server or a dependency on torchrun environment variables.
        invocation = broadcast_object_list([uuid4().hex])[0]
        store = dist.PrefixStore(
            f"holobrain/http-resume/{invocation}/", _get_default_store()
        )
    try:
        if accelerator.is_local_main_process:
            # Never mix stale cache files or freshly initialized state with
            # a resume checkpoint. Each invocation gets its own directory.
            try:
                Path(cache_dir).mkdir(parents=True, exist_ok=True)
                staging = TemporaryDirectory(prefix="http-", dir=cache_dir)
                logger.info("Staging %s in %s", input_dir, staging.name)
                download_http_checkpoint(input_dir, staging.name)
            except Exception as exc:
                # All ranks must participate in this collective, including
                # nodes where HTTP or disk IO failed, before any rank loads.
                error = exc
        if store is not None:
            # check() is nonblocking: long HTTP transfers must not consume
            # the training process group's collective or Store.wait timeout.
            store.set(str(dist.get_rank()), "ready")
            ready = [str(rank) for rank in range(dist.get_world_size())]
            while not store.check(ready):
                time.sleep(0.1)
        results = gather_object(
            [
                (
                    staging.name if staging else None,
                    str(error) if error else None,
                )
            ]
        )
        if store is not None:
            # Every peer has left the readiness loop before this collective
            # completes. Unique invocation keys also isolate repeated loads.
            store.delete_key(str(dist.get_rank()))
        for rank, (_, failure) in enumerate(results):
            if failure is not None:
                raise RuntimeError(
                    f"HTTP checkpoint download failed on rank {rank} "
                    f"for {input_dir}: {failure}"
                ) from error
        local_main_rank = (
            accelerator.process_index - accelerator.local_process_index
        )
        local_dir = results[local_main_rank][0]
        accelerator.load_state(local_dir, **kwargs)
        # A local main rank must not remove files still used by its peers.
        accelerator.wait_for_everyone()
    finally:
        if staging is not None:
            staging.cleanup()
