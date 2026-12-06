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

"""Propagate worker exceptions without entering a training collective."""

import os
import signal
import sys
import threading
import traceback
from contextlib import contextmanager
from datetime import timedelta
from typing import Iterator

from torch.distributed import PrefixStore, TCPStore
from torch.distributed.elastic.multiprocessing.errors import get_error_handler


@contextmanager
def distributed_failure_guard() -> Iterator[None]:
    """Terminate all launched ranks when one raises an uncaught exception.

    Use once at the training entrypoint, before config loading or process
    group initialization. This connects to the launcher's existing store;
    it does not create a process group or synchronize training steps.

    On failure, write the Elastic error file and traceback before notifying
    peers. Then exit without Python/CUDA/DataLoader teardown, which can hang
    after a partial distributed failure. The launcher reaps local workers.
    Single-process runs keep normal Python exception and cleanup semantics.
    """
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        yield
        return

    rank = int(os.environ["RANK"])
    client = TCPStore(
        os.environ["MASTER_ADDR"],
        int(os.environ["MASTER_PORT"]),
        is_master=False,
        timeout=timedelta(seconds=10),
    )
    run_id = os.environ.get("TORCHELASTIC_RUN_ID", "default")
    attempt = os.environ.get("TORCHELASTIC_RESTART_COUNT", "0")
    store = PrefixStore(f"holobrain/failure/{run_id}/{attempt}/", client)
    stopped = threading.Event()
    abort_lock = threading.Lock()
    error_handler = get_error_handler()

    def abort(message: str, record_error: bool = True) -> None:
        # Every observer retains the original traceback in its own node's
        # Elastic summary, even if the local launcher sees this rank first.
        if record_error:
            try:
                raise RuntimeError(message)
            except RuntimeError as error:
                error_handler.record_exception(error)
        print(message, file=sys.stderr, flush=True)
        try:
            # The first error has already been published before this call.
            # Do not wait for peer acknowledgements here: a peer may have
            # failed before it could enter the guard, and waiting for it
            # would recreate the launcher hang this guard is meant to avoid.
            store.set(f"ack/{rank}", "1")
        except Exception as error:
            print(
                f"Rank {rank}: failure acknowledgement incomplete: {error}",
                file=sys.stderr,
                flush=True,
            )
        # torchrun gives each worker its own session/process group. Include
        # DataLoader children: os._exit alone would leave them orphaned.
        if hasattr(os, "getpgrp") and os.getpgrp() == os.getpid():
            os.killpg(os.getpgrp(), signal.SIGKILL)
        os._exit(1)

    def watch() -> None:
        while not stopped.wait(0.2):
            try:
                if store.check(["first_error"]):
                    message = store.get("first_error").decode()
                    with abort_lock:
                        abort(message)
            except Exception:
                if not stopped.is_set():
                    with abort_lock:
                        abort(
                            f"Rank {rank}: failure notification store lost.\n"
                            + traceback.format_exc()
                        )
                return

    monitor = threading.Thread(
        target=watch, name="distributed-failure-monitor", daemon=True
    )
    monitor.start()
    try:
        yield
        store.set(f"done/{rank}", "1")
        done = [f"done/{i}" for i in range(world_size)]
        # Poll rather than block on this connection: the monitor must remain
        # able to read failures while another rank is still finishing work.
        while not store.check(done):
            stopped.wait(0.2)
    except BaseException as error:
        if isinstance(error, SystemExit) and error.code in (None, 0):
            raise
        with abort_lock:
            # Persist this rank's real exception before any peer can exit.
            error_handler.record_exception(error)
            message = (
                f"Original failure on rank {rank}:\n{traceback.format_exc()}"
            )
            own_message = message
            print(message, file=sys.stderr, flush=True)
            try:
                message = store.compare_set(
                    "first_error", "", message
                ).decode()
            except Exception as notify_error:
                print(
                    f"Rank {rank}: could not notify peers: {notify_error}",
                    file=sys.stderr,
                    flush=True,
                )
            abort(message, record_error=message != own_message)
    finally:
        stopped.set()
        monitor.join(timeout=1)
