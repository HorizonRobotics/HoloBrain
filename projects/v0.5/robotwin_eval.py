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

import argparse
import json
import logging
import multiprocessing
import os
import re
import subprocess
import sys
from pathlib import Path

import torch

from holobrain.utils import log_basic_config

logger = logging.getLogger(__file__)

# Upstream RoboTwin colourises the summary line; the patched eval_policy.py in
# our eval-suite image prints it plain. Strip SGR codes so both parse.
ANSI_SGR_RE = re.compile(r"\x1b\[[0-9;]*m")
SUCCESS_RATE_RE = re.compile(
    r"Success rate:\s*(\d+)\s*/\s*(\d+)\s*=>\s*([\d.]+)%"
)

# Tasks the expert planner practically cannot solve on a given embodiment. It
# rejects seed after seed, so they burn the whole seed budget and either never
# finish or report a rate measured over a handful of episodes. Skip them
# outright rather than pay hours for a number that gets discarded anyway.
EXCLUDED_TASKS_BY_TASK_CONFIG = {
    "demo_clean_ur5-wsg": (
        "put_bottles_dustbin",
        "handover_block",
        "put_object_cabinet",
    ),
}


def _default_policy_config_path():
    source_tree_path = (
        Path(__file__).resolve().parents[2]
        / "holobrain/policies/robotwin/deploy_policy.yml"
    )
    if source_tree_path.exists():
        return source_tree_path
    return Path("holobrain/policies/robotwin/deploy_policy.yml")


def _resolve_path(path):
    return Path(path).expanduser().resolve()


def _append_override(command, key, value):
    if value is None:
        return
    command.extend([key, str(value)])


def _list_robotwin_tasks(robotwin_root):
    env_dir = _resolve_path(robotwin_root) / "envs"
    return [
        x[:-3]
        for x in os.listdir(env_dir)
        if x.endswith(".py") and not x.startswith("_")
    ]


def allocate_tasks_to_workers(task_names, num_gpus, processes_per_gpu=1):
    """Round-robin tasks over num_gpus * processes_per_gpu workers.

    Worker slots are ordered GPU-major so that a short task list spreads
    across every GPU before any GPU takes a second process.
    """
    if num_gpus < 1:
        raise ValueError("num_gpus must be >= 1.")
    if processes_per_gpu < 1:
        raise ValueError("processes_per_gpu must be >= 1.")
    if not task_names:
        return []
    worker_gpu_ids = [
        gpu_id for _ in range(processes_per_gpu) for gpu_id in range(num_gpus)
    ]
    worker_gpu_ids = worker_gpu_ids[: len(task_names)]
    allocated = [(gpu_id, []) for gpu_id in worker_gpu_ids]
    for index, task_name in enumerate(task_names):
        allocated[index % len(allocated)][1].append(task_name)
    return allocated


def eval_tasks(gpu_id, task_names, args, results=None):
    if_cluster = os.environ.get("CLUSTER") is not None
    if results is None:
        results = {}
    robotwin_root = _resolve_path(getattr(args, "robotwin_root", "."))
    policy_config_path = _resolve_path(
        getattr(args, "policy_config_path", None)
        or _default_policy_config_path()
    )
    for task_name in task_names:
        if not if_cluster:
            log_dir = f"eval_result/{task_name}/{args.task_config}"
        else:
            log_dir = f"eval_result/{task_name}/{args.task_config}"
        os.makedirs(log_dir, exist_ok=True)
        log_file = os.path.join(log_dir, "log.txt")
        logger.info(f"Start to eval task[{task_name}], log file: {log_file}")
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        command = [
            "python3",
            str(robotwin_root / "script/eval_policy.py"),
            "--config",
            str(policy_config_path),
            "--overrides",
            "--task_config",
            args.task_config,
            "--task_name",
            task_name,
            "--model_config",
            args.model_config,
            "--model_processor",
            args.model_processor,
            "--model_prefix",
            args.model_prefix,
            "--test_num",
            str(args.test_num),
            "--load_impl",
            getattr(args, "load_impl", "native"),
        ]
        _append_override(
            command,
            "--vlm_ckpt_dir",
            str(Path(args.vlm_ckpt_dir).expanduser().absolute())
            if args.vlm_ckpt_dir
            else None,
        )
        _append_override(command, "--urdf_dir", args.urdf_dir)
        for name in ("sample_temperature", "sample_top_k", "sample_top_p"):
            _append_override(command, f"--{name}", getattr(args, name, None))
        with open(log_file, "w", encoding="utf-8") as f:
            ret = subprocess.run(
                command,
                env=env,
                cwd=str(robotwin_root),
                stdout=f,
                stderr=subprocess.STDOUT,
            )
        if ret.returncode == 0:
            with open(log_file, "r", encoding="utf-8") as f:
                output = f.read().strip().split("\n")
            for out in output[::-1]:
                out = ANSI_SGR_RE.sub("", out)
                if "Success rate" in out:
                    match = SUCCESS_RATE_RE.search(out)
                    if match:
                        num_success = int(match.group(1))
                        num_tested = int(match.group(2))
                        results[task_name] = {
                            "success_rate": float(match.group(3)),
                            "num_success": num_success,
                            "num_tested": num_tested,
                        }
                        logger.info(
                            f"{task_name}: tested "
                            f"{num_tested}/{args.test_num} episodes, {out}"
                        )
                        if num_tested < args.test_num:
                            logger.warning(
                                f"Task[{task_name}] only completed "
                                f"{num_tested}/{args.test_num} episodes; its "
                                f"success rate is unreliable and is excluded "
                                f"from the mean."
                            )
                    else:
                        logger.error(
                            f"Failed to parse result for task {task_name}"
                        )
                        results[task_name] = {
                            "success_rate": 0.0,
                            "num_success": 0,
                            "num_tested": 0,
                        }
                    break
        else:
            logger.info(
                f"Fail to eval task[{task_name}] with returncode {ret.returncode}"  # noqa: E501
            )
    return results


if __name__ == "__main__":
    log_basic_config(
        format="%rank %(asctime)s %(levelname)s %(filename)s:%(lineno)d | %(message)s",  # noqa: E501
        level=logging.INFO,
    )

    parser = argparse.ArgumentParser()
    parser.add_argument("--task_config", type=str)
    parser.add_argument("--model_config", type=str)
    parser.add_argument(
        "--model_processor", type=str, default="robotwin2_0_processor"
    )
    parser.add_argument("--sample_temperature", type=float, default=None)
    parser.add_argument("--sample_top_k", type=int, default=None)
    parser.add_argument("--sample_top_p", type=float, default=None)
    parser.add_argument("--model_prefix", type=str, default="model")
    parser.add_argument("--task_names", type=str, default=None)
    parser.add_argument("--vlm_ckpt_dir", type=str, default=None)
    parser.add_argument("--urdf_dir", type=str, default=None)
    parser.add_argument("--test_num", type=int, default=100)
    parser.add_argument(
        "--load_impl",
        type=str,
        choices=("native", "accelerate"),
        default="native",
        help=(
            "Weight loader; legacy namespace migration runs automatically "
            "before loading."
        ),
    )
    parser.add_argument("--processes_per_gpu", type=int, default=1)
    parser.add_argument(
        "--robotwin_root",
        type=str,
        default=".",
        help="Local RobotWin checkout root. Defaults to current directory.",
    )
    parser.add_argument(
        "--policy_config_path",
        type=str,
        default=None,
        help=(
            "Path to holobrain/policies/robotwin/deploy_policy.yml. "
            "Defaults to this script's sibling config."
        ),
    )
    args = parser.parse_args()

    logger.info("\n" + json.dumps(vars(args), indent=4))

    task_names = args.task_names
    all_task_names = _list_robotwin_tasks(args.robotwin_root)
    if task_names is None:
        task_names = all_task_names
    else:
        task_names = task_names.strip().split(",")

    num_gpus = torch.cuda.device_count()
    if num_gpus == 0:
        raise RuntimeError("No GPUs found! Please check CUDA availability.")

    excluded_task_names = set(
        EXCLUDED_TASKS_BY_TASK_CONFIG.get(args.task_config, ())
    )
    valid_task_names = []
    for task_name in task_names:
        if task_name not in all_task_names:
            logger.warning(f"Task {task_name} is invalid !!")
            continue
        if task_name in excluded_task_names:
            logger.warning(
                f"Skip task[{task_name}] under task_config "
                f"[{args.task_config}]: the expert planner cannot reliably "
                f"solve it on this embodiment."
            )
            continue
        valid_task_names.append(task_name)

    logger.info(
        f"Found {num_gpus} GPUs. Distributing {len(valid_task_names)} tasks "
        f"with {args.processes_per_gpu} process(es) per GPU..."
    )
    tasks_allocated = allocate_tasks_to_workers(
        valid_task_names,
        num_gpus,
        args.processes_per_gpu,
    )

    if len(tasks_allocated) > 1:
        processes = []
        manager = multiprocessing.Manager()
        results = manager.dict()
        for worker_id, (gpu_id, task_names_per_worker) in enumerate(
            tasks_allocated
        ):
            logger.info(
                f"worker {worker_id} (gpu {gpu_id}): {task_names_per_worker}"
            )
            p = multiprocessing.Process(
                target=eval_tasks,
                args=(gpu_id, task_names_per_worker, args, results),
            )
            p.start()
            processes.append(p)

        for p in processes:
            p.join()
        results = dict(results)
    elif tasks_allocated:
        gpu_id, worker_task_names = tasks_allocated[0]
        results = eval_tasks(gpu_id, worker_task_names, args)
    else:
        results = {}
    results = dict(sorted(results.items()))

    # A task that ran out of expert-planner seed attempts stops early, so its
    # rate can come from a single episode -- or none. Averaging those in would
    # let a 1-episode sample swing the benchmark as hard as a 50-episode one.
    complete = {
        name: r["success_rate"]
        for name, r in results.items()
        if r["num_tested"] >= args.test_num
    }
    incomplete = {
        name: r for name, r in results.items() if name not in complete
    }
    missing = [x for x in valid_task_names if x not in results]

    summary = {
        "success_rate": {
            name: r["success_rate"] for name, r in results.items()
        },
        "num_tested": {name: r["num_tested"] for name, r in results.items()},
        "test_num_per_task": args.test_num,
        "num_tasks_in_mean": len(complete),
        "mean": sum(complete.values()) / len(complete) if complete else None,
    }
    if incomplete:
        summary["excluded_incomplete"] = {
            name: f"{r['num_success']}/{r['num_tested']}"
            for name, r in incomplete.items()
        }
    if missing:
        summary["excluded_no_result"] = missing

    if incomplete:
        logger.warning(
            "Excluded %d task(s) from the mean for running fewer than %d "
            "episodes: %s",
            len(incomplete),
            args.test_num,
            ", ".join(
                f"{name} ({r['num_tested']} episodes)"
                for name, r in incomplete.items()
            ),
        )
    if missing:
        logger.warning(
            "No result reported for %d task(s): %s",
            len(missing),
            ", ".join(missing),
        )
    if not complete:
        logger.error(
            "No task completed all %d episodes; mean is undefined.",
            args.test_num,
        )

    logger.info(json.dumps(summary, indent=4))

    if not complete:
        # Exiting 0 here would hand the job scheduler a valid-looking summary
        # whose mean is null, which reads as "score 0" rather than "the run
        # produced nothing".
        sys.exit(1)
