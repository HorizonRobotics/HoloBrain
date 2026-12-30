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

"""Serve one HoloBrain policy over HTTP for a real-world robot."""

from __future__ import annotations
import argparse
import json
import logging
import sys
import threading
from pathlib import Path

from flask import Flask, Response, jsonify, request

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from holobrain.policies.horizon_realworld import (  # noqa: E402
    HoloBrainPolicy,
)

logger = logging.getLogger(__name__)


def positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="HoloBrain Model Server",
        allow_abbrev=False,
    )
    parser.add_argument(
        "--port",
        type=int,
        default=6050,
        help="Port to run the server on.",
    )
    parser.add_argument(
        "--server_name",
        type=str,
        default="holobrain",
        help="Route name for the inference endpoint.",
    )
    parser.add_argument(
        "--model_dir",
        type=Path,
        default=Path("model"),
        help="Local model directory.",
    )
    parser.add_argument(
        "--model_url",
        type=str,
        default=None,
        help="Training checkpoint URL used to fill missing model files.",
    )
    parser.add_argument(
        "--model_processor",
        type=str,
        default=None,
        help=(
            "Processor json name, with or without .json. Required for "
            "--model_url downloads unless model_dir already contains a single "
            "processor json."
        ),
    )
    parser.add_argument(
        "--compile_decoder",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Compile the decoder for inference (disabled by default).",
    )
    parser.add_argument(
        "--vlm_ckpt_dir",
        type=Path,
        default=None,
        help="Optional VLM checkpoint directory to link as model_dir/ckpt.",
    )
    parser.add_argument(
        "--urdf_dir",
        type=Path,
        default=None,
        help="Optional URDF directory to link as model_dir/urdf.",
    )
    parser.add_argument("--clip_action_len", "-c", type=int, default=None)
    parser.add_argument(
        "--simulated_delay_horizon",
        "-d",
        type=int,
        default=None,
        help=(
            "Simulate RTC during synchronous inference using the previous "
            "clipped suffix. Horizon is in model prediction steps; "
            "0 or omission disables simulation."
        ),
    )
    parser.add_argument(
        "--interpolation",
        type=positive_float,
        default=200 / 30,
        help="Interpolation ratio between model and real-world action rates.",
    )
    parser.add_argument(
        "--max_action_delta",
        type=positive_float,
        default=None,
        help=(
            "Optional max per-dimension action change between adjacent output "
            "steps. Extra steps are linearly inserted when exceeded."
        ),
    )
    parser.add_argument(
        "--sample_temperature",
        type=float,
        default=None,
        help=(
            "Sampling temperature: token temperature for discrete decoding "
            "(0 is greedy), or initial Gaussian noise scale for diffusion "
            "(0 starts at the mean). Overrides the checkpoint default."
        ),
    )
    parser.add_argument(
        "--sample_top_k",
        type=int,
        default=None,
        help=(
            "Token sampling top-k for the discrete decoder; 0 keeps every "
            "code. Overrides the checkpoint's configured default."
        ),
    )
    parser.add_argument(
        "--sample_top_p",
        type=float,
        default=None,
        help=(
            "Sampling top-p: token nucleus threshold for discrete decoding, "
            "or central Gaussian mass per initial noise component for "
            "diffusion. 1 disables filtering. Overrides the checkpoint "
            "default."
        ),
    )
    return parser.parse_args(argv)


def configure_logging(server_name: str, port: int) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    logger.name = f"{server_name} server in [{port}]"


def resolve_model_processor(
    model_dir: Path,
    model_processor: str | None,
) -> str:
    if model_processor is not None:
        return model_processor.removesuffix(".json") + ".json"

    # Public bundles also include config.json and inference pipeline configs.
    processor_files = sorted(
        path.name
        for path in model_dir.glob("*.json")
        if path.is_file()
        and path.name != "config.json"
        and not path.name.endswith(".config.json")
    )
    if len(processor_files) == 1:
        return processor_files[0]
    if not processor_files:
        raise ValueError(
            "--model_processor is required because no processor json was "
            f"found in {model_dir}."
        )
    raise ValueError(
        "--model_processor is required because multiple processor json files "
        f"were found in {model_dir}: {processor_files}."
    )


def create_app(
    policy: HoloBrainPolicy,
    server_name: str,
    reset_requested: threading.Event | None = None,
) -> Flask:
    app = Flask(__name__, static_folder=None)
    if reset_requested is None:
        reset_requested = threading.Event()
    policy_lock = threading.Lock()
    required_keys = [
        f"{name}_{suffix}"
        for name in policy.processor.cfg.cam_names
        for suffix in ("color", "depth", "intrinsic")
    ] + ["instruction"]

    @app.route(f"/{server_name}", methods=["POST"])
    def model_infer() -> Response | tuple[Response, int]:
        data = {**request.files, **request.form}
        for key in required_keys:
            if key not in data:
                return jsonify({"error": f"Missing key: {key}"}), 400
        try:
            timestamp_ns = data.pop("timestamp_ns", None)
            if timestamp_ns is not None:
                timestamp_ns = int(timestamp_ns)
            with policy_lock:
                if reset_requested.is_set():
                    reset_requested.clear()
                    policy.reset()
                    logger.info("Policy reset before inference")
                result = policy.get_action(data)
                result["timestamp_ns"] = timestamp_ns
                return Response(
                    json.dumps(result), mimetype="application/json"
                )
        except Exception as exc:
            logger.exception("Error during inference")
            return jsonify({"error": str(exc)}), 500

    return app


def listen_for_reset(reset_requested: threading.Event) -> None:
    """Queue a reset on r + Enter without touching an in-flight policy."""
    try:
        for line in sys.stdin:
            if line.strip().lower() == "r":
                reset_requested.set()
                logger.info("Policy reset queued for the next inference")
    except (OSError, ValueError):
        logger.info("Terminal input is unavailable; reset listener stopped")


def main(argv: list[str] | None = None) -> None:
    from gevent.pywsgi import WSGIServer

    args = parse_args(argv)
    configure_logging(args.server_name, args.port)

    processor_file = resolve_model_processor(
        args.model_dir,
        args.model_processor,
    )
    policy = HoloBrainPolicy(
        model_dir=args.model_dir,
        model_url=args.model_url,
        processor_file=processor_file,
        vlm_ckpt_dir=args.vlm_ckpt_dir,
        urdf_dir=args.urdf_dir,
        clip_action_len=args.clip_action_len,
        simulated_delay_horizon=args.simulated_delay_horizon,
        interpolation=args.interpolation,
        max_action_delta=args.max_action_delta,
        sample_temperature=args.sample_temperature,
        sample_top_k=args.sample_top_k,
        sample_top_p=args.sample_top_p,
        compile_decoder=args.compile_decoder,
    )
    reset_requested = threading.Event()
    app = create_app(policy, args.server_name, reset_requested)
    threading.Thread(
        target=listen_for_reset,
        args=(reset_requested,),
        name="policy-reset-input",
        daemon=True,
    ).start()
    logger.info(
        "Enter r + Enter to reset the policy before its next inference"
    )

    logger.info(
        "Serving HoloBrain model at /%s on port %s",
        args.server_name,
        args.port,
    )
    http_server = WSGIServer(("", args.port), app)
    http_server.serve_forever()


if __name__ == "__main__":
    main()
