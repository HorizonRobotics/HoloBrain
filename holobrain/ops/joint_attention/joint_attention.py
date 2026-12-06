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

import logging
import statistics
import types
from collections import OrderedDict
from pathlib import Path
from typing import Literal

import torch
from torch.amp import custom_bwd, custom_fwd
from torch.autograd.function import Function, once_differentiable

try:
    from holobrain.ops.joint_attention import (  # type: ignore
        joint_attention_ext as _ext,
    )
except ImportError:
    _ext: types.ModuleType | None = None


_FOLD_MODES = {"query": 1, "key": 2}
_FOLD_CACHE_SIZE = 256
_fold_cache: OrderedDict[tuple, int] = OrderedDict()
_logger = logging.getLogger(__name__)


def _load_extension() -> types.ModuleType:
    global _ext
    if _ext is not None:
        return _ext
    from torch.utils.cpp_extension import load

    root = Path(__file__).resolve().parent
    _ext = load(
        name="holobrain_joint_attention_ext",
        sources=[
            str(root / "src/joint_attention.cpp"),
            str(root / "src/joint_attention_cuda.cu"),
        ],
        with_cuda=True,
        extra_cflags=["-O3"],
        extra_cuda_cflags=[
            "-O3",
            "--expt-extended-lambda",
            "-D__CUDA_NO_HALF_OPERATORS__",
            "-D__CUDA_NO_HALF_CONVERSIONS__",
            "-D__CUDA_NO_HALF2_OPERATORS__",
        ],
    )
    return _ext


def _select_fold(
    ext: types.ModuleType,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    joint_pe: torch.Tensor,
    mask: torch.Tensor,
    scale: float,
    needs_backward: bool,
) -> int:
    """Measure both implementations once per device and execution shape.

    The extension trials do not use autograd or mutate caller inputs. Training
    measures the complete forward/backward pair; inference measures forward
    alone. Cache entries own no tensors, graphs, or CUDA events.
    """
    signature = (
        q.device.index,
        tuple(q.shape),
        tuple(k.shape),
        joint_pe.shape[0],
        bool(mask.numel()),
        needs_backward,
        torch.backends.cuda.matmul.allow_tf32,
        torch.are_deterministic_algorithms_enabled(),
    )
    cached = _fold_cache.get(signature)
    if cached is not None:
        _fold_cache.move_to_end(signature)
        return cached

    with torch.cuda.device(q.device):
        if torch.cuda.is_current_stream_capturing():
            # Timing synchronizes the stream, which capture forbids. Do not
            # cache this estimate: a later uncaptured call can still tune it.
            return _FOLD_MODES["key" if k.shape[3] < q.shape[3] else "query"]

        grad_output = torch.ones_like(q) if needs_backward else None

        def run(mode: int) -> None:
            output, logsumexp = ext.joint_attention_forward_gemm(
                q, k, v, joint_pe, mask, scale, mode
            )
            output.nan_to_num_()
            if grad_output is not None:
                ext.joint_attention_backward_gemm(
                    q,
                    k,
                    v,
                    joint_pe,
                    mask,
                    logsumexp,
                    output,
                    grad_output,
                    scale,
                    mode,
                )

        modes = tuple(_FOLD_MODES.values())
        times: dict[int, list[float]] = {mode: [] for mode in modes}

        def exclude_oom(mode: int) -> None:
            del times[mode]
            _logger.warning(
                "joint attention %s tuning ran out of memory for q=%s, "
                "k=%s; excluding this candidate",
                "key" if mode == _FOLD_MODES["key"] else "query",
                tuple(q.shape),
                tuple(k.shape),
            )

        # Warm both paths before measuring either (cuBLAS and allocator state
        # otherwise bias the first candidate). A candidate that does not fit
        # must not prevent selection of the other one. Other errors propagate.
        for mode in modes:
            try:
                run(mode)
            except torch.OutOfMemoryError:
                exclude_oom(mode)
                if not times:
                    raise
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        for trial in range(5):
            for mode in modes if trial % 2 == 0 else modes[::-1]:
                if mode not in times:
                    continue
                start.record()
                try:
                    run(mode)
                except torch.OutOfMemoryError:
                    exclude_oom(mode)
                    if not times:
                        raise
                    continue
                end.record()
                end.synchronize()
                times[mode].append(start.elapsed_time(end))

    medians = {
        mode: statistics.median(times[mode]) if mode in times else float("inf")
        for mode in modes
    }
    chosen = min(medians, key=medians.get)
    _fold_cache[signature] = chosen
    if len(_fold_cache) > _FOLD_CACHE_SIZE:
        _fold_cache.popitem(last=False)
    _logger.debug(
        "joint attention selected %s for q=%s, k=%s, backward=%s "
        "(query %.3f ms, key %.3f ms)",
        "key" if chosen == _FOLD_MODES["key"] else "query",
        tuple(q.shape),
        tuple(k.shape),
        needs_backward,
        medians[_FOLD_MODES["query"]],
        medians[_FOLD_MODES["key"]],
    )
    return chosen


class JointAttentionFunction(Function):
    @staticmethod
    @custom_fwd(device_type="cuda")
    def forward(
        ctx, q, k, v, joint_pe, scale, attn_mask, fold, needs_backward
    ):
        if not q.is_cuda:
            raise RuntimeError("joint_attention_func requires CUDA tensors")
        if any(x.dtype != torch.float32 for x in (q, k, v, joint_pe)):
            raise TypeError("joint attention internals require float32")

        if attn_mask is None:
            mask = q.new_empty((0,), dtype=torch.bool)
        else:
            mask = attn_mask.to(device=q.device, dtype=torch.bool).contiguous()
        ext = _load_extension()
        mode = (
            _select_fold(
                ext, q, k, v, joint_pe, mask, float(scale), needs_backward
            )
            if fold == "auto"
            else _FOLD_MODES[fold]
        )
        output, logsumexp = ext.joint_attention_forward_gemm(
            q, k, v, joint_pe, mask, float(scale), mode
        )
        # The extension already returns a fresh output tensor.  Sanitize it
        # in place so fully masked rows do not trigger another full-size
        # allocation and copy on every training step.
        output.nan_to_num_()
        # Save the output and one FP32 normalizer per query row. Backward
        # recomputes score tiles, so no full score/probability matrix survives
        # forward. The inputs (including an optional dense mask) stay saved.
        ctx.save_for_backward(q, k, v, joint_pe, mask, logsumexp, output)
        ctx.scale = float(scale)
        ctx.fold = mode
        return output

    @staticmethod
    @once_differentiable
    @custom_bwd(device_type="cuda")
    def backward(ctx, grad_output):
        q, k, v, joint_pe, mask, logsumexp, output = ctx.saved_tensors
        grad_output = grad_output.float().contiguous()
        ext = _load_extension()
        gradients = ext.joint_attention_backward_gemm(
            q,
            k,
            v,
            joint_pe,
            mask,
            logsumexp,
            output,
            grad_output,
            float(ctx.scale),
            ctx.fold,
        )
        return (*gradients, None, None, None, None)


def joint_attention_func(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    joint_pe: torch.Tensor,
    scale: float,
    attn_mask: torch.Tensor | None = None,
    *,
    fold: Literal["auto", "query", "key"] = "auto",
) -> torch.Tensor:
    """Compute joint-gated attention in FP32, returning an FP32 tensor.

    ``joint_pe`` has shape ``(1 or B, H, N, M, D)``. A batch of one is
    broadcast without copying; backward sums its gradients across samples.
    Inputs are converted before the autograd function so their gradients
    flow back through the casts to the original dtypes. The function records
    disabled autocast for backward as well as forward.

    ``fold="auto"`` times query- and key-side kernels on the first call for
    each device/shape/mask/training signature, then caches the faster pair.
    Training includes backward in this comparison. The first call therefore
    incurs warmup and stream synchronization; subsequent calls do neither.
    A candidate that runs out of memory is excluded; other errors propagate.
    Prewarm before CUDA graph capture to use a measured choice inside the
    graph. An unseen signature during capture uses the smaller gate expansion
    without timing. Explicit ``"query"``/``"key"`` skips tuning for benchmarks.
    """
    if fold not in ("auto", *_FOLD_MODES):
        raise ValueError(
            f"fold must be 'auto', 'query' or 'key', got {fold!r}"
        )
    needs_backward = torch.is_grad_enabled() and any(
        x.requires_grad for x in (q, k, v, joint_pe)
    )
    with torch.autocast(device_type="cuda", enabled=False):
        return JointAttentionFunction.apply(
            q.float().contiguous(),
            k.float().contiguous(),
            v.float().contiguous(),
            joint_pe.float().contiguous(),
            scale,
            attn_mask,
            fold,
            needs_backward,
        )
