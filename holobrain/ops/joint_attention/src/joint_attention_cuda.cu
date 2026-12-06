/*
 * Project HoloBrain
 *
 * Copyright (c) 2024-2026 Horizon Robotics. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *       http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
 * implied. See the License for the specific language governing
 * permissions and limitations under the License.
 */

#include <ATen/AccumulateType.h>
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include <cmath>
#include <algorithm>
#include <limits>

void joint_attention_accumulate_gate_grads_cuda(
    const at::Tensor& tile, const at::Tensor& q, const at::Tensor& gate,
    at::Tensor grad_q, at::Tensor grad_gate, int64_t start);


std::vector<at::Tensor> joint_attention_backward_gemm_packed_cuda(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& joint_pe, const at::Tensor& mask,
    const at::Tensor& logsumexp, const at::Tensor& output,
    const at::Tensor& grad_output, double scale);

namespace {

constexpr int kWarpSize = 32;
constexpr int kWarpsPerBlock = 4;
constexpr int kWarpThreads = kWarpSize * kWarpsPerBlock;
constexpr int kMaxChannelsPerLane = 8;

bool use_key_folding(const at::Tensor& q, const at::Tensor& k, int64_t fold) {
  return fold == 2 || (fold == 0 && k.size(3) < q.size(3));
}

int64_t key_fold_query_tile(const at::Tensor& q, const at::Tensor& k) {
  // Bound both the score tile and the gated-key channel broadcast. A 16M
  // element tile keeps the discrete decoder's short query-joint axis together.
  // Backward reuses the gated-key allocation for its gradient after dQ, so
  // at most three tile-sized buffers are live at the same time.
  constexpr int64_t budget = 16 * 1024 * 1024;
  const int64_t elements_per_joint =
      q.size(0) * q.size(1) * k.size(2) * k.size(3) *
      std::max(q.size(3), q.size(4));
  return std::max<int64_t>(
      1, std::min(q.size(2), budget / elements_per_joint));
}

__global__ void accumulate_key_gate_grads_kernel(
    const float* __restrict__ tile,
    const at::PackedTensorAccessor32<float, 5, at::RestrictPtrTraits> k,
    const at::PackedTensorAccessor32<float, 5, at::RestrictPtrTraits> gate,
    float* __restrict__ grad_k, float* __restrict__ grad_gate,
    int start, int count, int heads, int joints, int keys, int steps, int dim,
    int64_t key_elements, int64_t gate_elements) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < key_elements) {
    const int c = i % dim;
    const int t = (i / dim) % steps;
    const int m = (i / (dim * steps)) % keys;
    const int bh = i / (static_cast<int64_t>(dim) * steps * keys);
    const int gate_batch = gate.size(0) == 1 ? 0 : bh / heads;
    float sum = 0.0f;
    for (int n = 0; n < count; ++n) {
      const int64_t offset =
          ((((static_cast<int64_t>(bh) * count + n) * keys + m) * steps + t) *
           dim) + c;
      sum += tile[offset] * gate[gate_batch][bh % heads][start + n][m][c];
    }
    // Query tiles execute in stream order; a thread owns the entire key sum.
    grad_k[i] += sum;
  }
  if (i < gate_elements) {
    const int c = i % dim;
    const int m = (i / dim) % keys;
    const int n = (i / (dim * keys)) % count;
    const int bh = i / (static_cast<int64_t>(dim) * keys * count);
    const int h = bh % heads;
    const int first_batch = gate.size(0) == 1 ? 0 : bh / heads;
    const int end_batch = gate.size(0) == 1 ? k.size(0) : first_batch + 1;
    float sum = 0.0f;
    for (int b = first_batch; b < end_batch; ++b) {
      for (int t = 0; t < steps; ++t) {
        const int64_t offset =
            (((((static_cast<int64_t>(b) * heads + h) * count + n) * keys + m) *
              steps + t) * dim) + c;
        sum += tile[offset] * k[b][h][m][t][c];
      }
    }
    const int64_t dst =
        ((static_cast<int64_t>(bh) * joints + start + n) * keys + m) * dim + c;
    grad_gate[dst] = sum;
  }
}

std::vector<at::Tensor> joint_attention_forward_key_gemm_cuda(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& joint_pe, const at::Tensor& mask, double scale) {
  const int64_t batch = q.size(0);
  const int64_t heads = q.size(1);
  const int64_t joints = q.size(2);
  const int64_t steps = q.size(3);
  const int64_t dim = q.size(4);
  const int64_t keys = k.size(2);
  const int64_t key_steps = k.size(3);
  const int64_t key_count = keys * key_steps;
  const int64_t tile_size = key_fold_query_tile(q, k);
  auto output = at::empty(q.sizes(), q.options());
  auto logsumexp = at::empty({batch, heads, joints, steps}, q.options());
  auto value = v.reshape({batch * heads, key_count, dim});
  for (int64_t start = 0; start < joints; start += tile_size) {
    const int64_t count = std::min(tile_size, joints - start);
    auto query = q.narrow(2, start, count)
                     .reshape({batch * heads * count, steps, dim});
    auto gated_key =
        (joint_pe.narrow(2, start, count).unsqueeze(4) * k.unsqueeze(2))
            .reshape({batch * heads * count, key_count, dim});
    auto scores = at::bmm(query, gated_key.transpose(1, 2))
                      .reshape({batch, heads, count, steps, keys, key_steps});
    scores.mul_(scale);
    if (mask.numel() != 0) {
      scores.masked_fill_(mask.narrow(1, start, count).unsqueeze(1), -INFINITY);
    }
    auto flat = scores.reshape({batch * heads, count * steps, key_count});
    logsumexp.narrow(2, start, count).copy_(
        at::logsumexp(flat, -1).reshape({batch, heads, count, steps}));
    auto probability = at::softmax(flat, -1);
    output.narrow(2, start, count).copy_(
        at::bmm(probability, value).reshape({batch, heads, count, steps, dim}));
  }
  return {output, logsumexp};
}

std::vector<at::Tensor> joint_attention_backward_key_gemm_cuda(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& joint_pe, const at::Tensor& mask,
    const at::Tensor& logsumexp, const at::Tensor& output,
    const at::Tensor& grad_output, double scale) {
  const int64_t batch = q.size(0);
  const int64_t heads = q.size(1);
  const int64_t joints = q.size(2);
  const int64_t steps = q.size(3);
  const int64_t dim = q.size(4);
  const int64_t keys = k.size(2);
  const int64_t key_steps = k.size(3);
  const int64_t key_count = keys * key_steps;
  const int64_t tile_size = key_fold_query_tile(q, k);
  auto grad_q = at::empty(q.sizes(), q.options());
  auto grad_k = at::zeros(k.sizes(), k.options());
  auto grad_v = at::zeros(v.sizes(), v.options());
  auto grad_gate = at::empty(joint_pe.sizes(), joint_pe.options());
  auto value = v.reshape({batch * heads, key_count, dim});
  auto grad_value = grad_v.reshape({batch * heads, key_count, dim});
  auto weighted = (grad_output * output).sum(-1);
  for (int64_t start = 0; start < joints; start += tile_size) {
    const int64_t count = std::min(tile_size, joints - start);
    const int64_t rows = count * steps;
    auto query = q.narrow(2, start, count)
                     .reshape({batch * heads * count, steps, dim});
    auto gated_key =
        (joint_pe.narrow(2, start, count).unsqueeze(4) * k.unsqueeze(2))
            .reshape({batch * heads * count, key_count, dim});
    auto probability = at::bmm(query, gated_key.transpose(1, 2))
                           .reshape({batch, heads, count, steps, keys, key_steps});
    probability.mul_(scale);
    if (mask.numel() != 0) {
      probability.masked_fill_(
          mask.narrow(1, start, count).unsqueeze(1), -INFINITY);
    }
    probability = probability.reshape({batch * heads, rows, key_count});
    probability.sub_(logsumexp.narrow(2, start, count)
                         .reshape({batch * heads, rows, 1})).exp_();
    probability.nan_to_num_();
    auto dout = grad_output.narrow(2, start, count)
                    .reshape({batch * heads, rows, dim});
    grad_value.add_(at::bmm(probability.transpose(1, 2), dout));
    auto ds = at::bmm(dout, value.transpose(1, 2));
    ds.sub_(weighted.narrow(2, start, count)
                .reshape({batch * heads, rows, 1}))
        .mul_(probability).mul_(scale);
    probability = at::Tensor();
    ds = ds.reshape({batch * heads * count, steps, key_count});
    grad_q.narrow(2, start, count).copy_(
        at::bmm(ds, gated_key).reshape({batch, heads, count, steps, dim}));
    // d(gate*K) has exactly the same layout as gate*K. Reuse its allocation.
    at::bmm_out(gated_key, ds.transpose(1, 2), query);
    const int64_t gate_elements = joint_pe.size(0) * heads * count * keys * dim;
    const int64_t elements = std::max(k.numel(), gate_elements);
    accumulate_key_gate_grads_kernel
        <<<(elements + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
            gated_key.data_ptr<float>(),
            k.packed_accessor32<float, 5, at::RestrictPtrTraits>(),
            joint_pe.packed_accessor32<float, 5, at::RestrictPtrTraits>(),
            grad_k.data_ptr<float>(), grad_gate.data_ptr<float>(), start, count,
            heads, joints, keys, key_steps, dim, k.numel(), gate_elements);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {grad_q, grad_k, grad_v, grad_gate};
}

template <typename scalar_t>
__device__ __forceinline__ float to_float(scalar_t value) {
  return static_cast<float>(value);
}

template <typename scalar_t>
__device__ __forceinline__ scalar_t from_float(float value) {
  return static_cast<scalar_t>(value);
}

template <typename scalar_t>
__global__ void accumulate_gate_grads_kernel(
    const scalar_t* __restrict__ tile,
    const at::PackedTensorAccessor32<scalar_t, 5, at::RestrictPtrTraits> q,
    const at::PackedTensorAccessor32<scalar_t, 5, at::RestrictPtrTraits> gate,
    float* __restrict__ grad_q, scalar_t* __restrict__ grad_gate, int start,
    int count, int heads, int joints, int steps, int keys, int dim,
    int64_t query_elements, int64_t gate_elements) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < query_elements) {
    const int c = i % dim;
    const int t = (i / dim) % steps;
    const int n = (i / (dim * steps)) % joints;
    const int bh = i / (dim * steps * joints);
    const int gate_batch = gate.size(0) == 1 ? 0 : bh / heads;
    float sum = 0.0f;
    for (int m = 0; m < count; ++m) {
      const int64_t offset =
          (((static_cast<int64_t>(bh) * count + m) * joints + n) * steps + t) *
              dim +
          c;
      sum += to_float(tile[offset]) *
             to_float(gate[gate_batch][bh % heads][n][start + m][c]);
    }
    grad_q[i] += sum;
  }
  if (i < gate_elements) {
    const int c = i % dim;
    const int n = (i / dim) % joints;
    const int m = (i / (dim * joints)) % count;
    const int bh = i / (dim * joints * count);
    float sum = 0.0f;
    // One thread owns the shared gate gradient, including its batch sum.
    // This avoids atomics and a (B,H,N,M,D) gradient temporary.
    const int first_batch = gate.size(0) == 1 ? 0 : bh / heads;
    const int end_batch = gate.size(0) == 1 ? q.size(0) : first_batch + 1;
    const int h = bh % heads;
    for (int b = first_batch; b < end_batch; ++b) {
      for (int t = 0; t < steps; ++t) {
        const int64_t offset =
            ((((static_cast<int64_t>(b) * heads + h) * count + m) * joints + n) *
                 steps + t) * dim + c;
        sum += to_float(tile[offset]) * to_float(q[b][h][n][t][c]);
      }
    }
    const int64_t dst =
        ((static_cast<int64_t>(bh) * joints + n) * keys + start + m) * dim + c;
    grad_gate[dst] = from_float<scalar_t>(sum);
  }
}
__device__ __forceinline__ void block_sum(float* shared, float value) {
  const int tid = threadIdx.x;
  shared[tid] = value;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) shared[tid] += shared[tid + stride];
    __syncthreads();
  }
}

__device__ __forceinline__ float warp_sum(float value) {
  for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(0xffffffff, value, offset);
  }
  return value;
}

template <typename scalar_t>
__device__ __forceinline__ float score_for_key(
    const scalar_t* q, const scalar_t* k, const scalar_t* gate, float* shared,
    int64_t q_offset, int64_t k_offset, int64_t gate_offset, int dim,
    float scale) {
  float partial = 0.0f;
  for (int d = threadIdx.x; d < dim; d += blockDim.x) {
    partial += to_float(q[q_offset + d]) * to_float(gate[gate_offset + d]) *
               to_float(k[k_offset + d]);
  }
  block_sum(shared, partial);
  const float score = shared[0] * scale;
  __syncthreads();
  return score;
}

template <typename scalar_t>
__global__ void joint_attention_forward_kernel(
    const scalar_t* __restrict__ q, const scalar_t* __restrict__ k,
    const scalar_t* __restrict__ v, const scalar_t* __restrict__ gate,
    const bool* __restrict__ mask, scalar_t* __restrict__ output,
    float* __restrict__ logsumexp, int batch,
    int heads, int query_joints, int query_steps, int key_joints,
    int key_steps, int dim, float scale, bool has_mask) {
  extern __shared__ float shared[];
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int64_t rows = static_cast<int64_t>(batch) * heads * query_joints *
                       query_steps;
  if (row >= rows) return;

  const int tid = threadIdx.x;
  const int64_t tq = row % query_steps;
  const int64_t tmp1 = row / query_steps;
  const int64_t query_joint = tmp1 % query_joints;
  const int64_t tmp2 = tmp1 / query_joints;
  const int64_t head = tmp2 % heads;
  const int64_t batch_index = tmp2 / heads;

  const int64_t q_row = (((batch_index * heads + head) * query_joints +
                          query_joint) * query_steps + tq) * dim;
  const int64_t out_row = q_row;
  if (tid == 0) {
    shared[2] = -INFINITY;
    shared[3] = 0.0f;
  }
  __syncthreads();

  // One thread owns one output channel. The accumulator remains in fp32
  // registers, while score reduction uses shared memory only for one key at a
  // time.
  const int d = tid;
  float accumulator = 0.0f;

  for (int joint = 0; joint < key_joints; ++joint) {
    const int64_t gate_offset =
        (((batch_index * heads + head) * query_joints + query_joint) *
         key_joints + joint) * dim;
    for (int tk = 0; tk < key_steps; ++tk) {
      const int64_t key_offset =
          (((batch_index * heads + head) * key_joints + joint) * key_steps +
           tk) * dim;
      float score = score_for_key(q, k, gate, shared + 8, q_row, key_offset,
                                  gate_offset, dim, scale);
      const bool blocked =
          has_mask && mask[(((batch_index * query_joints + query_joint) *
                             query_steps + tq) * key_joints +
                            joint) *
                               key_steps +
                           tk];
      if (blocked) score = -INFINITY;

      float old_scale = 1.0f;
      float weight = 0.0f;
      if (tid == 0) {
        const float max_score = shared[2];
        if (isfinite(score)) {
          if (!isfinite(max_score) || score > max_score) {
            old_scale = isfinite(max_score) ? expf(max_score - score) : 0.0f;
            shared[2] = score;
            shared[3] = shared[3] * old_scale + 1.0f;
            weight = 1.0f;
          } else {
            weight = expf(score - max_score);
            shared[3] += weight;
          }
        }
        shared[0] = old_scale;
        shared[1] = weight;
      }
      __syncthreads();
      if (d < dim) {
        accumulator *= shared[0];
        if (shared[1] != 0.0f) {
          const int64_t v_offset =
              (((batch_index * heads + head) * key_joints + joint) *
                   key_steps +
               tk) *
                  dim +
              d;
          accumulator += shared[1] * to_float(v[v_offset]);
        }
      }
      __syncthreads();
    }
  }

  if (d < dim) {
    const float value = shared[3] == 0.0f
                            ? 0.0f
                            : accumulator / shared[3];
    output[out_row + d] = from_float<scalar_t>(value);
  }
}

template <typename scalar_t>
__global__ void joint_attention_backward_kernel(
    const scalar_t* __restrict__ q, const scalar_t* __restrict__ k,
    const scalar_t* __restrict__ v, const scalar_t* __restrict__ gate,
    const bool* __restrict__ mask, const scalar_t* __restrict__ grad_output,
    float* __restrict__ grad_q, float* __restrict__ grad_k,
    float* __restrict__ grad_v, float* __restrict__ grad_gate, int batch,
    int heads, int query_joints, int query_steps, int key_joints,
    int key_steps, int dim, float scale, bool has_mask) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int64_t rows = static_cast<int64_t>(batch) * heads * query_joints *
                       query_steps;
  if (row >= rows) return;
  const int tid = threadIdx.x;
  const int64_t tq = row % query_steps;
  const int64_t tmp1 = row / query_steps;
  const int64_t query_joint = tmp1 % query_joints;
  const int64_t tmp2 = tmp1 / query_joints;
  const int64_t head = tmp2 % heads;
  const int64_t batch_index = tmp2 / heads;
  const int64_t q_row = (((batch_index * heads + head) * query_joints +
                          query_joint) * query_steps + tq) * dim;
  extern __shared__ float shared[];
  if (tid == 0) {
    shared[2] = -INFINITY;
    shared[3] = 0.0f;
  }
  __syncthreads();
  for (int joint = 0; joint < key_joints; ++joint) {
    const int64_t gate_offset =
        (((batch_index * heads + head) * query_joints + query_joint) *
         key_joints + joint) * dim;
    for (int tk = 0; tk < key_steps; ++tk) {
      const int64_t key_offset =
          (((batch_index * heads + head) * key_joints + joint) * key_steps +
           tk) * dim;
      float score = score_for_key(q, k, gate, shared + 8, q_row, key_offset,
                                  gate_offset, dim, scale);
      const bool blocked =
          has_mask && mask[(((batch_index * query_joints + query_joint) *
                             query_steps + tq) * key_joints +
                            joint) *
                               key_steps +
                           tk];
      if (blocked) score = -INFINITY;
      if (tid == 0 && isfinite(score)) {
        const float old_max = shared[2];
        if (!isfinite(old_max) || score > old_max) {
          const float old_scale = isfinite(old_max) ? expf(old_max - score) : 0.0f;
          shared[2] = score;
          shared[3] = shared[3] * old_scale + 1.0f;
        } else {
          shared[3] += expf(score - old_max);
        }
      }
      __syncthreads();
    }
  }

  float weighted_grad_score = 0.0f;
  // First pass computes sum(p * dL/dp), needed by the softmax derivative.
  for (int joint = 0; joint < key_joints; ++joint) {
    const int64_t gate_offset =
        (((batch_index * heads + head) * query_joints + query_joint) *
         key_joints + joint) * dim;
    for (int tk = 0; tk < key_steps; ++tk) {
      const int64_t key_offset =
          (((batch_index * heads + head) * key_joints + joint) * key_steps +
           tk) * dim;
      float score = score_for_key(q, k, gate, shared + 8, q_row, key_offset,
                                  gate_offset, dim, scale);
      const bool blocked =
          has_mask && mask[(((batch_index * query_joints + query_joint) *
                             query_steps + tq) * key_joints +
                            joint) *
                               key_steps +
                           tk];
      if (blocked || !isfinite(score)) continue;
      const float probability = expf(score - shared[2]) / shared[3];
      float partial = 0.0f;
      for (int d = tid; d < dim; d += blockDim.x) {
        const int64_t v_offset =
            (((batch_index * heads + head) * key_joints + joint) *
                 key_steps +
             tk) *
                dim +
            d;
        partial += to_float(grad_output[q_row + d]) * to_float(v[v_offset]);
      }
      block_sum(shared + 8, partial);
      if (tid == 0) weighted_grad_score += probability * shared[8];
      __syncthreads();
    }
  }
  if (tid == 0) shared[4] = weighted_grad_score;
  __syncthreads();

  float local_grad_q = 0.0f;
  for (int joint = 0; joint < key_joints; ++joint) {
    const int64_t gate_offset =
        (((batch_index * heads + head) * query_joints + query_joint) *
         key_joints + joint) * dim;
    for (int tk = 0; tk < key_steps; ++tk) {
      const int64_t key_offset =
          (((batch_index * heads + head) * key_joints + joint) * key_steps +
           tk) * dim;
      float score = score_for_key(q, k, gate, shared + 8, q_row, key_offset,
                                  gate_offset, dim, scale);
      const bool blocked =
          has_mask && mask[(((batch_index * query_joints + query_joint) *
                             query_steps + tq) * key_joints +
                            joint) *
                               key_steps +
                           tk];
      if (blocked || !isfinite(score)) continue;
      const float probability = expf(score - shared[2]) / shared[3];
      float partial = 0.0f;
      for (int d = tid; d < dim; d += blockDim.x) {
        const int64_t v_offset =
            (((batch_index * heads + head) * key_joints + joint) *
                 key_steps +
             tk) *
                dim +
            d;
        partial += to_float(grad_output[q_row + d]) * to_float(v[v_offset]);
      }
      block_sum(shared + 8, partial);
      const float grad_score =
          probability * (shared[8] - shared[4]) * scale;
      __syncthreads();

      for (int d = tid; d < dim; d += blockDim.x) {
        const float q_value = to_float(q[q_row + d]);
        const float gate_value = to_float(gate[gate_offset + d]);
        const float k_value = to_float(k[key_offset + d]);
        const int64_t v_offset =
            (((batch_index * heads + head) * key_joints + joint) *
                 key_steps +
             tk) *
                dim +
            d;
        local_grad_q += grad_score * gate_value * k_value;
        atomicAdd(grad_k + key_offset + d, grad_score * q_value * gate_value);
        atomicAdd(grad_v + v_offset,
                  probability * to_float(grad_output[q_row + d]));
        atomicAdd(grad_gate + gate_offset + d,
                  grad_score * q_value * k_value);
      }
      __syncthreads();
    }
  }

  for (int d = tid; d < dim; d += blockDim.x) {
    grad_q[q_row + d] = local_grad_q;
  }
}

template <typename scalar_t>
__global__ void joint_attention_forward_warp_kernel(
    const scalar_t* __restrict__ q, const scalar_t* __restrict__ k,
    const scalar_t* __restrict__ v, const scalar_t* __restrict__ gate,
    const bool* __restrict__ mask, scalar_t* __restrict__ output,
    float* __restrict__ logsumexp, int batch,
    int heads, int query_joints, int query_steps, int key_joints,
    int key_steps, int dim, float scale, bool has_mask) {
  const int warp = threadIdx.x / kWarpSize;
  const int lane = threadIdx.x % kWarpSize;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp;
  const int64_t rows = static_cast<int64_t>(batch) * heads * query_joints *
                       query_steps;
  if (row >= rows) return;

  const int64_t tq = row % query_steps;
  const int64_t tmp1 = row / query_steps;
  const int64_t query_joint = tmp1 % query_joints;
  const int64_t tmp2 = tmp1 / query_joints;
  const int64_t head = tmp2 % heads;
  const int64_t batch_index = tmp2 / heads;
  const int64_t q_row = (((batch_index * heads + head) * query_joints +
                          query_joint) * query_steps + tq) * dim;
  const int channels_per_lane = (dim + kWarpSize - 1) / kWarpSize;
  float accumulator[kMaxChannelsPerLane] = {0.0f};
  float max_score = -INFINITY;
  float exp_sum = 0.0f;

  for (int joint = 0; joint < key_joints; ++joint) {
    const int64_t gate_offset =
        (((batch_index * heads + head) * query_joints + query_joint) *
         key_joints + joint) * dim;
    for (int tk = 0; tk < key_steps; ++tk) {
      const int64_t key_offset =
          (((batch_index * heads + head) * key_joints + joint) * key_steps +
           tk) * dim;
      float partial = 0.0f;
      for (int d = lane; d < dim; d += kWarpSize) {
        partial += to_float(q[q_row + d]) * to_float(gate[gate_offset + d]) *
                   to_float(k[key_offset + d]);
      }
      float score = warp_sum(partial);
      score = __shfl_sync(0xffffffff, score, 0) * scale;
      const bool blocked =
          has_mask && mask[(((batch_index * query_joints + query_joint) *
                             query_steps + tq) * key_joints +
                            joint) *
                               key_steps +
                           tk];
      if (blocked) score = -INFINITY;

      float old_scale = 1.0f;
      float weight = 0.0f;
      if (lane == 0) {
        if (isfinite(score)) {
          if (!isfinite(max_score) || score > max_score) {
            old_scale = isfinite(max_score) ? expf(max_score - score) : 0.0f;
            max_score = score;
            exp_sum = exp_sum * old_scale + 1.0f;
            weight = 1.0f;
          } else {
            weight = expf(score - max_score);
            exp_sum += weight;
          }
        }
      }
      old_scale = __shfl_sync(0xffffffff, old_scale, 0);
      weight = __shfl_sync(0xffffffff, weight, 0);
      for (int j = 0; j < channels_per_lane; ++j) {
        const int d = lane + j * kWarpSize;
        if (d < dim) {
          accumulator[j] *= old_scale;
          if (weight != 0.0f) {
            const int64_t v_offset =
                (((batch_index * heads + head) * key_joints + joint) *
                     key_steps +
                 tk) *
                    dim +
                d;
            accumulator[j] += weight * to_float(v[v_offset]);
          }
        }
      }
    }
  }
  exp_sum = __shfl_sync(0xffffffff, exp_sum, 0);
  if (lane == 0) {
    logsumexp[row] = exp_sum == 0.0f ? -INFINITY : max_score + logf(exp_sum);
  }
  for (int j = 0; j < channels_per_lane; ++j) {
    const int d = lane + j * kWarpSize;
    if (d < dim) {
      output[q_row + d] = from_float<scalar_t>(
          exp_sum == 0.0f ? 0.0f : accumulator[j] / exp_sum);
    }
  }
}

template <typename scalar_t>
__global__ void joint_attention_backward_warp_kernel(
    const scalar_t* __restrict__ q, const scalar_t* __restrict__ k,
    const scalar_t* __restrict__ v, const scalar_t* __restrict__ gate,
    const bool* __restrict__ mask, const float* __restrict__ logsumexp,
    const scalar_t* __restrict__ grad_output,
    float* __restrict__ grad_q, float* __restrict__ grad_k,
    float* __restrict__ grad_v, float* __restrict__ grad_gate, int batch,
    int heads, int query_joints, int query_steps, int key_joints,
    int key_steps, int dim, float scale, bool has_mask) {
  const int warp = threadIdx.x / kWarpSize;
  const int lane = threadIdx.x % kWarpSize;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp;
  const int64_t rows = static_cast<int64_t>(batch) * heads * query_joints *
                       query_steps;
  if (row >= rows) return;

  const int64_t tq = row % query_steps;
  const int64_t tmp1 = row / query_steps;
  const int64_t query_joint = tmp1 % query_joints;
  const int64_t tmp2 = tmp1 / query_joints;
  const int64_t head = tmp2 % heads;
  const int64_t batch_index = tmp2 / heads;
  const int64_t q_row = (((batch_index * heads + head) * query_joints +
                          query_joint) * query_steps + tq) * dim;
  const int channels_per_lane = (dim + kWarpSize - 1) / kWarpSize;
  float local_grad_q[kMaxChannelsPerLane] = {0.0f};
  const float row_logsumexp = logsumexp[row];
  if (!isfinite(row_logsumexp)) return;

  // Second pass: calculate sum(p * dL/dp) for the softmax derivative.
  float weighted_grad_score = 0.0f;
  for (int joint = 0; joint < key_joints; ++joint) {
    const int64_t gate_offset =
        (((batch_index * heads + head) * query_joints + query_joint) *
         key_joints + joint) * dim;
    for (int tk = 0; tk < key_steps; ++tk) {
      const int64_t key_offset =
          (((batch_index * heads + head) * key_joints + joint) * key_steps +
           tk) * dim;
      float partial = 0.0f;
      for (int d = lane; d < dim; d += kWarpSize) {
        partial += to_float(q[q_row + d]) * to_float(gate[gate_offset + d]) *
                   to_float(k[key_offset + d]);
      }
      float score = warp_sum(partial);
      score = __shfl_sync(0xffffffff, score, 0) * scale;
      const bool blocked =
          has_mask && mask[(((batch_index * query_joints + query_joint) *
                             query_steps + tq) * key_joints +
                            joint) *
                               key_steps +
                           tk];
      if (blocked || !isfinite(score)) continue;
      const float probability = expf(score - row_logsumexp);
      float dot_partial = 0.0f;
      for (int d = lane; d < dim; d += kWarpSize) {
        const int64_t v_offset =
            (((batch_index * heads + head) * key_joints + joint) * key_steps +
             tk) * dim +
            d;
        dot_partial += to_float(grad_output[q_row + d]) * to_float(v[v_offset]);
      }
      const float dot =
          __shfl_sync(0xffffffff, warp_sum(dot_partial), 0);
      if (lane == 0) weighted_grad_score += probability * dot;
    }
  }
  weighted_grad_score = __shfl_sync(0xffffffff, weighted_grad_score, 0);

  // Third pass: gradients of q, k, v and the joint gate.
  for (int joint = 0; joint < key_joints; ++joint) {
    const int64_t gate_offset =
        (((batch_index * heads + head) * query_joints + query_joint) *
         key_joints + joint) * dim;
    for (int tk = 0; tk < key_steps; ++tk) {
      const int64_t key_offset =
          (((batch_index * heads + head) * key_joints + joint) * key_steps +
           tk) * dim;
      float partial = 0.0f;
      for (int d = lane; d < dim; d += kWarpSize) {
        partial += to_float(q[q_row + d]) * to_float(gate[gate_offset + d]) *
                   to_float(k[key_offset + d]);
      }
      float score = warp_sum(partial);
      score = __shfl_sync(0xffffffff, score, 0) * scale;
      const bool blocked =
          has_mask && mask[(((batch_index * query_joints + query_joint) *
                             query_steps + tq) * key_joints +
                            joint) *
                               key_steps +
                           tk];
      if (blocked || !isfinite(score)) continue;
      const float probability = expf(score - row_logsumexp);
      float dot_partial = 0.0f;
      for (int d = lane; d < dim; d += kWarpSize) {
        const int64_t v_offset =
            (((batch_index * heads + head) * key_joints + joint) * key_steps +
             tk) * dim +
            d;
        dot_partial += to_float(grad_output[q_row + d]) * to_float(v[v_offset]);
      }
      const float dot =
          __shfl_sync(0xffffffff, warp_sum(dot_partial), 0);
      const float grad_score =
          probability * (dot - weighted_grad_score) * scale;
      for (int j = 0; j < channels_per_lane; ++j) {
        const int d = lane + j * kWarpSize;
        if (d < dim) {
          const float q_value = to_float(q[q_row + d]);
          const float gate_value = to_float(gate[gate_offset + d]);
          const float k_value = to_float(k[key_offset + d]);
          const int64_t v_offset =
              (((batch_index * heads + head) * key_joints + joint) * key_steps +
               tk) * dim +
              d;
          local_grad_q[j] += grad_score * gate_value * k_value;
          atomicAdd(grad_k + key_offset + d, grad_score * q_value * gate_value);
          atomicAdd(grad_v + v_offset,
                    probability * to_float(grad_output[q_row + d]));
          atomicAdd(grad_gate + gate_offset + d,
                    grad_score * q_value * k_value);
        }
      }
    }
  }
  for (int j = 0; j < channels_per_lane; ++j) {
    const int d = lane + j * kWarpSize;
    if (d < dim) grad_q[q_row + d] = local_grad_q[j];
  }
}

template <typename scalar_t>
void launch_forward(const at::Tensor& q, const at::Tensor& k,
                    const at::Tensor& v, const at::Tensor& gate,
                    const at::Tensor& mask, at::Tensor& output,
                    at::Tensor& logsumexp, double scale) {
  const int batch = q.size(0);
  const int heads = q.size(1);
  const int query_joints = q.size(2);
  const int query_steps = q.size(3);
  const int key_joints = k.size(2);
  const int key_steps = k.size(3);
  const int dim = q.size(4);
  const int64_t rows = static_cast<int64_t>(batch) * heads * query_joints *
                       query_steps;
  const bool has_mask = mask.numel() != 0;
  const bool* mask_ptr = has_mask ? mask.data_ptr<bool>() : nullptr;
  auto stream = at::cuda::getCurrentCUDAStream();
  const int64_t blocks =
      (rows + kWarpsPerBlock - 1) / kWarpsPerBlock;
  joint_attention_forward_warp_kernel<scalar_t><<<blocks, kWarpThreads, 0,
                                                   stream>>>(
      q.data_ptr<scalar_t>(), k.data_ptr<scalar_t>(), v.data_ptr<scalar_t>(),
      gate.data_ptr<scalar_t>(), mask_ptr, output.data_ptr<scalar_t>(),
      logsumexp.data_ptr<float>(), batch, heads, query_joints, query_steps,
      key_joints, key_steps, dim, static_cast<float>(scale), has_mask);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename scalar_t>
__global__ void accumulate_gate_grads_packed_kernel(
    const scalar_t* __restrict__ tile,
    const at::PackedTensorAccessor32<scalar_t, 5, at::RestrictPtrTraits> q,
    const at::PackedTensorAccessor32<scalar_t, 5, at::RestrictPtrTraits> gate,
    float* __restrict__ grad_q, scalar_t* __restrict__ grad_gate, int start,
    int count, int heads, int joints, int steps, int keys, int dim,
    int64_t query_elements, int64_t gate_elements) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < query_elements) {
    const int c = i % dim;
    const int t = (i / dim) % steps;
    const int n = (i / (dim * steps)) % joints;
    const int bh = i / (dim * steps * joints);
    const int b = bh / heads;
    const int h = bh % heads;
    float sum = 0.0f;
    for (int m = 0; m < count; ++m) {
      const int64_t tile_base =
          (((static_cast<int64_t>(b) * count + m) * heads + h) * joints + n) *
              steps * dim +
          t * dim + c;
      sum += to_float(tile[tile_base]) *
             to_float(gate[gate.size(0) == 1 ? 0 : b][h][n][start + m][c]);
    }
    grad_q[i] += sum;
  }
  if (i < gate_elements) {
    const int c = i % dim;
    const int n = (i / dim) % joints;
    const int m = (i / (dim * joints)) % count;
    const int bh = i / (dim * joints * count);
    const int b = bh / heads;
    const int h = bh % heads;
    float sum = 0.0f;
    const int first_batch = gate.size(0) == 1 ? 0 : b;
    const int end_batch = gate.size(0) == 1 ? q.size(0) : b + 1;
    for (int batch_index = first_batch; batch_index < end_batch; ++batch_index) {
      for (int t = 0; t < steps; ++t) {
        const int64_t tile_base =
            (((static_cast<int64_t>(batch_index) * count + m) * heads + h) *
                 joints + n) * steps * dim + t * dim + c;
        sum += to_float(tile[tile_base]) *
               to_float(q[batch_index][h][n][t][c]);
      }
    }
    const int64_t dst =
        ((static_cast<int64_t>(bh) * joints + n) * keys + start + m) * dim + c;
    grad_gate[dst] = from_float<scalar_t>(sum);
  }
}
void joint_attention_accumulate_gate_grads_packed_cuda(
    const at::Tensor& tile, const at::Tensor& q, const at::Tensor& gate,
    at::Tensor grad_q, at::Tensor grad_gate, int64_t start) {
  TORCH_CHECK(q.is_cuda() && gate.device() == q.device() &&
                  tile.device() == q.device() &&
                  grad_q.device() == q.device() &&
                  grad_gate.device() == q.device(),
              "gradient tensors must share a CUDA device");
  TORCH_CHECK(q.dim() == 5 && gate.dim() == 5 && tile.dim() == 6,
              "invalid packed gradient tile rank");
  TORCH_CHECK(q.scalar_type() == at::kFloat &&
                  q.scalar_type() == tile.scalar_type() &&
                  q.scalar_type() == gate.scalar_type() &&
                  q.scalar_type() == grad_gate.scalar_type() &&
                  grad_q.scalar_type() == at::kFloat,
              "packed gradient dtype mismatch");
  TORCH_CHECK(tile.is_contiguous() && grad_q.is_contiguous() &&
                  grad_gate.is_contiguous(),
              "packed gradient buffers must be contiguous");
  TORCH_CHECK(grad_q.sizes() == q.sizes() && grad_gate.sizes() == gate.sizes(),
              "packed gradient output shape mismatch");
  TORCH_CHECK(tile.size(0) == q.size(0) && tile.size(1) > 0 &&
                  tile.size(2) == q.size(1) && tile.size(3) == q.size(2) &&
                  tile.size(4) == q.size(3) && tile.size(5) == q.size(4) &&
                  (gate.size(0) == 1 || gate.size(0) == q.size(0)) &&
                  gate.size(1) == q.size(1) &&
                  gate.size(2) == q.size(2) && gate.size(4) == q.size(4) &&
                  start >= 0 && start + tile.size(1) <= gate.size(3),
              "invalid packed gradient tile shape or range");
  const c10::cuda::CUDAGuard guard(q.device());
  const int count = tile.size(1);
  const int64_t gate_elements =
      gate.size(0) * q.size(1) * count * q.size(2) * q.size(4);
  const int64_t elements = std::max(q.numel(), gate_elements);
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half, at::ScalarType::BFloat16, q.scalar_type(),
      "joint_attention_accumulate_gate_grads_packed", [&] {
        accumulate_gate_grads_packed_kernel<scalar_t>
            <<<(elements + 255) / 256, 256, 0,
               at::cuda::getCurrentCUDAStream()>>>(
                tile.data_ptr<scalar_t>(),
                q.packed_accessor32<scalar_t, 5, at::RestrictPtrTraits>(),
                gate.packed_accessor32<scalar_t, 5, at::RestrictPtrTraits>(),
                grad_q.data_ptr<float>(), grad_gate.data_ptr<scalar_t>(), start,
                count, q.size(1), q.size(2), q.size(3), gate.size(3), q.size(4),
                q.numel(), gate_elements);
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename scalar_t>
void launch_backward(const at::Tensor& q, const at::Tensor& k,
                     const at::Tensor& v, const at::Tensor& gate,
                     const at::Tensor& mask, const at::Tensor& logsumexp,
                     const at::Tensor& grad_output,
                     at::Tensor& grad_q, at::Tensor& grad_k,
                     at::Tensor& grad_v, at::Tensor& grad_gate, double scale) {
  const int batch = q.size(0);
  const int heads = q.size(1);
  const int query_joints = q.size(2);
  const int query_steps = q.size(3);
  const int key_joints = k.size(2);
  const int key_steps = k.size(3);
  const int dim = q.size(4);
  const int64_t rows = static_cast<int64_t>(batch) * heads * query_joints *
                       query_steps;
  const bool has_mask = mask.numel() != 0;
  const bool* mask_ptr = has_mask ? mask.data_ptr<bool>() : nullptr;
  auto stream = at::cuda::getCurrentCUDAStream();
  const int64_t blocks = (rows + kWarpsPerBlock - 1) / kWarpsPerBlock;
  joint_attention_backward_warp_kernel<scalar_t>
      <<<blocks, kWarpThreads, 0, stream>>>(
          q.data_ptr<scalar_t>(), k.data_ptr<scalar_t>(), v.data_ptr<scalar_t>(),
          gate.data_ptr<scalar_t>(), mask_ptr, logsumexp.data_ptr<float>(),
          grad_output.data_ptr<scalar_t>(), grad_q.data_ptr<float>(),
          grad_k.data_ptr<float>(),
          grad_v.data_ptr<float>(), grad_gate.data_ptr<float>(), batch, heads,
          query_joints, query_steps, key_joints, key_steps, dim,
          static_cast<float>(scale), has_mask);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

std::vector<at::Tensor> joint_attention_forward_cuda(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& joint_pe, const at::Tensor& mask, double scale) {
  const c10::cuda::CUDAGuard guard(q.device());
  auto output = at::zeros_like(q);
  auto logsumexp = at::empty(
      {q.size(0), q.size(1), q.size(2), q.size(3)},
      q.options().dtype(at::kFloat));
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half, at::ScalarType::BFloat16, q.scalar_type(),
      "joint_attention_forward_cuda", [&] {
        launch_forward<scalar_t>(q, k, v, joint_pe, mask, output, logsumexp,
                                 scale);
      });
  return {output, logsumexp};
}

std::vector<at::Tensor> joint_attention_forward_gemm_cuda(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& joint_pe, const at::Tensor& mask, double scale,
    int64_t fold) {
  const c10::cuda::CUDAGuard guard(q.device());
  if (use_key_folding(q, k, fold)) {
    return joint_attention_forward_key_gemm_cuda(q, k, v, joint_pe, mask, scale);
  }
  const int64_t batch = q.size(0);
  const int64_t heads = q.size(1);
  const int64_t query_joints = q.size(2);
  const int64_t query_steps = q.size(3);
  const int64_t key_joints = k.size(2);
  const int64_t key_steps = k.size(3);
  const int64_t dim = q.size(4);
  const int64_t key_count = key_joints * key_steps;
  // Bound scores along query joints, and channel broadcasts along key
  // joints. Keep GEMM parallelism without retaining a full attention matrix.
  // Keep one score tile resident while allowing cuBLAS to handle a useful
  // number of query rows per launch.  Small per-device batches use a tighter
  // workspace for the memory regression; repeated training batches use the
  // wider tile to reduce launch and allocation overhead.
  const int64_t kTileElements =
      batch >= 16 ? 16 * 1024 * 1024
                  : (batch <= 8 ? 8 * 1024 * 1024 : 12 * 1024 * 1024);
  const int64_t query_tile = std::max<int64_t>(
      1, std::min(query_joints,
                  kTileElements / (batch * heads * query_steps * key_count)));
  auto output = at::empty(q.sizes(), q.options());
  auto logsumexp = at::empty(
      {batch, heads, query_joints, query_steps}, q.options());
  for (int64_t n = 0; n < query_joints; n += query_tile) {
    const int64_t ns = std::min(query_tile, query_joints - n);
    const int64_t rows = ns * query_steps;
    auto query = q.narrow(2, n, ns);
    auto gate = joint_pe.narrow(2, n, ns);
    const int64_t joint_tile_cap = batch <= 8 ? 8 : 16;
    const int64_t joint_tile = std::max<int64_t>(
        1, std::min<int64_t>(joint_tile_cap,
                             kTileElements / (batch * heads * rows * dim)));
    auto scores = at::empty(
        {batch, heads, ns, query_steps, key_joints, key_steps}, q.options());
    for (int64_t start = 0; start < key_joints; start += joint_tile) {
      const int64_t count = std::min(joint_tile, key_joints - start);
      auto qg = query.unsqueeze(2) *
                gate.narrow(3, start, count).permute({0, 1, 3, 2, 4}).unsqueeze(4);
      auto key = k.narrow(2, start, count)
                     .reshape({batch * heads * count, key_steps, dim});
      auto tile = at::bmm(qg.reshape({batch * heads * count, rows, dim}),
                          key.transpose(1, 2))
                      .reshape({batch, heads, count, ns, query_steps, key_steps})
                      .permute({0, 1, 3, 4, 2, 5});
      tile.mul_(scale);
      scores.narrow(4, start, count).copy_(tile);
    }
    if (mask.numel() != 0) {
      scores.masked_fill_(mask.narrow(1, n, ns).unsqueeze(1), -INFINITY);
    }
    auto flat = scores.reshape({batch * heads, rows, key_count});
    logsumexp.narrow(2, n, ns).copy_(
        at::logsumexp(flat, -1).reshape({batch, heads, ns, query_steps}));
    auto probability = at::softmax(flat, -1);
    output.narrow(2, n, ns).copy_(
        at::bmm(probability, v.reshape({batch * heads, key_count, dim}))
            .reshape({batch, heads, ns, query_steps, dim}));
  }
  return {output, logsumexp};
}

std::vector<at::Tensor> joint_attention_backward_cuda(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& joint_pe, const at::Tensor& mask,
    const at::Tensor& logsumexp,
    const at::Tensor& grad_output, double scale) {
  const c10::cuda::CUDAGuard guard(q.device());
  auto float_options = q.options().dtype(at::kFloat);
  auto grad_q = at::zeros(q.sizes(), float_options);
  auto grad_k = at::zeros(k.sizes(), float_options);
  auto grad_v = at::zeros(v.sizes(), float_options);
  auto grad_gate = at::zeros(joint_pe.sizes(), float_options);
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half, at::ScalarType::BFloat16, q.scalar_type(),
      "joint_attention_backward_cuda", [&] {
        launch_backward<scalar_t>(q, k, v, joint_pe, mask, logsumexp,
                                  grad_output, grad_q, grad_k, grad_v,
                                  grad_gate, scale);
      });
  return {grad_q.to(q.scalar_type()), grad_k.to(k.scalar_type()),
          grad_v.to(v.scalar_type()), grad_gate.to(joint_pe.scalar_type())};
}

std::vector<at::Tensor> joint_attention_backward_gemm_packed_cuda(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& joint_pe, const at::Tensor& mask,
    const at::Tensor& logsumexp, const at::Tensor& output,
    const at::Tensor& grad_output, double scale) {
  const c10::cuda::CUDAGuard guard(q.device());
  const int64_t batch = q.size(0);
  const int64_t heads = q.size(1);
  const int64_t joints = q.size(2);
  const int64_t steps = q.size(3);
  const int64_t dim = q.size(4);
  const int64_t keys = k.size(2);
  const int64_t key_steps = k.size(3);
  const int64_t rows = joints * steps;
  auto grad_q = at::zeros_like(q);
  // Reorder key/value once so each tile can be reshaped into the GEMM batch
  // layout without creating another non-contiguous temporary.
  auto k_packed = k.permute({0, 2, 1, 3, 4}).contiguous();
  auto v_packed = v.reshape({batch, heads, keys, key_steps, dim})
                      .permute({0, 2, 1, 3, 4})
                      .contiguous();
  auto grad_k_packed = at::empty(
      {batch, keys, heads, key_steps, dim}, q.options());
  auto grad_v_packed = at::empty(
      {batch, keys, heads, key_steps, dim}, q.options());
  auto grad_gate = at::empty_like(joint_pe);
  auto grad_out = grad_output.reshape({batch, heads, rows, dim});
  auto weighted = (grad_output * output)
                      .sum(-1)
                      .reshape({batch, heads, 1, rows, 1});
  auto normalizer = logsumexp.reshape({batch, heads, 1, rows, 1});
  at::Tensor mask_layout;
  if (mask.numel() != 0) {
    mask_layout = mask.permute({0, 3, 1, 2, 4})
                      .unsqueeze(2)
                      .reshape({batch, keys, 1, rows, key_steps});
  }
  const int64_t elements_per_joint =
      batch * heads * rows * std::max<int64_t>(dim, key_steps);
  const int64_t tile_budget = 14 * 1024 * 1024;
  const int64_t tile_size = std::max<int64_t>(
      1, std::min<int64_t>(4, tile_budget / elements_per_joint));
  for (int64_t start = 0; start < keys; start += tile_size) {
    const int64_t count = std::min(tile_size, keys - start);
    auto gate = joint_pe.narrow(3, start, count)
                    .permute({0, 3, 1, 2, 4});
    auto key = k_packed.narrow(1, start, count);
    auto key_bmm = key.reshape({batch * count * heads, key_steps, dim});
    auto gated_q = (q.unsqueeze(1) * gate.unsqueeze(4))
                       .reshape({batch * count * heads, rows, dim});
    auto prob = at::bmm(gated_q, key_bmm.transpose(1, 2))
                    .reshape({batch, count, heads, rows, key_steps});
    prob.mul_(scale);
    if (mask.numel() != 0) {
      prob.masked_fill_(mask_layout.narrow(1, start, count), -INFINITY);
    }
    auto packed_normalizer = normalizer.permute({0, 2, 1, 3, 4});
    prob.sub_(packed_normalizer).exp_();
    prob.nan_to_num_();
    auto value = v_packed.narrow(1, start, count)
                     .reshape({batch * count * heads, key_steps, dim});
    auto dout = grad_out.unsqueeze(1)
                    .expand({batch, count, heads, rows, dim})
                    .reshape({batch * count * heads, rows, dim});
    auto grad_v_tile = at::bmm(
        prob.reshape({batch * count * heads, rows, key_steps})
            .transpose(1, 2),
        dout);
    grad_v_packed.narrow(1, start, count)
        .copy_(grad_v_tile.reshape({batch, count, heads, key_steps, dim}));
    auto ds = at::bmm(dout, value.transpose(1, 2))
                  .reshape({batch, count, heads, rows, key_steps});
    auto packed_weighted = weighted.permute({0, 2, 1, 3, 4});
    ds.sub_(packed_weighted).mul_(prob).mul_(scale);
    auto grad_k_tile = at::bmm(
        ds.reshape({batch * count * heads, rows, key_steps})
            .transpose(1, 2),
        gated_q);
    grad_k_packed.narrow(1, start, count)
        .copy_(grad_k_tile.reshape({batch, count, heads, key_steps, dim}));
    auto grad_gated_q = at::bmm(
        ds.reshape({batch * count * heads, rows, key_steps}), key_bmm);
    joint_attention_accumulate_gate_grads_packed_cuda(
        grad_gated_q.reshape({batch, count, heads, joints, steps, dim}), q,
        joint_pe, grad_q, grad_gate, start);
  }
  auto grad_k = grad_k_packed.permute({0, 2, 1, 3, 4}).contiguous();
  auto grad_v = grad_v_packed.permute({0, 2, 1, 3, 4})
                    .reshape({batch, heads, keys * key_steps, dim})
                    .contiguous();
  return {grad_q, grad_k, grad_v, grad_gate};
}

std::vector<at::Tensor> joint_attention_backward_gemm_cuda(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& joint_pe, const at::Tensor& mask,
    const at::Tensor& logsumexp, const at::Tensor& output,
    const at::Tensor& grad_output, double scale, int64_t fold) {
  const c10::cuda::CUDAGuard guard(q.device());
  if (use_key_folding(q, k, fold)) {
    return joint_attention_backward_key_gemm_cuda(
        q, k, v, joint_pe, mask, logsumexp, output, grad_output, scale);
  }
  const int64_t batch = q.size(0);
  const int64_t heads = q.size(1);
  const int64_t joints = q.size(2);
  const int64_t steps = q.size(3);
  const int64_t dim = q.size(4);
  const int64_t keys = k.size(2);
  const int64_t key_steps = k.size(3);
  const int64_t rows = joints * steps;
  // The packed layout pays one full k/v reorder.  It only amortizes that
  // cost when the key-joint axis is substantially larger than the training
  // presets, so keep the regular path for the common 25/54-joint cases.
  if (batch >= 16 && dim == 48 && keys >= 128) {
    return joint_attention_backward_gemm_packed_cuda(
        q, k, v, joint_pe, mask, logsumexp, output, grad_output, scale);
  }
  auto grad_q = at::zeros_like(q);
  auto grad_k = at::empty_like(k);
  auto grad_v = at::empty_like(v);
  auto grad_gate = at::empty_like(joint_pe);
  auto grad_out = grad_output.reshape({batch, heads, rows, dim});
  auto weighted = (grad_output * output)
                      .sum(-1)
                      .reshape({batch, heads, 1, rows, 1});
  auto normalizer = logsumexp.reshape({batch, heads, 1, rows, 1});

  at::Tensor mask_layout;
  if (mask.numel() != 0) {
    mask_layout = mask.permute({0, 3, 1, 2, 4})
                      .unsqueeze(1)
                      .reshape({batch, 1, keys, rows, key_steps});
  }

  const int64_t elements_per_joint =
      batch * heads * rows * std::max<int64_t>(dim, key_steps);
  const int64_t tile_budget = 14 * 1024 * 1024;
  const int64_t max_tile = 8;
  const int64_t tile_size = std::max<int64_t>(
      1, std::min<int64_t>(max_tile, tile_budget / elements_per_joint));
  for (int64_t start = 0; start < keys; start += tile_size) {
    const int64_t count = std::min(tile_size, keys - start);
    auto gate = joint_pe.narrow(3, start, count)
                    .permute({0, 1, 3, 2, 4});
    auto key = k.narrow(2, start, count);
    auto key_bmm = key.reshape({batch * heads * count, key_steps, dim});
    auto gated_q = (q.unsqueeze(2) * gate.unsqueeze(4))
                       .reshape({batch * heads * count, rows, dim});
    auto prob = at::bmm(gated_q, key_bmm.transpose(1, 2))
                    .reshape({batch, heads, count, rows, key_steps});
    prob.mul_(scale);
    if (mask.numel() != 0) {
      prob.masked_fill_(mask_layout.narrow(2, start, count), -INFINITY);
    }
    prob.sub_(normalizer).exp_();
    prob.nan_to_num_();
    // Keep this tile for dK and dQ/dGate. Rebuilding q*gate after dV/dS
    // costs another large elementwise pass and is slower than retaining the
    // tile-local buffer.
    auto value = v.narrow(2, start * key_steps, count * key_steps)
                     .reshape({batch, heads, count, key_steps, dim});
    auto value_bmm = value.reshape({batch * heads * count, key_steps, dim});
    auto dout = grad_out.unsqueeze(2)
                    .expand({batch, heads, count, rows, dim})
                    .reshape({batch * heads * count, rows, dim});
    auto grad_v_tile = at::bmm(
        prob.reshape({batch * heads * count, rows, key_steps})
            .transpose(1, 2),
        dout);
    auto ds = at::bmm(dout, value_bmm.transpose(1, 2))
                  .reshape({batch, heads, count, rows, key_steps});
    ds.sub_(weighted).mul_(prob).mul_(scale);
    grad_v.narrow(2, start * key_steps, count * key_steps)
        .copy_(grad_v_tile.reshape({batch, heads, count * key_steps, dim}));
    grad_v_tile = at::Tensor();
    dout = at::Tensor();
    // The score tile is no longer needed after dS.  Release it before the
    // fused dQ/dGate accumulation below.
    prob = at::Tensor();
    value = at::Tensor();
    auto grad_k_tile = at::bmm(
        ds.reshape({batch * heads * count, rows, key_steps})
            .transpose(1, 2),
        gated_q);
    grad_k.narrow(2, start, count)
        .copy_(grad_k_tile.reshape({batch, heads, count, key_steps, dim}));
    grad_k_tile = at::Tensor();
    at::bmm_out(
        gated_q,
        ds.reshape({batch * heads * count, rows, key_steps}), key_bmm);
    joint_attention_accumulate_gate_grads_cuda(
        gated_q.reshape({batch, heads, count, joints, steps, dim}), q,
        joint_pe, grad_q, grad_gate, start);
  }
  return {grad_q, grad_k, grad_v, grad_gate};
}

void joint_attention_accumulate_gate_grads_cuda(
    const at::Tensor& tile, const at::Tensor& q, const at::Tensor& gate,
    at::Tensor grad_q, at::Tensor grad_gate, int64_t start) {
  TORCH_CHECK(q.is_cuda() && gate.device() == q.device() &&
                  tile.device() == q.device() &&
                  grad_q.device() == q.device() &&
                  grad_gate.device() == q.device(),
              "gradient tensors must share a CUDA device");
  TORCH_CHECK(q.dim() == 5 && gate.dim() == 5 && tile.dim() == 6,
              "invalid query, gate or gradient tile rank");
  TORCH_CHECK(q.scalar_type() == at::kFloat &&
                  q.scalar_type() == tile.scalar_type() &&
                  q.scalar_type() == gate.scalar_type() &&
                  q.scalar_type() == grad_gate.scalar_type() &&
                  grad_q.scalar_type() == at::kFloat,
              "gradient dtype mismatch");
  TORCH_CHECK(tile.is_contiguous() && grad_q.is_contiguous() &&
                  grad_gate.is_contiguous(),
              "gradient buffers must be contiguous");
  TORCH_CHECK(grad_q.sizes() == q.sizes() && grad_gate.sizes() == gate.sizes(),
              "gradient output shape mismatch");
  TORCH_CHECK(tile.size(0) == q.size(0) && tile.size(1) == q.size(1) &&
                  tile.size(3) == q.size(2) && tile.size(4) == q.size(3) &&
                  tile.size(5) == q.size(4) &&
                  (gate.size(0) == 1 || gate.size(0) == q.size(0)) &&
                  gate.size(1) == q.size(1) && gate.size(2) == q.size(2) &&
                  gate.size(4) == q.size(4) && start >= 0 && tile.size(2) > 0 &&
                  start + tile.size(2) <= gate.size(3),
              "invalid gradient tile shape or range");
  const c10::cuda::CUDAGuard guard(q.device());
  const int count = tile.size(2);
  const int64_t gate_elements =
      gate.size(0) * q.size(1) * count * q.size(2) * q.size(4);
  const int64_t elements = std::max(q.numel(), gate_elements);
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half, at::ScalarType::BFloat16, q.scalar_type(),
      "joint_attention_accumulate_gate_grads", [&] {
        accumulate_gate_grads_kernel<scalar_t>
            <<<(elements + 255) / 256, 256, 0,
               at::cuda::getCurrentCUDAStream()>>>(
                tile.data_ptr<scalar_t>(),
                q.packed_accessor32<scalar_t, 5, at::RestrictPtrTraits>(),
                gate.packed_accessor32<scalar_t, 5, at::RestrictPtrTraits>(),
                grad_q.data_ptr<float>(), grad_gate.data_ptr<scalar_t>(), start,
                count, q.size(1), q.size(2), q.size(3), gate.size(3), q.size(4),
                q.numel(), gate_elements);
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
