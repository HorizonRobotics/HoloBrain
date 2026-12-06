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

#include <torch/extension.h>

#include <vector>

std::vector<at::Tensor> joint_attention_forward_cuda(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& joint_pe, const at::Tensor& mask, double scale);

std::vector<at::Tensor> joint_attention_forward_gemm_cuda(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& joint_pe, const at::Tensor& mask, double scale,
    int64_t fold = 0);

std::vector<at::Tensor> joint_attention_backward_cuda(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& joint_pe, const at::Tensor& mask,
    const at::Tensor& logsumexp,
    const at::Tensor& grad_output, double scale);

std::vector<at::Tensor> joint_attention_backward_gemm_cuda(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& joint_pe, const at::Tensor& mask,
    const at::Tensor& logsumexp, const at::Tensor& output,
    const at::Tensor& grad_output, double scale, int64_t fold = 0);

void joint_attention_accumulate_gate_grads_cuda(
    const at::Tensor& tile, const at::Tensor& q, const at::Tensor& gate,
    at::Tensor grad_q, at::Tensor grad_gate, int64_t start);

namespace {
void check_inputs(const at::Tensor& q, const at::Tensor& k,
                  const at::Tensor& v, const at::Tensor& joint_pe,
                  const at::Tensor& mask) {
  TORCH_CHECK(q.is_cuda(), "q must be a CUDA tensor");
  TORCH_CHECK(k.is_cuda() && v.is_cuda() && joint_pe.is_cuda(),
              "all inputs must be CUDA tensors");
  TORCH_CHECK(k.device() == q.device() && v.device() == q.device() &&
                  joint_pe.device() == q.device() && mask.device() == q.device(),
              "all inputs must be on the same CUDA device");
  TORCH_CHECK(q.dim() == 5, "q must have shape (B,H,N,Tq,D)");
  TORCH_CHECK(k.dim() == 5, "k must have shape (B,H,M,Tk,D)");
  TORCH_CHECK(q.numel() > 0 && k.numel() > 0,
              "q and k dimensions must be nonzero");
  TORCH_CHECK(v.dim() == 4, "v must have shape (B,H,M*Tk,D)");
  TORCH_CHECK(joint_pe.dim() == 5,
              "joint_pe must have shape (1 or B,H,N,M,D)");
  TORCH_CHECK(q.scalar_type() == at::kFloat &&
                  k.scalar_type() == at::kFloat &&
                  v.scalar_type() == at::kFloat &&
                  joint_pe.scalar_type() == at::kFloat,
              "q, k, v and joint_pe must be float32");
  TORCH_CHECK(q.size(0) == k.size(0) && q.size(1) == k.size(1),
              "q and k batch/head dimensions must match");
  TORCH_CHECK(q.size(0) == v.size(0) && q.size(1) == v.size(1),
              "q and v batch/head dimensions must match");
  TORCH_CHECK((joint_pe.size(0) == 1 || q.size(0) == joint_pe.size(0)) &&
                  q.size(1) == joint_pe.size(1) &&
                  q.size(2) == joint_pe.size(2),
              "joint_pe batch must be 1 or B, and head/query-joint "
              "dimensions must match q");
  TORCH_CHECK(k.size(2) == joint_pe.size(3),
              "joint_pe key-joint dimension must match k");
  TORCH_CHECK(q.size(4) == k.size(4) && q.size(4) == joint_pe.size(4),
              "channel dimensions must match");
  TORCH_CHECK(q.size(4) <= 256,
              "head dimension must be <= 256 for the CUDA kernel");
  TORCH_CHECK(v.size(2) == k.size(2) * k.size(3) &&
                  v.size(3) == k.size(4),
              "v must flatten the k joint and temporal dimensions");
  TORCH_CHECK(mask.numel() == 0 ||
                  (mask.dim() == 5 && mask.size(0) == q.size(0) &&
                   mask.size(1) == q.size(2) && mask.size(2) == q.size(3) &&
                   mask.size(3) == k.size(2) && mask.size(4) == k.size(3)),
              "mask must have shape (B,N,Tq,M,Tk)");
}

void check_logsumexp(const at::Tensor& q, const at::Tensor& logsumexp) {
  TORCH_CHECK(logsumexp.dim() == 4 && logsumexp.size(0) == q.size(0) &&
                  logsumexp.size(1) == q.size(1) &&
                  logsumexp.size(2) == q.size(2) &&
                  logsumexp.size(3) == q.size(3),
              "logsumexp must have shape (B,H,N,Tq)");
  TORCH_CHECK(logsumexp.scalar_type() == at::kFloat,
              "logsumexp must be float32");
  TORCH_CHECK(logsumexp.device() == q.device(),
              "logsumexp must be on the same CUDA device as q");
}
}  // namespace

std::vector<at::Tensor> joint_attention_forward(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& joint_pe, const at::Tensor& mask, double scale) {
  check_inputs(q, k, v, joint_pe, mask);
  // The legacy warp kernel assumes a separate gate for every sample.
  // Use the tiled implementation for shared gates without materializing B copies.
  if (joint_pe.size(0) == 1 && q.size(0) != 1) {
    return joint_attention_forward_gemm_cuda(q, k, v, joint_pe, mask, scale);
  }
  return joint_attention_forward_cuda(q, k, v, joint_pe, mask, scale);
}

std::vector<at::Tensor> joint_attention_forward_gemm(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& joint_pe, const at::Tensor& mask, double scale,
    int64_t fold) {
  check_inputs(q, k, v, joint_pe, mask);
  TORCH_CHECK(fold >= 0 && fold <= 2,
              "fold must be 0 (auto), 1 (query), or 2 (key)");
  return joint_attention_forward_gemm_cuda(
      q, k, v, joint_pe, mask, scale, fold);
}

std::vector<at::Tensor> joint_attention_backward(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& joint_pe, const at::Tensor& mask,
    const at::Tensor& logsumexp,
    const at::Tensor& grad_output, double scale) {
  check_inputs(q, k, v, joint_pe, mask);
  check_logsumexp(q, logsumexp);
  TORCH_CHECK(grad_output.sizes() == q.sizes(),
              "grad_output must have the same shape as q");
  if (joint_pe.size(0) == 1 && q.size(0) != 1) {
    auto forward = joint_attention_forward_gemm_cuda(
        q, k, v, joint_pe, mask, scale);
    forward[0].nan_to_num_();
    return joint_attention_backward_gemm_cuda(
        q, k, v, joint_pe, mask, logsumexp, forward[0], grad_output, scale);
  }
  return joint_attention_backward_cuda(q, k, v, joint_pe, mask, logsumexp,
                                       grad_output, scale);
}

std::vector<at::Tensor> joint_attention_backward_gemm(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& joint_pe, const at::Tensor& mask,
    const at::Tensor& logsumexp, const at::Tensor& output,
    const at::Tensor& grad_output, double scale, int64_t fold) {
  check_inputs(q, k, v, joint_pe, mask);
  TORCH_CHECK(fold >= 0 && fold <= 2,
              "fold must be 0 (auto), 1 (query), or 2 (key)");
  check_logsumexp(q, logsumexp);
  TORCH_CHECK(output.sizes() == q.sizes() &&
                  output.scalar_type() == q.scalar_type() &&
                  output.device() == q.device(),
              "output must match q shape, dtype and device");
  TORCH_CHECK(grad_output.sizes() == q.sizes() &&
                  grad_output.scalar_type() == q.scalar_type() &&
                  grad_output.device() == q.device(),
              "grad_output must match q shape, dtype and device");
  TORCH_CHECK(mask.numel() == 0 || mask.is_contiguous(),
              "mask must be contiguous");
  return joint_attention_backward_gemm_cuda(
      q, k, v, joint_pe, mask, logsumexp, output, grad_output, scale, fold);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("joint_attention_accumulate_gate_grads",
        &joint_attention_accumulate_gate_grads_cuda,
        "Accumulate query and gate gradients from a GEMM tile (CUDA)");
  m.def("joint_attention_forward", &joint_attention_forward,
        "Fused joint-gated attention forward (CUDA)");
  m.def("joint_attention_forward_gemm", &joint_attention_forward_gemm,
        "Tensor-core tiled joint-gated attention forward (CUDA)",
        pybind11::arg("q"), pybind11::arg("k"), pybind11::arg("v"),
        pybind11::arg("joint_pe"), pybind11::arg("mask"),
        pybind11::arg("scale"), pybind11::arg("fold") = 0);
  m.def("joint_attention_backward", &joint_attention_backward,
        "Fused joint-gated attention backward (CUDA)");
  m.def("joint_attention_backward_gemm", &joint_attention_backward_gemm,
        "Tiled GEMM joint-gated attention backward (CUDA)",
        pybind11::arg("q"), pybind11::arg("k"), pybind11::arg("v"),
        pybind11::arg("joint_pe"), pybind11::arg("mask"),
        pybind11::arg("logsumexp"), pybind11::arg("output"),
        pybind11::arg("grad_output"), pybind11::arg("scale"),
        pybind11::arg("fold") = 0);
}
