// MoE A2P/P2A boundary kernels for Granite-style MoE.
//
// A2P: residual + x * x_scale -> RMSNorm -> gate -> top-k -> dispatch metadata
// P2A: per-expert weighted combine -> residual + acc * x_scale -> next RMSNorm
//
// Expert GEMM is left to PyTorch/cuBLAS; this file owns routing metadata,
// expert-major scatter, and the P2A combine+norm boundary.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/util/Optional.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cmath>
#include <type_traits>

namespace {

constexpr int kBlock = 256;
constexpr int kMaxExperts = 64;

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_down_sync(0xffffffffu, v, offset);
  }
  return v;
}

__device__ __forceinline__ void load_bf16x8_to_float8(
    const __nv_bfloat16* p, float (&out)[8]) {
  const float4 raw = *reinterpret_cast<const float4*>(p);
  const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(pairs[i]);
    out[2 * i] = f.x;
    out[2 * i + 1] = f.y;
  }
}

// Fast path for E <= 32: 8 warps, 4 experts per warp. Each lane loads 8 bf16
// of x once per chunk and reuses it across the 4 experts of its warp.
__global__ void moe_gate_topk_kernel_vec(
    const __nv_bfloat16* __restrict__ x,       // [T, H]
    const __nv_bfloat16* __restrict__ gate_w,  // [E, H]
    int* __restrict__ topk_ids,                // [T, K]
    float* __restrict__ topk_weights,          // [T, K]
    int valid_tokens,
    int hidden,
    int num_experts,
    int topk) {
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  if (t >= valid_tokens) {
    if (tid == 0) {
      for (int k = 0; k < topk; ++k) {
        topk_ids[t * topk + k] = -1;
        topk_weights[t * topk + k] = 0.0f;
      }
    }
    return;
  }

  __shared__ float logits[kMaxExperts];
  const int lane = tid & 31;
  const int warp = tid >> 5;

  float acc[4][8];
#pragma unroll
  for (int l = 0; l < 4; ++l) {
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[l][j] = 0.0f;
  }

  for (int base = lane * 8; base < hidden; base += 32 * 8) {
    float xv[8];
    load_bf16x8_to_float8(x + t * hidden + base, xv);
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      const int e = warp + l * 8;
      if (e < num_experts) {
        float wv[8];
        load_bf16x8_to_float8(gate_w + e * hidden + base, wv);
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[l][j] += xv[j] * wv[j];
      }
    }
  }

#pragma unroll
  for (int l = 0; l < 4; ++l) {
    const int e = warp + l * 8;
    if (e < num_experts) {
      float v = 0.0f;
#pragma unroll
      for (int j = 0; j < 8; ++j) v += acc[l][j];
      v = warp_reduce_sum(v);
      if (lane == 0) logits[e] = v;
    }
  }
  __syncthreads();

  if (tid == 0) {
    bool used[kMaxExperts];
    float selected[kMaxExperts];
    for (int e = 0; e < num_experts; ++e) used[e] = false;
    for (int k = 0; k < topk; ++k) {
      int best = -1;
      float best_v = -INFINITY;
      for (int e = 0; e < num_experts; ++e) {
        if (!used[e] && logits[e] > best_v) {
          best_v = logits[e];
          best = e;
        }
      }
      used[best] = true;
      selected[k] = best_v;
      topk_ids[t * topk + k] = best;
    }
    float max_v = selected[0];
    for (int k = 1; k < topk; ++k) max_v = fmaxf(max_v, selected[k]);
    float sum = 0.0f;
    for (int k = 0; k < topk; ++k) {
      selected[k] = expf(selected[k] - max_v);
      sum += selected[k];
    }
    const float inv_sum = 1.0f / sum;
    for (int k = 0; k < topk; ++k) {
      topk_weights[t * topk + k] = selected[k] * inv_sum;
    }
  }
}

__global__ void moe_dispatch_kernel(
    const int* __restrict__ topk_ids,      // [T, K]
    const float* __restrict__ topk_weights,// [T, K]
    int* __restrict__ token_slot_map,      // [T, K]
    int* __restrict__ expert_offsets,      // [E+1]
    int* __restrict__ num_tokens_per_expert, // [E]
    int* __restrict__ sorted_token_ids,    // [T*K]
    int* __restrict__ sorted_expert_ids,   // [T*K]
    float* __restrict__ sorted_weights,    // [T*K]
    int* __restrict__ total_slots,         // [1]
    int valid_tokens,
    int num_experts,
    int topk,
    int num_items) {
  __shared__ int counts[kMaxExperts];
  __shared__ int cursor[kMaxExperts];
  __shared__ int offsets[kMaxExperts];

  for (int e = threadIdx.x; e < num_experts; e += blockDim.x) counts[e] = 0;
  __syncthreads();

  for (int i = threadIdx.x; i < num_items; i += blockDim.x) {
    const int t = i / topk;
    const int e = topk_ids[i];
    if (t < valid_tokens && e >= 0) atomicAdd(&counts[e], 1);
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    int acc = 0;
    for (int e = 0; e < num_experts; ++e) {
      offsets[e] = acc;
      expert_offsets[e] = acc;
      num_tokens_per_expert[e] = counts[e];
      acc += counts[e];
    }
    expert_offsets[num_experts] = acc;
    total_slots[0] = acc;
  }
  __syncthreads();

  for (int e = threadIdx.x; e < num_experts; e += blockDim.x) cursor[e] = 0;
  __syncthreads();

  for (int i = threadIdx.x; i < num_items; i += blockDim.x) {
    const int t = i / topk;
    const int e = topk_ids[i];
    if (t < valid_tokens && e >= 0) {
      const int slot = offsets[e] + atomicAdd(&cursor[e], 1);
      token_slot_map[i] = slot;
      sorted_token_ids[slot] = t;
      sorted_expert_ids[slot] = e;
      sorted_weights[slot] = topk_weights[i];
    } else {
      token_slot_map[i] = -1;
    }
  }
}

__global__ void moe_scatter_rows_kernel(
    const __nv_bfloat16* __restrict__ x,     // [T, H]
    const int* __restrict__ token_slot_map,  // [T, K]
    __nv_bfloat16* __restrict__ out,         // [T*K, H]
    int valid_tokens,
    int hidden,
    int topk,
    int num_items) {
  const int i = blockIdx.x;
  const int slot = token_slot_map[i];
  if (slot < 0) return;
  const int t = i / topk;
  if (t >= valid_tokens) return;
  const __nv_bfloat16* src = x + static_cast<int64_t>(t) * hidden;
  __nv_bfloat16* dst = out + static_cast<int64_t>(slot) * hidden;
  // 16-byte vector copy: 8 bf16 per thread per iteration.
  for (int h = threadIdx.x * 8; h < hidden; h += blockDim.x * 8) {
    *reinterpret_cast<float4*>(dst + h) = *reinterpret_cast<const float4*>(src + h);
  }
}

__global__ void moe_pad_experts_kernel(
    const __nv_bfloat16* __restrict__ expert_input,  // [T*K, H] expert-major
    const int* __restrict__ expert_offsets,          // [E+1]
    __nv_bfloat16* __restrict__ padded,              // [E, cap, H], zeroed
    int cap,
    int hidden) {
  const int e = blockIdx.x;
  const int start = expert_offsets[e];
  const int n = expert_offsets[e + 1] - start;
  for (int r = 0; r < cap && r < n; ++r) {
    const __nv_bfloat16* src = expert_input + static_cast<int64_t>(start + r) * hidden;
    __nv_bfloat16* dst = padded + (static_cast<int64_t>(e) * cap + r) * hidden;
    for (int h = threadIdx.x * 8; h < hidden; h += blockDim.x * 8) {
      *reinterpret_cast<float4*>(dst + h) = *reinterpret_cast<const float4*>(src + h);
    }
  }
}

__global__ void moe_unpad_experts_kernel(
    const __nv_bfloat16* __restrict__ padded,        // [E, cap, H]
    const int* __restrict__ expert_offsets,          // [E+1]
    __nv_bfloat16* __restrict__ expert_output,       // [T*K, H]
    int cap,
    int hidden) {
  const int e = blockIdx.x;
  const int start = expert_offsets[e];
  const int n = expert_offsets[e + 1] - start;
  for (int r = 0; r < n; ++r) {
    const __nv_bfloat16* src = padded + (static_cast<int64_t>(e) * cap + r) * hidden;
    __nv_bfloat16* dst = expert_output + static_cast<int64_t>(start + r) * hidden;
    for (int h = threadIdx.x * 8; h < hidden; h += blockDim.x * 8) {
      *reinterpret_cast<float4*>(dst + h) = *reinterpret_cast<const float4*>(src + h);
    }
  }
}

template <int ITERS>
__global__ void p2a_combine_kernel(
    const __nv_bfloat16* __restrict__ expert_out,  // [T*K, H]
    const int* __restrict__ token_slot_map,        // [T, K]
    const float* __restrict__ topk_weights,        // [T, K]
    const __nv_bfloat16* __restrict__ residual,    // [T, H]
    const __nv_bfloat16* __restrict__ next_norm_w, // [H]
    const __nv_bfloat16* __restrict__ shared_out,  // [T, H] or nullptr
    __nv_bfloat16* __restrict__ normed,            // [T, H]
    __nv_bfloat16* __restrict__ residual_out,      // [T, H]
    int valid_tokens,
    int hidden,
    int topk,
    float eps,
    float inv_hidden,
    float x_scale) {
  const int t = blockIdx.x;
  const int tid = threadIdx.x;

  if (t >= valid_tokens) {
    for (int it = 0; it < ITERS; ++it) {
      const int h = (it * kBlock + tid);
      if (h < hidden) {
        normed[t * hidden + h] = __float2bfloat16(0.0f);
        residual_out[t * hidden + h] = __float2bfloat16(0.0f);
      }
    }
    return;
  }

  float s_local[ITERS];
  float sum = 0.0f;
#pragma unroll
  for (int it = 0; it < ITERS; ++it) {
    const int h = it * kBlock + tid;
    if (h < hidden) {
      float acc = 0.0f;
      for (int k = 0; k < topk; ++k) {
        const int slot = token_slot_map[t * topk + k];
        if (slot >= 0) {
          acc += topk_weights[t * topk + k] *
                 __bfloat162float(expert_out[static_cast<int64_t>(slot) * hidden + h]);
        }
      }
      if (shared_out != nullptr) {
        acc += __bfloat162float(shared_out[t * hidden + h]);
      }
      const float s = __bfloat162float(residual[t * hidden + h]) + acc * x_scale;
      s_local[it] = s;
      sum += s * s;
    }
  }

  __shared__ float warp_sums[8];
  sum = warp_reduce_sum(sum);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  if (lane == 0) warp_sums[warp] = sum;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < (kBlock / 32)) ? warp_sums[lane] : 0.0f;
    v = warp_reduce_sum(v);
    if (lane == 0) warp_sums[0] = v;
  }
  __syncthreads();

  const float rms = rsqrtf(warp_sums[0] * inv_hidden + eps);
#pragma unroll
  for (int it = 0; it < ITERS; ++it) {
    const int h = it * kBlock + tid;
    if (h < hidden) {
      const float s = s_local[it];
      residual_out[t * hidden + h] = __float2bfloat16(s);
      normed[t * hidden + h] =
          __float2bfloat16(s * rms * __bfloat162float(next_norm_w[h]));
    }
  }
}

}  // namespace

std::vector<torch::Tensor> moe_gate_topk(
    torch::Tensor x,
    torch::Tensor gate_w,
    int64_t topk,
    int64_t valid_tokens) {
  TORCH_CHECK(x.is_cuda() && gate_w.is_cuda(), "inputs must be CUDA");
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16, "x must be bf16");
  TORCH_CHECK(gate_w.scalar_type() == torch::kBFloat16, "gate_w must be bf16");
  TORCH_CHECK(x.is_contiguous() && gate_w.is_contiguous(), "inputs must be contiguous");
  TORCH_CHECK(x.dim() == 2 && gate_w.dim() == 2, "x/gate_w must be 2D");
  TORCH_CHECK(x.size(1) == gate_w.size(1), "hidden mismatch");
  const int64_t num_experts = gate_w.size(0);
  TORCH_CHECK(num_experts <= 32, "optimized gate kernel supports <= 32 experts");
  TORCH_CHECK(x.size(1) % 8 == 0, "hidden must be divisible by 8");
  TORCH_CHECK(topk > 0 && topk <= num_experts, "bad topk");

  const int64_t tokens = x.size(0);
  auto topk_ids = torch::empty({tokens, topk}, x.options().dtype(torch::kInt32));
  auto topk_weights = torch::empty({tokens, topk}, x.options().dtype(torch::kFloat32));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  moe_gate_topk_kernel_vec<<<tokens, kBlock, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(gate_w.data_ptr()),
      topk_ids.data_ptr<int>(),
      topk_weights.data_ptr<float>(),
      static_cast<int>(valid_tokens),
      static_cast<int>(x.size(1)),
      static_cast<int>(num_experts),
      static_cast<int>(topk));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {topk_ids, topk_weights};
}

std::vector<torch::Tensor> moe_dispatch(
    torch::Tensor topk_ids,
    torch::Tensor topk_weights,
    int64_t num_experts,
    int64_t valid_tokens) {
  TORCH_CHECK(topk_ids.is_cuda() && topk_weights.is_cuda(), "inputs must be CUDA");
  TORCH_CHECK(topk_ids.scalar_type() == torch::kInt32, "topk_ids must be int32");
  TORCH_CHECK(topk_weights.scalar_type() == torch::kFloat32, "topk_weights must be float32");
  TORCH_CHECK(topk_ids.is_contiguous() && topk_weights.is_contiguous(), "inputs must be contiguous");
  TORCH_CHECK(topk_ids.dim() == 2 && topk_weights.sizes() == topk_ids.sizes(), "shape mismatch");
  TORCH_CHECK(num_experts <= kMaxExperts, "too many experts");

  const int64_t tokens = topk_ids.size(0);
  const int64_t topk = topk_ids.size(1);
  auto opts_i = topk_ids.options();
  // moe_dispatch_kernel writes every element of these tensors, including
  // token_slot_map[i] = -1 for invalid slots. Avoid four extra fill kernels.
  auto expert_offsets = torch::empty({num_experts + 1}, opts_i);
  auto num_tokens_per_expert = torch::empty({num_experts}, opts_i);
  auto token_slot_map = torch::empty({tokens, topk}, opts_i);
  auto sorted_token_ids = torch::empty({tokens * topk}, opts_i);
  auto sorted_expert_ids = torch::empty({tokens * topk}, opts_i);
  auto sorted_weights = torch::empty({tokens * topk}, topk_weights.options());
  auto total_slots = torch::empty({1}, opts_i);

  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  moe_dispatch_kernel<<<1, kBlock, 0, stream>>>(
      topk_ids.data_ptr<int>(),
      topk_weights.data_ptr<float>(),
      token_slot_map.data_ptr<int>(),
      expert_offsets.data_ptr<int>(),
      num_tokens_per_expert.data_ptr<int>(),
      sorted_token_ids.data_ptr<int>(),
      sorted_expert_ids.data_ptr<int>(),
      sorted_weights.data_ptr<float>(),
      total_slots.data_ptr<int>(),
      static_cast<int>(valid_tokens),
      static_cast<int>(num_experts),
      static_cast<int>(topk),
      static_cast<int>(tokens * topk));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {expert_offsets, num_tokens_per_expert, token_slot_map,
          sorted_token_ids, sorted_expert_ids, sorted_weights, total_slots};
}

torch::Tensor moe_scatter_rows(
    torch::Tensor x,
    torch::Tensor token_slot_map,
    int64_t valid_tokens) {
  TORCH_CHECK(x.is_cuda() && token_slot_map.is_cuda(), "inputs must be CUDA");
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16, "x must be bf16");
  TORCH_CHECK(x.is_contiguous() && token_slot_map.is_contiguous(), "inputs must be contiguous");
  const int64_t tokens = x.size(0);
  const int64_t hidden = x.size(1);
  const int64_t topk = token_slot_map.size(1);
  TORCH_CHECK(token_slot_map.size(0) == tokens, "slot map shape mismatch");
  TORCH_CHECK(hidden % 8 == 0, "hidden must be divisible by 8");
  auto out = torch::empty({tokens * topk, hidden}, x.options());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  moe_scatter_rows_kernel<<<tokens * topk, kBlock, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      token_slot_map.data_ptr<int>(),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
      static_cast<int>(valid_tokens),
      static_cast<int>(hidden),
      static_cast<int>(topk),
      static_cast<int>(tokens * topk));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

torch::Tensor moe_pad_experts(
    torch::Tensor expert_input,
    torch::Tensor expert_offsets,
    int64_t num_experts,
    int64_t cap) {
  TORCH_CHECK(expert_input.is_cuda() && expert_offsets.is_cuda(), "inputs must be CUDA");
  TORCH_CHECK(expert_input.scalar_type() == torch::kBFloat16, "expert_input must be bf16");
  TORCH_CHECK(expert_offsets.scalar_type() == torch::kInt32, "expert_offsets must be int32");
  TORCH_CHECK(expert_input.is_contiguous() && expert_offsets.is_contiguous(),
              "inputs must be contiguous");
  TORCH_CHECK(expert_offsets.numel() == num_experts + 1, "offset shape mismatch");
  TORCH_CHECK(cap > 0, "cap must be positive");
  const int64_t hidden = expert_input.size(1);
  TORCH_CHECK(hidden % 8 == 0, "hidden must be divisible by 8");
  auto padded = torch::zeros({num_experts, cap, hidden}, expert_input.options());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  moe_pad_experts_kernel<<<num_experts, kBlock, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(expert_input.data_ptr()),
      expert_offsets.data_ptr<int>(),
      reinterpret_cast<__nv_bfloat16*>(padded.data_ptr()),
      static_cast<int>(cap),
      static_cast<int>(hidden));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return padded;
}

torch::Tensor moe_unpad_experts(
    torch::Tensor padded,
    torch::Tensor expert_offsets,
    int64_t num_experts,
    int64_t cap,
    int64_t num_rows) {
  TORCH_CHECK(padded.is_cuda() && expert_offsets.is_cuda(), "inputs must be CUDA");
  TORCH_CHECK(padded.scalar_type() == torch::kBFloat16, "padded must be bf16");
  TORCH_CHECK(expert_offsets.scalar_type() == torch::kInt32, "expert_offsets must be int32");
  TORCH_CHECK(padded.is_contiguous() && expert_offsets.is_contiguous(),
              "inputs must be contiguous");
  TORCH_CHECK(padded.size(0) == num_experts && padded.size(1) == cap, "padded shape mismatch");
  const int64_t hidden = padded.size(2);
  TORCH_CHECK(hidden % 8 == 0, "hidden must be divisible by 8");
  auto out = torch::empty({num_rows, hidden}, padded.options());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  moe_unpad_experts_kernel<<<num_experts, kBlock, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(padded.data_ptr()),
      expert_offsets.data_ptr<int>(),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
      static_cast<int>(cap),
      static_cast<int>(hidden));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

std::vector<torch::Tensor> p2a_combine(
    torch::Tensor expert_out,
    torch::Tensor token_slot_map,
    torch::Tensor topk_weights,
    torch::Tensor residual,
    torch::Tensor next_norm_w,
    int64_t valid_tokens,
    double eps,
    double x_scale,
    c10::optional<torch::Tensor> shared_out = c10::nullopt) {
  TORCH_CHECK(expert_out.is_cuda() && token_slot_map.is_cuda() && topk_weights.is_cuda(),
              "inputs must be CUDA");
  TORCH_CHECK(expert_out.scalar_type() == torch::kBFloat16, "expert_out must be bf16");
  TORCH_CHECK(residual.scalar_type() == torch::kBFloat16, "residual must be bf16");
  TORCH_CHECK(next_norm_w.scalar_type() == torch::kBFloat16, "next_norm_w must be bf16");
  TORCH_CHECK(token_slot_map.scalar_type() == torch::kInt32, "slot map must be int32");
  TORCH_CHECK(topk_weights.scalar_type() == torch::kFloat32, "weights must be float32");
  TORCH_CHECK(expert_out.is_contiguous() && token_slot_map.is_contiguous() &&
              topk_weights.is_contiguous() && residual.is_contiguous() &&
              next_norm_w.is_contiguous(), "inputs must be contiguous");

  const int64_t tokens = residual.size(0);
  const int64_t hidden = residual.size(1);
  const int64_t topk = token_slot_map.size(1);
  TORCH_CHECK(hidden <= 2048, "hidden too large");
  const __nv_bfloat16* shared_ptr = nullptr;
  if (shared_out.has_value() && shared_out->defined() && shared_out->numel() > 0) {
    const auto& s = *shared_out;
    TORCH_CHECK(s.is_cuda() && s.scalar_type() == torch::kBFloat16,
                "shared_out must be CUDA bf16");
    TORCH_CHECK(s.is_contiguous(), "shared_out must be contiguous");
    TORCH_CHECK(s.sizes() == residual.sizes(), "shared_out shape mismatch");
    shared_ptr = reinterpret_cast<const __nv_bfloat16*>(s.data_ptr());
  }
  auto normed = torch::empty_like(residual);
  auto residual_out = torch::empty_like(residual);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  auto launch = [&](auto iters_tag) {
    constexpr int ITERS = decltype(iters_tag)::value;
    p2a_combine_kernel<ITERS><<<tokens, kBlock, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(expert_out.data_ptr()),
        token_slot_map.data_ptr<int>(),
        topk_weights.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(residual.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(next_norm_w.data_ptr()),
        shared_ptr,
        reinterpret_cast<__nv_bfloat16*>(normed.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(residual_out.data_ptr()),
        static_cast<int>(valid_tokens),
        static_cast<int>(hidden),
        static_cast<int>(topk),
        static_cast<float>(eps),
        1.0f / static_cast<float>(hidden),
        static_cast<float>(x_scale));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  };
  if (hidden <= kBlock * 2) {
    launch(std::integral_constant<int, 2>{});
  } else if (hidden <= kBlock * 4) {
    launch(std::integral_constant<int, 4>{});
  } else {
    launch(std::integral_constant<int, 8>{});
  }
  return {normed, residual_out};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("moe_gate_topk", &moe_gate_topk);
  m.def("moe_dispatch", &moe_dispatch);
  m.def("moe_scatter_rows", &moe_scatter_rows);
  m.def("moe_pad_experts", &moe_pad_experts);
  m.def("moe_unpad_experts", &moe_unpad_experts);
  m.def("p2a_combine", &p2a_combine,
        pybind11::arg("expert_out"), pybind11::arg("token_slot_map"),
        pybind11::arg("topk_weights"), pybind11::arg("residual"),
        pybind11::arg("next_norm_w"), pybind11::arg("valid_tokens"),
        pybind11::arg("eps"), pybind11::arg("x_scale"),
        pybind11::arg("shared_out") = pybind11::none());
}
