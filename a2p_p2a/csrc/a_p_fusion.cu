// A/P fusion experiments for Qwen3-style dense decoder layers.
//
// A: q/k per-head RMSNorm + RoPE + paged KV write in one kernel. q/k are
//    head-contiguous slices of the fused QKV projection output (their token
//    stride is the full QKV width), rewritten in place so the attention kernel
//    consumes them directly. k is already in registers after norm/rope; v is
//    read once and written to the cache, so the standalone store_kvcache
//    Triton kernel disappears.
//
// P: gate/up projection is still cuBLAS; the activation half is a vectorised
//    silu(gate) * up kernel.  A monolithic P kernel would have to re-read the
//    gate/up weights or duplicate a GEMM, so the useful fusion boundary here is
//    the elementwise epilogue.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cstdlib>
#include <type_traits>

namespace {

constexpr int kBlock = 256;

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_down_sync(0xffffffffu, v, offset);
  }
  return v;
}

__device__ __forceinline__ void load_bf16x4_to_float4(
    const __nv_bfloat16* p, float (&out)[4]) {
  const uint2 raw = *reinterpret_cast<const uint2*>(p);
  const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const float2 f = __bfloat1622float2(pairs[i]);
    out[2 * i] = f.x;
    out[2 * i + 1] = f.y;
  }
}

__device__ __forceinline__ void store_float4_to_bf16x4(
    __nv_bfloat16* p, const float (&v)[4]) {
  __nv_bfloat162 pairs[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    pairs[i] = __floats2bfloat162_rn(v[2 * i], v[2 * i + 1]);
  }
  uint2 raw;
  __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(&raw);
  dst[0] = pairs[0];
  dst[1] = pairs[1];
  *reinterpret_cast<uint2*>(p) = raw;
}

template <int ELEMS>
__device__ __forceinline__ void copy_bf16_vec(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst) {
  if constexpr (ELEMS == 4) {
    *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(src);
  } else {
#pragma unroll
    for (int j = 0; j < ELEMS; ++j) {
      dst[j] = src[j];
    }
  }
}

// One warp handles one head.  Lane `l` owns head_dim/32 contiguous elements.
// With head_dim 128 that is 4 bf16 = one 8-byte vector load/store.  NORM=false
// is the Granite/Llama path: RoPE only, no per-head RMSNorm.
template <int ELEMS, bool NORM>
__device__ __forceinline__ void norm_rope_head(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    const float* __restrict__ cos_sin,
    int head_dim,
    int lane,
    float eps,
    float (&out)[ELEMS]) {
  const int base = lane * ELEMS;
  float v[ELEMS];
  float sum = 0.0f;

  if constexpr (ELEMS == 4) {
    load_bf16x4_to_float4(x + base, v);
  } else {
#pragma unroll
    for (int j = 0; j < ELEMS; ++j) {
      v[j] = __bfloat162float(x[base + j]);
    }
  }

  if constexpr (NORM) {
    if constexpr (ELEMS == 4) {
      float wv[4];
      load_bf16x4_to_float4(weight + base, wv);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        sum += v[j] * v[j];
      }
      sum = warp_reduce_sum(sum);
      sum = __shfl_sync(0xffffffffu, sum, 0);
      const float rms = rsqrtf(sum / static_cast<float>(head_dim) + eps);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        v[j] = __bfloat162float(__float2bfloat16(v[j] * rms));
        v[j] *= wv[j];
        v[j] = __bfloat162float(__float2bfloat16(v[j]));
      }
    } else {
#pragma unroll
      for (int j = 0; j < ELEMS; ++j) {
        sum += v[j] * v[j];
      }
      sum = warp_reduce_sum(sum);
      sum = __shfl_sync(0xffffffffu, sum, 0);
      const float rms = rsqrtf(sum / static_cast<float>(head_dim) + eps);
#pragma unroll
      for (int j = 0; j < ELEMS; ++j) {
        v[j] = __bfloat162float(__float2bfloat16(v[j] * rms));
        v[j] *= __bfloat162float(weight[base + j]);
        v[j] = __bfloat162float(__float2bfloat16(v[j]));
      }
    }
  }

  // RoPE rotates (x[j], x[j + head_dim/2]).  Lane l and l^16 own the two
  // halves of the same pair, so one shuffle exchanges all ELEMS partners.
  float partner[ELEMS];
#pragma unroll
  for (int j = 0; j < ELEMS; ++j) {
    partner[j] = __shfl_xor_sync(0xffffffffu, v[j], 16);
  }

  const int half = head_dim >> 1;
  const int cs_base = base & (half - 1);  // head_dim is a power of two here
#pragma unroll
  for (int j = 0; j < ELEMS; ++j) {
    const float c = cos_sin[cs_base + j];
    const float s = cos_sin[half + cs_base + j];
    v[j] = (lane < 16) ? (v[j] * c - partner[j] * s)
                       : (v[j] * c + partner[j] * s);
  }

#pragma unroll
  for (int j = 0; j < ELEMS; ++j) {
    out[j] = v[j];
  }
  if constexpr (ELEMS == 4) {
    store_float4_to_bf16x4(x + base, v);
  } else {
#pragma unroll
    for (int j = 0; j < ELEMS; ++j) {
      x[base + j] = __float2bfloat16(v[j]);
    }
  }
}

template <int ELEMS, int WARPS, bool NORM>
__global__ void qk_norm_rope_kernel(
    __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ q_weight,
    const __nv_bfloat16* __restrict__ k_weight,
    const float* __restrict__ cos_sin_cache,
    const int64_t* __restrict__ positions,
    int num_q_heads,
    int num_k_heads,
    int head_dim,
    int64_t q_token_stride,
    int64_t k_token_stride,
    const __nv_bfloat16* __restrict__ v,
    int64_t v_token_stride,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    int64_t cache_slot_stride,
    const int32_t* __restrict__ slot_mapping,
    float eps) {
  // One warp per head.  grid.y is the token, grid.x covers all q and k heads;
  // spreading heads over CTAs gives tiny decode batches enough blocks to use
  // more than one SM.
  const int token = blockIdx.y;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int h = blockIdx.x * WARPS + warp;
  const int total_heads = num_q_heads + num_k_heads;
  if (h >= total_heads) {
    return;
  }
  const int64_t pos = positions[token];
  const float* cs = cos_sin_cache + pos * head_dim;
  if (h < num_q_heads) {
    const int64_t off = static_cast<int64_t>(token) * q_token_stride +
                        static_cast<int64_t>(h) * head_dim;
    float out[ELEMS];
    norm_rope_head<ELEMS, NORM>(q + off, q_weight, cs, head_dim, lane, eps, out);
  } else {
    const int kh = h - num_q_heads;
    const int64_t off = static_cast<int64_t>(token) * k_token_stride +
                        static_cast<int64_t>(kh) * head_dim;
    float out[ELEMS];
    norm_rope_head<ELEMS, NORM>(k + off, k_weight, cs, head_dim, lane, eps, out);

    if (k_cache != nullptr) {
      const int slot = slot_mapping[token];
      if (slot >= 0) {
        const int64_t cache_off = static_cast<int64_t>(slot) * cache_slot_stride +
                                  static_cast<int64_t>(kh) * head_dim +
                                  static_cast<int64_t>(lane) * ELEMS;
        // k is already normalised/rotated in registers; only v is a fresh read.
        if constexpr (ELEMS == 4) {
          store_float4_to_bf16x4(k_cache + cache_off, out);
        } else {
#pragma unroll
          for (int j = 0; j < ELEMS; ++j) {
            k_cache[cache_off + j] = __float2bfloat16(out[j]);
          }
        }
        const int64_t v_off = static_cast<int64_t>(token) * v_token_stride +
                              static_cast<int64_t>(kh) * head_dim +
                              static_cast<int64_t>(lane) * ELEMS;
        copy_bf16_vec<ELEMS>(v + v_off, v_cache + cache_off);
      }
    }
  }
}

__device__ __forceinline__ float silu_scalar(float x) {
  // Match PyTorch's bf16 SiLU -> bf16 multiply path in the MoE baseline.
  return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float silu_round_bf16(float x) {
  return __bfloat162float(__float2bfloat16(silu_scalar(x)));
}

__global__ void silu_mul_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    __nv_bfloat16* __restrict__ out,
    int intermediate) {
  // grid.y = token, grid.x covers intermediate/8 vectors.  This avoids an
  // integer divide/modulo per element that the flat version paid.
  const int row = blockIdx.y;
  const int vec = blockIdx.x * blockDim.x + threadIdx.x;
  const int vec_per_row = intermediate / 8;
  if (vec >= vec_per_row) {
    return;
  }
  const int64_t col = static_cast<int64_t>(vec) * 8;
  const int64_t in_base = static_cast<int64_t>(row) * (2 * static_cast<int64_t>(intermediate)) + col;
  const int64_t up_base = in_base + intermediate;
  const int64_t out_base = static_cast<int64_t>(row) * intermediate + col;

  const uint4 gate_raw = *reinterpret_cast<const uint4*>(gate_up + in_base);
  const uint4 up_raw = *reinterpret_cast<const uint4*>(gate_up + up_base);
  const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gate_raw);
  const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(&up_raw);
  __nv_bfloat162 res[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 gf = __bfloat1622float2(gp[i]);
    const float2 uf = __bfloat1622float2(up[i]);
    res[i] = __floats2bfloat162_rn(silu_round_bf16(gf.x) * uf.x,
                                   silu_round_bf16(gf.y) * uf.y);
  }
  uint4 raw;
  __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(&raw);
  dst[0] = res[0];
  dst[1] = res[1];
  dst[2] = res[2];
  dst[3] = res[3];
  *reinterpret_cast<uint4*>(out + out_base) = raw;
}

}  // namespace

void qk_norm_rope_impl(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor q_weight,
    torch::Tensor k_weight,
    torch::Tensor cos_sin_cache,
    torch::Tensor positions,
    double eps,
    torch::Tensor* v,
    torch::Tensor* k_cache,
    torch::Tensor* v_cache,
    torch::Tensor* slot_mapping,
    bool apply_norm) {
  TORCH_CHECK(q.is_cuda() && k.is_cuda(), "q/k must be CUDA");
  TORCH_CHECK(q.scalar_type() == torch::kBFloat16 && k.scalar_type() == torch::kBFloat16,
              "q/k must be bf16");
  if (apply_norm) {
    TORCH_CHECK(q_weight.scalar_type() == torch::kBFloat16 &&
                k_weight.scalar_type() == torch::kBFloat16,
                "norm weights must be bf16");
  }
  TORCH_CHECK(cos_sin_cache.scalar_type() == torch::kFloat32,
              "cos_sin_cache must be fp32");
  TORCH_CHECK(cos_sin_cache.is_contiguous(), "cos_sin_cache must be contiguous");
  TORCH_CHECK(q.dim() == 3 && k.dim() == 3, "q/k must be [T, heads, head_dim]");
  TORCH_CHECK(q.size(0) == k.size(0), "q/k token count mismatch");
  const int head_dim = static_cast<int>(q.size(2));
  TORCH_CHECK(k.size(2) == head_dim, "q/k head_dim mismatch");
  // q/k may be slices of the fused QKV buffer: token stride can be larger
  // than heads * head_dim, but each head must still be contiguous.
  TORCH_CHECK(q.stride(2) == 1 && k.stride(2) == 1, "q/k last dim must be contiguous");
  TORCH_CHECK(q.stride(1) == head_dim && k.stride(1) == head_dim,
              "q/k head stride mismatch");
  TORCH_CHECK(head_dim == 64 || head_dim == 128, "head_dim must be 64 or 128");
  if (apply_norm) {
    TORCH_CHECK(q_weight.numel() == head_dim && k_weight.numel() == head_dim,
                "norm weight shape mismatch");
  }
  TORCH_CHECK(positions.scalar_type() == torch::kInt64, "positions must be int64");
  TORCH_CHECK(positions.numel() == q.size(0), "positions size mismatch");

  const int tokens = static_cast<int>(q.size(0));
  if (tokens == 0) {
    return;
  }
  const int num_q_heads = static_cast<int>(q.size(1));
  const int num_k_heads = static_cast<int>(k.size(1));
  const int total_heads = num_q_heads + num_k_heads;

  const __nv_bfloat16* q_weight_ptr =
      apply_norm ? reinterpret_cast<const __nv_bfloat16*>(q_weight.data_ptr()) : nullptr;
  const __nv_bfloat16* k_weight_ptr =
      apply_norm ? reinterpret_cast<const __nv_bfloat16*>(k_weight.data_ptr()) : nullptr;
  const __nv_bfloat16* v_ptr = nullptr;
  __nv_bfloat16* k_cache_ptr = nullptr;
  __nv_bfloat16* v_cache_ptr = nullptr;
  const int32_t* slot_ptr = nullptr;
  int64_t v_token_stride = 0;
  int64_t cache_slot_stride = 0;

  if (v != nullptr) {
    TORCH_CHECK(k_cache != nullptr && v_cache != nullptr && slot_mapping != nullptr,
                "KV cache and slot mapping are required with v");
    TORCH_CHECK(v->is_cuda() && v->scalar_type() == torch::kBFloat16,
                "v must be CUDA bf16");
    TORCH_CHECK(v->dim() == 3 && v->size(0) == q.size(0) &&
                v->size(1) == num_k_heads && v->size(2) == head_dim,
                "v shape must match k");
    TORCH_CHECK(v->stride(2) == 1 && v->stride(1) == head_dim,
                "v head layout mismatch");
    TORCH_CHECK(k_cache->is_cuda() && v_cache->is_cuda(),
                "KV cache must be CUDA");
    TORCH_CHECK(k_cache->scalar_type() == torch::kBFloat16 &&
                v_cache->scalar_type() == torch::kBFloat16,
                "fused KV write supports bf16 cache only");
    TORCH_CHECK(k_cache->is_contiguous() && v_cache->is_contiguous(),
                "KV cache must be contiguous");
    TORCH_CHECK(k_cache->numel() == v_cache->numel(),
                "k/v cache size mismatch");
    const int64_t slot_stride = static_cast<int64_t>(num_k_heads) * head_dim;
    TORCH_CHECK(slot_stride > 0 && k_cache->numel() % slot_stride == 0,
                "KV cache size is not a multiple of kv_heads * head_dim");
    TORCH_CHECK(slot_mapping->is_cuda() && slot_mapping->is_contiguous(),
                "slot_mapping must be CUDA contiguous");
    TORCH_CHECK(slot_mapping->scalar_type() == torch::kInt32,
                "slot_mapping must be int32");
    TORCH_CHECK(slot_mapping->numel() == q.size(0),
                "slot_mapping size mismatch");
    v_ptr = reinterpret_cast<const __nv_bfloat16*>(v->data_ptr());
    v_token_stride = v->stride(0);
    k_cache_ptr = reinterpret_cast<__nv_bfloat16*>(k_cache->data_ptr());
    v_cache_ptr = reinterpret_cast<__nv_bfloat16*>(v_cache->data_ptr());
    slot_ptr = slot_mapping->data_ptr<int32_t>();
    cache_slot_stride = slot_stride;
  }

  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  int warps = 4;
  if (const char* env = std::getenv("A2P_A_WARPS")) {
    const int n = std::atoi(env);
    if (n == 1 || n == 2 || n == 4 || n == 8) {
      warps = n;
    }
  }
  const int blocks_x = (total_heads + warps - 1) / warps;

  auto launch = [&](auto elems_tag, auto warps_tag, auto norm_tag) {
    constexpr int ELEMS = decltype(elems_tag)::value;
    constexpr int WARPS = decltype(warps_tag)::value;
    constexpr bool NORM = decltype(norm_tag)::value;
    qk_norm_rope_kernel<ELEMS, WARPS, NORM><<<dim3(blocks_x, tokens), WARPS * 32, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(q.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(k.data_ptr()),
        q_weight_ptr,
        k_weight_ptr,
        cos_sin_cache.data_ptr<float>(),
        positions.data_ptr<int64_t>(),
        num_q_heads,
        num_k_heads,
        head_dim,
        q.stride(0),
        k.stride(0),
        v_ptr,
        v_token_stride,
        k_cache_ptr,
        v_cache_ptr,
        cache_slot_stride,
        slot_ptr,
        static_cast<float>(eps));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  };
  auto dispatch_warps = [&](auto elems_tag, auto norm_tag) {
    switch (warps) {
      case 1: launch(elems_tag, std::integral_constant<int, 1>{}, norm_tag); break;
      case 2: launch(elems_tag, std::integral_constant<int, 2>{}, norm_tag); break;
      case 4: launch(elems_tag, std::integral_constant<int, 4>{}, norm_tag); break;
      default: launch(elems_tag, std::integral_constant<int, 8>{}, norm_tag); break;
    }
  };
  if (apply_norm) {
    if (head_dim == 128) {
      dispatch_warps(std::integral_constant<int, 4>{}, std::true_type{});
    } else {
      dispatch_warps(std::integral_constant<int, 2>{}, std::true_type{});
    }
  } else {
    if (head_dim == 128) {
      dispatch_warps(std::integral_constant<int, 4>{}, std::false_type{});
    } else {
      dispatch_warps(std::integral_constant<int, 2>{}, std::false_type{});
    }
  }
}

void qk_norm_rope(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor q_weight,
    torch::Tensor k_weight,
    torch::Tensor cos_sin_cache,
    torch::Tensor positions,
    double eps) {
  qk_norm_rope_impl(q, k, q_weight, k_weight, cos_sin_cache, positions, eps,
                    nullptr, nullptr, nullptr, nullptr, true);
}

void qk_norm_rope_kv(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor q_weight,
    torch::Tensor k_weight,
    torch::Tensor cos_sin_cache,
    torch::Tensor positions,
    double eps,
    torch::Tensor k_cache,
    torch::Tensor v_cache,
    torch::Tensor slot_mapping) {
  qk_norm_rope_impl(q, k, q_weight, k_weight, cos_sin_cache, positions, eps,
                    &v, &k_cache, &v_cache, &slot_mapping, true);
}

void rope_kv(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor cos_sin_cache,
    torch::Tensor positions,
    torch::Tensor k_cache,
    torch::Tensor v_cache,
    torch::Tensor slot_mapping) {
  qk_norm_rope_impl(q, k, torch::Tensor(), torch::Tensor(),
                    cos_sin_cache, positions, 0.0,
                    &v, &k_cache, &v_cache, &slot_mapping, false);
}

torch::Tensor silu_mul(torch::Tensor gate_up) {
  TORCH_CHECK(gate_up.is_cuda(), "gate_up must be CUDA");
  TORCH_CHECK(gate_up.scalar_type() == torch::kBFloat16, "gate_up must be bf16");
  TORCH_CHECK(gate_up.is_contiguous(), "gate_up must be contiguous");
  TORCH_CHECK(gate_up.dim() == 2, "gate_up must be [T, 2I]");
  const int64_t tokens = gate_up.size(0);
  const int64_t total = gate_up.size(1);
  TORCH_CHECK(total % 2 == 0, "last dim must be even");
  const int64_t intermediate = total / 2;
  TORCH_CHECK(intermediate % 8 == 0, "intermediate must be divisible by 8");

  auto out = torch::empty({tokens, intermediate}, gate_up.options());
  if (tokens == 0) {
    return out;
  }
  const int vec_per_row = static_cast<int>(intermediate / 8);
  const int blocks_x = (vec_per_row + kBlock - 1) / kBlock;
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  silu_mul_kernel<<<dim3(blocks_x, tokens), kBlock, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(gate_up.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
      static_cast<int>(intermediate));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("qk_norm_rope", &qk_norm_rope,
        "Qwen-style per-head q/k RMSNorm + RoPE (in place)",
        pybind11::arg("q"), pybind11::arg("k"),
        pybind11::arg("q_weight"), pybind11::arg("k_weight"),
        pybind11::arg("cos_sin_cache"), pybind11::arg("positions"),
        pybind11::arg("eps"));
  m.def("rope_kv", &rope_kv,
        "RoPE + paged KV write without q/k RMSNorm (Granite/Llama path)",
        pybind11::arg("q"), pybind11::arg("k"), pybind11::arg("v"),
        pybind11::arg("cos_sin_cache"), pybind11::arg("positions"),
        pybind11::arg("k_cache"), pybind11::arg("v_cache"),
        pybind11::arg("slot_mapping"));
  m.def("qk_norm_rope_kv", &qk_norm_rope_kv,
        "q/k RMSNorm + RoPE + paged KV write (in place)",
        pybind11::arg("q"), pybind11::arg("k"), pybind11::arg("v"),
        pybind11::arg("q_weight"), pybind11::arg("k_weight"),
        pybind11::arg("cos_sin_cache"), pybind11::arg("positions"),
        pybind11::arg("eps"), pybind11::arg("k_cache"), pybind11::arg("v_cache"),
        pybind11::arg("slot_mapping"));
  m.def("silu_mul", &silu_mul, "silu(gate) * up",
        pybind11::arg("gate_up"));
}
