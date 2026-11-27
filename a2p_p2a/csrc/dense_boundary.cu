// Dense A2P/P2A boundary kernel: residual add + RMSNorm.
//
// A2P: attn_out + residual -> rmsnorm -> MLP input
// P2A: mlp_out  + residual -> rmsnorm -> next attention input
//
// One CTA per token. Each thread keeps its slice of the summed activations
// in registers, so the second pass (normalize + store) does not re-read HBM.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <type_traits>

namespace {

constexpr int kBlock = 256;
constexpr int kVec = 8;          // bf16 elements per thread per iteration
constexpr int kMaxIters = 4;     // supports H <= kBlock * kVec * kMaxIters = 8192

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_down_sync(0xffffffffu, v, offset);
  }
  return v;
}

__device__ __forceinline__ void load_bf16x8_to_float8(
    const __nv_bfloat16* p, float (&out)[kVec]) {
  // 16 bytes = 8 bf16
  const float4 raw = *reinterpret_cast<const float4*>(p);
  const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(pairs[i]);
    out[2 * i] = f.x;
    out[2 * i + 1] = f.y;
  }
}

__device__ __forceinline__ void store_float8_to_bf16x8(
    __nv_bfloat16* p, const float (&v)[kVec]) {
  __nv_bfloat162 pairs[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    pairs[i] = __floats2bfloat162_rn(v[2 * i], v[2 * i + 1]);
  }
  float4 raw;
  __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(&raw);
  dst[0] = pairs[0];
  dst[1] = pairs[1];
  dst[2] = pairs[2];
  dst[3] = pairs[3];
  *reinterpret_cast<float4*>(p) = raw;
}

// H <= 8192, H % kVec == 0. ITERS is a compile-time specialization so the
// summed activations stay in registers instead of a dynamically indexed array.
template <int ITERS>
__global__ void add_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ normed,
    __nv_bfloat16* __restrict__ residual_out,
    int hidden,
    float eps,
    float inv_hidden,
    float x_scale) {
  const int token = blockIdx.x;
  const int tid = threadIdx.x;
  const int64_t base = static_cast<int64_t>(token) * hidden;

  float s[ITERS][kVec];
  float sum = 0.0f;

#pragma unroll
  for (int it = 0; it < ITERS; ++it) {
    const int offset = (it * kBlock + tid) * kVec;
    if (offset < hidden) {
      float xv[kVec];
      float rv[kVec];
      load_bf16x8_to_float8(x + base + offset, xv);
      load_bf16x8_to_float8(residual + base + offset, rv);
#pragma unroll
      for (int j = 0; j < kVec; ++j) {
        const float v = rv[j] + xv[j] * x_scale;
        s[it][j] = v;
        sum += v * v;
      }
    }
  }

  // Block-wide sum of squares.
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
    const int offset = (it * kBlock + tid) * kVec;
    if (offset < hidden) {
      float wv[kVec];
      load_bf16x8_to_float8(weight + offset, wv);
      float out[kVec];
#pragma unroll
      for (int j = 0; j < kVec; ++j) {
        out[j] = s[it][j] * rms * wv[j];
      }
      store_float8_to_bf16x8(residual_out + base + offset, s[it]);
      store_float8_to_bf16x8(normed + base + offset, out);
    }
  }
}

}  // namespace

std::vector<torch::Tensor> add_rmsnorm(
    torch::Tensor x,
    torch::Tensor residual,
    torch::Tensor weight,
    double eps,
    double x_scale) {
  TORCH_CHECK(x.is_cuda() && residual.is_cuda() && weight.is_cuda(), "inputs must be CUDA");
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16, "x must be bf16");
  TORCH_CHECK(residual.scalar_type() == torch::kBFloat16, "residual must be bf16");
  TORCH_CHECK(weight.scalar_type() == torch::kBFloat16, "weight must be bf16");
  TORCH_CHECK(x.is_contiguous() && residual.is_contiguous() && weight.is_contiguous(),
              "inputs must be contiguous");
  TORCH_CHECK(x.dim() == 2 && residual.sizes() == x.sizes(), "x/residual shape mismatch");
  TORCH_CHECK(weight.dim() == 1 && weight.size(0) == x.size(1), "weight shape mismatch");
  TORCH_CHECK(x.size(1) % kVec == 0, "hidden must be divisible by 8");
  TORCH_CHECK(x.size(1) <= kBlock * kVec * kMaxIters, "hidden too large");

  auto normed = torch::empty_like(x);
  auto residual_out = torch::empty_like(x);
  const int hidden = static_cast<int>(x.size(1));
  const int tokens = static_cast<int>(x.size(0));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  auto launch = [&](auto iters_tag) {
    constexpr int ITERS = decltype(iters_tag)::value;
    add_rmsnorm_kernel<ITERS><<<tokens, kBlock, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(residual.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(normed.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(residual_out.data_ptr()),
        hidden,
        static_cast<float>(eps),
        1.0f / static_cast<float>(hidden),
        static_cast<float>(x_scale));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  };
  if (hidden <= kBlock * kVec) {
    launch(std::integral_constant<int, 1>{});
  } else if (hidden <= 2 * kBlock * kVec) {
    launch(std::integral_constant<int, 2>{});
  } else {
    launch(std::integral_constant<int, 4>{});
  }
  return {normed, residual_out};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("add_rmsnorm", &add_rmsnorm, "dense A2P/P2A: residual add + RMSNorm",
        pybind11::arg("x"), pybind11::arg("residual"), pybind11::arg("weight"),
        pybind11::arg("eps"), pybind11::arg("x_scale") = 1.0);
}
