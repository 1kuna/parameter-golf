#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include <cuda.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

namespace {

__device__ __forceinline__ float warp_reduce_sum(float value) {
  for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(0xffffffff, value, offset);
  }
  return value;
}

__global__ void lao_attention_exact_cuda_warp_kernel(
    const float* q,
    const float* k,
    const float* v,
    const float* chunk_scores,
    const int64_t* chunk_assignment,
    const int64_t* chunk_offsets,
    float* out,
    int64_t B,
    int64_t Hq,
    int64_t Hk,
    int64_t T,
    int64_t D,
    int64_t C,
    int64_t head_repeat,
    bool enable_gqa,
    float scale) {
  const int64_t query_idx = static_cast<int64_t>(blockIdx.x);
  const int64_t total_queries = B * Hq * T;
  if (query_idx >= total_queries) {
    return;
  }

  __shared__ float score_cache[256];
  __shared__ float shared_running_max;
  __shared__ float shared_running_denom;
  __shared__ float shared_prev_scale;
  __shared__ float shared_weight;
  __shared__ float shared_bias;
  __shared__ int shared_chunk_start;
  __shared__ int shared_chunk_len;

  const int lane = threadIdx.x;
  const int64_t t = query_idx % T;
  const int64_t h = (query_idx / T) % Hq;
  const int64_t b = query_idx / (T * Hq);
  const int64_t kv_h = enable_gqa ? (h / head_repeat) : h;
  const int64_t query_chunk = chunk_assignment[t];
  const float q_lane = lane < D ? q[((b * Hq + h) * T + t) * D + lane] : 0.0f;

  float running_num = 0.0f;
  if (lane == 0) {
    shared_running_max = -INFINITY;
    shared_running_denom = 0.0f;
  }
  __syncwarp();

  for (int64_t chunk_idx = 0; chunk_idx < C; ++chunk_idx) {
    if (lane == 0) {
      shared_bias =
          chunk_idx < query_chunk ? chunk_scores[((b * Hq + h) * T + t) * C + chunk_idx] : 0.0f;
      shared_chunk_start = static_cast<int>(chunk_offsets[chunk_idx]);
      const int chunk_stop = static_cast<int>(min(chunk_offsets[chunk_idx + 1], t + 1));
      shared_chunk_len = chunk_stop - shared_chunk_start;
    }
    __syncwarp();
    if (shared_chunk_len <= 0) {
      continue;
    }

    float local_max = -INFINITY;
    for (int local_idx = 0; local_idx < shared_chunk_len; ++local_idx) {
      const int64_t j = shared_chunk_start + local_idx;
      float dot = lane < D ? q_lane * k[((b * Hk + kv_h) * T + j) * D + lane] : 0.0f;
      dot = warp_reduce_sum(dot);
      if (lane == 0) {
        score_cache[local_idx] = dot * scale + shared_bias;
        local_max = fmaxf(local_max, score_cache[local_idx]);
      }
      __syncwarp();
    }

    if (lane == 0) {
      const float new_max = fmaxf(shared_running_max, local_max);
      shared_prev_scale = isfinite(shared_running_max) ? expf(shared_running_max - new_max) : 0.0f;
      shared_running_denom *= shared_prev_scale;
      shared_running_max = new_max;
    }
    __syncwarp();

    if (lane < D) {
      running_num *= shared_prev_scale;
    }
    __syncwarp();

    for (int local_idx = 0; local_idx < shared_chunk_len; ++local_idx) {
      const int64_t j = shared_chunk_start + local_idx;
      if (lane == 0) {
        shared_weight = expf(score_cache[local_idx] - shared_running_max);
        shared_running_denom += shared_weight;
      }
      __syncwarp();
      if (lane < D) {
        running_num += shared_weight * v[((b * Hk + kv_h) * T + j) * D + lane];
      }
      __syncwarp();
    }
  }

  if (lane < D) {
    out[((b * Hq + h) * T + t) * D + lane] = running_num / shared_running_denom;
  }
}

__global__ void lao_attention_exact_cuda_generic_kernel(
    const float* q,
    const float* k,
    const float* v,
    const float* chunk_scores,
    const int64_t* chunk_assignment,
    const int64_t* chunk_offsets,
    float* out,
    int64_t B,
    int64_t Hq,
    int64_t Hk,
    int64_t T,
    int64_t D,
    int64_t C,
    int64_t head_repeat,
    bool enable_gqa,
    float scale) {
  const int64_t query_idx = static_cast<int64_t>(blockIdx.x);
  const int64_t total_queries = B * Hq * T;
  if (query_idx >= total_queries) {
    return;
  }

  __shared__ float partials[256];
  __shared__ float q_shared[256];
  __shared__ float score_cache[256];
  __shared__ float shared_running_max;
  __shared__ float shared_running_denom;
  __shared__ float shared_new_max;
  __shared__ float shared_prev_scale;
  __shared__ float shared_weight;
  __shared__ int shared_chunk_active;

  const int64_t d = threadIdx.x;
  const int64_t t = query_idx % T;
  const int64_t h = (query_idx / T) % Hq;
  const int64_t b = query_idx / (T * Hq);
  const int64_t kv_h = enable_gqa ? (h / head_repeat) : h;
  const int64_t query_chunk = chunk_assignment[t];

  if (d < D) {
    q_shared[d] = q[((b * Hq + h) * T + t) * D + d];
  }
  float running_num = 0.0f;
  if (threadIdx.x == 0) {
    shared_running_max = -INFINITY;
    shared_running_denom = 0.0f;
  }
  __syncthreads();

  for (int64_t chunk_idx = 0; chunk_idx < C; ++chunk_idx) {
    const float bias =
        chunk_idx < query_chunk ? chunk_scores[((b * Hq + h) * T + t) * C + chunk_idx] : 0.0f;
    float local_max = -INFINITY;
    const int64_t chunk_start = chunk_offsets[chunk_idx];
    const int64_t chunk_stop = min(chunk_offsets[chunk_idx + 1], t + 1);
    const int64_t chunk_len = chunk_stop - chunk_start;
    if (threadIdx.x == 0) {
      shared_chunk_active = chunk_len > 0 ? 1 : 0;
    }
    __syncthreads();
    if (!shared_chunk_active) {
      continue;
    }
    for (int64_t local_idx = 0; local_idx < chunk_len; ++local_idx) {
      const int64_t j = chunk_start + local_idx;
      partials[threadIdx.x] =
          d < D ? q_shared[d] * k[((b * Hk + kv_h) * T + j) * D + d] : 0.0f;
      __syncthreads();
      for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
          partials[threadIdx.x] += partials[threadIdx.x + stride];
        }
        __syncthreads();
      }
      if (threadIdx.x == 0) {
        score_cache[local_idx] = partials[0] * scale + bias;
        local_max = fmaxf(local_max, score_cache[local_idx]);
      }
      __syncthreads();
    }
    if (threadIdx.x == 0) {
      shared_new_max = fmaxf(shared_running_max, local_max);
      shared_prev_scale = isfinite(shared_running_max) ? expf(shared_running_max - shared_new_max) : 0.0f;
      shared_running_denom *= shared_prev_scale;
    }
    __syncthreads();
    if (d < D) {
      running_num *= shared_prev_scale;
    }
    __syncthreads();

    for (int64_t local_idx = 0; local_idx < chunk_len; ++local_idx) {
      const int64_t j = chunk_start + local_idx;
      if (threadIdx.x == 0) {
        shared_weight = expf(score_cache[local_idx] - shared_new_max);
        shared_running_denom += shared_weight;
      }
      __syncthreads();
      if (d < D) {
        running_num += shared_weight * v[((b * Hk + kv_h) * T + j) * D + d];
      }
      __syncthreads();
    }
    if (threadIdx.x == 0) {
      shared_running_max = shared_new_max;
    }
    __syncthreads();
  }

  if (d < D) {
    out[((b * Hq + h) * T + t) * D + d] = running_num / shared_running_denom;
  }
}

}  // namespace

torch::Tensor lao_attention_exact_cuda(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& chunk_scores,
    const torch::Tensor& chunk_assignment,
    const std::vector<int64_t>& chunk_offsets,
    bool enable_gqa) {
  TORCH_CHECK(q.device().is_cuda(), "q must be on CUDA");
  TORCH_CHECK(k.device().is_cuda(), "k must be on CUDA");
  TORCH_CHECK(v.device().is_cuda(), "v must be on CUDA");
  TORCH_CHECK(chunk_scores.device().is_cuda(), "chunk_scores must be on CUDA");
  TORCH_CHECK(chunk_assignment.device().is_cuda(), "chunk_assignment must be on CUDA");
  TORCH_CHECK(q.dim() == 4, "q must have shape [B, Hq, T, D]");
  TORCH_CHECK(k.dim() == 4, "k must have shape [B, Hk, T, D]");
  TORCH_CHECK(v.dim() == 4, "v must have shape [B, Hk, T, D]");
  TORCH_CHECK(chunk_scores.dim() == 4, "chunk_scores must have shape [B, Hq, T, C]");
  TORCH_CHECK(chunk_assignment.dim() == 1, "chunk_assignment must have shape [T]");

  const auto B = q.size(0);
  const auto Hq = q.size(1);
  const auto T = q.size(2);
  const auto D = q.size(3);
  const auto Hk = k.size(1);
  const auto C = chunk_scores.size(3);

  TORCH_CHECK(k.size(0) == B && v.size(0) == B, "batch sizes must match");
  TORCH_CHECK(k.size(2) == T && v.size(2) == T, "sequence lengths must match");
  TORCH_CHECK(k.size(3) == D && v.size(3) == D, "head dims must match");
  TORCH_CHECK(chunk_scores.size(0) == B, "chunk_scores batch size must match");
  TORCH_CHECK(chunk_scores.size(1) == Hq, "chunk_scores head count must match");
  TORCH_CHECK(chunk_scores.size(2) == T, "chunk_scores sequence length must match");
  TORCH_CHECK(chunk_assignment.size(0) == T, "chunk_assignment length must match");
  TORCH_CHECK(static_cast<int64_t>(chunk_offsets.size()) == C + 1, "chunk_offsets length must be C + 1");
  for (size_t i = 0; i + 1 < chunk_offsets.size(); ++i) {
    TORCH_CHECK(chunk_offsets[i + 1] - chunk_offsets[i] <= 256, "prototype CUDA kernel supports chunk_size <= 256");
  }

  int64_t head_repeat = 1;
  if (enable_gqa) {
    TORCH_CHECK(Hq % Hk == 0, "Hq must be divisible by Hk when enable_gqa=True");
    head_repeat = Hq / Hk;
  } else {
    TORCH_CHECK(Hq == Hk, "Hq must equal Hk when enable_gqa=False");
  }

  auto qf = q.contiguous().to(torch::kFloat32);
  auto kf = k.contiguous().to(torch::kFloat32);
  auto vf = v.contiguous().to(torch::kFloat32);
  auto sf = chunk_scores.contiguous().to(torch::kFloat32);
  auto ca = chunk_assignment.contiguous().to(torch::kInt64);
  auto offsets = torch::tensor(chunk_offsets, torch::TensorOptions().dtype(torch::kInt64).device(q.device()));
  auto out = torch::zeros({B, Hq, T, D}, qf.options());

  TORCH_CHECK(D <= 256, "prototype CUDA kernel currently supports head_dim <= 256");
  int threads = 1;
  while (threads < D) {
    threads <<= 1;
  }
  if (threads < 32) {
    threads = 32;
  }
  const int blocks = static_cast<int>(B * Hq * T);
  const float scale = 1.0f / std::sqrt(static_cast<float>(D));

  if (D <= 32) {
    lao_attention_exact_cuda_warp_kernel<<<blocks, 32>>>(
        qf.data_ptr<float>(),
        kf.data_ptr<float>(),
        vf.data_ptr<float>(),
        sf.data_ptr<float>(),
        ca.data_ptr<int64_t>(),
        offsets.data_ptr<int64_t>(),
        out.data_ptr<float>(),
        B,
        Hq,
        Hk,
        T,
        D,
        C,
        head_repeat,
        enable_gqa,
        scale);
  } else {
    lao_attention_exact_cuda_generic_kernel<<<blocks, threads>>>(
        qf.data_ptr<float>(),
        kf.data_ptr<float>(),
        vf.data_ptr<float>(),
        sf.data_ptr<float>(),
        ca.data_ptr<int64_t>(),
        offsets.data_ptr<int64_t>(),
        out.data_ptr<float>(),
        B,
        Hq,
        Hk,
        T,
        D,
        C,
        head_repeat,
        enable_gqa,
        scale);
  }
  auto err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "CUDA kernel launch failed: ", cudaGetErrorString(err));
  return out.to(q.scalar_type());
}
