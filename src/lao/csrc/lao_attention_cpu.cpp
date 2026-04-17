#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include <torch/extension.h>

namespace {

torch::Tensor lao_attention_exact_cpu(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& chunk_scores,
    const torch::Tensor& chunk_assignment,
    const std::vector<int64_t>& chunk_offsets,
    bool enable_gqa) {
  TORCH_CHECK(q.device().is_cpu(), "q must be on CPU");
  TORCH_CHECK(k.device().is_cpu(), "k must be on CPU");
  TORCH_CHECK(v.device().is_cpu(), "v must be on CPU");
  TORCH_CHECK(chunk_scores.device().is_cpu(), "chunk_scores must be on CPU");
  TORCH_CHECK(chunk_assignment.device().is_cpu(), "chunk_assignment must be on CPU");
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
  TORCH_CHECK(!chunk_offsets.empty() && chunk_offsets.front() == 0, "chunk_offsets must start at 0");
  TORCH_CHECK(chunk_offsets.back() == T, "chunk_offsets must end at T");
  for (size_t i = 0; i + 1 < chunk_offsets.size(); ++i) {
    TORCH_CHECK(chunk_offsets[i + 1] > chunk_offsets[i], "chunk_offsets must be strictly increasing");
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

  auto out = torch::zeros({B, Hq, T, D}, qf.options());

  auto q_acc = qf.accessor<float, 4>();
  auto k_acc = kf.accessor<float, 4>();
  auto v_acc = vf.accessor<float, 4>();
  auto s_acc = sf.accessor<float, 4>();
  auto ca_acc = ca.accessor<int64_t, 1>();
  auto out_acc = out.accessor<float, 4>();

  const float scale = 1.0f / std::sqrt(static_cast<float>(D));
  const float neg_inf = -std::numeric_limits<float>::infinity();

  for (int64_t b = 0; b < B; ++b) {
    for (int64_t h = 0; h < Hq; ++h) {
      const int64_t kv_h = enable_gqa ? (h / head_repeat) : h;
      for (int64_t t = 0; t < T; ++t) {
        const int64_t query_chunk = ca_acc[t];
        float running_max = neg_inf;
        float running_denom = 0.0f;
        std::vector<float> running_num(static_cast<size_t>(D), 0.0f);

        for (int64_t chunk_idx = 0; chunk_idx < C; ++chunk_idx) {
          const float bias = chunk_idx < query_chunk ? s_acc[b][h][t][chunk_idx] : 0.0f;
          float local_max = neg_inf;
          for (int64_t j = chunk_offsets[chunk_idx]; j < chunk_offsets[chunk_idx + 1]; ++j) {
            if (j > t) {
              break;
            }
            float dot = 0.0f;
            for (int64_t d = 0; d < D; ++d) {
              dot += q_acc[b][h][t][d] * k_acc[b][kv_h][j][d];
            }
            local_max = std::max(local_max, dot * scale + bias);
          }
          if (local_max == neg_inf) {
            continue;
          }

          const float new_max = std::max(running_max, local_max);
          const float prev_scale = running_max == neg_inf ? 0.0f : std::exp(running_max - new_max);
          for (int64_t d = 0; d < D; ++d) {
            running_num[static_cast<size_t>(d)] *= prev_scale;
          }
          running_denom *= prev_scale;

          for (int64_t j = chunk_offsets[chunk_idx]; j < chunk_offsets[chunk_idx + 1]; ++j) {
            if (j > t) {
              break;
            }
            float dot = 0.0f;
            for (int64_t d = 0; d < D; ++d) {
              dot += q_acc[b][h][t][d] * k_acc[b][kv_h][j][d];
            }
            const float weight = std::exp(dot * scale + bias - new_max);
            running_denom += weight;
            for (int64_t d = 0; d < D; ++d) {
              running_num[static_cast<size_t>(d)] += weight * v_acc[b][kv_h][j][d];
            }
          }
          running_max = new_max;
        }

        TORCH_CHECK(running_denom > 0.0f, "running_denom must stay positive");
        for (int64_t d = 0; d < D; ++d) {
          out_acc[b][h][t][d] = running_num[static_cast<size_t>(d)] / running_denom;
        }
      }
    }
  }

  return out.to(q.scalar_type());
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("lao_attention_exact_cpu", &lao_attention_exact_cpu, "Exact LAO attention CPU reference");
}
