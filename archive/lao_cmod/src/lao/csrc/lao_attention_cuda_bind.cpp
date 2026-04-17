#include <torch/extension.h>

#include <vector>

torch::Tensor lao_attention_exact_cuda(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& chunk_scores,
    const torch::Tensor& chunk_assignment,
    const std::vector<int64_t>& chunk_offsets,
    bool enable_gqa);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("lao_attention_exact_cuda", &lao_attention_exact_cuda, "Exact LAO attention CUDA reference");
}
