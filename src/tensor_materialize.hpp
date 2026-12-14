#pragma once

#include "pth_reader/pth_reader.hpp"

#include <cstdint>
#include <string_view>
#include <vector>

namespace pth_reader::detail {

/// Materializes a raw strided PyTorch storage slice into a contiguous row-major `Tensor`.
[[nodiscard]] Result<Tensor> materialize_strided_tensor(
    DType dtype,
    const std::vector<std::uint8_t>& blob,
    std::string_view storage_key,
    const std::vector<std::int64_t>& sizes,
    const std::vector<std::int64_t>& strides,
    std::int64_t offset,
    const LoadOptions& options
);

}  // namespace pth_reader::detail
