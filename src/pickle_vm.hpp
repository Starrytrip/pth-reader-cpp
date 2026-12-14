#pragma once

#include "pth_reader/pth_reader.hpp"
#include "zip_archive.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace pth_reader::detail {

/// Executes Pickle protocols 2-5 over a strict PyTorch global whitelist (no arbitrary code execution).
[[nodiscard]] Result<ValuePtr> run_safe_pickle_vm(
    const std::vector<std::uint8_t>& pkl,
    StoredZipArchive& archive,
    std::string prefix,
    const LoadOptions& options
);

}  // namespace pth_reader::detail
