#pragma once

#include "pth_reader/pth_reader.hpp"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace pth_reader::detail {

struct ZipEntry {
    std::uint16_t method = 0;
    std::uint64_t compressed_size = 0;
    std::uint64_t uncompressed_size = 0;
    std::uint64_t local_header_offset = 0;
};

/// Pure-C++23 STORED ZIP / ZIP64 archive reader (for modern PyTorch `.pth` containers).
class StoredZipArchive {
public:
    [[nodiscard]] static Result<StoredZipArchive> open(
        const std::filesystem::path& path,
        const LoadOptions& options
    );

    [[nodiscard]] std::optional<std::string> find_pkl_entry() const;

    [[nodiscard]] Result<std::vector<std::uint8_t>> read_entry(const std::string& name);

private:
    StoredZipArchive(std::ifstream in, std::uint64_t file_size, const LoadOptions& options)
        : in_(std::move(in)), file_size_(file_size), options_(options) {}

    std::ifstream in_;
    std::uint64_t file_size_ = 0;
    LoadOptions options_;
    std::unordered_map<std::string, ZipEntry> entries_;
};

}  // namespace pth_reader::detail
