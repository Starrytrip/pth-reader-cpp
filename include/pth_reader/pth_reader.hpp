#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <initializer_list>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace pth_reader {

enum class ErrorKind {
    Io,
    InvalidArchive,
    UnsupportedCompression,
    InvalidPickle,
    UnsafeGlobal,
    InvalidTensor,
};

struct Error {
    ErrorKind kind = ErrorKind::InvalidArchive;
    std::string message;
};

template <typename T>
using Result = std::expected<T, Error>;

enum class DType {
    Float32,
    Float16,
    BFloat16,
    Float64,
    Int32,
    Int64,
    Int16,
    Int8,
    UInt8,
    Bool,
};

[[nodiscard]] constexpr std::size_t dtype_size(DType dtype) noexcept {
    switch (dtype) {
        case DType::Float32: return 4;
        case DType::Float16: return 2;
        case DType::BFloat16: return 2;
        case DType::Float64: return 8;
        case DType::Int32: return 4;
        case DType::Int64: return 8;
        case DType::Int16: return 2;
        case DType::Int8: return 1;
        case DType::UInt8: return 1;
        case DType::Bool: return 1;
    }
    return 0;
}

[[nodiscard]] constexpr std::string_view dtype_name(DType dtype) noexcept {
    switch (dtype) {
        case DType::Float32: return "float32";
        case DType::Float16: return "float16";
        case DType::BFloat16: return "bfloat16";
        case DType::Float64: return "float64";
        case DType::Int32: return "int32";
        case DType::Int64: return "int64";
        case DType::Int16: return "int16";
        case DType::Int8: return "int8";
        case DType::UInt8: return "uint8";
        case DType::Bool: return "bool";
    }
    return "unknown";
}

/// Contiguous row-major little-endian tensor decoded from a PyTorch `.pth` archive.
struct Tensor {
    DType dtype = DType::Float32;
    std::vector<std::int64_t> shape;
    std::vector<std::uint8_t> data;

    [[nodiscard]] std::int64_t numel() const noexcept;
    [[nodiscard]] std::size_t nbytes() const noexcept { return data.size(); }
    [[nodiscard]] bool empty() const noexcept { return data.empty(); }

    template <typename T>
    [[nodiscard]] std::span<const T> as_span() const noexcept {
        static_assert(std::is_trivially_copyable_v<T>, "T must be trivially copyable");
        if (data.empty() || data.size() % sizeof(T) != 0) {
            return {};
        }
        return std::span<const T>(
            reinterpret_cast<const T*>(data.data()),
            data.size() / sizeof(T)
        );
    }
};

struct Value;
using ValuePtr = std::shared_ptr<Value>;

struct List {
    std::vector<ValuePtr> items;
};

struct Tuple {
    std::vector<ValuePtr> items;
};

struct Dict {
    std::vector<std::pair<ValuePtr, ValuePtr>> entries;

    void set(ValuePtr key, ValuePtr val);
    [[nodiscard]] ValuePtr find(std::string_view key) const;
};

struct Value {
    using Storage = std::variant<
        std::monostate,
        bool,
        std::int64_t,
        double,
        std::string,
        std::vector<std::uint8_t>,
        std::shared_ptr<List>,
        std::shared_ptr<Tuple>,
        std::shared_ptr<Dict>,
        std::shared_ptr<Tensor>
    >;

    Storage storage;

    [[nodiscard]] bool is_null() const noexcept;
    [[nodiscard]] std::optional<bool> as_bool() const noexcept;
    [[nodiscard]] std::optional<std::int64_t> as_int() const noexcept;
    [[nodiscard]] std::optional<double> as_double() const noexcept;
    [[nodiscard]] std::optional<std::string_view> as_string() const noexcept;
    [[nodiscard]] const std::vector<std::uint8_t>* as_bytes() const noexcept;
    [[nodiscard]] const List* as_list() const noexcept;
    [[nodiscard]] const Tuple* as_tuple() const noexcept;
    [[nodiscard]] const Dict* as_dict() const noexcept;
    [[nodiscard]] std::shared_ptr<Tensor> as_tensor() const noexcept;
};

struct LoadOptions {
    std::uint64_t max_central_dir_bytes = 512ull * 1024ull * 1024ull;
    std::uint64_t max_entry_bytes = 2ull * 1024ull * 1024ull * 1024ull;
    std::uint64_t max_tensor_bytes = 2ull * 1024ull * 1024ull * 1024ull;
};

struct Checkpoint {
    ValuePtr root;
    std::unordered_map<std::string, std::shared_ptr<Tensor>> tensors;
};

[[nodiscard]] Result<ValuePtr> load_value(
    const std::filesystem::path& path,
    const LoadOptions& options = {}
);

[[nodiscard]] std::unordered_map<std::string, std::shared_ptr<Tensor>> extract_tensors(
    const ValuePtr& root,
    std::initializer_list<std::string_view> preferred_subdicts = {"weight", "model", "state_dict"}
);

[[nodiscard]] Result<Checkpoint> load(
    const std::filesystem::path& path,
    const LoadOptions& options = {}
);

}  // namespace pth_reader
