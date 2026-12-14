#include "pth_reader/pth_reader.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>

namespace pth_reader {

namespace {

[[nodiscard]] std::string utf8_path(const std::filesystem::path& path) {
    const auto u8 = path.u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

template <typename T = void>
[[nodiscard]] std::unexpected<Error> fail(ErrorKind kind, std::string msg) {
    return std::unexpected(Error{kind, std::move(msg)});
}

[[nodiscard]] std::uint16_t read_u16_le(const std::uint8_t* p) noexcept {
    return static_cast<std::uint16_t>(p[0]) | (static_cast<std::uint16_t>(p[1]) << 8);
}

[[nodiscard]] std::uint32_t read_u32_le(const std::uint8_t* p) noexcept {
    return static_cast<std::uint32_t>(p[0]) |
           (static_cast<std::uint32_t>(p[1]) << 8) |
           (static_cast<std::uint32_t>(p[2]) << 16) |
           (static_cast<std::uint32_t>(p[3]) << 24);
}

[[nodiscard]] std::uint64_t read_u64_le(const std::uint8_t* p) noexcept {
    std::uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<std::uint64_t>(p[i]) << (i * 8);
    }
    return v;
}

// -----------------------------------------------------------------------------
// Pure-C++23 STORED ZIP / ZIP64 archive reader
// -----------------------------------------------------------------------------

struct ZipEntry {
    std::uint16_t method = 0;
    std::uint64_t compressed_size = 0;
    std::uint64_t uncompressed_size = 0;
    std::uint64_t local_header_offset = 0;
};

class StoredZipArchive {
public:
    static Result<StoredZipArchive> open(
        const std::filesystem::path& path,
        const LoadOptions& options
    ) {
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        if (!in) {
            return fail(ErrorKind::Io, "Failed to open checkpoint archive: " + utf8_path(path));
        }
        const auto end_pos = in.tellg();
        if (end_pos < 22) {
            return fail(
                ErrorKind::InvalidArchive,
                "File is too small to be a valid .pth ZIP archive: " + utf8_path(path)
            );
        }
        const std::uint64_t file_size = static_cast<std::uint64_t>(end_pos);
        const std::uint64_t tail_len = std::min<std::uint64_t>(file_size, 65557ull);
        const std::uint64_t tail_offset = file_size - tail_len;

        std::vector<std::uint8_t> tail(static_cast<std::size_t>(tail_len));
        in.seekg(static_cast<std::streamoff>(tail_offset));
        if (!in.read(reinterpret_cast<char*>(tail.data()), static_cast<std::streamsize>(tail_len))) {
            return fail(ErrorKind::Io, "Failed reading ZIP end-of-central-directory tail");
        }

        std::optional<std::size_t> eocd_rel;
        for (std::size_t i = tail.size() - 22 + 1; i-- > 0;) {
            if (tail[i] == 0x50 && tail[i + 1] == 0x4b && tail[i + 2] == 0x05 && tail[i + 3] == 0x06) {
                const std::uint16_t comment_len = read_u16_le(tail.data() + i + 20);
                if (i + 22 + comment_len == tail.size()) {
                    eocd_rel = i;
                    break;
                }
            }
        }
        if (!eocd_rel) {
            return fail(
                ErrorKind::InvalidArchive,
                "Missing ZIP EOCD signature (not a modern PyTorch ZIP .pth file)"
            );
        }

        const std::uint8_t* eocd = tail.data() + *eocd_rel;
        std::uint64_t cd_count = read_u16_le(eocd + 10);
        std::uint64_t cd_size = read_u32_le(eocd + 12);
        std::uint64_t cd_offset = read_u32_le(eocd + 16);

        // Handle optional ZIP64 EOCD Locator (20 bytes immediately preceding EOCD).
        if (*eocd_rel >= 20) {
            const std::uint8_t* loc = tail.data() + (*eocd_rel - 20);
            if (read_u32_le(loc) == 0x07064b50u) {
                const std::uint64_t zip64_eocd_offset = read_u64_le(loc + 8);
                if (zip64_eocd_offset > file_size || 56 > file_size - zip64_eocd_offset) {
                    return fail(ErrorKind::InvalidArchive, "Corrupt ZIP64 EOCD offset");
                }
                std::array<std::uint8_t, 56> z64{};
                in.seekg(static_cast<std::streamoff>(zip64_eocd_offset));
                if (!in.read(reinterpret_cast<char*>(z64.data()), static_cast<std::streamsize>(z64.size())) ||
                    read_u32_le(z64.data()) != 0x06064b50u) {
                    return fail(ErrorKind::InvalidArchive, "Invalid ZIP64 EOCD record");
                }
                cd_count = read_u64_le(z64.data() + 32);
                cd_size = read_u64_le(z64.data() + 40);
                cd_offset = read_u64_le(z64.data() + 48);
            }
        }

        if (cd_offset > file_size || cd_size > file_size - cd_offset ||
            cd_size > options.max_central_dir_bytes) {
            return fail(ErrorKind::InvalidArchive, "Invalid ZIP central directory bounds");
        }

        std::vector<std::uint8_t> cd(static_cast<std::size_t>(cd_size));
        if (!cd.empty()) {
            in.seekg(static_cast<std::streamoff>(cd_offset));
            if (!in.read(reinterpret_cast<char*>(cd.data()), static_cast<std::streamsize>(cd_size))) {
                return fail(ErrorKind::Io, "Failed reading ZIP central directory");
            }
        }

        StoredZipArchive archive(std::move(in), file_size, options);
        std::size_t pos = 0;
        for (std::uint64_t idx = 0; idx < cd_count; ++idx) {
            if (pos + 46 > cd.size() || read_u32_le(cd.data() + pos) != 0x02014b50u) {
                return fail(ErrorKind::InvalidArchive, "Corrupt ZIP central directory entry header");
            }
            const std::uint16_t method = read_u16_le(cd.data() + pos + 10);
            std::uint64_t comp_size = read_u32_le(cd.data() + pos + 20);
            std::uint64_t uncomp_size = read_u32_le(cd.data() + pos + 24);
            const std::uint16_t name_len = read_u16_le(cd.data() + pos + 28);
            const std::uint16_t extra_len = read_u16_le(cd.data() + pos + 30);
            const std::uint16_t comment_len = read_u16_le(cd.data() + pos + 32);
            std::uint64_t local_off = read_u32_le(cd.data() + pos + 42);

            const std::size_t record_end = pos + 46 + name_len + extra_len + comment_len;
            if (record_end > cd.size()) {
                return fail(ErrorKind::InvalidArchive, "Truncated ZIP central directory entry");
            }

            std::string name(reinterpret_cast<const char*>(cd.data() + pos + 46), name_len);

            // Parse ZIP64 extended information field (0x0001) when 32-bit sentinels are present.
            std::size_t ex = pos + 46 + name_len;
            const std::size_t ex_end = ex + extra_len;
            while (ex + 4 <= ex_end) {
                const std::uint16_t tag = read_u16_le(cd.data() + ex);
                const std::uint16_t sz = read_u16_le(cd.data() + ex + 2);
                ex += 4;
                if (ex + sz > ex_end) break;
                if (tag == 0x0001u) {
                    std::size_t zpos = ex;
                    if (uncomp_size == 0xffffffffu && zpos + 8 <= ex + sz) {
                        uncomp_size = read_u64_le(cd.data() + zpos);
                        zpos += 8;
                    }
                    if (comp_size == 0xffffffffu && zpos + 8 <= ex + sz) {
                        comp_size = read_u64_le(cd.data() + zpos);
                        zpos += 8;
                    }
                    if (local_off == 0xffffffffu && zpos + 8 <= ex + sz) {
                        local_off = read_u64_le(cd.data() + zpos);
                    }
                }
                ex += sz;
            }

            archive.entries_.emplace(
                std::move(name),
                ZipEntry{method, comp_size, uncomp_size, local_off}
            );
            pos = record_end;
        }

        return archive;
    }

    [[nodiscard]] std::optional<std::string> find_pkl_entry() const {
        for (const auto& [name, entry] : entries_) {
            (void)entry;
            if (name == "data.pkl" || (name.size() > 9 && name.ends_with("/data.pkl"))) {
                return name;
            }
        }
        return std::nullopt;
    }

    Result<std::vector<std::uint8_t>> read_entry(const std::string& name) {
        const auto it = entries_.find(name);
        if (it == entries_.end()) {
            return fail(ErrorKind::InvalidArchive, "Missing entry in .pth archive: " + name);
        }
        const ZipEntry& e = it->second;
        if (e.method != 0) {
            return fail(
                ErrorKind::UnsupportedCompression,
                "Unsupported compressed ZIP entry '" + name + "' (method " + std::to_string(e.method) +
                    "; expected STORED uncompressed PyTorch zip)"
            );
        }
        if (e.local_header_offset > file_size_ || 30 > file_size_ - e.local_header_offset) {
            return fail(ErrorKind::InvalidArchive, "Corrupt local file header offset for: " + name);
        }

        std::array<std::uint8_t, 30> lfh{};
        in_.seekg(static_cast<std::streamoff>(e.local_header_offset));
        if (!in_.read(reinterpret_cast<char*>(lfh.data()), static_cast<std::streamsize>(lfh.size())) ||
            read_u32_le(lfh.data()) != 0x04034b50u) {
            return fail(ErrorKind::InvalidArchive, "Invalid ZIP local file header for: " + name);
        }

        const std::uint16_t name_len = read_u16_le(lfh.data() + 26);
        const std::uint16_t extra_len = read_u16_le(lfh.data() + 28);
        const std::uint64_t data_offset = e.local_header_offset + 30 + name_len + extra_len;
        if (data_offset > file_size_ || e.uncompressed_size > file_size_ - data_offset) {
            return fail(ErrorKind::InvalidArchive, "Truncated ZIP entry data for: " + name);
        }
        if (e.uncompressed_size > options_.max_entry_bytes) {
            return fail(ErrorKind::InvalidArchive, "ZIP entry exceeds safety size limit: " + name);
        }

        std::vector<std::uint8_t> data(static_cast<std::size_t>(e.uncompressed_size));
        if (!data.empty()) {
            in_.seekg(static_cast<std::streamoff>(data_offset));
            if (!in_.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(data.size()))) {
                return fail(ErrorKind::Io, "Failed reading ZIP entry payload: " + name);
            }
        }
        return data;
    }

private:
    StoredZipArchive(std::ifstream in, std::uint64_t file_size, const LoadOptions& options)
        : in_(std::move(in)), file_size_(file_size), options_(options) {}

    std::ifstream in_;
    std::uint64_t file_size_ = 0;
    LoadOptions options_;
    std::unordered_map<std::string, ZipEntry> entries_;
};

// -----------------------------------------------------------------------------
// Pure-C++23 strided tensor materializer
// -----------------------------------------------------------------------------

Result<Tensor> materialize_strided_tensor(
    DType dtype,
    const std::vector<std::uint8_t>& blob,
    std::string_view storage_key,
    const std::vector<std::int64_t>& sizes,
    const std::vector<std::int64_t>& strides,
    std::int64_t offset,
    const LoadOptions& options
) {
    if (sizes.size() != strides.size()) {
        return fail(ErrorKind::InvalidTensor, "Mismatched sizes and strides rank in _rebuild_tensor");
    }
    if (offset < 0) {
        return fail(ErrorKind::InvalidTensor, "Negative storage offset in _rebuild_tensor");
    }

    const std::size_t elem_size = dtype_size(dtype);
    if (elem_size == 0) {
        return fail(ErrorKind::InvalidTensor, "Zero element size for storage dtype");
    }

    const std::int64_t avail_elems = static_cast<std::int64_t>(blob.size() / elem_size);
    std::int64_t total_elems = 1;
    bool is_empty = false;

    for (std::size_t i = 0; i < sizes.size(); ++i) {
        if (sizes[i] < 0 || strides[i] < 0) {
            return fail(ErrorKind::InvalidTensor, "Negative tensor size or stride in .pth");
        }
        if (sizes[i] == 0) {
            is_empty = true;
            total_elems = 0;
        } else if (!is_empty) {
            if (total_elems > std::numeric_limits<std::int64_t>::max() / sizes[i]) {
                return fail(ErrorKind::InvalidTensor, "Tensor element count overflow in .pth");
            }
            total_elems *= sizes[i];
        }
    }

    if (is_empty) {
        if (offset > avail_elems) {
            return fail(ErrorKind::InvalidTensor, "Storage offset exceeds blob length for empty tensor");
        }
        Tensor out;
        out.dtype = dtype;
        out.shape = sizes;
        return out;
    }

    const std::uint64_t u_elems = static_cast<std::uint64_t>(total_elems);
    if (u_elems > options.max_tensor_bytes / elem_size) {
        return fail(ErrorKind::InvalidTensor, "Tensor byte size exceeds safety limit");
    }
    const std::size_t out_bytes = static_cast<std::size_t>(u_elems * elem_size);

    std::int64_t max_index = offset;
    for (std::size_t i = 0; i < sizes.size(); ++i) {
        if (sizes[i] > 1 && strides[i] > 0) {
            const std::int64_t span = sizes[i] - 1;
            if (span > (std::numeric_limits<std::int64_t>::max() - max_index) / strides[i]) {
                return fail(ErrorKind::InvalidTensor, "Tensor stride span overflow in .pth");
            }
            max_index += span * strides[i];
        }
    }
    if (max_index >= avail_elems) {
        return fail(
            ErrorKind::InvalidTensor,
            "Tensor slice out of bounds for storage key '" + std::string(storage_key) + "' (need " +
                std::to_string(max_index + 1) + " elems, have " + std::to_string(avail_elems) + ")"
        );
    }

    bool is_contiguous = true;
    std::int64_t expected_stride = 1;
    for (std::size_t i = sizes.size(); i-- > 0;) {
        if (sizes[i] > 1) {
            if (strides[i] != expected_stride) {
                is_contiguous = false;
                break;
            }
            expected_stride *= sizes[i];
        }
    }

    Tensor out;
    out.dtype = dtype;
    out.shape = sizes;
    out.data.resize(out_bytes);

    if (is_contiguous) {
        const std::size_t src_byte_offset = static_cast<std::size_t>(offset) * elem_size;
        std::memcpy(out.data.data(), blob.data() + src_byte_offset, out_bytes);
        return out;
    }

    // General N-D strided -> contiguous row-major copy (supports transposed / broadcast views).
    const std::size_t rank = sizes.size();
    std::vector<std::int64_t> coords(rank, 0);
    std::int64_t src_idx = offset;

    for (std::int64_t elem = 0; elem < total_elems; ++elem) {
        const std::size_t dst_byte_offset = static_cast<std::size_t>(elem) * elem_size;
        const std::size_t src_byte_offset = static_cast<std::size_t>(src_idx) * elem_size;
        std::memcpy(out.data.data() + dst_byte_offset, blob.data() + src_byte_offset, elem_size);

        if (elem + 1 < total_elems) {
            for (std::size_t dim = rank; dim-- > 0;) {
                if (++coords[dim] < sizes[dim]) {
                    src_idx += strides[dim];
                    break;
                }
                src_idx -= (sizes[dim] - 1) * strides[dim];
                coords[dim] = 0;
            }
        }
    }

    return out;
}

// -----------------------------------------------------------------------------
// Restricted Safe Pickle VM (no arbitrary code execution)
// -----------------------------------------------------------------------------

struct VmVal;
using VmValPtr = std::shared_ptr<VmVal>;

struct VmList {
    std::vector<VmValPtr> items;
};

struct VmTuple {
    std::vector<VmValPtr> items;
};

struct VmDict {
    std::vector<std::pair<VmValPtr, VmValPtr>> entries;

    void set(VmValPtr key, VmValPtr val);
};

struct VmGlobal {
    std::string module;
    std::string name;
};

struct VmStorage {
    DType dtype = DType::Float32;
    std::string key;
    std::string device;
    std::int64_t numel = 0;
};

struct VmVal {
    using Storage = std::variant<
        std::monostate,
        bool,
        std::int64_t,
        double,
        std::string,
        std::vector<std::uint8_t>,
        std::shared_ptr<VmList>,
        std::shared_ptr<VmTuple>,
        std::shared_ptr<VmDict>,
        VmGlobal,
        VmStorage,
        std::shared_ptr<Tensor>
    >;
    Storage value;
};

void VmDict::set(VmValPtr key, VmValPtr val) {
    if (key) {
        if (const auto* ks = std::get_if<std::string>(&key->value)) {
            for (auto& [ek, ev] : entries) {
                if (ek) {
                    if (const auto* eks = std::get_if<std::string>(&ek->value)) {
                        if (*eks == *ks) {
                            ev = std::move(val);
                            return;
                        }
                    }
                }
            }
        }
    }
    entries.emplace_back(std::move(key), std::move(val));
}

template <typename T>
VmValPtr make_vm_val(T&& v) {
    return std::make_shared<VmVal>(VmVal{VmVal::Storage{std::forward<T>(v)}});
}

std::optional<DType> storage_dtype(std::string_view module, std::string_view name) {
    if (module != "torch" && module != "torch.storage") {
        return std::nullopt;
    }
    if (name == "FloatStorage") return DType::Float32;
    if (name == "HalfStorage") return DType::Float16;
    if (name == "BFloat16Storage") return DType::BFloat16;
    if (name == "DoubleStorage") return DType::Float64;
    if (name == "IntStorage") return DType::Int32;
    if (name == "LongStorage") return DType::Int64;
    if (name == "ShortStorage") return DType::Int16;
    if (name == "CharStorage") return DType::Int8;
    if (name == "ByteStorage") return DType::UInt8;
    if (name == "BoolStorage") return DType::Bool;
    return std::nullopt;
}

bool is_allowed_global(std::string_view module, std::string_view name) {
    if (module == "collections" && name == "OrderedDict") return true;
    if ((module == "builtins" || module == "__builtin__") && name == "dict") return true;
    if (module == "torch._utils" && (name == "_rebuild_tensor_v2" || name == "_rebuild_tensor")) return true;
    return storage_dtype(module, name).has_value();
}

Result<std::vector<std::int64_t>> extract_int_seq(const VmValPtr& v, std::string_view label) {
    if (!v) {
        return fail(ErrorKind::InvalidTensor, "Null sequence for " + std::string(label));
    }
    const std::vector<VmValPtr>* items = nullptr;
    if (const auto* t = std::get_if<std::shared_ptr<VmTuple>>(&v->value)) {
        items = &(*t)->items;
    } else if (const auto* l = std::get_if<std::shared_ptr<VmList>>(&v->value)) {
        items = &(*l)->items;
    } else {
        return fail(ErrorKind::InvalidTensor, "Expected tuple/list for " + std::string(label));
    }
    std::vector<std::int64_t> out;
    out.reserve(items->size());
    for (const auto& item : *items) {
        if (!item) {
            return fail(ErrorKind::InvalidTensor, "Null int item in " + std::string(label));
        }
        if (const auto* iv = std::get_if<std::int64_t>(&item->value)) {
            out.push_back(*iv);
        } else {
            return fail(ErrorKind::InvalidTensor, "Non-integer element in " + std::string(label));
        }
    }
    return out;
}

Result<ValuePtr> convert_vm_val(
    const VmValPtr& src,
    std::unordered_map<const VmVal*, ValuePtr>& memo
) {
    if (!src) {
        return std::make_shared<Value>(Value{std::monostate{}});
    }
    if (const auto it = memo.find(src.get()); it != memo.end()) {
        return it->second;
    }

    if (std::holds_alternative<std::monostate>(src->value)) {
        return memo[src.get()] = std::make_shared<Value>(Value{std::monostate{}});
    }
    if (const auto* b = std::get_if<bool>(&src->value)) {
        return memo[src.get()] = std::make_shared<Value>(Value{*b});
    }
    if (const auto* i = std::get_if<std::int64_t>(&src->value)) {
        return memo[src.get()] = std::make_shared<Value>(Value{*i});
    }
    if (const auto* d = std::get_if<double>(&src->value)) {
        return memo[src.get()] = std::make_shared<Value>(Value{*d});
    }
    if (const auto* s = std::get_if<std::string>(&src->value)) {
        return memo[src.get()] = std::make_shared<Value>(Value{*s});
    }
    if (const auto* bytes = std::get_if<std::vector<std::uint8_t>>(&src->value)) {
        return memo[src.get()] = std::make_shared<Value>(Value{*bytes});
    }
    if (const auto* t = std::get_if<std::shared_ptr<Tensor>>(&src->value)) {
        return memo[src.get()] = std::make_shared<Value>(Value{*t});
    }
    if (const auto* lst = std::get_if<std::shared_ptr<VmList>>(&src->value)) {
        auto out_list = std::make_shared<List>();
        auto out_val = std::make_shared<Value>(Value{out_list});
        memo[src.get()] = out_val;
        out_list->items.reserve((*lst)->items.size());
        for (const auto& item : (*lst)->items) {
            auto conv = convert_vm_val(item, memo);
            if (!conv) return std::unexpected(conv.error());
            out_list->items.push_back(std::move(*conv));
        }
        return out_val;
    }
    if (const auto* tup = std::get_if<std::shared_ptr<VmTuple>>(&src->value)) {
        auto out_tup = std::make_shared<Tuple>();
        auto out_val = std::make_shared<Value>(Value{out_tup});
        memo[src.get()] = out_val;
        out_tup->items.reserve((*tup)->items.size());
        for (const auto& item : (*tup)->items) {
            auto conv = convert_vm_val(item, memo);
            if (!conv) return std::unexpected(conv.error());
            out_tup->items.push_back(std::move(*conv));
        }
        return out_val;
    }
    if (const auto* dict = std::get_if<std::shared_ptr<VmDict>>(&src->value)) {
        auto out_dict = std::make_shared<Dict>();
        auto out_val = std::make_shared<Value>(Value{out_dict});
        memo[src.get()] = out_val;
        out_dict->entries.reserve((*dict)->entries.size());
        for (const auto& [k, v] : (*dict)->entries) {
            auto ck = convert_vm_val(k, memo);
            if (!ck) return std::unexpected(ck.error());
            auto cv = convert_vm_val(v, memo);
            if (!cv) return std::unexpected(cv.error());
            out_dict->entries.emplace_back(std::move(*ck), std::move(*cv));
        }
        return out_val;
    }

    return fail(
        ErrorKind::InvalidPickle,
        "Unexpected internal pickle global or unresolved storage in .pth output tree"
    );
}

class SafePickleVm {
public:
    SafePickleVm(
        const std::vector<std::uint8_t>& pkl,
        StoredZipArchive& archive,
        std::string prefix,
        const LoadOptions& options
    )
        : pkl_(pkl), archive_(archive), prefix_(std::move(prefix)), options_(options) {}

    Result<ValuePtr> run() {
        while (pos_ < pkl_.size()) {
            const std::uint8_t op = pkl_[pos_++];
            switch (op) {
                case 0x80: {  // PROTO
                    auto p = read_u8();
                    if (!p) return std::unexpected(p.error());
                    if (*p < 2 || *p > 5) {
                        return fail(ErrorKind::InvalidPickle, "Unsupported pickle protocol: " + std::to_string(*p));
                    }
                    break;
                }
                case 0x95: {  // FRAME (protocol 4+)
                    if (pos_ + 8 > pkl_.size()) {
                        return fail(ErrorKind::InvalidPickle, "Truncated pickle FRAME header");
                    }
                    pos_ += 8;
                    break;
                }
                case 0x2e: {  // STOP
                    if (stack_.size() != 1) {
                        return fail(
                            ErrorKind::InvalidPickle,
                            "Pickle STOP with invalid stack depth: " + std::to_string(stack_.size())
                        );
                    }
                    std::unordered_map<const VmVal*, ValuePtr> memo;
                    return convert_vm_val(stack_.back(), memo);
                }
                case 0x28: {  // MARK
                    marks_.push_back(stack_.size());
                    break;
                }
                case 0x4e: {  // NONE
                    stack_.push_back(make_vm_val(std::monostate{}));
                    break;
                }
                case 0x88: {  // NEWTRUE
                    stack_.push_back(make_vm_val(true));
                    break;
                }
                case 0x89: {  // NEWFALSE
                    stack_.push_back(make_vm_val(false));
                    break;
                }
                case 0x4b: {  // BININT1
                    auto v = read_u8();
                    if (!v) return std::unexpected(v.error());
                    stack_.push_back(make_vm_val(static_cast<std::int64_t>(*v)));
                    break;
                }
                case 0x4d: {  // BININT2
                    auto v = read_u16();
                    if (!v) return std::unexpected(v.error());
                    stack_.push_back(make_vm_val(static_cast<std::int64_t>(*v)));
                    break;
                }
                case 0x4a: {  // BININT (signed 32-bit)
                    auto v = read_u32();
                    if (!v) return std::unexpected(v.error());
                    stack_.push_back(make_vm_val(static_cast<std::int64_t>(static_cast<std::int32_t>(*v))));
                    break;
                }
                case 0x8a: {  // LONG1
                    auto n = read_u8();
                    if (!n) return std::unexpected(n.error());
                    auto v = read_signed_int_le(*n);
                    if (!v) return std::unexpected(v.error());
                    stack_.push_back(make_vm_val(*v));
                    break;
                }
                case 0x8b: {  // LONG4
                    auto raw_n = read_u32();
                    if (!raw_n) return std::unexpected(raw_n.error());
                    const auto n = static_cast<std::int32_t>(*raw_n);
                    if (n < 0 || n > 16) {
                        return fail(ErrorKind::InvalidPickle, "Unsupported pickle LONG4 byte length");
                    }
                    auto v = read_signed_int_le(static_cast<std::size_t>(n));
                    if (!v) return std::unexpected(v.error());
                    stack_.push_back(make_vm_val(*v));
                    break;
                }
                case 0x47: {  // BINFLOAT (8-byte big-endian IEEE754 double)
                    if (pos_ + 8 > pkl_.size()) {
                        return fail(ErrorKind::InvalidPickle, "Truncated pickle BINFLOAT");
                    }
                    std::uint64_t bits = 0;
                    for (int i = 0; i < 8; ++i) {
                        bits = (bits << 8) | static_cast<std::uint64_t>(pkl_[pos_++]);
                    }
                    double d = 0.0;
                    std::memcpy(&d, &bits, sizeof(d));
                    stack_.push_back(make_vm_val(d));
                    break;
                }
                case 0x58: {  // BINUNICODE
                    auto n = read_u32();
                    if (!n) return std::unexpected(n.error());
                    auto s = read_string(*n);
                    if (!s) return std::unexpected(s.error());
                    stack_.push_back(make_vm_val(std::move(*s)));
                    break;
                }
                case 0x8c: {  // SHORT_BINUNICODE
                    auto n = read_u8();
                    if (!n) return std::unexpected(n.error());
                    auto s = read_string(*n);
                    if (!s) return std::unexpected(s.error());
                    stack_.push_back(make_vm_val(std::move(*s)));
                    break;
                }
                case 0x42: {  // BINBYTES
                    auto n = read_u32();
                    if (!n) return std::unexpected(n.error());
                    auto b = read_bytes(*n);
                    if (!b) return std::unexpected(b.error());
                    stack_.push_back(make_vm_val(std::move(*b)));
                    break;
                }
                case 0x43: {  // SHORT_BINBYTES
                    auto n = read_u8();
                    if (!n) return std::unexpected(n.error());
                    auto b = read_bytes(*n);
                    if (!b) return std::unexpected(b.error());
                    stack_.push_back(make_vm_val(std::move(*b)));
                    break;
                }
                case 0x29: {  // EMPTY_TUPLE
                    stack_.push_back(make_vm_val(std::make_shared<VmTuple>()));
                    break;
                }
                case 0x85:  // TUPLE1
                case 0x86:  // TUPLE2
                case 0x87: {  // TUPLE3
                    const std::size_t k = static_cast<std::size_t>(op - 0x85 + 1);
                    if (stack_.size() < k) {
                        return fail(ErrorKind::InvalidPickle, "Pickle stack underflow in TUPLE1/2/3");
                    }
                    auto t = std::make_shared<VmTuple>();
                    t->items.assign(
                        std::make_move_iterator(stack_.end() - static_cast<std::ptrdiff_t>(k)),
                        std::make_move_iterator(stack_.end())
                    );
                    stack_.resize(stack_.size() - k);
                    stack_.push_back(make_vm_val(std::move(t)));
                    break;
                }
                case 0x74: {  // TUPLE
                    auto mark = pop_mark();
                    if (!mark) return std::unexpected(mark.error());
                    auto t = std::make_shared<VmTuple>();
                    t->items.assign(
                        std::make_move_iterator(stack_.begin() + static_cast<std::ptrdiff_t>(*mark)),
                        std::make_move_iterator(stack_.end())
                    );
                    stack_.resize(*mark);
                    stack_.push_back(make_vm_val(std::move(t)));
                    break;
                }
                case 0x5d: {  // EMPTY_LIST
                    stack_.push_back(make_vm_val(std::make_shared<VmList>()));
                    break;
                }
                case 0x61: {  // APPEND
                    if (stack_.size() < 2) {
                        return fail(ErrorKind::InvalidPickle, "Pickle stack underflow in APPEND");
                    }
                    auto val = std::move(stack_.back());
                    stack_.pop_back();
                    auto* lst = std::get_if<std::shared_ptr<VmList>>(&stack_.back()->value);
                    if (!lst) return fail(ErrorKind::InvalidPickle, "Pickle APPEND target is not a list");
                    (*lst)->items.push_back(std::move(val));
                    break;
                }
                case 0x65: {  // APPENDS
                    auto mark = pop_mark();
                    if (!mark) return std::unexpected(mark.error());
                    if (*mark == 0) {
                        return fail(ErrorKind::InvalidPickle, "Pickle APPENDS missing list below mark");
                    }
                    auto* lst = std::get_if<std::shared_ptr<VmList>>(&stack_[*mark - 1]->value);
                    if (!lst) return fail(ErrorKind::InvalidPickle, "Pickle APPENDS target is not a list");
                    for (std::size_t i = *mark; i < stack_.size(); ++i) {
                        (*lst)->items.push_back(std::move(stack_[i]));
                    }
                    stack_.resize(*mark);
                    break;
                }
                case 0x7d: {  // EMPTY_DICT
                    stack_.push_back(make_vm_val(std::make_shared<VmDict>()));
                    break;
                }
                case 0x73: {  // SETITEM
                    if (stack_.size() < 3) {
                        return fail(ErrorKind::InvalidPickle, "Pickle stack underflow in SETITEM");
                    }
                    auto val = std::move(stack_.back());
                    stack_.pop_back();
                    auto key = std::move(stack_.back());
                    stack_.pop_back();
                    auto* dict = std::get_if<std::shared_ptr<VmDict>>(&stack_.back()->value);
                    if (!dict) return fail(ErrorKind::InvalidPickle, "Pickle SETITEM target is not a dict");
                    (*dict)->set(std::move(key), std::move(val));
                    break;
                }
                case 0x75: {  // SETITEMS
                    auto mark = pop_mark();
                    if (!mark) return std::unexpected(mark.error());
                    if (*mark == 0) {
                        return fail(ErrorKind::InvalidPickle, "Pickle SETITEMS missing dict below mark");
                    }
                    if ((stack_.size() - *mark) % 2 != 0) {
                        return fail(ErrorKind::InvalidPickle, "Pickle SETITEMS odd number of items");
                    }
                    auto* dict = std::get_if<std::shared_ptr<VmDict>>(&stack_[*mark - 1]->value);
                    if (!dict) return fail(ErrorKind::InvalidPickle, "Pickle SETITEMS target is not a dict");
                    for (std::size_t i = *mark; i < stack_.size(); i += 2) {
                        (*dict)->set(std::move(stack_[i]), std::move(stack_[i + 1]));
                    }
                    stack_.resize(*mark);
                    break;
                }
                case 0x63: {  // GLOBAL
                    auto mod = read_line();
                    if (!mod) return std::unexpected(mod.error());
                    auto name = read_line();
                    if (!name) return std::unexpected(name.error());
                    if (!is_allowed_global(*mod, *name)) {
                        return fail(
                            ErrorKind::UnsafeGlobal,
                            "Blocked unsafe or unsupported pickle global: " + *mod + "." + *name
                        );
                    }
                    stack_.push_back(make_vm_val(VmGlobal{std::move(*mod), std::move(*name)}));
                    break;
                }
                case 0x93: {  // STACK_GLOBAL
                    if (stack_.size() < 2) {
                        return fail(ErrorKind::InvalidPickle, "Pickle stack underflow in STACK_GLOBAL");
                    }
                    auto name_v = std::move(stack_.back());
                    stack_.pop_back();
                    auto mod_v = std::move(stack_.back());
                    stack_.pop_back();
                    const auto* mod = mod_v ? std::get_if<std::string>(&mod_v->value) : nullptr;
                    const auto* name = name_v ? std::get_if<std::string>(&name_v->value) : nullptr;
                    if (!mod || !name) {
                        return fail(ErrorKind::InvalidPickle, "Pickle STACK_GLOBAL expects two strings");
                    }
                    if (!is_allowed_global(*mod, *name)) {
                        return fail(
                            ErrorKind::UnsafeGlobal,
                            "Blocked unsafe or unsupported pickle global: " + *mod + "." + *name
                        );
                    }
                    stack_.push_back(make_vm_val(VmGlobal{*mod, *name}));
                    break;
                }
                case 0x71: {  // BINPUT
                    auto idx = read_u8();
                    if (!idx) return std::unexpected(idx.error());
                    if (stack_.empty()) {
                        return fail(ErrorKind::InvalidPickle, "Pickle BINPUT on empty stack");
                    }
                    memo_[*idx] = stack_.back();
                    break;
                }
                case 0x72: {  // LONG_BINPUT
                    auto idx = read_u32();
                    if (!idx) return std::unexpected(idx.error());
                    if (stack_.empty()) {
                        return fail(ErrorKind::InvalidPickle, "Pickle LONG_BINPUT on empty stack");
                    }
                    memo_[*idx] = stack_.back();
                    break;
                }
                case 0x94: {  // MEMOIZE
                    if (stack_.empty()) {
                        return fail(ErrorKind::InvalidPickle, "Pickle MEMOIZE on empty stack");
                    }
                    const std::uint32_t idx = static_cast<std::uint32_t>(memo_.size());
                    memo_[idx] = stack_.back();
                    break;
                }
                case 0x68: {  // BINGET
                    auto idx = read_u8();
                    if (!idx) return std::unexpected(idx.error());
                    const auto it = memo_.find(*idx);
                    if (it == memo_.end()) {
                        return fail(ErrorKind::InvalidPickle, "Missing pickle memo index");
                    }
                    stack_.push_back(it->second);
                    break;
                }
                case 0x6a: {  // LONG_BINGET
                    auto idx = read_u32();
                    if (!idx) return std::unexpected(idx.error());
                    const auto it = memo_.find(*idx);
                    if (it == memo_.end()) {
                        return fail(ErrorKind::InvalidPickle, "Missing pickle memo index");
                    }
                    stack_.push_back(it->second);
                    break;
                }
                case 0x51: {  // BINPERSID
                    if (stack_.empty()) {
                        return fail(ErrorKind::InvalidPickle, "Pickle BINPERSID on empty stack");
                    }
                    auto pid = std::move(stack_.back());
                    stack_.pop_back();
                    auto storage = parse_persistent_storage(pid);
                    if (!storage) return std::unexpected(storage.error());
                    stack_.push_back(make_vm_val(std::move(*storage)));
                    break;
                }
                case 0x52: {  // REDUCE
                    if (stack_.size() < 2) {
                        return fail(ErrorKind::InvalidPickle, "Pickle REDUCE stack underflow");
                    }
                    auto args = std::move(stack_.back());
                    stack_.pop_back();
                    auto callable = std::move(stack_.back());
                    stack_.pop_back();
                    auto res = reduce_callable(callable, args);
                    if (!res) return std::unexpected(res.error());
                    stack_.push_back(std::move(*res));
                    break;
                }
                case 0x81: {  // NEWOBJ
                    if (stack_.size() < 2) {
                        return fail(ErrorKind::InvalidPickle, "Pickle NEWOBJ stack underflow");
                    }
                    auto args = std::move(stack_.back());
                    stack_.pop_back();
                    auto cls = std::move(stack_.back());
                    stack_.pop_back();
                    auto res = reduce_callable(cls, args);
                    if (!res) return std::unexpected(res.error());
                    stack_.push_back(std::move(*res));
                    break;
                }
                case 0x62: {  // BUILD
                    if (stack_.size() < 2) {
                        return fail(ErrorKind::InvalidPickle, "Pickle BUILD stack underflow");
                    }
                    auto state = std::move(stack_.back());
                    stack_.pop_back();
                    auto& target = stack_.back();
                    if (auto* dict = std::get_if<std::shared_ptr<VmDict>>(&target->value)) {
                        if (state) {
                            if (const auto* sdict = std::get_if<std::shared_ptr<VmDict>>(&state->value)) {
                                for (const auto& [k, v] : (*sdict)->entries) {
                                    (*dict)->set(k, v);
                                }
                            }
                        }
                    }
                    break;
                }
                default: {
                    std::ostringstream oss;
                    oss << "Unsupported pickle opcode 0x" << std::hex << static_cast<unsigned>(op);
                    return fail(ErrorKind::InvalidPickle, oss.str());
                }
            }
        }
        return fail(ErrorKind::InvalidPickle, "Unexpected end of pickle stream without STOP opcode");
    }

private:
    Result<std::uint8_t> read_u8() {
        if (pos_ >= pkl_.size()) return fail(ErrorKind::InvalidPickle, "Unexpected EOF in pickle");
        return pkl_[pos_++];
    }

    Result<std::uint16_t> read_u16() {
        if (pos_ + 2 > pkl_.size()) return fail(ErrorKind::InvalidPickle, "Unexpected EOF in pickle");
        const auto v = read_u16_le(pkl_.data() + pos_);
        pos_ += 2;
        return v;
    }

    Result<std::uint32_t> read_u32() {
        if (pos_ + 4 > pkl_.size()) return fail(ErrorKind::InvalidPickle, "Unexpected EOF in pickle");
        const auto v = read_u32_le(pkl_.data() + pos_);
        pos_ += 4;
        return v;
    }

    Result<std::int64_t> read_signed_int_le(std::size_t n) {
        if (n == 0) return std::int64_t{0};
        if (n > 8 || pos_ + n > pkl_.size()) {
            return fail(ErrorKind::InvalidPickle, "Unsupported or truncated pickle integer length");
        }
        std::uint64_t u = 0;
        for (std::size_t i = 0; i < n; ++i) {
            u |= static_cast<std::uint64_t>(pkl_[pos_ + i]) << (i * 8);
        }
        if ((pkl_[pos_ + n - 1] & 0x80u) != 0 && n < 8) {
            u |= (~0ull) << (n * 8);
        }
        pos_ += n;
        return static_cast<std::int64_t>(u);
    }

    Result<std::string> read_string(std::size_t len) {
        if (pos_ + len > pkl_.size()) return fail(ErrorKind::InvalidPickle, "Truncated pickle string");
        std::string out(reinterpret_cast<const char*>(pkl_.data() + pos_), len);
        pos_ += len;
        return out;
    }

    Result<std::vector<std::uint8_t>> read_bytes(std::size_t len) {
        if (pos_ + len > pkl_.size()) return fail(ErrorKind::InvalidPickle, "Truncated pickle bytes");
        std::vector<std::uint8_t> out(
            pkl_.begin() + static_cast<std::ptrdiff_t>(pos_),
            pkl_.begin() + static_cast<std::ptrdiff_t>(pos_ + len)
        );
        pos_ += len;
        return out;
    }

    Result<std::string> read_line() {
        const std::size_t start = pos_;
        while (pos_ < pkl_.size() && pkl_[pos_] != '\n') {
            ++pos_;
        }
        if (pos_ >= pkl_.size()) {
            return fail(ErrorKind::InvalidPickle, "Unterminated line in pickle stream");
        }
        std::string line(reinterpret_cast<const char*>(pkl_.data() + start), pos_ - start);
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        ++pos_;
        return line;
    }

    Result<std::size_t> pop_mark() {
        if (marks_.empty()) return fail(ErrorKind::InvalidPickle, "Pickle mark stack underflow");
        const std::size_t m = marks_.back();
        marks_.pop_back();
        if (m > stack_.size()) return fail(ErrorKind::InvalidPickle, "Corrupt pickle mark index");
        return m;
    }

    Result<VmStorage> parse_persistent_storage(const VmValPtr& pid) {
        const auto* tup = pid ? std::get_if<std::shared_ptr<VmTuple>>(&pid->value) : nullptr;
        if (!tup || (*tup)->items.size() < 5) {
            return fail(ErrorKind::InvalidTensor, "Invalid PyTorch persistent storage tuple");
        }
        const auto& items = (*tup)->items;
        const auto* tag = items[0] ? std::get_if<std::string>(&items[0]->value) : nullptr;
        if (!tag || *tag != "storage") {
            return fail(ErrorKind::InvalidTensor, "Unsupported persistent id tag");
        }
        const auto* cls = items[1] ? std::get_if<VmGlobal>(&items[1]->value) : nullptr;
        if (!cls) return fail(ErrorKind::InvalidTensor, "Invalid storage class in persistent id");
        const auto dtype = storage_dtype(cls->module, cls->name);
        if (!dtype) {
            return fail(
                ErrorKind::InvalidTensor,
                "Unsupported PyTorch storage type: " + cls->module + "." + cls->name
            );
        }
        const auto* key = items[2] ? std::get_if<std::string>(&items[2]->value) : nullptr;
        const auto* dev = items[3] ? std::get_if<std::string>(&items[3]->value) : nullptr;
        const auto* numel = items[4] ? std::get_if<std::int64_t>(&items[4]->value) : nullptr;
        if (!key || !dev || !numel || *numel < 0) {
            return fail(ErrorKind::InvalidTensor, "Malformed storage metadata in persistent id");
        }
        return VmStorage{*dtype, *key, *dev, *numel};
    }

    Result<VmValPtr> reduce_callable(const VmValPtr& callable, const VmValPtr& args_val) {
        const auto* glob = callable ? std::get_if<VmGlobal>(&callable->value) : nullptr;
        const auto* args = args_val ? std::get_if<std::shared_ptr<VmTuple>>(&args_val->value) : nullptr;
        if (!glob || !args) {
            return fail(ErrorKind::InvalidPickle, "Invalid pickle REDUCE callable or arguments");
        }

        if ((glob->module == "collections" && glob->name == "OrderedDict") ||
            ((glob->module == "builtins" || glob->module == "__builtin__") && glob->name == "dict")) {
            auto d = std::make_shared<VmDict>();
            if (!(*args)->items.empty()) {
                const auto& first = (*args)->items[0];
                if (first) {
                    if (const auto* lst = std::get_if<std::shared_ptr<VmList>>(&first->value)) {
                        for (const auto& pair_v : (*lst)->items) {
                            const auto* pair =
                                pair_v ? std::get_if<std::shared_ptr<VmTuple>>(&pair_v->value) : nullptr;
                            if (pair && (*pair)->items.size() == 2) {
                                d->set((*pair)->items[0], (*pair)->items[1]);
                            }
                        }
                    }
                }
            }
            return make_vm_val(std::move(d));
        }

        if (glob->module == "torch._utils" &&
            (glob->name == "_rebuild_tensor_v2" || glob->name == "_rebuild_tensor")) {
            return rebuild_tensor((*args)->items);
        }

        return fail(
            ErrorKind::UnsafeGlobal,
            "Unsupported pickle REDUCE target: " + glob->module + "." + glob->name
        );
    }

    Result<VmValPtr> rebuild_tensor(const std::vector<VmValPtr>& args) {
        if (args.size() < 4) {
            return fail(ErrorKind::InvalidTensor, "_rebuild_tensor requires at least 4 arguments");
        }
        const auto* storage = args[0] ? std::get_if<VmStorage>(&args[0]->value) : nullptr;
        const auto* offset = args[1] ? std::get_if<std::int64_t>(&args[1]->value) : nullptr;
        if (!storage || !offset || *offset < 0) {
            return fail(ErrorKind::InvalidTensor, "Invalid storage or offset in _rebuild_tensor");
        }
        auto sizes = extract_int_seq(args[2], "sizes");
        if (!sizes) return std::unexpected(sizes.error());
        auto strides = extract_int_seq(args[3], "strides");
        if (!strides) return std::unexpected(strides.error());

        std::shared_ptr<std::vector<std::uint8_t>> blob;
        if (const auto it = storage_cache_.find(storage->key); it != storage_cache_.end()) {
            blob = it->second;
        } else {
            auto loaded = archive_.read_entry(prefix_ + "data/" + storage->key);
            if (!loaded) return std::unexpected(loaded.error());
            blob = std::make_shared<std::vector<std::uint8_t>>(std::move(*loaded));
            storage_cache_.emplace(storage->key, blob);
        }

        auto tensor_res = materialize_strided_tensor(
            storage->dtype,
            *blob,
            storage->key,
            *sizes,
            *strides,
            *offset,
            options_
        );
        if (!tensor_res) return std::unexpected(tensor_res.error());
        return make_vm_val(std::make_shared<Tensor>(std::move(*tensor_res)));
    }

    const std::vector<std::uint8_t>& pkl_;
    StoredZipArchive& archive_;
    std::string prefix_;
    LoadOptions options_;

    std::size_t pos_ = 0;
    std::vector<VmValPtr> stack_;
    std::vector<std::size_t> marks_;
    std::unordered_map<std::uint32_t, VmValPtr> memo_;
    std::unordered_map<std::string, std::shared_ptr<std::vector<std::uint8_t>>> storage_cache_;
};

}  // namespace

// -----------------------------------------------------------------------------
// Public API implementations
// -----------------------------------------------------------------------------

std::int64_t Tensor::numel() const noexcept {
    std::int64_t total = 1;
    for (const std::int64_t d : shape) {
        if (d <= 0) return 0;
        total *= d;
    }
    return total;
}

void Dict::set(ValuePtr key, ValuePtr val) {
    if (key) {
        if (const auto ks = key->as_string()) {
            for (auto& [ek, ev] : entries) {
                if (ek) {
                    if (const auto eks = ek->as_string()) {
                        if (*eks == *ks) {
                            ev = std::move(val);
                            return;
                        }
                    }
                }
            }
        }
    }
    entries.emplace_back(std::move(key), std::move(val));
}

ValuePtr Dict::find(std::string_view key) const {
    for (const auto& [ek, ev] : entries) {
        if (ek) {
            if (const auto eks = ek->as_string()) {
                if (*eks == key) {
                    return ev;
                }
            }
        }
    }
    return nullptr;
}

bool Value::is_null() const noexcept {
    return std::holds_alternative<std::monostate>(storage);
}

std::optional<bool> Value::as_bool() const noexcept {
    if (const auto* b = std::get_if<bool>(&storage)) return *b;
    return std::nullopt;
}

std::optional<std::int64_t> Value::as_int() const noexcept {
    if (const auto* i = std::get_if<std::int64_t>(&storage)) return *i;
    return std::nullopt;
}

std::optional<double> Value::as_double() const noexcept {
    if (const auto* d = std::get_if<double>(&storage)) return *d;
    return std::nullopt;
}

std::optional<std::string_view> Value::as_string() const noexcept {
    if (const auto* s = std::get_if<std::string>(&storage)) return std::string_view(*s);
    return std::nullopt;
}

const std::vector<std::uint8_t>* Value::as_bytes() const noexcept {
    return std::get_if<std::vector<std::uint8_t>>(&storage);
}

const List* Value::as_list() const noexcept {
    if (const auto* l = std::get_if<std::shared_ptr<List>>(&storage)) return l->get();
    return nullptr;
}

const Tuple* Value::as_tuple() const noexcept {
    if (const auto* t = std::get_if<std::shared_ptr<Tuple>>(&storage)) return t->get();
    return nullptr;
}

const Dict* Value::as_dict() const noexcept {
    if (const auto* d = std::get_if<std::shared_ptr<Dict>>(&storage)) return d->get();
    return nullptr;
}

std::shared_ptr<Tensor> Value::as_tensor() const noexcept {
    if (const auto* t = std::get_if<std::shared_ptr<Tensor>>(&storage)) return *t;
    return nullptr;
}

Result<ValuePtr> load_value(const std::filesystem::path& path, const LoadOptions& options) {
    auto archive = StoredZipArchive::open(path, options);
    if (!archive) return std::unexpected(archive.error());

    const auto pkl_entry = archive->find_pkl_entry();
    if (!pkl_entry) {
        return fail(ErrorKind::InvalidArchive, "Missing data.pkl in PyTorch archive: " + utf8_path(path));
    }
    const std::string prefix =
        pkl_entry->substr(0, pkl_entry->size() - std::string_view("data.pkl").size());

    auto pkl_bytes = archive->read_entry(*pkl_entry);
    if (!pkl_bytes) return std::unexpected(pkl_bytes.error());

    SafePickleVm vm(*pkl_bytes, *archive, prefix, options);
    return vm.run();
}

std::unordered_map<std::string, std::shared_ptr<Tensor>> extract_tensors(
    const ValuePtr& root,
    std::initializer_list<std::string_view> preferred_subdicts
) {
    std::unordered_map<std::string, std::shared_ptr<Tensor>> out;
    if (!root) return out;
    const Dict* root_dict = root->as_dict();
    if (!root_dict) return out;

    const Dict* tensor_dict = root_dict;
    for (const std::string_view sub_key : preferred_subdicts) {
        if (auto sub_val = root_dict->find(sub_key)) {
            if (const Dict* sub_dict = sub_val->as_dict()) {
                tensor_dict = sub_dict;
                break;
            }
        }
    }

    for (const auto& [k_val, v_val] : tensor_dict->entries) {
        if (!k_val || !v_val) continue;
        const auto key = k_val->as_string();
        auto tensor = v_val->as_tensor();
        if (key && tensor) {
            out.emplace(std::string(*key), std::move(tensor));
        }
    }
    return out;
}

Result<Checkpoint> load(const std::filesystem::path& path, const LoadOptions& options) {
    auto root = load_value(path, options);
    if (!root) return std::unexpected(root.error());

    Checkpoint out;
    out.root = std::move(*root);
    out.tensors = extract_tensors(out.root);
    return out;
}

}  // namespace pth_reader
