#include "pth_reader/pth_reader.hpp"

#include "detail.hpp"
#include "pickle_vm.hpp"
#include "zip_archive.hpp"

#include <string_view>

namespace pth_reader {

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
    auto archive = detail::StoredZipArchive::open(path, options);
    if (!archive) return std::unexpected(archive.error());

    const auto pkl_entry = archive->find_pkl_entry();
    if (!pkl_entry) {
        return detail::fail(
            ErrorKind::InvalidArchive,
            "Missing data.pkl in PyTorch archive: " + detail::utf8_path(path)
        );
    }
    const std::string prefix =
        pkl_entry->substr(0, pkl_entry->size() - std::string_view("data.pkl").size());

    auto pkl_bytes = archive->read_entry(*pkl_entry);
    if (!pkl_bytes) return std::unexpected(pkl_bytes.error());

    return detail::run_safe_pickle_vm(*pkl_bytes, *archive, prefix, options);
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
