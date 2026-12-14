#include "pth_reader/pth_reader.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

int g_failures = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        ++g_failures;
    } else {
        std::cout << "[PASS] " << msg << "\n";
    }
}

struct TempDir {
    std::filesystem::path path;
    explicit TempDir(const std::string& name) {
        path = std::filesystem::temp_directory_path() / name;
        std::filesystem::remove_all(path);
        std::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

void push_u16(std::vector<std::uint8_t>& b, std::uint16_t v) {
    b.push_back(static_cast<std::uint8_t>(v & 0xffu));
    b.push_back(static_cast<std::uint8_t>((v >> 8) & 0xffu));
}

void push_u32(std::vector<std::uint8_t>& b, std::uint32_t v) {
    for (int i = 0; i < 4; ++i) {
        b.push_back(static_cast<std::uint8_t>((v >> (i * 8)) & 0xffu));
    }
}

void push_i64(std::vector<std::uint8_t>& b, std::int64_t v) {
    const auto u = static_cast<std::uint64_t>(v);
    for (int i = 0; i < 8; ++i) {
        b.push_back(static_cast<std::uint8_t>((u >> (i * 8)) & 0xffu));
    }
}

void pkl_str(std::vector<std::uint8_t>& p, const std::string& s) {
    if (s.size() < 256) {
        p.push_back(0x8c);
        p.push_back(static_cast<std::uint8_t>(s.size()));
    } else {
        p.push_back(0x58);
        push_u32(p, static_cast<std::uint32_t>(s.size()));
    }
    p.insert(p.end(), s.begin(), s.end());
}

void pkl_int(std::vector<std::uint8_t>& p, std::int64_t v) {
    if (v >= 0 && v < 256) {
        p.push_back(0x4b);
        p.push_back(static_cast<std::uint8_t>(v));
    } else if (v >= -2147483648ll && v <= 2147483647ll) {
        p.push_back(0x4a);
        push_u32(p, static_cast<std::uint32_t>(static_cast<std::int32_t>(v)));
    } else {
        p.push_back(0x8a);
        p.push_back(8);
        push_i64(p, v);
    }
}

void pkl_double(std::vector<std::uint8_t>& p, double d) {
    p.push_back(0x47);
    std::uint64_t bits = 0;
    std::memcpy(&bits, &d, sizeof(bits));
    for (int i = 7; i >= 0; --i) {
        p.push_back(static_cast<std::uint8_t>((bits >> (i * 8)) & 0xffu));
    }
}

void pkl_global(std::vector<std::uint8_t>& p, const std::string& mod, const std::string& name) {
    p.push_back(0x63);
    p.insert(p.end(), mod.begin(), mod.end());
    p.push_back('\n');
    p.insert(p.end(), name.begin(), name.end());
    p.push_back('\n');
}

void pkl_int_tuple(std::vector<std::uint8_t>& p, const std::vector<std::int64_t>& vals) {
    if (vals.empty()) {
        p.push_back(0x29);
        return;
    }
    p.push_back(0x28);
    for (const auto v : vals) {
        pkl_int(p, v);
    }
    p.push_back(0x74);
}

void pkl_push_tensor(
    std::vector<std::uint8_t>& p,
    const std::string& storage_cls,
    const std::string& storage_key,
    std::int64_t storage_numel,
    std::int64_t offset,
    const std::vector<std::int64_t>& shape,
    const std::vector<std::int64_t>& strides
) {
    pkl_global(p, "torch._utils", "_rebuild_tensor_v2");
    p.push_back(0x28);  // MARK args tuple

    // Persistent storage tuple: ("storage", cls, key, "cpu", numel)
    p.push_back(0x28);
    pkl_str(p, "storage");
    pkl_global(p, "torch", storage_cls);
    pkl_str(p, storage_key);
    pkl_str(p, "cpu");
    pkl_int(p, storage_numel);
    p.push_back(0x74);  // TUPLE
    p.push_back(0x51);  // BINPERSID

    pkl_int(p, offset);
    pkl_int_tuple(p, shape);
    pkl_int_tuple(p, strides);
    p.push_back(0x89);  // requires_grad = False
    pkl_global(p, "collections", "OrderedDict");
    p.push_back(0x29);
    p.push_back(0x52);

    p.push_back(0x74);  // TUPLE args
    p.push_back(0x52);  // REDUCE
}

struct ZipEntrySpec {
    std::string name;
    std::vector<std::uint8_t> data;
    std::uint16_t method = 0;
};

void write_zip(const std::filesystem::path& path, const std::vector<ZipEntrySpec>& entries) {
    std::vector<std::uint8_t> out;
    struct CdRecord {
        std::string name;
        std::uint32_t size;
        std::uint32_t offset;
        std::uint16_t method;
    };
    std::vector<CdRecord> cds;
    for (const auto& entry : entries) {
        const auto off = static_cast<std::uint32_t>(out.size());
        push_u32(out, 0x04034b50u);
        push_u16(out, 20);
        push_u16(out, 0);
        push_u16(out, entry.method);
        push_u16(out, 0);
        push_u16(out, 0);
        push_u32(out, 0);
        push_u32(out, static_cast<std::uint32_t>(entry.data.size()));
        push_u32(out, static_cast<std::uint32_t>(entry.data.size()));
        push_u16(out, static_cast<std::uint16_t>(entry.name.size()));
        push_u16(out, 0);
        out.insert(out.end(), entry.name.begin(), entry.name.end());
        out.insert(out.end(), entry.data.begin(), entry.data.end());
        cds.push_back({entry.name, static_cast<std::uint32_t>(entry.data.size()), off, entry.method});
    }

    const auto cd_off = static_cast<std::uint32_t>(out.size());
    for (const auto& r : cds) {
        push_u32(out, 0x02014b50u);
        push_u16(out, 20);
        push_u16(out, 20);
        push_u16(out, 0);
        push_u16(out, r.method);
        push_u16(out, 0);
        push_u16(out, 0);
        push_u32(out, 0);
        push_u32(out, r.size);
        push_u32(out, r.size);
        push_u16(out, static_cast<std::uint16_t>(r.name.size()));
        push_u16(out, 0);
        push_u16(out, 0);
        push_u16(out, 0);
        push_u16(out, 0);
        push_u32(out, 0);
        push_u32(out, r.offset);
        out.insert(out.end(), r.name.begin(), r.name.end());
    }
    const auto cd_size = static_cast<std::uint32_t>(out.size() - cd_off);
    push_u32(out, 0x06054b50u);
    push_u16(out, 0);
    push_u16(out, 0);
    push_u16(out, static_cast<std::uint16_t>(cds.size()));
    push_u16(out, static_cast<std::uint16_t>(cds.size()));
    push_u32(out, cd_size);
    push_u32(out, cd_off);
    push_u16(out, 0);

    std::ofstream wf(path, std::ios::binary | std::ios::trunc);
    wf.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
}

std::vector<std::uint8_t> float_bytes(const std::vector<float>& vals) {
    std::vector<std::uint8_t> bytes(vals.size() * sizeof(float));
    std::memcpy(bytes.data(), vals.data(), bytes.size());
    return bytes;
}

std::vector<std::uint8_t> i64_bytes(const std::vector<std::int64_t>& vals) {
    std::vector<std::uint8_t> bytes(vals.size() * sizeof(std::int64_t));
    std::memcpy(bytes.data(), vals.data(), bytes.size());
    return bytes;
}

}  // namespace

int main() {
    try {
        TempDir tmp("pth_reader_standalone_tests");

        // 1. Missing file -> Io
        {
            const auto res = pth_reader::load(tmp.path / "missing.pth");
            check(!res.has_value() && res.error().kind == pth_reader::ErrorKind::Io, "missing file reports ErrorKind::Io");
        }

        // 2. Non-ZIP file -> InvalidArchive
        {
            const auto p = tmp.path / "corrupt.pth";
            std::ofstream f(p, std::ios::binary);
            f << "not a valid zip archive payload at all";
            f.close();
            const auto res = pth_reader::load(p);
            check(
                !res.has_value() && res.error().kind == pth_reader::ErrorKind::InvalidArchive,
                "corrupt non-ZIP file reports ErrorKind::InvalidArchive"
            );
        }

        // 3. Compressed entry -> UnsupportedCompression
        {
            const auto p = tmp.path / "deflated.pth";
            write_zip(p, {{"archive/data.pkl", {0x80, 0x04, 0x4e, 0x2e}, 8}});
            const auto res = pth_reader::load(p);
            check(
                !res.has_value() && res.error().kind == pth_reader::ErrorKind::UnsupportedCompression,
                "compressed ZIP entry reports ErrorKind::UnsupportedCompression"
            );
        }

        // 4. Unsafe pickle global -> UnsafeGlobal
        {
            std::vector<std::uint8_t> bad_pkl = {0x80, 0x04};
            pkl_global(bad_pkl, "os", "system");
            bad_pkl.push_back(0x2e);
            const auto p = tmp.path / "unsafe.pth";
            write_zip(p, {{"archive/data.pkl", bad_pkl, 0}});
            const auto res = pth_reader::load(p);
            check(
                !res.has_value() && res.error().kind == pth_reader::ErrorKind::UnsafeGlobal,
                "unsafe pickle global (os.system) reports ErrorKind::UnsafeGlobal"
            );
        }

        // 5. Out-of-bounds tensor slice -> InvalidTensor
        {
            std::vector<std::uint8_t> pkl = {0x80, 0x04, 0x7d, 0x28};
            pkl_str(pkl, "bad");
            pkl_push_tensor(pkl, "FloatStorage", "0", 4, 2, {2, 3}, {3, 1});
            pkl.push_back(0x75);
            pkl.push_back(0x2e);
            const auto p = tmp.path / "oob.pth";
            write_zip(p, {
                {"ckpt/data.pkl", pkl, 0},
                {"ckpt/data/0", float_bytes({1.0f, 2.0f, 3.0f, 4.0f}), 0},
            });
            const auto res = pth_reader::load(p);
            check(
                !res.has_value() && res.error().kind == pth_reader::ErrorKind::InvalidTensor,
                "out-of-bounds tensor stride reports ErrorKind::InvalidTensor"
            );
        }

        // 6. Full synthetic checkpoint: metadata + contiguous + non-contiguous + int64 + scalar + empty
        {
            std::vector<std::uint8_t> pkl = {0x80, 0x04, 0x7d, 0x28};
            pkl_str(pkl, "version");
            pkl_str(pkl, "v2");
            pkl_str(pkl, "f0");
            pkl_int(pkl, 1);
            pkl_str(pkl, "iteration");
            pkl_int(pkl, 123456);
            pkl_str(pkl, "lr");
            pkl_double(pkl, 1.5e-4);

            // Nested "model" sub-dict containing contiguous, strided, int64, scalar, empty tensors
            pkl_str(pkl, "model");
            pkl.push_back(0x7d);
            pkl.push_back(0x28);

            pkl_str(pkl, "contig");
            pkl_push_tensor(pkl, "FloatStorage", "0", 8, 0, {2, 3}, {3, 1});

            pkl_str(pkl, "transposed_offset");
            pkl_push_tensor(pkl, "FloatStorage", "0", 8, 1, {2, 3}, {1, 2});

            pkl_str(pkl, "indices");
            pkl_push_tensor(pkl, "LongStorage", "1", 3, 0, {3}, {1});

            pkl_str(pkl, "scalar");
            pkl_push_tensor(pkl, "FloatStorage", "0", 8, 7, {}, {});

            pkl_str(pkl, "empty");
            pkl_push_tensor(pkl, "FloatStorage", "0", 8, 0, {0, 4}, {4, 1});

            pkl.push_back(0x75);  // SETITEMS for model dict
            pkl.push_back(0x75);  // SETITEMS for root dict
            pkl.push_back(0x2e);  // STOP

            const auto p = tmp.path / "valid.pth";
            write_zip(p, {
                {"ckpt/data.pkl", pkl, 0},
                {"ckpt/data/0", float_bytes({10.f, 20.f, 30.f, 40.f, 50.f, 60.f, 70.f, 80.f}), 0},
                {"ckpt/data/1", i64_bytes({11, -22, 333}), 0},
            });

            const auto res = pth_reader::load(p);
            check(res.has_value(), "loads valid synthetic .pth archive");
            if (res) {
                const pth_reader::Dict* root = res->root ? res->root->as_dict() : nullptr;
                check(root != nullptr, "root value is a dict");
                if (root) {
                    const auto ver = root->find("version");
                    check(ver && ver->as_string() == "v2", "reads string metadata");
                    const auto f0 = root->find("f0");
                    check(f0 && f0->as_int() == 1, "reads int metadata");
                    const auto iter = root->find("iteration");
                    check(iter && iter->as_int() == 123456, "reads 32-bit int metadata");
                    const auto lr = root->find("lr");
                    check(lr && lr->as_double() && std::abs(*lr->as_double() - 1.5e-4) < 1e-12, "reads double metadata");
                }

                check(res->tensors.size() == 5, "extract_tensors discovers nested model subdict tensors");

                const auto contig_it = res->tensors.find("contig");
                check(contig_it != res->tensors.end(), "contains contiguous float32 tensor");
                if (contig_it != res->tensors.end()) {
                    const auto& t = *contig_it->second;
                    const auto vals = t.as_span<float>();
                    check(
                        t.dtype == pth_reader::DType::Float32 &&
                            t.shape == std::vector<std::int64_t>({2, 3}) &&
                            vals.size() == 6 &&
                            vals[0] == 10.f && vals[1] == 20.f && vals[2] == 30.f &&
                            vals[3] == 40.f && vals[4] == 50.f && vals[5] == 60.f,
                        "contiguous float32 tensor bytes & shape match"
                    );
                }

                const auto trans_it = res->tensors.find("transposed_offset");
                check(trans_it != res->tensors.end(), "contains transposed strided tensor");
                if (trans_it != res->tensors.end()) {
                    const auto& t = *trans_it->second;
                    const auto vals = t.as_span<float>();
                    // offset=1, shape={2,3}, strides={1,2}:
                    // row 0: idx 1,3,5 -> 20,40,60
                    // row 1: idx 2,4,6 -> 30,50,70
                    check(
                        t.shape == std::vector<std::int64_t>({2, 3}) &&
                            vals.size() == 6 &&
                            vals[0] == 20.f && vals[1] == 40.f && vals[2] == 60.f &&
                            vals[3] == 30.f && vals[4] == 50.f && vals[5] == 70.f,
                        "non-contiguous strided+offset float32 tensor materializes row-major"
                    );
                }

                const auto idx_it = res->tensors.find("indices");
                check(idx_it != res->tensors.end(), "contains int64 tensor");
                if (idx_it != res->tensors.end()) {
                    const auto& t = *idx_it->second;
                    const auto vals = t.as_span<std::int64_t>();
                    check(
                        t.dtype == pth_reader::DType::Int64 &&
                            vals.size() == 3 &&
                            vals[0] == 11 && vals[1] == -22 && vals[2] == 333,
                        "int64 tensor values match"
                    );
                }

                const auto scalar_it = res->tensors.find("scalar");
                check(scalar_it != res->tensors.end(), "contains 0-D scalar tensor");
                if (scalar_it != res->tensors.end()) {
                    const auto& t = *scalar_it->second;
                    const auto vals = t.as_span<float>();
                    check(t.numel() == 1 && vals.size() == 1 && vals[0] == 80.f, "0-D scalar tensor matches");
                }

                const auto empty_it = res->tensors.find("empty");
                check(empty_it != res->tensors.end(), "contains empty tensor");
                if (empty_it != res->tensors.end()) {
                    const auto& t = *empty_it->second;
                    check(t.numel() == 0 && t.empty(), "empty tensor has 0 bytes");
                }
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "[ERROR] Unhandled exception: " << e.what() << "\n";
        ++g_failures;
    }

    if (g_failures > 0) {
        std::cerr << g_failures << " test check(s) FAILED.\n";
        return 1;
    }
    std::cout << "All pth_reader_tests passed.\n";
    return 0;
}
