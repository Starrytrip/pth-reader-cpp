#include "zip_archive.hpp"

#include "detail.hpp"

#include <algorithm>
#include <array>

namespace pth_reader::detail {

Result<StoredZipArchive> StoredZipArchive::open(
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

    // Scan backward from EOF for End of Central Directory signature (PK\x05\x06).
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

std::optional<std::string> StoredZipArchive::find_pkl_entry() const {
    for (const auto& [name, entry] : entries_) {
        (void)entry;
        if (name == "data.pkl" || (name.size() > 9 && name.ends_with("/data.pkl"))) {
            return name;
        }
    }
    return std::nullopt;
}

Result<std::vector<std::uint8_t>> StoredZipArchive::read_entry(const std::string& name) {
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

}  // namespace pth_reader::detail
