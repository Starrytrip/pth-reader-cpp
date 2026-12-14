#include "tensor_materialize.hpp"

#include "detail.hpp"

#include <cstring>
#include <limits>
#include <string>

namespace pth_reader::detail {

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

}  // namespace pth_reader::detail
