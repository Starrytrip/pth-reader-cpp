# pth-reader-cpp (Pure C++23 PyTorch `.pth` Reader)

A standalone, zero-dependency C++23 static library for safely reading modern PyTorch `.pth` / `.pt` archives without Python or LibTorch.

## Features

- **Zero external dependencies**: Pure C++23 standard library only (`std::expected`, `std::variant`, `std::span`, `std::filesystem`).
- **Safe Pickle VM**: Implements Pickle protocols 2–5 over a strict class/global whitelist (`collections.OrderedDict`, `builtins.dict`, `torch._utils._rebuild_tensor_v2`, `torch._utils._rebuild_tensor`, and PyTorch storage classes). Arbitrary Python callables (e.g. `os.system`) are rejected with `ErrorKind::UnsafeGlobal`.
- **STORED ZIP / ZIP64 reader**: Reads modern uncompressed PyTorch ZIP archives directly, including ZIP64 EOCD and extended extra fields.
- **Full strided materialization**: Converts contiguous, sliced, offset, transposed, broadcast, scalar (`0-D`), and empty tensors into contiguous row-major byte buffers (`pth_reader::Tensor`).

## Build & Run Tests (Standalone)

```bash
cmake -B build -G Ninja
cmake --build build
ctest --test-dir build --output-on-failure
```

## CMake Integration

Using `add_subdirectory`:

```cmake
add_subdirectory(path/to/pth-reader-cpp "${CMAKE_BINARY_DIR}/_deps/pth-reader-build")
target_link_libraries(your_target PRIVATE pth_reader::pth_reader)
```

Or using `FetchContent`:

```cmake
include(FetchContent)
FetchContent_Declare(
  pth_reader
  SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../pth-reader-cpp"
)
FetchContent_MakeAvailable(pth_reader)
target_link_libraries(your_target PRIVATE pth_reader::pth_reader)
```

## Example Usage

```cpp
#include <pth_reader/pth_reader.hpp>

auto ckpt = pth_reader::load("model.pth");
if (!ckpt) {
    // Inspect ckpt.error().kind and ckpt.error().message
}
for (const auto& [name, tensor] : ckpt->tensors) {
    // tensor->dtype, tensor->shape, tensor->data / tensor->as_span<float>()
}
```
