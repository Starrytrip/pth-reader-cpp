English | [简体中文](README.zh-CN.md)

# pth-reader-cpp

A standalone, **zero-dependency** **C++23** static library for safely reading modern PyTorch `.pth` / `.pt` archives — no Python runtime and no LibTorch required.

---

## Features

- **Zero external dependencies**: Pure C++23 standard library only (`<expected>`, `<variant>`, `<span>`, `<filesystem>`). No LibTorch, Python, zlib, or third-party JSON dependencies.
- **Safe Pickle VM**: Executes Pickle protocols 2–5 over a strict class/global whitelist. Any arbitrary callable (such as `os.system`, `eval`, or `subprocess`) is immediately rejected with `ErrorKind::UnsafeGlobal`.
- **STORED ZIP & ZIP64 archive reader**: Directly parses uncompressed PyTorch ZIP containers (`PK\x05\x06` EOCD, `PK\x06\x07` ZIP64 Locator, `PK\x06\x06` ZIP64 EOCD, and `0x0001` extra fields), supporting >4 GiB checkpoints.
- **Pure-C++23 strided tensor materialization**: Bounds- and overflow-checked conversion from storage slices (contiguous fast-path `memcpy`, plus general N-D odometer copy for transposed, non-zero-offset, broadcast, scalar `0-D`, and empty views) into contiguous row-major `pth_reader::Tensor` buffers.
- **Full metadata + tensor extraction**: Preserves checkpoint metadata via `Value` / `Dict` / `List` / `Tuple` while extracting weight maps via `extract_tensors`.

---

## Repository Layout & Architecture

```text
pth-reader-cpp/
├── include/pth_reader/pth_reader.hpp   # Public C++23 API (Error, DType, Tensor, Value, LoadOptions)
├── src/
│   ├── detail.hpp                      # Internal helpers (UTF-8 path formatting, little-endian reads)
│   ├── zip_archive.{hpp,cpp}           # Stage 1: STORED ZIP / ZIP64 container & entry reader
│   ├── pickle_vm.{hpp,cpp}             # Stage 2: Restricted whitelisted Pickle VM (protocols 2–5)
│   ├── tensor_materialize.{hpp,cpp}    # Stage 3: Bounds-checked strided -> contiguous tensor copy
│   └── pth_reader.cpp                  # Public API orchestration (load_value / extract_tensors / load)
├── tests/pth_reader_tests.cpp          # Standalone unit tests (synthetic archives, security & bounds checks)
└── CMakeLists.txt
```

### Parsing Pipeline

1. **Archive indexing (`src/zip_archive.cpp`)**: Scans backward from EOF for EOCD / ZIP64 records, builds the central directory index, locates `data.pkl` (with or without archive prefix), and enforces `method == 0` (STORED).
2. **Restricted Pickle execution (`src/pickle_vm.cpp`)**: Runs a stack-based VM (`stack_`, `marks_`, `memo_`) over `data.pkl`, rejecting any non-whitelisted global symbol.
3. **Tensor materialization (`src/tensor_materialize.cpp`)**: Resolves `BINPERSID` persistent storages against `<prefix>data/<key>` blobs (with in-memory blob caching for shared storage views), verifies strides/bounds/limits, and copies elements into contiguous row-major byte buffers.
4. **Public checkpoint assembly (`src/pth_reader.cpp`)**: Converts internal VM objects into `ValuePtr` and collects tensor entries from `"weight"`, `"model"`, `"state_dict"`, or the root dict via `extract_tensors()`.

---

## Supported Storage Types & Whitelist

### Storage Classes (`torch` / `torch.storage`)

| PyTorch Storage Class | `pth_reader::DType` | Element Size | `dtype_name` |
|---|---|---|---|
| `FloatStorage` | `DType::Float32` | 4 bytes | `"float32"` |
| `HalfStorage` | `DType::Float16` | 2 bytes | `"float16"` |
| `BFloat16Storage` | `DType::BFloat16` | 2 bytes | `"bfloat16"` |
| `DoubleStorage` | `DType::Float64` | 8 bytes | `"float64"` |
| `IntStorage` | `DType::Int32` | 4 bytes | `"int32"` |
| `LongStorage` | `DType::Int64` | 8 bytes | `"int64"` |
| `ShortStorage` | `DType::Int16` | 2 bytes | `"int16"` |
| `CharStorage` | `DType::Int8` | 1 byte | `"int8"` |
| `ByteStorage` | `DType::UInt8` | 1 byte | `"uint8"` |
| `BoolStorage` | `DType::Bool` | 1 byte | `"bool"` |

### Whitelisted Pickle Globals

- `collections.OrderedDict`
- `builtins.dict`, `__builtin__.dict`
- `torch._utils._rebuild_tensor_v2`, `torch._utils._rebuild_tensor`
- The `*Storage` classes under `torch` and `torch.storage` listed above

---

## Build & Run Tests (Standalone)

Requires a **C++23** compiler (MSVC 19.38+, GCC 13+, or Clang 17+) and CMake 3.24+.

```bash
cmake -B build -G Ninja
cmake --build build
ctest --test-dir build --output-on-failure
```

---

## CMake Integration

### Option A: `FetchContent`

```cmake
include(FetchContent)
FetchContent_Declare(
  pth_reader
  GIT_REPOSITORY https://github.com/Starrytrip/pth-reader-cpp.git
  GIT_TAG main
)
FetchContent_MakeAvailable(pth_reader)

target_link_libraries(your_target PRIVATE pth_reader::pth_reader)
```

### Option B: `add_subdirectory`

```cmake
add_subdirectory(path/to/pth-reader-cpp "${CMAKE_BINARY_DIR}/_deps/pth-reader-build")
target_link_libraries(your_target PRIVATE pth_reader::pth_reader)
```

---

## Example Usage

```cpp
#include <pth_reader/pth_reader.hpp>

#include <iostream>

int main() {
    auto ckpt = pth_reader::load("model.pth");
    if (!ckpt) {
        std::cerr << "Failed to load checkpoint: " << ckpt.error().message << '\n';
        return 1;
    }

    if (const pth_reader::Dict* root = ckpt->root ? ckpt->root->as_dict() : nullptr) {
        if (auto ver = root->find("version"); ver && ver->as_string()) {
            std::cout << "version = " << *ver->as_string() << '\n';
        }
    }

    for (const auto& [name, tensor] : ckpt->tensors) {
        std::cout << name << " [" << pth_reader::dtype_name(tensor->dtype) << "]"
                  << " numel=" << tensor->numel() << '\n';
        if (tensor->dtype == pth_reader::DType::Float32) {
            auto floats = tensor->as_span<float>();
            if (!floats.empty()) {
                std::cout << "  first=" << floats.front() << '\n';
            }
        }
    }
    return 0;
}
```

---

## Scope & Limitations

- Targets modern PyTorch ZIP archives written with `STORED` (uncompressed) entries (`_use_new_zipfile_serialization=True`). Legacy non-ZIP pickle checkpoints and compressed ZIP entries fail explicitly with `ErrorKind::InvalidArchive` / `ErrorKind::UnsupportedCompression`.
- Custom pickled Python classes outside the whitelist are rejected by design with `ErrorKind::UnsafeGlobal`.
