[English](README.md) | 简体中文

# pth-reader-cpp

一个**零第三方依赖**、纯 **C++23** 实现的 PyTorch `.pth` / `.pt` 检查点安全读取库 —— 无需 Python 运行时，无需 LibTorch。

---

## 核心特性

- **零外部依赖**：仅依赖 C++23 标准库（`<expected>`、`<variant>`、`<span>`、`<filesystem>` 等），不引入 LibTorch、Python、zlib 或 JSON 库。
- **默认安全反序列化**：内置受限 Pickle 栈式虚拟机（支持协议 2–5），严格基于**全局符号白名单**执行；遇到任意 Python 可调用对象（例如 `os.system`、`eval`、`subprocess`）立即拒绝并返回 `ErrorKind::UnsafeGlobal`。
- **STORED ZIP & ZIP64 容器支持**：直接解析现代 PyTorch 写入的未压缩 ZIP 归档（`PK\x05\x06` EOCD、`PK\x06\x07` ZIP64 Locator、`PK\x06\x06` ZIP64 EOCD 及 `0x0001` 扩展字段），支持大于 4 GiB 的大模型文件。
- **纯 C++23 张量步长物化**：内置越界与整数溢出校验；对行主序连续切片走单次 `memcpy` 快路径，对转置、非零 `storage_offset`、广播视图、`0-D` 标量及空张量走通用 N 维里程计重排为紧凑行主序字节缓冲。
- **完整对象树 + 权重提取**：不仅提取权重张量，还通过 `Value` / `Dict` / `List` / `Tuple` 保留 checkpoint 中的超参数与元信息（如 `version`、`epoch`、`config` 等）。

---

## 目录结构与工作原理

```text
pth-reader-cpp/
├── include/pth_reader/pth_reader.hpp   # 唯一公开头文件（Error, DType, Tensor, Value, LoadOptions, API）
├── src/
│   ├── detail.hpp                      # UTF-8 路径、错误构造、小端整数读取等内部工具
│   ├── zip_archive.{hpp,cpp}           # 第 1 层：STORED ZIP / ZIP64 归档解析与条目定位
│   ├── pickle_vm.{hpp,cpp}             # 第 2 层：受限安全 Pickle 虚拟机与持久化存储解析
│   ├── tensor_materialize.{hpp,cpp}    # 第 3 层：多维步长 -> 连续行主序 Tensor 物化
│   └── pth_reader.cpp                  # 对外 API 入口（load_value / extract_tensors / load）
├── tests/pth_reader_tests.cpp          # 独立单元测试（合成 .pth 归档、恶意全局拦截、越界校验等）
└── CMakeLists.txt
```

### `.pth` 解析四步流程

1. **打开并索引 ZIP 容器**（`src/zip_archive.cpp`）：从文件末尾倒序搜索 `PK\x05\x06` EOCD（必要时继续读取 `PK\x06\x07` Locator 与 `PK\x06\x06` ZIP64 EOCD），读取 Central Directory 建立条目索引表并定位 `data.pkl` 与目录前缀。
2. **执行安全 Pickle 虚拟机**（`src/pickle_vm.cpp`）：顺序解释 `data.pkl` 中的 Pickle 字节码（支持 `stack_`、`marks_`、`memo_` 与 `BUILD` 状态更新）；引用外部类时严格校验白名单，并在内部用 `VmVal` 构建对象树。
3. **物化张量字节缓冲**（`src/tensor_materialize.cpp`）：当虚拟机 `REDUCE` 到 `torch._utils._rebuild_tensor(_v2)` 时，从归档读取 `<prefix>data/<key>` 原始存储块（带存储块缓存以复用多视图共享存储），校验形状、步长与字节数上限后物化为紧凑 `pth_reader::Tensor`。
4. **输出结果与权重映射**（`src/pth_reader.cpp`）：将内部 `VmVal` 树转换为公开 `ValuePtr`；调用 `load()` 时通过 `extract_tensors()` 自动从 `"weight"` / `"model"` / `"state_dict"`（若无则回退至根字典）提取全部张量。

---

## 支持的存储类型与白名单

### 支持的 PyTorch 存储类（`torch` / `torch.storage`）

| PyTorch 存储类 | `pth_reader::DType` | 单元素字节数 (`dtype_size`) | `dtype_name` |
|---|---|---|---|
| `FloatStorage` | `DType::Float32` | 4 | `"float32"` |
| `HalfStorage` | `DType::Float16` | 2 | `"float16"` |
| `BFloat16Storage` | `DType::BFloat16` | 2 | `"bfloat16"` |
| `DoubleStorage` | `DType::Float64` | 8 | `"float64"` |
| `IntStorage` | `DType::Int32` | 4 | `"int32"` |
| `LongStorage` | `DType::Int64` | 8 | `"int64"` |
| `ShortStorage` | `DType::Int16` | 2 | `"int16"` |
| `CharStorage` | `DType::Int8` | 1 | `"int8"` |
| `ByteStorage` | `DType::UInt8` | 1 | `"uint8"` |
| `BoolStorage` | `DType::Bool` | 1 | `"bool"` |

### 允许的 Pickle 全局符号白名单

- `collections.OrderedDict`
- `builtins.dict`、`__builtin__.dict`
- `torch._utils._rebuild_tensor_v2`、`torch._utils._rebuild_tensor`
- 上表中 `torch` / `torch.storage` 命名空间下的各 `*Storage` 类型

### 错误分类（`ErrorKind`）

| 枚举值 | 触发场景 |
|---|---|
| `ErrorKind::Io` | 文件不存在、打开失败或底层读取错误 |
| `ErrorKind::InvalidArchive` | 非法 ZIP / ZIP64 结构、缺失 `data.pkl`、条目越界或超过安全大小限制 |
| `ErrorKind::UnsupportedCompression` | 遇到了非 `STORED`（压缩方式 `method != 0`）的 ZIP 条目 |
| `ErrorKind::InvalidPickle` | 不支持的 Pickle 协议/操作码、栈下溢、流截断 |
| `ErrorKind::UnsafeGlobal` | Pickle 中出现了白名单之外的全局符号或 `REDUCE` 目标（如 `os.system`） |
| `ErrorKind::InvalidTensor` | 维数与步长不匹配、负步长/负偏移、元素溢出、存储切片越界或不支持的存储类型 |

---

## 独立编译与测试

环境要求：支持 **C++23**（如 MSVC 19.38+ / GCC 13+ / Clang 17+）和 CMake 3.24+。

```bash
cmake -B build -G Ninja
cmake --build build
ctest --test-dir build --output-on-failure
```

---

## 集成到你的 CMake 项目

### 方式 A：`FetchContent`（直接从 GitHub 拉取）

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

### 方式 B：`add_subdirectory`（本地子目录或相邻仓库）

```cmake
add_subdirectory(path/to/pth-reader-cpp "${CMAKE_BINARY_DIR}/_deps/pth-reader-build")
target_link_libraries(your_target PRIVATE pth_reader::pth_reader)
```

*(提示：作为子项目引入时，`PTH_READER_BUILD_TESTS` 默认为 `OFF`，不会污染主工程测试目标。)*

---

## C++23 使用示例

```cpp
#include <pth_reader/pth_reader.hpp>

#include <iostream>

int main() {
    pth_reader::LoadOptions opts;
    opts.max_tensor_bytes = 4ull * 1024ull * 1024ull * 1024ull;  // 可按需调整单张量字节上限

    auto ckpt = pth_reader::load("model.pth", opts);
    if (!ckpt) {
        const auto& err = ckpt.error();
        if (err.kind == pth_reader::ErrorKind::UnsafeGlobal) {
            std::cerr << "安全拦截: " << err.message << '\n';
        } else {
            std::cerr << "加载失败: " << err.message << '\n';
        }
        return 1;
    }

    // 1. 读取顶层元数据
    if (const pth_reader::Dict* root = ckpt->root ? ckpt->root->as_dict() : nullptr) {
        if (auto ver = root->find("version"); ver && ver->as_string()) {
            std::cout << "version = " << *ver->as_string() << '\n';
        }
        if (auto iter = root->find("iteration"); iter && iter->as_int()) {
            std::cout << "iteration = " << *iter->as_int() << '\n';
        }
    }

    // 2. 遍历提取出的权重张量
    for (const auto& [name, tensor] : ckpt->tensors) {
        std::cout << name << " | dtype=" << pth_reader::dtype_name(tensor->dtype)
                  << " | numel=" << tensor->numel()
                  << " | bytes=" << tensor->nbytes() << '\n';

        if (tensor->dtype == pth_reader::DType::Float32) {
            auto floats = tensor->as_span<float>();
            if (!floats.empty()) {
                std::cout << "  first value = " << floats.front() << '\n';
            }
        }
    }
    return 0;
}
```

若需要自定义提取子字典的查找优先级（默认依次尝试 `"weight"`、`"model"`、`"state_dict"`），可以直接调用 `load_value` 与 `extract_tensors`：

```cpp
auto root = pth_reader::load_value("checkpoint.pt");
if (root) {
    auto params = pth_reader::extract_tensors(*root, {"ema_model", "state_dict"});
}
```

---

## 设计边界与注意事项

- **仅支持现代 PyTorch ZIP 归档（STORED 未压缩）**：适用于 `torch.save(..., _use_new_zipfile_serialization=True)`（PyTorch 1.6+ 默认格式）。旧版纯 Pickle 流（非 ZIP 格式）或使用 Deflate 压缩的 ZIP 条目会显式返回错误。
- **按设计拒绝自定义 Python 类**：任何非白名单全局类（如自定义配置对象或任意函数调用）都会触发 `ErrorKind::UnsafeGlobal`；仅适合加载包含基础类型（标量、字符串、字节、列表、元组、字典）与标准张量的权重文件。
- **字节序假定**：解码出的 `Tensor::data` 为源文件中的小端原始字节布局（主流 x86_64 / ARM64 小端平台可直接通过 `as_span<T>()` 零拷贝读取）。
