# Buddy-MLIR 项目导览（面向读源码）

`buddy-mlir` 是一个基于 LLVM MLIR 的编译器框架，目标是把上层 DSL/模型侧的表示，逐步 lowering 到面向特定 DSA（域专用加速器/指令集）的实现，并提供相应的优化、翻译到 LLVM IR、以及（在本仓库内）一套带 Buddy 扩展的 LLVM 后端能力。

## 从哪里开始看（最短路径）

- 工具入口（最能串起全链路）：
  - `tools/buddy-opt/buddy-opt.cpp`：类似 `mlir-opt` 的 driver，注册本项目 dialect 与 passes，是“有哪些能力”的总索引。
  - `tools/buddy-translate/buddy-translate.cpp` + `midend/lib/Target/LLVMIR/ConvertBuddyToLLVMIR.cpp`：注册 `buddy-to-llvmir` 翻译，把（包含 Buddy 方言的）MLIR 翻译成 LLVM IR。
  - `tools/buddy-llc/CMakeLists.txt`：基于 LLVM 的 `llc` 构建 `buddy-llc`，链接一组 `Buddy*` 组件（本仓库 `backend/` 定义）。
  - `tools/buddy-lsp-server/buddy-lsp-server.cpp`：面向自定义方言的 LSP server（类似 `mlir-lsp-server`）。
- 中端核心（方言与 Pass 的“本体”）：
  - `midend/include/Dialect/**`：方言声明与 TableGen（`.td`）文件。
  - `midend/lib/Dialect/**`：方言实现。
  - `midend/lib/Conversion/**`：各种优化与 lowering pass（Conv/MatMul、RVV/Gemmini/IME/AME 等）。
  - `midend/lib/InitAll.cpp`：提供给 CAPI/嵌入式场景的“注册全集”入口（注意：这里注册的方言集合可能比 `buddy-opt` 的更精简）。

## 目录结构速览

- `frontend/`
  - `frontend/Interfaces/buddy/**`：对下游暴露的 C++ 接口头文件（安装时也会被 `cmake install` 拷贝）。
  - `frontend/Python/**`：Python 侧前端/图表示与变换，构建后会被同步到 `build/python_packages/buddy/compiler/**`（见 `frontend/Python/CMakeLists.txt`）。
  - `frontend/FrontendGen/**`：`buddy-frontendgen` 工具及其库（一个小型前端生成/解析子系统）。
- `midend/`
  - `midend/include/Dialect/*`：主要方言：`Bud`、`DAP`、`DIP`、`RVV`、`VectorExp`、`Gemmini`、`IME`、`AME`、`GPU`、`VIR` 等。
  - `midend/lib/Conversion/*`：对应方言的 lowering / 向量化 / 图优化等 pass（例如 `LowerRVV`、`LowerGemmini`、`MatMulOptimization`、`ConvVectorization`、`TosaElementwiseFusion` 等）。
  - `midend/lib/Target/LLVMIR/**`：Buddy 方言到 LLVM IR 的翻译注册与实现；`BuddyToLLVMIRTranslationRegistration` 负责聚合各 dialect 的翻译库。
  - `midend/lib/CAPI` + `midend/python/`：MLIR CAPI 与 Python 绑定（`buddy_mlir.*`），用于 Python 侧调用/注册 dialect 与 pass。
- `backend/`
  - `backend/include/llvm/IR/*.td`：Buddy 扩展 intrinsics 的 TableGen 定义，并生成 `buddy_intrinsics_gen`（会被多处依赖）。
  - `backend/llvm/lib/**`：一套以 `Buddy*` 为前缀的 LLVM 组件（含 `Target/RISCV` 扩展）。`backend/llvm/lib/Target/RISCV` 会从上游 LLVM RISC-V 目标拷贝源码到 build 目录再编译，并叠加 `RISCVBuddyExt.td` 等扩展定义。
- `runtime/`
  - `runtime/buddy_rng_utils.cpp`：面向 Python 驱动执行的运行时辅助库（当前主要是 `buddy_rng_utils`）。
- `tools/`
  - `buddy-opt`：优化/变换 driver（全方言 + 全 pass 的聚合入口）。
  - `buddy-translate`：翻译工具（含 `buddy-to-llvmir`）。
  - `buddy-llc`：代码生成工具（基于 `llc`，链接 Buddy 扩展 LLVM 组件）。
  - `buddy-lsp-server`：LSP server（支持 Buddy 自定义方言）。
  - `tools/buddy_tools/`：Python wheel 里的 console entrypoints，运行 wheel 内打包的二进制。
- `llvm/`：LLVM 子模块（用于两步或一步构建）。
- `examples/` / `tests/`：示例与基于 `lit` 的回归测试（`ninja check-buddy` / `ninja check-tests`）。

## 一条典型的编译链路（概念上）

1. （可选）Python 前端在 `buddy.compiler` 里构建/改写图表示，生成或驱动 MLIR 侧 IR。
2. 用 `buddy-opt` 对输入 MLIR 运行优化与 lowering pipeline：
   - 算子/图级优化：Conv/MatMul/Transpose/TOSA rewrite 等（见 `midend/lib/Conversion/**`）。
   - lowering 到目标相关方言：例如 RVV/Gemmini/IME/AME/VIR 等。
3. 用 `buddy-translate --buddy-to-llvmir` 翻译到 LLVM IR（`midend/lib/Target/LLVMIR/**` 负责注册与聚合翻译）。
4. 用 `buddy-llc`（Buddy 扩展 LLVM）进一步生成目标代码/汇编（特别是 RISC-V 相关扩展在 `backend/llvm/lib/Target/RISCV`）。

## Python 打包（理解 wheel 里都有什么）

`setup.py` 假设你已经有一个带编译产物的 CMake build tree（默认 `./build`，或 `BUDDY_BUILD_DIR` 指定），它会把：

- `build/python_packages/buddy/**`（来自 `frontend/Python` 同步）、
- `build/python_packages/buddy_mlir/**`（来自 `midend/python` 绑定与 `_mlir_libs` 原生库）、
- 以及 `build/bin`、`build/lib`（作为 `buddy_tools/bin`、`buddy_tools/lib`）

一起打进 wheel，并通过 `buddy_tools.cli` 暴露 `buddy-opt`/`buddy-translate`/`buddy-llc`/`buddy-lsp-server` 等 console scripts。

## 常见“我该去哪改”的定位表

- 新增/修改方言：`midend/include/Dialect/<X>/*` + `midend/lib/Dialect/<X>/*`，再把方言注册接到 `buddy-opt`（`tools/buddy-opt/buddy-opt.cpp`）以及（如需给 Python/CAPI）`midend/lib/InitAll.cpp`。
- 新增/修改 pass：通常落在 `midend/lib/Conversion/<Group>/*`，并确保：
  - 有对应的 `register*Pass()` 符号；
  - `buddy-opt.cpp` 调用注册函数；
  - `tools/buddy-opt/CMakeLists.txt` 链接到对应 pass 库（否则 driver 里注册函数可能链接不到）。
- 新增/修改 MLIR→LLVMIR 翻译：在 `midend/lib/Target/LLVMIR/Dialect/<X>/*` 增量实现，并加入 `midend/lib/Target/LLVMIR/CMakeLists.txt` 的聚合库，确保 `ConvertBuddyToLLVMIR.cpp` 的 registry 回调注册到你的 dialect translation。
- 新增/修改 LLVM 后端扩展（intrinsics/target）：`backend/include/llvm/IR/*.td` 与 `backend/llvm/lib/**`，RISC-V 扩展主要在 `backend/llvm/lib/Target/RISCV`。
