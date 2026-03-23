# VIR 方言与相关 Pass 调研报告（持续维护）

更新时间：2026-03-22（UTC）

本文档用于持续记录 buddy-mlir 仓库内 `vir`（Dynamic Vector IR）方言与相关 lowering/转换 pass 的现状、端到端可用性评估、缺口与改进建议。

> 约定：从 2026-03-21 起，所有与 VIR 方言相关的调研结论、问题定位、实现任务与变更，都在本文档内追加记录（见文末 Changelog）。

## 1. 代码入口与索引

### 1.1 VIR 方言实现位置

- 方言 TableGen：`midend/include/Dialect/VIR/`
  - `VIRDialect.td` / `VIROps.td` / `VIRTypes.td` / `VIRAttrs.td`
- 方言 C++ 实现：`midend/lib/Dialect/VIR/`
  - `VIRDialect.cpp` / `VIROps.cpp` / `VIRTypes.cpp` / `VIRAttrs.cpp`

### 1.2 相关 Pass

- `lower-linalg-to-vir`：`midend/lib/Conversion/LinalgToVIR/LinalgToVIRPass.cpp`
- `lower-vir-to-vector`：`midend/lib/Conversion/VIRToVector/VIRToVectorPass.cpp`
- pass 注册入口（driver 汇总）：`tools/buddy-opt/buddy-opt.cpp`

### 1.3 现有测试与示例（可复用为证据）

- `tests/Conversion/linalg-to-vir.mlir`：验证 `lower-linalg-to-vir` 的产物结构
- `examples/VIRDialect/vir-basic.mlir`、`examples/VIRDialect/vir-arith.mlir`、`examples/VIRDialect/vir-memory.mlir` 等：演示 `lower-vir-to-vector` 后走到 `mlir-runner` 的链路

## 2. VIR 方言现状（IR 能力）

### 2.1 Type：`!vir.vec<...>`（DynamicVectorType）

- 定义：`midend/include/Dialect/VIR/VIRTypes.td`
- 语法（文档描述）：支持若干静态维度 + 一个动态维度 `?` + element type，可选 scaling factor（`m2`/`f4` 等）。
- 实现：`midend/lib/Dialect/VIR/VIRTypes.cpp`

#### 关键观察（P0 风险）

1) **解析器强制要求出现 `?`，但仓库里存在全静态 `!vir.vec<...>` 的用例。**

- `DynamicVectorType::parse()` 中固定 `parser.parseQuestion()`（必须存在 `?`），因此按实现推断 **无法解析** `!vir.vec<4x8xf32>` 这类全静态形式。
- 但 `tests/Conversion/linalg-to-vir.mlir` 的 CHECK 期望出现 `!vir.vec<4x8xf32>`（例如转置用例），这与 parse 约束存在冲突风险。

> 影响：一旦 IR 中真实产生/打印出全静态 `!vir.vec<...>`，round-trip 解析/打印可能失败，进而影响工具链（`buddy-opt`、测试、序列化）。

### 2.2 Attr：ScalingFactorAttr（`#vir.sf<...>` / 简写 `m2`、`f4`）

- 定义：`midend/include/Dialect/VIR/VIRAttrs.td`
- 实现：`midend/lib/Dialect/VIR/VIRAttrs.cpp`（自定义 parse/print）

### 2.3 Ops（当前集合非常小）

定义位置：`midend/include/Dialect/VIR/VIROps.td`

- `vir.set_vl`：动态向量区域（Region）容器，设置 VL
- 内存：
  - `vir.load`：从 memref 加载到 `!vir.vec`
  - `vir.store`：从 `!vir.vec` 存回 memref
- 常量/构造：
  - `vir.constant`：常量向量
  - `vir.broadcast`：标量广播为向量
- 算术：
  - `vir.fma`：FMA（lhs * rhs + acc）

结论：**VIR 目前仅覆盖了“区域 + load/store + broadcast/constant + fma”这一小撮算子**，不足以承载从 `linalg` 过来的通用 elementwise/reduction/控制流等需求。

## 3. Pass 现状与覆盖面

### 3.1 `lower-linalg-to-vir`（LinalgToVIR）

文件：`midend/lib/Conversion/LinalgToVIR/LinalgToVIRPass.cpp`

#### 主要策略（按实现）

- 针对 `linalg::LinalgOp`（match AnyOpTypeTag 后再 dyn_cast）：
  - 必须是 `pure buffer semantics`（否则拒绝）
  - 计算“公共迭代空间形状”与 VL：**只允许最后一维动态**（leading dynamic dims 不支持）
  - 对 inputs/outputs 做 memref 变换以对齐迭代空间（expand_shape / transpose / subview 支持 broadcast stride 0）
  - 将输入 memref 映射为 VIR 向量：
    - 当前实现把“整个 memref”视为一个向量：`vir.load %subview[]`（注意：indices 为空）
  - 将 linalg region body 内的 op 转成“向量化形式”：
    - `arith.constant` 会转为 `vir.broadcast`
    - 对 “elementwise mappable” 内部 op：通过 `rewriter.create(op->getName().getIdentifier(), ...)` **原样重建 op**，但 operands/results 改为 `!vir.vec`
      - 这意味着会在 `vir.set_vl` region 内产生 `arith.addf/addi/mulf/...` 等 **非 `vir.*` 操作**
  - reduction / `linalg.index` / 非 projected permutation：明确不支持或 TODO

#### 当前限制（从源码与测试归纳）

- 仅支持 projected permutation indexing maps；非 projected permutation 的 gather/scatter TODO
- 仅支持“最后一维动态”，leading dynamic dims 会 match failure
- reduction 明确 TODO（`// TODO: Handle reductions when reduction is supported in VIR.`）
- `linalg.index` 明确不支持
- （2026-03-22 更新）支持 `linalg.matmul` 的专用 lowering（float、rank-2 memref），可端到端执行（见 7.2 的新用例）。

### 3.2 `lower-vir-to-vector`（VIRToVector）

文件：`midend/lib/Conversion/VIRToVector/VIRToVectorPass.cpp`

#### 主要策略（按实现）

- 以 `vir.set_vl` 为核心：把 region lowering 成两段循环
  - 主循环：step = vectorWidth（固定或 scalable）做 vector.load/vector.store
  - 尾循环：step = 1 做标量 memref.load/memref.store
- 通过一个 `virSymbolTable`（`DenseMap<Value, Value>`）在 lowering 过程中把 VIR value 映射到 vector/scalar value
- `lowerBlock()` 使用 `TypeSwitch` 逐条处理 region 内 op：
  - 支持的 `vir.*`：`vir.load/store/constant/broadcast/fma`
  - 支持嵌套：`affine.for`（递归降低）
  - 支持标量 `memref.load`（复制并重映射 operands）
  - （2026-03-21 更新）为支撑 `lower-linalg-to-vir` 的产物，额外支持/克隆：
    - `arith.constant`
    - `arith.addf/addi/subf/subi/mulf/muli/divf/negf`
    - `memref.dim/transpose/subview/expand_shape`
  - 其他 op：走 Default 分支，发出 Warning（不产生等价替换）

#### 关键限制（P0 风险）

1) **`vir.set_vl` region 内混合 dialect 的可支持范围有限（尤其是 `arith.*`）。**

- `lower-linalg-to-vir` 会在 `vir.set_vl` region 内生成 `arith.addf/addi/mulf/subf/divf/negf/...` 等向量 op（operands/results 为 `!vir.vec`）。
- 2026-03-21 更新：`lower-vir-to-vector` 已补齐一组常见 `arith.*`（`addf/addi/subf/subi/mulf/muli/divf/negf`）的 lowering，因此最小端到端用例可跑通。
- 仍需注意：若 region 内出现更多 `arith.*` / 其他 dialect op，当前仍可能走 Warning/缺失映射路径，需要通过“扩展覆盖矩阵”或“收敛到纯 vir.*”来系统化解决。

2) **`vir.load/vir.store` 的 indices 语义需要明确化（当前实现支持空 indices 的“隐式约定”）。**

- `lower-linalg-to-vir` 当前生成的 `vir.load` 形态为 `vir.load %mem[]`（indices 为空）。
- 2026-03-21 更新：`lower-vir-to-vector` 已支持 `vir.load/store` 空 indices：
  - 当 indices 为空时，默认将“所有前置维度 index = 0”，并将最后一维视为被 `mainLoopIV` 向量化推进的维度。
- 仍需注意：这是一种 lowering 层面的隐式约定，建议后续在 VIR 的 op 语义/文档中固定下来（或让 LinalgToVIR 显式生成 indices）。

结论：**截至 2026-03-21，`lower-linalg-to-vir` → `lower-vir-to-vector` 已能跑通一个最小端到端回归（见 `tests/Conversion/linalg-to-vir-to-vector.mlir`），但覆盖面仍有限，需要用更多端到端用例拉齐边界与语义约定**。

## 4. 端到端可用性评估（现状结论）

评估主线：`linalg` → `vir` → `vector/llvm`

### 4.1 现状可运行链路（已存在示例）

- `examples/VIRDialect/vir-basic.mlir`、`examples/VIRDialect/vir-arith.mlir` 等：
  - 手写 `vir.*` region（`vir.load/store` 使用显式 indices）
  - 走 `-lower-vir-to-vector` 后，再走 `convert-vector-to-llvm` 等链路，最后由 `mlir-runner` 执行

### 4.2 端到端阻断点（从实现推断 + 现有测试证据）

P0 阻断（需要优先解决，才能谈“完善”）：

- （已缓解）阻断 A：`lower-linalg-to-vir` 在 `vir.set_vl` region 内生成 `arith.*`，`lower-vir-to-vector` 过去不支持（已补齐常见子集）。
- （已缓解）阻断 B：`lower-linalg-to-vir` 生成 `vir.load %mem[]`（空 indices），`lower-vir-to-vector` 过去假设 `indices.back()` 存在（已支持空 indices 的隐式约定）。
- **阻断 C：`!vir.vec` 的 parse 约束与仓库用例存在冲突风险（全静态形状）。**

> 2026-03-21 更新：已通过增强 `lower-vir-to-vector`（支持常见 `arith.*`、支持 `vir.load/store` 空 indices、克隆必要的 `memref.*` view ops）打通了一个最小端到端回归用例（见 `tests/Conversion/linalg-to-vir-to-vector.mlir`）。但 `!vir.vec` 的“全静态形状”语法/解析冲突风险仍需单独澄清与修复。

## 5. 缺口清单（按优先级）

### P0（端到端阻断）

- P0.1：将 `vir.load/vir.store` 的 indices 约定写入 VIR 语义/文档（当前 lowering 已支持空 indices，但需要“标准化”）
- P0.2：将 `vir.set_vl` region 内的算子集系统化（当前已支持一组常见 `arith.*`，但仍需覆盖矩阵与策略收敛）
- P0.3：修复/明确 `!vir.vec` 的语法：是否允许全静态形状；并让 parse/print/测试三者一致

### P1（覆盖面与表达能力）

- P1.1：补齐 VIR 的基础 elementwise 算子集（add/mul/sub/div/neg/and/or/xor/icmp/fcmp/select 等）
- P1.2：支持 reduction（至少常见 sum/max/min）与对应 lowering
- P1.3：支持 `linalg.index` 等与 induction variable 相关语义（或明确不支持并提供替代）

### P2（工程化与可维护性）

- P2.1：为 VIR 的语义/类型/indices 约定补齐文档（在本报告或 `docs/` 中落地）
- P2.2：增加端到端回归测试：覆盖 `-lower-linalg-to-vir -lower-vir-to-vector` 组合

## 5.1 `linalg.generic` 当前支持情况与缺口（面向“尽可能覆盖 linalg”）

### 当前“可跑通”的 `linalg.generic` 子集（以 E2E 用例为准）

截至 2026-03-22，端到端（`linalg`→`vir`→`vector/llvm`→`mlir-runner`）已验证可工作的主要形态：

- **纯 buffer 语义**：输入/输出为 `memref`，且 `hasPureBufferSemantics()` 为真。
- **1D parallel 为主**：`linalg.generic` 的 loop 形态以 1D `parallel` 为主（VL 取最后一维），可以覆盖常见 pointwise/AXPY 类算子。
- **elementwise body**：
  - 支持 `arith.constant`（会被转换成 `vir.broadcast`）。
  - 支持一组常见 `arith.*` 算术链：`addf/addi/subf/subi/mulf/muli/divf/negf`（在 `lower-vir-to-vector` 中显式支持）。
- **投影置换（projected permutation）索引**：`lower-linalg-to-vir` 目前仅支持 projected permutation（否则会拒绝），并会引入 `memref.transpose/subview/expand_shape` 等 view ops（E2E pipeline 需要 `--expand-strided-metadata` 才能顺利进入 LLVM）。

### 距离“全量覆盖 linalg 方言”的主要缺口

下面这些缺口是“语义/通路层面”的，不是补几个 pattern 就能完全解决；其中部分已在 5.（缺口清单）中出现，这里按 `linalg.generic` / linalg 方言全覆盖视角再收敛一遍：

- **Reduction 语义缺失（P0/P1）**：
  - `lower-linalg-to-vir` 当前对 reduction 仅留 TODO；`vir` 本身也缺少 reduce op 语义与 lowering。
  - 影响：`linalg.matmul` 之外的 sum/max/min 等 reduction 形态、softmax 等都会卡住。
- **`linalg.index` 不支持（P1）**：需要将 induction/indexing 语义引入 VIR（类似 `vector.step`/`vector.create_mask`/`vector.broadcast` 的组合，或引入 VIR 自己的 “vid/stepvector” 抽象）。
- **非 projected permutation indexing maps（gather/scatter）缺失（P1）**：
  - 目前仅支持 projected permutation；更一般的 map 需要 `gather`/`scatter` 语义（对应 vector.transfer + mask 或者显式 gather/scatter op）。
- **多维 `!vir.vec<...x?xT>` 的通用 lowering 语义不完整（P0/P1）**：
  - `lower-vir-to-vector` 目前天然只“向量化最后一维”，对 leading dims 的遍历/展开需要在 `vir.set_vl` region 内显式生成外层循环或在 lowering 中展开。
  - 这也是为什么目前 2D `linalg.generic` 只能作为失败复现（见 `tests/Conversion/Inputs/linalg-to-vir-to-vector-2d-f32.mlir`）。
- **`arith.*` 覆盖仍不全（P1）**：
  - 当前 `lower-vir-to-vector` 只覆盖了少量算术；缺少比较（`cmpf/cmpi`）、选择（`select`）、min/max、abs、位运算、类型转换（ext/trunc）、整数除法/取余等。
  - 即便 `linalg.generic` body 是 elementwise，出现这些 op 仍会触发不支持路径。
- **tensor 语义与 bufferization（P2）**：
  - 若目标是覆盖上游更多 linalg pipeline（tensor 语义的 linalg-on-tensors），需要把 bufferization 作为前置或让 VIR 支持 tensor（当前走纯 memref/buffer）。

## 5.2 VIR 与 MLIR `vector` 方言相比：代码生成通路的“不完善点”

VIR 当前的 codegen 主通路是：`vir` →（`lower-vir-to-vector`）→ `vector` →（上游转换）→ LLVM。与上游 `vector` 方言的成熟通路相比，主要不完善点如下：

- **算子集非常小**：VIR ops 目前只有 `set_vl/load/store/constant/broadcast/fma`，大量 `vector` 方言常见能力（shuffle、extract/insert、mask、reduce、transfer、warp-level 等）在 VIR 中没有等价表达。
- **`vir.set_vl` 作为 region 容器的语义不完整**：
  - `vir.set_vl` 在 IR 设计上允许返回值（results 是 variadic），但当前 lowering 主要面向“无返回值的 region”（LinalgToVIR 也只生成无结果的 set_vl）。
  - 与 `vector` 方言在 SSA 上的组合能力相比，`set_vl` 返回值链路仍是空白。
- **多维动态向量类型的 lowering 语义不清晰/不完整**：
  - 上游 `vector<...>` 对多维向量有清晰的 elementwise 与 transfer 语义；VIR 的 `!vir.vec<...>` 目前更像“最后一维是 VL 的动态向量抽象”，但 leading dims 的含义在 codegen 路径中没有被系统处理。
- **mask/predication 通路缺失**：
  - 目前 tail 通过标量循环处理，而不是利用 `vector.maskedload/store` / vp 形式（这在性能与语义表达上都不如 `vector` 方言成熟）。
- **scaling factor attribute 未真正进入 codegen 语义**：
  - `!vir.vec` 有 scaling factor attr，但 lowering 侧对其语义支持非常有限（锚点类型选择还会显式跳过带 scalingFactor 的类型）。
- **对 view-like memref ops 的依赖更“脆”**：
  - `lower-linalg-to-vir` 引入 `memref.subview/transpose/expand_shape` 后，E2E pipeline 需要 `--expand-strided-metadata` 才能顺利到 LLVM；相比之下，上游 `vector.transfer_*` 的路径通常更直接。

## 6. 改进建议（可落地路线）

### 路线 A（推荐）：在 VIR 内表达 elementwise，并在 VIRToVector 中完整 lowering VIR

- 让 `lower-linalg-to-vir` 输出尽量“纯 vir.*”：
  - elementwise 从 “重建 `arith.*`” 改为 “重建对应 `vir.*`”
  - 同时扩展 `VIROps.td` 增加必要算子集
- `lower-vir-to-vector` 只需要支持 `vir.*`（更可控、IR 更统一）

优点：IR 边界清晰；后续可按 VIR 语义统一优化/合法化。  
缺点：需要一次性扩展 VIR op 集合与 lowering 覆盖。

### 路线 B：让 VIRToVector 也能识别并 lowering `arith.*`（当 operands/results 为 `!vir.vec`）

- 在 `lowerBlock()` 的 TypeSwitch 中增加 `arith.addf/addi/...` 等：
  - vector 模式映射到 `vector.*`（或直接保留 `arith.*` 但要确保 operands/results 类型已是 `vector<...>`）
  - tail 模式映射到标量 `arith.*`
- 同时修正 `vir.load` 空 indices 的问题（至少保证 indices 非空）

优点：改动集中在 VIRToVector；短期打通端到端更快。  
缺点：region 内混合 dialect 的语义边界更复杂，长期维护成本更高。

### 路线 C：调整 `vir.load` 语义为“整块加载/存储”，并重写 VIRToVector 的 lowering 策略

- 让 `vir.load %mem[]` 明确表示 “load whole shaped memref into vir.vec”
- VIRToVector 采用 `vector.transfer_read/write` 或 reshape/flatten 的策略来做块向量化

优点：贴近 LinalgToVIR 当前输出形态。  
缺点：lowering 更复杂，且需要更明确的 shape/layout 约束。

## 7. 复现与验证建议（命令）

### 7.1 已有可运行示例（手写 VIR）

- 参考：`examples/VIRDialect/vir-basic.mlir`、`examples/VIRDialect/vir-arith.mlir`
- 本机（本仓库）可复现命令（使用两步构建产物）：
  - `buddy-opt`：`build/bin/buddy-opt`
  - `mlir-runner`：`llvm/build/bin/mlir-runner`
  - 运行时依赖：`llvm/build/lib/libmlir_runner_utils.so`、`llvm/build/lib/libmlir_c_runner_utils.so`

```bash
# vir-basic：验证 vir.constant / vir.broadcast / vir.store + set_vl lowering
build/bin/buddy-opt examples/VIRDialect/vir-basic.mlir \
  -lower-vir-to-vector="vector-width=4" -cse \
  -convert-vector-to-scf -lower-affine -convert-scf-to-cf -convert-cf-to-llvm \
  -convert-vector-to-llvm -finalize-memref-to-llvm -convert-arith-to-llvm \
  -convert-func-to-llvm -reconcile-unrealized-casts \
| llvm/build/bin/mlir-runner -O0 -e main -entry-point-result=void \
  -shared-libs=llvm/build/lib/libmlir_runner_utils.so,llvm/build/lib/libmlir_c_runner_utils.so

# vir-arith：验证 vir.load / vir.fma / vir.store 的 lowering
build/bin/buddy-opt examples/VIRDialect/vir-arith.mlir \
  -lower-vir-to-vector="vector-width=4" -cse \
  -convert-vector-to-scf -lower-affine -convert-scf-to-cf -convert-cf-to-llvm \
  -convert-vector-to-llvm -finalize-memref-to-llvm -convert-arith-to-llvm \
  -convert-func-to-llvm -reconcile-unrealized-casts \
| llvm/build/bin/mlir-runner -O0 -e main -entry-point-result=void \
  -shared-libs=llvm/build/lib/libmlir_runner_utils.so,llvm/build/lib/libmlir_c_runner_utils.so
```

> 说明：本机环境下 `llvm/build/lib/libmlir_c_runner_utils.so` 需要单独构建（例如 `ninja -C llvm/build mlir_c_runner_utils`），否则 `printMemref*` 等符号可能不可用。

### 7.2 建议新增的端到端回归（待实现）

- 已实现一个最小端到端回归（`linalg` → `vir` → `vector/llvm` → `mlir-runner`）：
  - 新增：`tests/Conversion/linalg-to-vir-to-vector.mlir`
  - 覆盖：`linalg.generic`（1D、动态长度）→ `lower-linalg-to-vir` → `lower-vir-to-vector` → LLVM 执行
- 追加了两个同 pipeline 的端到端用例（仍限定在 1D 形态）：
  - `tests/Conversion/linalg-to-vir-to-vector-1d-i32.mlir`：覆盖 `arith.addi`（整数向量）
  - `tests/Conversion/linalg-to-vir-to-vector-scalar-broadcast-f32.mlir`：覆盖标量常量在 linalg body 内参与计算（需要 `vir.broadcast`/广播路径）
- 新增一个 `linalg.matmul` 端到端用例（2D 输出、沿 N 维向量化）：
  - `tests/Conversion/linalg-matmul-to-vir-to-vector-f32.mlir`
- 扩展 `linalg.matmul` 回归面：
  - `tests/Conversion/linalg-matmul-to-vir-to-vector-tail-f32.mlir`：N=10，验证 vector-width=4 下 tail loop 功能正确
  - `tests/Conversion/linalg-matmul-to-vir-to-vector-accumulate-f32.mlir`：C 预置为 1.0，验证累加语义（acc = load(C) 再做 fma）
- 扩展 `linalg.generic` 回归面（覆盖更多算术链与类型）：
  - `tests/Conversion/linalg-generic-to-vir-to-vector-arith-chain-f32.mlir`：覆盖 addf/mulf/subf/divf/negf
  - `tests/Conversion/linalg-generic-to-vir-to-vector-arith-chain-i32.mlir`：覆盖 addi/muli/subi
  - `tests/Conversion/linalg-generic-to-vir-to-vector-cmp-select-f32.mlir`：覆盖 cmpf +（向量）select（relu），并验证 tail loop
  - `tests/Conversion/linalg-generic-to-vir-to-vector-minmax-f32.mlir`：覆盖 maximumf/minimumf（clamp）
  - `tests/Conversion/linalg-generic-to-vir-to-vector-bitwise-shift-i32.mlir`：覆盖 andi/ori/xori + shli/shrui

该用例的 RUN pipeline 关键点：

- 需要在 LLVM lowering 前加入 `--expand-strided-metadata`，以便后续 `--finalize-memref-to-llvm` 处理 `memref.subview/transpose` 等 view ops（这些 op 来自 `lower-linalg-to-vir` 的 memref 对齐变换）。

后续建议（扩展回归面）：

- 在 `tests/Conversion/linalg-to-vir.mlir` 中挑选更多形态（broadcast stride0、permutation 等），增加对应端到端执行用例（或拆分为多个 `*-to-vector.mlir` 文件），逐步覆盖 `LinalgToVIR` 的已支持路径与已知限制。
- （2026-03-22 更新）2D `linalg.generic` 已解锁：通过补齐多维 `!vir.vec<...x?xT>` 的 lowering 语义（对 leading static dims 生成外层循环，并在 `vir.load/store` 空 indices 时使用 leading IVs + VL IV），新增并跑通 `tests/Conversion/linalg-to-vir-to-vector-2d-f32.mlir`。
- `linalg.matmul` 当前通过专用 lowering 绕开了 `!vir.vec<4x?xf32>`（只生成 `!vir.vec<?xf32>` 并在 `vir.set_vl` region 内显式生成 M/K 方向的 `affine.for`），因此可先功能性支持 matmul，再逐步补齐通用多维 `vir.vec` 语义。
- （2026-03-22 更新）Triton-RISCV 下沉得到的 linalg 级 matmul kernel 已能端到端跑通：`experiments/matmul_ir/2026-03-22/linalg_bufferized_no_vec_no_loops.mlir`（已补了 `main` 包装，M=32/N=64/K=16，A/B 全 1.0，输出首行应全为 16.0）。本机复现命令：

```bash
build/bin/buddy-opt experiments/matmul_ir/2026-03-22/linalg_bufferized_no_vec_no_loops.mlir \
  -lower-linalg-to-vir -lower-vir-to-vector="vector-width=4" -cse \
  -convert-vector-to-scf -expand-strided-metadata -lower-affine \
  -convert-scf-to-cf -convert-cf-to-llvm -convert-vector-to-llvm \
  -finalize-memref-to-llvm -convert-arith-to-llvm -convert-func-to-llvm \
  -reconcile-unrealized-casts \
| llvm/build/bin/mlir-runner -O0 -e main -entry-point-result=i32 \
  -shared-libs=llvm/build/lib/libmlir_runner_utils.so,llvm/build/lib/libmlir_c_runner_utils.so
```

## 8. Changelog（所有 VIR 相关工作在此追加）

- 2026-03-21 | 初版调研：梳理 VIR 方言/Pass 现状，识别端到端三大 P0 阻断（arith.* lowering、vir.load 空 indices、!vir.vec 全静态语法冲突风险），并给出三条改进路线建议。
- 2026-03-21 | 端到端打通（最小用例）与回归落地：增强 `lower-vir-to-vector` 以支持 `lower-linalg-to-vir` 产物（`arith.*`、`memref.*` view ops、`vir.load/store` 空 indices），新增 `tests/Conversion/linalg-to-vir-to-vector.mlir` 并用 `mlir-runner` 执行验证；补齐本机运行所需的 `libmlir_c_runner_utils` 构建说明。
- 2026-03-21 | 扩展端到端回归集合：新增 `tests/Conversion/linalg-to-vir-to-vector-1d-i32.mlir` 与 `tests/Conversion/linalg-to-vir-to-vector-scalar-broadcast-f32.mlir`；补充一个 2D 失败复现到 `tests/Conversion/Inputs/linalg-to-vir-to-vector-2d-f32.mlir` 作为后续多维支持的目标用例。
- 2026-03-22 | 支持 `linalg.matmul` 端到端：在 `lower-linalg-to-vir` 增加 `linalg.matmul` 专用 lowering（生成 `vir.set_vl` + `affine.for` + `vir.load/broadcast/fma/store` 的结构，只产出 1D `!vir.vec<?xf32>`），并新增 `tests/Conversion/linalg-matmul-to-vir-to-vector-f32.mlir` 用 `mlir-runner` 验证功能正确。
- 2026-03-22 | 扩展端到端回归覆盖：新增 matmul tail/accumulate 用例（`tests/Conversion/linalg-matmul-to-vir-to-vector-tail-f32.mlir`、`tests/Conversion/linalg-matmul-to-vir-to-vector-accumulate-f32.mlir`），以及 `linalg.generic` 的更复杂算术链与 i32 覆盖（`tests/Conversion/linalg-generic-to-vir-to-vector-arith-chain-f32.mlir`、`tests/Conversion/linalg-generic-to-vir-to-vector-arith-chain-i32.mlir`），均通过 `mlir-runner` 验证。
- 2026-03-22 | 补齐多维 `!vir.vec` lowering 语义：`lower-vir-to-vector` 支持对 `!vir.vec<k x ? x T>` 的 leading static dims 生成外层循环，并让 `vir.load/store` 的空 indices 使用这些 leading IVs；`lower-linalg-to-vir` 对输出 `vir.store` 改用空 indices 以触发该语义。新增并跑通 2D 端到端用例 `tests/Conversion/linalg-to-vir-to-vector-2d-f32.mlir`。
- 2026-03-22 | 扩展 `arith.*` 端到端覆盖与补齐 select 语义：`lower-vir-to-vector` 新增对 cmp/select、min/max、位运算/移位、div/rem、常见 cast/convert 的直通 lowering；为规避本仓库 MLIR 版本对（向量）`arith.select` 的类型约束，引入 `vir.select` 并在 `lower-linalg-to-vir` 中对 `arith.select` 做专门转换，随后在 `lower-vir-to-vector` 中将其 lowering 为（向量路径）`llvm.select` /（tail 标量路径）`arith.select`。新增并跑通 3 个端到端回归：`tests/Conversion/linalg-generic-to-vir-to-vector-cmp-select-f32.mlir`、`tests/Conversion/linalg-generic-to-vir-to-vector-minmax-f32.mlir`、`tests/Conversion/linalg-generic-to-vir-to-vector-bitwise-shift-i32.mlir`。
- 2026-03-22 | 打通 Triton kernel 级示例端到端：修复 `lower-linalg-to-vir` 在 `linalg.fill`/标量 yield 场景下的 `vir.store` 类型不匹配（yield 值为 scalar 时自动 `vir.broadcast` 到输出向量类型），并补充 `experiments/matmul_ir/2026-03-22/linalg_bufferized_no_vec_no_loops.mlir` 的 `main` 包装；使用 `-lower-linalg-to-vir -lower-vir-to-vector` 并注意 `--expand-strided-metadata` 需放在 `--lower-affine` 之前，已可用 `mlir-runner` 成功执行并打印首行全 16.0。
- 2026-03-22 | 新增三组实验样例可运行性分析：`experiments/vecadd/linalg_bufferized_no_vec_no_loops.mlir` 可直接走 `-lower-linalg-to-vir -lower-vir-to-vector` 跑通；`experiments/softmax/...` 与 `experiments/layernorm/...` 由于当前 VIR 路径仍不覆盖 reduction / `linalg.index` / `math.*` / 部分 cast 组合，直接链路不稳定。已验证“可运行修复方案”是先 `--convert-linalg-to-loops`，再串联 `-lower-linalg-to-vir -lower-vir-to-vector`（两者作为 no-op 兼容经过），并加 `--convert-math-to-llvm`；三者均可由 `mlir-runner` 成功返回 0。
- 2026-03-22 | 稳定性修复：在 `LinalgGenericToVIRPattern` 增加前置 guard（拒绝 reduction iterators、rank-0 output、`linalg.index`）以避免不支持形态发生“部分改写后崩溃”的路径，问题形态改为早期 `matchFailure`。

## 9. 实验样例状态（2026-03-22）

- `experiments/vecadd/linalg_bufferized_no_vec_no_loops.mlir`
  - 直接链路：✅ 可运行（`-lower-linalg-to-vir -lower-vir-to-vector`）
- `experiments/softmax/linalg_bufferized_no_vec_no_loops.mlir`
  - 直接链路：❌ 当前 VIR 通路未覆盖 `linalg.reduce` + `math.exp`
  - 修复后链路：✅ 可运行（先 `--convert-linalg-to-loops`）
- `experiments/layernorm/linalg_bufferized_no_vec_no_loops.mlir`
  - 直接链路：❌ 当前 VIR 通路未覆盖 `linalg.index`/reduction/部分 `extf` 组合
  - 修复后链路：✅ 可运行（先 `--convert-linalg-to-loops`）

统一可运行命令（适用于上述 3 个 `_main.mlir`）：

```bash
build/bin/buddy-opt <file>.mlir \
  --convert-linalg-to-loops \
  -lower-linalg-to-vir -lower-vir-to-vector="vector-width=4" -cse \
  --convert-vector-to-scf --expand-strided-metadata --lower-affine \
  --convert-math-to-llvm --convert-scf-to-cf --convert-cf-to-llvm \
  --convert-vector-to-llvm --finalize-memref-to-llvm \
  --convert-arith-to-llvm --convert-func-to-llvm \
  --reconcile-unrealized-casts \
| llvm/build/bin/mlir-runner -O0 -e main -entry-point-result=i32 \
  -shared-libs=llvm/build/lib/libmlir_runner_utils.so,llvm/build/lib/libmlir_c_runner_utils.so
```

## 10. v2 迁移与本轮更新（2026-03-23）

### 10.1 记录迁移

- 从本轮起，VIR 相关调研与实现记录统一写入 `vir-report-v2.md`。
- `vir-report.md` 历史内容已迁移为本文件初始基线，后续以本文件为准持续更新。

### 10.2 `linalg.reduce`（Softmax MVP）当前实现

- 在 `lower-linalg-to-vir` 新增了 `LinalgReduceToVIRPattern`，先打通 Softmax 所需最小子集：
  - 形态：单输入 + 单输出、`dimensions=[0]`、输入 rank-1 `memref<*xf32>`、输出 rank-0 `memref<f32>`
  - combiner：`arith.addf` 或 `arith.maxnumf`
  - lowering：直接改写为标量 `scf.for` 归约（`memref.load` + `scf.iter_args` + `memref.store`），不新增 `vir.reduce` op
- 新增了 `LinalgGenericToVIRPattern` 的前置可支持性检查，避免不支持 op（如 `math.exp`/`linalg.index`）发生“部分改写后崩溃”。

### 10.3 回归与验证

- 新增 conversion 回归：
  - `tests/Conversion/linalg-reduce-to-vir-scalar-addf-f32.mlir`
  - `tests/Conversion/linalg-reduce-to-vir-scalar-maxnumf-f32.mlir`
  - 两者均通过 `buddy-opt -lower-linalg-to-vir | FileCheck`
- 实验文件验证结论：
  - `experiments/vecadd/linalg_bufferized_no_vec_no_loops.mlir`：可运行
  - `experiments/softmax/linalg_bufferized_no_vec_no_loops.mlir`：可运行（使用统一可运行 pipeline）
  - `experiments/layernorm/linalg_bufferized_no_vec_no_loops.mlir`：可运行（使用统一可运行 pipeline）
- 统一可运行 pipeline（3 个实验均已实测返回 0）：

```bash
build/bin/buddy-opt <file>.mlir \
  --convert-linalg-to-loops \
  -lower-linalg-to-vir -lower-vir-to-vector="vector-width=4" -cse \
  --convert-vector-to-scf --expand-strided-metadata --lower-affine \
  --convert-math-to-llvm --convert-scf-to-cf --convert-cf-to-llvm \
  --convert-vector-to-llvm --finalize-memref-to-llvm \
  --convert-arith-to-llvm --convert-func-to-llvm \
  --reconcile-unrealized-casts \
| llvm/build/bin/mlir-runner -O0 -e main -entry-point-result=i32 \
  -shared-libs=llvm/build/lib/libmlir_runner_utils.so,llvm/build/lib/libmlir_c_runner_utils.so
```

### 10.4 下一步（聚焦 Softmax 真·VIR 链路）

- 当前 Softmax 仍有 `math.exp` 所在 `linalg.generic` 未走 VIR（MVP 阶段由 `--convert-linalg-to-loops` 吃掉）。
- 下一步建议优先补齐：
  - `math.exp`（至少 f32）在 VIR 路径中的表达与 lowering
  - 之后再把 softmax pipeline 中的 `--convert-linalg-to-loops` 去掉，实现完整 `linalg -> vir -> vector/llvm -> runner` 闭环。

### 10.5 继续推进：Softmax 真·VIR 链路（2026-03-23）

- 已补齐 `math.exp` 在 `linalg.generic` 的 VIR 路径支持：
  - `lower-linalg-to-vir` 的 generic preflight 现在允许 `math.exp`。
  - `lower-vir-to-vector` 新增 `math.exp` 降低（动态向量类型映射到 `vector<...>`/标量后创建 `math.exp`）。
- 新增端到端回归：
  - `tests/Conversion/linalg-generic-to-vir-to-vector-math-exp-f32.mlir`
  - 覆盖 `linalg.generic(math.exp)` -> `vir` -> `vector/llvm` -> `mlir-runner`
  - pipeline 中加入 `--convert-math-to-llvm`，用例已通过。
- Softmax 现状更新：
  - `experiments/softmax/linalg_bufferized_no_vec_no_loops.mlir` 现已可在**不加 `--convert-linalg-to-loops`** 的情况下跑通（保留 `--convert-math-to-llvm`）。
  - 这意味着 softmax 的 `linalg.reduce` + `math.exp` 主链路已进入 VIR 路径。

### 10.6 继续推进：i1 掩码路径与 LayerNorm 现状（2026-03-23）

- 补齐了同一 `vir.set_vl` region 内“混合元素类型” lowering 语义：
  - `vir.load` / `vir.constant` / `vir.broadcast` 不再统一使用单一 `targetVectorType`，而是按各自 `!vir.vec<...xT>` 的元素类型派生具体 `vector<...xT>`。
  - 解决了 `i1` 掩码与 `f32` 数据混用时的类型错配（此前会出现从 `memref<f32>` 读到 `vector<...xi1>` 的错误路径）。
- 新增端到端回归：
  - `tests/Conversion/linalg-to-vir-to-vector-mask-select-f32.mlir`
  - 覆盖 `linalg.generic(cmpi -> memref<...xi1>)` + `linalg.generic(select)` 的掩码路径，已通过 `mlir-runner`。
- LayerNorm 现状：
  - `experiments/layernorm/linalg_bufferized_no_vec_no_loops.mlir` 在“不加 `--convert-linalg-to-loops`”链路下仍未完全打通；主要剩余阻断是 `linalg.index` 相关 generic 未进入 VIR 路径（输出中残留 `linalg.generic/linalg.index`）。
  - 使用统一 fallback pipeline（含 `--convert-linalg-to-loops`）可稳定运行。

### 10.7 继续推进：`linalg.index`/cast generic fallback 打通（2026-03-23）

- 在 `lower-linalg-to-vir` 的 `LinalgGenericToVIRPattern` 前置检查中，修复了 cast 语义识别路径：
  - 对 `isScalarCastOp` 命中的 body op 直接 `continue`，避免被后续“unsupported generic inner op”误判拦截。
- 新增并验证 index fallback 回归：
  - `tests/Conversion/linalg-index-generic-to-scf-fallback.mlir`
  - `buddy-opt -lower-linalg-to-vir | FileCheck` 通过。
- 结合已有的 `lowerIndexOnlyGenericToScalarLoop` / `lowerSimpleCastGenericToScalarLoop`，当前三组实验在**不加 `--convert-linalg-to-loops`** 的 direct VIR 链路均可运行返回 0：
  - `experiments/vecadd/linalg_bufferized_no_vec_no_loops.mlir`
  - `experiments/softmax/linalg_bufferized_no_vec_no_loops.mlir`
  - `experiments/layernorm/linalg_bufferized_no_vec_no_loops.mlir`
- 验证命令（统一）：

```bash
build/bin/buddy-opt <file>.mlir \
  -lower-linalg-to-vir -lower-vir-to-vector="vector-width=4" -cse \
  --convert-vector-to-scf --expand-strided-metadata --lower-affine \
  --convert-math-to-llvm --convert-scf-to-cf --convert-cf-to-llvm \
  --convert-vector-to-llvm --finalize-memref-to-llvm \
  --convert-arith-to-llvm --convert-func-to-llvm \
  --reconcile-unrealized-casts \
| llvm/build/bin/mlir-runner -O0 -e main -entry-point-result=i32 \
  -shared-libs=llvm/build/lib/libmlir_runner_utils.so,llvm/build/lib/libmlir_c_runner_utils.so
```

### 10.8 继续推进：fp16/fp32 cast 语义现状与回归加固（2026-03-23）

- 对 `linalg.generic` 中 `arith.extf/truncf` 做了 direct VIR 路径尝试，结论是当前 MLIR 约束下仍不成立：
  - 失败形态：`arith.extf/truncf` 不能直接作用在 `!vir.vec<...>`（报 cast incompatible）。
  - 因此 `extf/truncf` 仍需走现有 `lowerSimpleCastGenericToScalarLoop` fallback（`linalg.generic` -> `scf.for` 标量循环）保证功能正确。
- 为防回归，新增两条 conversion 回归（均已通过）：
  - `tests/Conversion/linalg-generic-cast-to-scf-fallback-extf-f16-f32.mlir`
  - `tests/Conversion/linalg-generic-cast-to-scf-fallback-truncf-f32-f16.mlir`
  - 覆盖 `f16->f32` 与 `f32->f16` 的 cast generic 在 `-lower-linalg-to-vir` 下稳定走 fallback。
- 兼容性复验：
  - `experiments/vecadd/linalg_bufferized_no_vec_no_loops.mlir`：direct VIR 链路返回 0
  - `experiments/softmax/linalg_bufferized_no_vec_no_loops.mlir`：direct VIR 链路返回 0
  - `experiments/layernorm/linalg_bufferized_no_vec_no_loops.mlir`：direct VIR 链路返回 0

## 11. Changelog（v2 续写）

- 2026-03-23 | 报告迁移：从 `vir-report.md` 迁移到 `vir-report-v2.md`，后续仅维护 v2。
- 2026-03-23 | `linalg.reduce` MVP：在 `lower-linalg-to-vir` 增加 `LinalgReduceToVIRPattern`，支持 1D f32 + rank-0 输出 + `addf/maxnumf`，lower 到标量 `scf.for` 归约。
- 2026-03-23 | 稳定性增强：`LinalgGenericToVIRPattern` 增加前置可支持性检查，避免不支持 body op 的部分改写导致崩溃。
- 2026-03-23 | 回归新增：`tests/Conversion/linalg-reduce-to-vir-scalar-addf-f32.mlir`、`tests/Conversion/linalg-reduce-to-vir-scalar-maxnumf-f32.mlir`。
- 2026-03-23 | 实验验证：`vecadd/softmax/layernorm` 三个 `_main.mlir` 通过统一 pipeline（含 `--convert-linalg-to-loops`）均可由 `mlir-runner` 返回 0。
- 2026-03-23 | Softmax 继续打通：支持 `math.exp` 经由 `linalg.generic -> vir -> vector` 降低，新增 `tests/Conversion/linalg-generic-to-vir-to-vector-math-exp-f32.mlir` 并通过；`experiments/softmax/linalg_bufferized_no_vec_no_loops.mlir` 在不使用 `--convert-linalg-to-loops` 的链路下（含 `--convert-math-to-llvm`）可成功运行。
- 2026-03-23 | 掩码类型路径修复：`lower-vir-to-vector` 对 `vir.load/constant/broadcast` 改为按各 `!vir.vec` 结果类型派生 vector 类型，修复 `i1` mask 与 `f32` 混合 lowering 的类型错配；新增并跑通 `tests/Conversion/linalg-to-vir-to-vector-mask-select-f32.mlir`。
- 2026-03-23 | LayerNorm 直接 VIR 链路状态更新：当前主要剩余阻断为 `linalg.index` 相关 generic 未降低，仍建议使用 `--convert-linalg-to-loops` 作为过渡方案。
- 2026-03-23 | generic fallback 修复：`LinalgGenericToVIRPattern` 对 cast body op 的前置检查改为“识别后直接放行至 fallback”，避免误判为 unsupported；`tests/Conversion/linalg-index-generic-to-scf-fallback.mlir` 通过。
- 2026-03-23 | direct VIR 链路状态刷新：`vecadd/softmax/layernorm` 三个 `linalg_bufferized_no_vec_no_loops.mlir` 在不加 `--convert-linalg-to-loops` 的统一 pipeline 下均可由 `mlir-runner` 返回 0。
- 2026-03-23 | fp16/fp32 cast 现状确认：`arith.extf/truncf` 仍不能直接在 `!vir.vec` 上建模，继续采用 cast-generic 的 `scf.for` fallback；新增 `tests/Conversion/linalg-generic-cast-to-scf-fallback-extf-f16-f32.mlir` 与 `tests/Conversion/linalg-generic-cast-to-scf-fallback-truncf-f32-f16.mlir` 作为稳定性回归。
