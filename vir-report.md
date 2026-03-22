# VIR 方言与相关 Pass 调研报告（持续维护）

更新时间：2026-03-21（UTC）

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

该用例的 RUN pipeline 关键点：

- 需要在 LLVM lowering 前加入 `--expand-strided-metadata`，以便后续 `--finalize-memref-to-llvm` 处理 `memref.subview/transpose` 等 view ops（这些 op 来自 `lower-linalg-to-vir` 的 memref 对齐变换）。

后续建议（扩展回归面）：

- 在 `tests/Conversion/linalg-to-vir.mlir` 中挑选更多形态（broadcast stride0、permutation 等），增加对应端到端执行用例（或拆分为多个 `*-to-vector.mlir` 文件），逐步覆盖 `LinalgToVIR` 的已支持路径与已知限制。
- 多维（例如 `memref<4x?xf32>`）的端到端目前无法作为“通过型回归”落地：`lower-linalg-to-vir` 会产出 `!vir.vec<4x?xf32>`，但当前 `lower-vir-to-vector` 只向量化最后一维且缺少对 leading dims 的迭代/展开。已将一个 2D 复现样例放到 `tests/Conversion/Inputs/linalg-to-vir-to-vector-2d-f32.mlir` 作为后续修复的目标用例。

## 8. Changelog（所有 VIR 相关工作在此追加）

- 2026-03-21 | 初版调研：梳理 VIR 方言/Pass 现状，识别端到端三大 P0 阻断（arith.* lowering、vir.load 空 indices、!vir.vec 全静态语法冲突风险），并给出三条改进路线建议。
- 2026-03-21 | 端到端打通（最小用例）与回归落地：增强 `lower-vir-to-vector` 以支持 `lower-linalg-to-vir` 产物（`arith.*`、`memref.*` view ops、`vir.load/store` 空 indices），新增 `tests/Conversion/linalg-to-vir-to-vector.mlir` 并用 `mlir-runner` 执行验证；补齐本机运行所需的 `libmlir_c_runner_utils` 构建说明。
- 2026-03-21 | 扩展端到端回归集合：新增 `tests/Conversion/linalg-to-vir-to-vector-1d-i32.mlir` 与 `tests/Conversion/linalg-to-vir-to-vector-scalar-broadcast-f32.mlir`；补充一个 2D 失败复现到 `tests/Conversion/Inputs/linalg-to-vir-to-vector-2d-f32.mlir` 作为后续多维支持的目标用例。
