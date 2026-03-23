## 1. 阶段化支持结论

### 阶段一：刚接手任务时的情况
- 刚接手时情况：VIR 主链路已具备 `vir.set_vl/load/store/broadcast/fma` 与基础 `lower-vir-to-vector`，但 `linalg -> vir -> vector/llvm` 仅在少量手写 VIR 示例可稳定运行。
- 主要限制：`vir.set_vl` 内混合 `arith.*` 覆盖不全、`vir.load/store` 空 indices 语义未标准化、`!vir.vec` 全静态形态存在 parse/print 与测试预期冲突风险。
- 技术边界：`linalg.generic` 仅覆盖有限 elementwise 子集，reduction/`linalg.index`/部分 cast 与 `math.*` 路径存在阻断。

### 阶段二：已完成的情况
- 已完成情况：截至 2026-03-23（UTC），`lower-linalg-to-vir` 与 `lower-vir-to-vector` 的关键阻断已阶段性打通，`vecadd/softmax/layernorm` 三个实验 `_main.mlir` 在 direct VIR 链路均可返回 0。
- 主要做法/验证结果：
  - 补齐 `lower-vir-to-vector` 对常见 `arith.*`、`cmp/select`、min/max、位运算/移位、`math.exp`、视图类 `memref.*` 的 lowering。
  - `linalg.reduce` 增加 MVP（1D f32、rank-0 输出、`addf/maxnumf`），以标量 `scf.for` fallback 保证语义正确。
  - 修复混合元素类型（如 `i1` mask + `f32` 数据）在同一 `vir.set_vl` 的类型派生问题。
  - 新增并通过多组 conversion/E2E 回归（含 matmul、2D generic、mask-select、math.exp、cast fallback）。
- 已验证范围：`buddy-opt` 转换 + `mlir-runner` 执行链路可复现，关键回归在仓库 `tests/Conversion/` 已落地。

### 阶段三：正在做/后续计划
- 正在做/后续计划：继续从“可运行”走向“语义完备”，优先收敛 VIR 的类型/indices 约定与算子边界。
- 重点事项：
  - 明确并固化 `vir.load/store` 空 indices 语义（文档与实现一致）。
  - 处理 `!vir.vec` 全静态形态的 parse/print/测试一致性问题。
  - 评估 `extf/truncf` 在 `!vir.vec` 上的长期方案（当前仍需 `scf.for` fallback）。
- 剩余边界/风险：reduction 全量语义、`linalg.index` 的通用向量化表达、以及更广泛 `linalg` 形态（非 projected permutation、更复杂 mixed-type body）仍未完全覆盖。

## 2. 函数级关键改动（文件 + 函数）

- 文件：`midend/lib/Conversion/LinalgToVIR/LinalgToVIRPass.cpp`
- 函数：`LinalgReduceToVIRPattern::matchAndRewrite`
- 作用：新增 `linalg.reduce` 的 Softmax MVP 支持，先保证关键实验可执行。
- 关键逻辑：
  - 约束输入形态为单输入/单输出、`dimensions=[0]`、输入 rank-1 f32、输出 rank-0。
  - 识别 combiner 仅允许 `arith.addf` 或 `arith.maxnumf`。
  - 重写为标量 `scf.for + iter_args` 归约，再 `memref.store` 写回结果。
  - 不引入新 `vir.reduce`，以低风险 fallback 先打通主链路。

- 文件：`midend/lib/Conversion/LinalgToVIR/LinalgToVIRPass.cpp`
- 函数：`LinalgGenericToVIRPattern::matchAndRewrite`（含 preflight/fallback 分支）
- 作用：稳定 generic 转换入口，避免“不支持形态部分改写后崩溃”。
- 关键逻辑：
  - 前置拒绝 reduction iterators、rank-0 output、不支持的 body op。
  - 对 `linalg.index` 与 cast 类 body op 放行到标量 `scf.for` fallback。
  - 支持 `math.exp` 进入 VIR 路径，提升 softmax direct VIR 覆盖。
  - 维持 projected permutation 与最后一维 VL 约束，边界清晰。

- 文件：`midend/lib/Conversion/VIRToVector/VIRToVectorPass.cpp`
- 函数：`VIRToVectorLowering::lowerBlock`
- 作用：扩展 `vir.set_vl` region 内可 lowering 的混合算子覆盖。
- 关键逻辑：
  - 新增/补齐对 `arith.*`（算术、比较、select、min/max、位运算、移位、div/rem、常见 cast）的处理。
  - 支持 `math.exp` 向量/标量路径 lowering，并配合 `--convert-math-to-llvm`。
  - 未覆盖 op 保持 warning 路径，避免静默错误。

- 文件：`midend/lib/Conversion/VIRToVector/VIRToVectorPass.cpp`
- 函数：`VIRToVectorLowering::lowerVirLoadOp`、`lowerVirStoreOp`、`lowerVirBroadcastOp`、`lowerVirConstantOp`
- 作用：修复空 indices 与 mixed-type（`i1`/`f32`）场景的 lowering 语义。
- 关键逻辑：
  - 空 indices 时采用“leading 维默认 IV + 最后一维由 VL IV 推进”的约定。
  - 各 op 按各自 `!vir.vec<...xT>` 推导目标 `vector<...xT>`，不再共用单一向量类型。
  - 保障掩码 select 路径类型一致，消除 i1/f32 错配。

- 文件：`tests/Conversion/*.mlir`
- 函数：各测试文件 `func.func @main`
- 作用：建立“功能点 -> 回归样例”映射，保证后续迭代可回归。
- 关键逻辑：
  - `linalg-generic-to-vir-to-vector-math-exp-f32.mlir`：验证 `math.exp` direct VIR。
  - `linalg-to-vir-to-vector-mask-select-f32.mlir`：验证 i1 mask + select。
  - `linalg-reduce-to-vir-scalar-{addf,maxnumf}-f32.mlir`：验证 reduce MVP。
  - `linalg-generic-cast-to-scf-fallback-{extf,truncf}-*.mlir`：锁定 cast fallback 语义。

## 3. 三个关键节点的一键命令

### 节点一：接手时基线（手写 VIR 基础链路）【已实测】
```bash
build/bin/buddy-opt examples/VIRDialect/vir-basic.mlir \
  -lower-vir-to-vector="vector-width=4" -cse \
  -convert-vector-to-scf -lower-affine -convert-scf-to-cf -convert-cf-to-llvm \
  -convert-vector-to-llvm -finalize-memref-to-llvm -convert-arith-to-llvm \
  -convert-func-to-llvm -reconcile-unrealized-casts \
| llvm/build/bin/mlir-runner -O0 -e main -entry-point-result=void \
  -shared-libs=llvm/build/lib/libmlir_runner_utils.so,llvm/build/lib/libmlir_c_runner_utils.so
```

### 节点二：本周完成里程碑（direct VIR 统一实验链路）【已实测】
```bash
build/bin/buddy-opt experiments/softmax/linalg_bufferized_no_vec_no_loops.mlir \
  -lower-linalg-to-vir -lower-vir-to-vector="vector-width=4" -cse \
  --convert-vector-to-scf --expand-strided-metadata --lower-affine \
  --convert-math-to-llvm --convert-scf-to-cf --convert-cf-to-llvm \
  --convert-vector-to-llvm --finalize-memref-to-llvm \
  --convert-arith-to-llvm --convert-func-to-llvm \
  --reconcile-unrealized-casts \
| llvm/build/bin/mlir-runner -O0 -e main -entry-point-result=i32 \
  -shared-libs=llvm/build/lib/libmlir_runner_utils.so,llvm/build/lib/libmlir_c_runner_utils.so
```

### 节点三：后续边界验证（cast fallback 稳定性）【已实测】
```bash
build/bin/buddy-opt tests/Conversion/linalg-generic-cast-to-scf-fallback-extf-f16-f32.mlir \
  -lower-linalg-to-vir | build/bin/FileCheck \
  tests/Conversion/linalg-generic-cast-to-scf-fallback-extf-f16-f32.mlir
```
