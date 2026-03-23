# VIR 支持度总结（基于 `vir-report.md`）

## 1. 阶段化支持结论

### 阶段一：`matmul` 之前（基础 VIR 通路）

支持范围：
- `linalg.generic` 的一部分 elementwise 形态可转到 VIR。
- `vir.set_vl / vir.load / vir.store / vir.constant / vir.broadcast / vir.fma` 主干可用。
- `lower-linalg-to-vir -> lower-vir-to-vector -> llvm` 最小链路可跑。

主要限制：
- reduction 不支持。
- `linalg.index` 不支持。
- `vir.set_vl` 区域内混合 dialect 的覆盖有限（后续逐步补齐）。
- `!vir.vec` 全静态形态与 parse/print 约束仍有一致性风险。

### 阶段二：跑通 `matmul` 之后

支持范围提升：
- `linalg.matmul` 端到端可运行（含 tail、accumulate 回归）。
- 2D 计算通过专用 lowering 进入 VIR 通路。

主要做法：
- 在 `lower-linalg-to-vir` 增加 `matmul` 专用 pattern。
- 在 `vir.set_vl` 内显式生成 `affine.for`（M/K 方向），沿 N 维向量化。
- 优先用 1D `!vir.vec<?xT>` 打通功能链路，再逐步补通用多维语义。

### 阶段三：`softmax` 推进阶段（reduce/exp）

当前状态：
- 稳定 fallback：`--convert-linalg-to-loops` 后可稳定运行 softmax。
- 新进展：`linalg.reduce + math.exp` 已进入 VIR 主链路；softmax 在不加 `--convert-linalg-to-loops` 时可运行（仍需 `--convert-math-to-llvm`）。

剩余边界：
- `linalg.reduce` 当前是 MVP 子集，不是通用 reduction 框架。
- `linalg.index` 相关 generic 仍是 LayerNorm 等场景的主要阻断点。

---

## 2. 函数级关键改动（文件 + 函数）

### 2.1 `matmul` 关键改动

- 文件：`midend/lib/Conversion/LinalgToVIR/LinalgToVIRPass.cpp`
- 函数：`lowerMatmulToVIR`（约 `:592`）
- 作用：新增 `linalg.matmul` 专用 lowering。
- 关键逻辑：
  - 检查 A/B/C 为 rank-2 memref 且元素类型匹配。
  - 以 `N` 维作为 VL 创建 `vir.set_vl`。
  - 在 region 内构造 `affine.for(M)` + `affine.for(K)`。
  - `A[i,k]` 标量 load -> `vir.broadcast`；`B[k,:]` 向量 `vir.load`；累加用 `vir.fma`；最后 `vir.store` 到 `C[i,:]`。

- 文件：`midend/lib/Conversion/VIRToVector/VIRToVectorPass.cpp`
- 函数：`VIRSetVLLowering::lowerBlock`（约 `:311`）
- 作用：把 `vir.set_vl` region 内 op 递归 lower 到 vector/scalar 路径。
- 关键逻辑：
  - 支持 `affine.for` 递归 lowering。
  - `vir.load/store` 支持空 indices 语义（自动拼接 leading IV + VL IV）。

- 文件：`midend/lib/Conversion/VIRToVector/VIRToVectorPass.cpp`
- 函数：`matchAndRewrite(vir::SetVLOp ...)`（约 `:984`）
- 作用：生成主向量循环 + tail 标量循环，并支持 leading static dims 外层循环。

### 2.2 `softmax`（reduce/exp）关键改动

- 文件：`midend/lib/Conversion/LinalgToVIR/LinalgToVIRPass.cpp`
- 函数：`lowerReduceToScalarLoop`（约 `:292`）
- 作用：新增 `linalg.reduce` 的 MVP lowering。
- 当前支持边界：
  - 单输入单输出。
  - 输入 rank-1、输出 rank-0。
  - `f32`。
  - `dimensions=[0]`。
  - combiner 仅 `arith.addf` / `arith.maxnumf`。

- 文件：`midend/lib/Conversion/LinalgToVIR/LinalgToVIRPass.cpp`
- 函数：`isSupportedGenericBodyOp`（约 `:570`）
- 作用：将 `math::ExpOp` 纳入 generic body 支持集合。

- 文件：`midend/lib/Conversion/VIRToVector/VIRToVectorPass.cpp`
- 函数：`VIRSetVLLowering::lowerBlock`（约 `:961` 片段）
- 作用：新增 `math::ExpOp` lowering（向量/标量双路径）。

- 文件：`midend/lib/Conversion/LinalgToVIR/LinalgToVIRPass.cpp`
- 函数：`LinalgGenericToVIRPattern::matchAndRewrite`（约 `:867`）
- 作用：加 preflight guard，避免不支持 op 触发部分改写后崩溃。

---

## 3. 三个关键节点的一键命令

说明：以下命令默认在仓库根目录执行（当前目录即 `/home/zxl/ruyi/buddy-mlir`）。

### 3.1 阶段一样例：基础 `linalg.generic` 经 VIR 端到端

```bash
build/bin/buddy-opt tests/Conversion/linalg-to-vir-to-vector.mlir \
  -lower-linalg-to-vir -lower-vir-to-vector="vector-width=4" -cse \
  -convert-vector-to-scf -expand-strided-metadata -lower-affine \
  -convert-scf-to-cf -convert-cf-to-llvm -convert-vector-to-llvm \
  -finalize-memref-to-llvm -convert-arith-to-llvm -convert-func-to-llvm \
  -reconcile-unrealized-casts \
| llvm/build/bin/mlir-runner -O0 -e main -entry-point-result=i32 \
  -shared-libs=llvm/build/lib/libmlir_runner_utils.so,llvm/build/lib/libmlir_c_runner_utils.so
```

### 3.2 阶段二样例：`matmul` 端到端跑通

```bash
build/bin/buddy-opt tests/Conversion/linalg-matmul-to-vir-to-vector-f32.mlir \
  -lower-linalg-to-vir -lower-vir-to-vector="vector-width=4" -cse \
  -convert-vector-to-scf -expand-strided-metadata -lower-affine \
  -convert-scf-to-cf -convert-cf-to-llvm -convert-vector-to-llvm \
  -finalize-memref-to-llvm -convert-arith-to-llvm -convert-func-to-llvm \
  -reconcile-unrealized-casts \
| llvm/build/bin/mlir-runner -O0 -e main -entry-point-result=i32 \
  -shared-libs=llvm/build/lib/libmlir_runner_utils.so,llvm/build/lib/libmlir_c_runner_utils.so
```

### 3.3 阶段三样例：softmax 的两条链路

1) 稳定 fallback（先转 loops，再经过 VIR/vector，便于回归）

```bash
build/bin/buddy-opt experiments/softmax/linalg_bufferized_no_vec_no_loops.mlir \
  --convert-linalg-to-loops \
  -lower-linalg-to-vir -lower-vir-to-vector="vector-width=4" -cse \
  --convert-vector-to-scf --expand-strided-metadata --lower-affine \
  --convert-math-to-llvm --convert-scf-to-cf --convert-cf-to-llvm \
  --convert-vector-to-llvm --finalize-memref-to-llvm \
  --convert-arith-to-llvm --convert-func-to-llvm --reconcile-unrealized-casts \
| llvm/build/bin/mlir-runner -O0 -e main -entry-point-result=i32 \
  -shared-libs=llvm/build/lib/libmlir_runner_utils.so,llvm/build/lib/libmlir_c_runner_utils.so
```

2) 当前推进链路（不加 `--convert-linalg-to-loops`，由 VIR 直接承接 `reduce + exp`）

```bash
build/bin/buddy-opt experiments/softmax/linalg_bufferized_no_vec_no_loops.mlir \
  -lower-linalg-to-vir -lower-vir-to-vector="vector-width=4" -cse \
  --convert-vector-to-scf --expand-strided-metadata --lower-affine \
  --convert-math-to-llvm --convert-scf-to-cf --convert-cf-to-llvm \
  --convert-vector-to-llvm --finalize-memref-to-llvm \
  --convert-arith-to-llvm --convert-func-to-llvm --reconcile-unrealized-casts \
| llvm/build/bin/mlir-runner -O0 -e main -entry-point-result=i32 \
  -shared-libs=llvm/build/lib/libmlir_runner_utils.so,llvm/build/lib/libmlir_c_runner_utils.so
```

