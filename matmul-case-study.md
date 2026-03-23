# matmul-case-study

本文基于：
- 输入：`experiments/matmul/linalg_bufferized_no_vec_no_loops.mlir`
- pass 链路：`-lower-linalg-to-vir` -> `-lower-vir-to-vector="vector-width=4"` -> LLVM lowering
- 本次复现实验产物：
  - `/tmp/matmul_after_lower_linalg_to_vir.mlir`
  - `/tmp/matmul_after_lower_vir_to_vector.mlir`
  - `/tmp/matmul_final.ll`

## 1) 输入 IR 中的 matmul 是什么样

来自 `experiments/matmul/linalg_bufferized_no_vec_no_loops.mlir`：

```mlir
%alloc_16 = memref.alloc() {alignment = 64 : i64} : memref<32x64xf32>
memref.copy %alloc, %alloc_16 : memref<32x64xf32> to memref<32x64xf32>
linalg.matmul ins(%alloc_6, %alloc_11 : memref<32x16xf32>, memref<16x64xf32>) outs(%alloc_16 : memref<32x64xf32>)
linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]}
  ins(%arg18, %alloc_16 : memref<32x64xf32>, memref<32x64xf32>)
  outs(%arg18 : memref<32x64xf32>) {
^bb0(%in: f32, %in_17: f32, %out: f32):
  %62 = arith.addf %in, %in_17 : f32
  linalg.yield %62 : f32
}
```

语义：先算 `alloc_16 = A(32x16) * B(16x64)`，再和 `%arg18` 做一次 elementwise add 累加。

## 2) `-lower-linalg-to-vir` 后 IR

`linalg.matmul` 被替换为 `vir.set_vl` 包裹的 VIR+affine 结构（摘自 `/tmp/matmul_after_lower_linalg_to_vir.mlir`）：

```mlir
vir.set_vl %c64 : index {
  affine.for %arg19 = 0 to 32 {
    %62 = vir.load %alloc_16[%arg19, %c0] : memref<32x64xf32> -> !vir.vec<?xf32>
    %63 = affine.for %arg20 = 0 to 16 iter_args(%arg21 = %62) -> (!vir.vec<?xf32>) {
      %64 = memref.load %alloc_6[%arg19, %arg20] : memref<32x16xf32>
      %65 = vir.broadcast %64 : f32 -> !vir.vec<?xf32>
      %66 = vir.load %alloc_11[%arg20, %c0] : memref<16x64xf32> -> !vir.vec<?xf32>
      %67 = vir.fma %65, %66, %arg21 : !vir.vec<?xf32>
      affine.yield %67 : !vir.vec<?xf32>
    }
    vir.store %63, %alloc_16[%arg19, %c0] : !vir.vec<?xf32> -> memref<32x64xf32>
  }
  vector.yield
}
```

后面的 `linalg.generic` add 也被 lower 到另一个 `vir.set_vl %c64` 区域，实际形态是：

```mlir
vir.set_vl %c64 : index {
  %transpose = memref.transpose %alloc_16 (d0, d1) -> (d0, d1) : memref<32x64xf32> to memref<32x64xf32, strided<[64, 1]>>
  %transpose_17 = memref.transpose %arg18 (d0, d1) -> (d0, d1) : memref<32x64xf32> to memref<32x64xf32, strided<[64, 1]>>
  %62 = vir.load %transpose_17[] : memref<32x64xf32, strided<[64, 1]>> -> !vir.vec<32x64xf32>
  %63 = vir.load %transpose[] : memref<32x64xf32, strided<[64, 1]>> -> !vir.vec<32x64xf32>
  %64 = arith.addf %62, %63 : !vir.vec<32x64xf32>
  vir.store %64, %transpose_17[] : !vir.vec<32x64xf32> -> memref<32x64xf32, strided<[64, 1]>>
  vector.yield
}
```

可对应回 `linalg.generic` 的语义：
- `ins(%arg18, %alloc_16)` 对应两次 `vir.load`
- block 内 `arith.addf` 直接提升到 `!vir.vec<32x64xf32>` 上执行
- `outs(%arg18)` 对应 `vir.store` 回写

## 3) `-lower-vir-to-vector="vector-width=4"` 后 IR

VIR 动态向量被展开为“主向量循环(step=4) + tail 标量循环”（摘自 `/tmp/matmul_after_lower_vir_to_vector.mlir`）：

```mlir
affine.for %arg19 = #map(%c0_20) to #map(%61) step 4 {
  affine.for %arg20 = 0 to 32 {
    %67 = vector.load %alloc_18[%arg20, %66] : memref<32x64xf32>, vector<4xf32>
    %68 = affine.for %arg21 = 0 to 16 iter_args(%arg22 = %67) -> (vector<4xf32>) {
      %70 = memref.load %alloc_8[%arg20, %arg21] : memref<32x16xf32>
      %71 = vector.broadcast %70 : f32 to vector<4xf32>
      %73 = vector.load %alloc_13[%arg21, %72] : memref<16x64xf32>, vector<4xf32>
      %74 = vector.fma %71, %73, %arg22 : vector<4xf32>
      affine.yield %74 : vector<4xf32>
    }
    vector.store %68, %alloc_18[%arg20, %69] : memref<32x64xf32>, vector<4xf32>
  }
}

affine.for %arg19 = #map(%63) to #map(%c64) {
  affine.for %arg20 = 0 to 32 {
    %67 = memref.load %alloc_18[%arg20, %66] : memref<32x64xf32>
    %68 = affine.for %arg21 = 0 to 16 iter_args(%arg22 = %67) -> (f32) {
      %70 = memref.load %alloc_8[%arg20, %arg21] : memref<32x16xf32>
      %72 = memref.load %alloc_13[%arg21, %71] : memref<16x64xf32>
      %73 = arith.mulf %70, %72 : f32
      %74 = arith.addf %73, %arg22 : f32
      affine.yield %74 : f32
    }
    memref.store %68, %alloc_18[%arg20, %69] : memref<32x64xf32>
  }
}
```

这里 `%c64` 恰好可被 4 整除，所以 tail 循环存在但不执行有效迭代；结构仍会生成。

## 4) 两个 pass 对 op 的具体转换

### 4.1 `lower-linalg-to-vir`

核心实现：`midend/lib/Conversion/LinalgToVIR/LinalgToVIRPass.cpp`。

- `linalg.matmul` -> `vir.set_vl + affine.for(M) + affine.for(K)`
- `memref.load A[i,k]` -> 标量 `a`
- `a` -> `vir.broadcast`（扩成 `!vir.vec<?xf32>`）
- `B[k, 0:]` -> `vir.load`
- 三者累加更新 -> `vir.fma`
- 写回 `C[i, 0:]` -> `vir.store`
- 原 `linalg.matmul` 删除

此外，通用 elementwise `linalg.generic`（本例中的 add）被改写为：
- 输入 memref -> `vir.load`
- 内部标量/逐元素算子 -> 对应 VIR 向量值上的 `arith.*`
- `linalg.yield` -> `vir.store`

### 4.2 `lower-vir-to-vector="vector-width=4"`

核心实现：`midend/lib/Conversion/VIRToVector/VIRToVectorPass.cpp`。

- `vir.set_vl(vl)` ->
  - 主循环：`affine.for iv = 0 .. (vl - vl%4) step 4`
  - tail 循环：`affine.for iv = (vl - vl%4) .. vl step 1`
- `vir.load` -> 主循环中 `vector.load`；tail 中 `memref.load`
- `vir.store` -> 主循环中 `vector.store`；tail 中 `memref.store`
- `vir.broadcast` -> 主循环中 `vector.broadcast`；tail 退化为标量直通
- `vir.fma` -> 主循环中 `vector.fma`；tail 退化为 `arith.mulf + arith.addf`
- `affine.for`/`affine.yield` 在 region 内递归重建，保留归约迭代结构

## 5) 最终 LLVM IR 是什么样

`/tmp/matmul_final.ll` 中可以看到向量与标量两条路径并存：

- 向量路径使用 `<4 x float>` 和 `@llvm.fmuladd.v4f32`：

```llvm
%437 = phi <4 x float> [ %452, %439 ], [ %434, %429 ]
...
%451 = load <4 x float>, ptr %450, align 4
%452 = call <4 x float> @llvm.fmuladd.v4f32(<4 x float> %446, <4 x float> %451, <4 x float> %437)
...
store <4 x float> %437, ptr %458, align 4
```

- 标量 tail 路径使用 `fmul/fadd`：

```llvm
%490 = load float, ptr %489, align 4
%491 = fmul float %485, %490
%492 = fadd float %491, %478
```

这与 `lower-vir-to-vector` 的主循环/尾循环设计完全对应。

## 6) 一键复现命令

```bash
# 1) linalg -> vir
build/bin/buddy-opt experiments/matmul/linalg_bufferized_no_vec_no_loops.mlir \
  -lower-linalg-to-vir \
  > /tmp/matmul_after_lower_linalg_to_vir.mlir

# 2) vir -> vector(width=4)
build/bin/buddy-opt experiments/matmul/linalg_bufferized_no_vec_no_loops.mlir \
  -lower-linalg-to-vir -lower-vir-to-vector="vector-width=4" \
  > /tmp/matmul_after_lower_vir_to_vector.mlir

# 3) 全链路到 LLVM IR
build/bin/buddy-opt experiments/matmul/linalg_bufferized_no_vec_no_loops.mlir \
  -lower-linalg-to-vir -lower-vir-to-vector="vector-width=4" -cse \
  -convert-vector-to-scf -expand-strided-metadata -lower-affine \
  -convert-scf-to-cf -convert-cf-to-llvm -convert-vector-to-llvm \
  -finalize-memref-to-llvm -convert-arith-to-llvm -convert-func-to-llvm \
  -reconcile-unrealized-casts \
| llvm/build/bin/mlir-translate --mlir-to-llvmir \
  > /tmp/matmul_final.ll

# 4) 用 mlir-runner 直接执行（期望返回 0）
build/bin/buddy-opt experiments/matmul/linalg_bufferized_no_vec_no_loops.mlir \
  -lower-linalg-to-vir -lower-vir-to-vector="vector-width=4" -cse \
  -convert-vector-to-scf -expand-strided-metadata -lower-affine \
  -convert-scf-to-cf -convert-cf-to-llvm -convert-vector-to-llvm \
  -finalize-memref-to-llvm -convert-arith-to-llvm -convert-func-to-llvm \
  -reconcile-unrealized-casts \
| llvm/build/bin/mlir-runner -O0 -e main -entry-point-result=i32 \
  -shared-libs=llvm/build/lib/libmlir_runner_utils.so,llvm/build/lib/libmlir_c_runner_utils.so
```

快速检查：

```bash
rg -n "linalg\.matmul|vir\.set_vl" /tmp/matmul_after_lower_linalg_to_vir.mlir
rg -n "vir\." /tmp/matmul_after_lower_vir_to_vector.mlir
rg -n "vector\.fma|llvm\.fmuladd\.v4f32|fmul float|fadd float" /tmp/matmul_final.ll
```
