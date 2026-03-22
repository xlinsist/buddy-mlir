// RUN: buddy-opt %s -lower-linalg-to-vir -lower-vir-to-vector="vector-width=4" -cse \
// RUN:   --convert-vector-to-scf --lower-affine --expand-strided-metadata --convert-scf-to-cf --convert-cf-to-llvm --convert-vector-to-llvm \
// RUN:   --finalize-memref-to-llvm --convert-arith-to-llvm --convert-func-to-llvm --reconcile-unrealized-casts \
// RUN: | mlir-runner -O0 -e main -entry-point-result=i32 \
// RUN:   -shared-libs=%mlir_runner_utils_dir/libmlir_runner_utils%shlibext,%mlir_runner_utils_dir/libmlir_c_runner_utils%shlibext \
// RUN: | FileCheck %s

func.func private @printMemrefF32(memref<*xf32>) attributes { llvm.emit_c_interface }

func.func @main() -> i32 {
  %c0 = arith.constant 0 : index
  %n = arith.constant 10 : index

  %A = memref.alloc() : memref<1x2xf32>
  %B = memref.alloc(%n) : memref<2x?xf32>
  %C = memref.alloc(%n) : memref<1x?xf32>

  // A = [1, 2]
  %a0 = arith.constant 1.0 : f32
  %a1 = arith.constant 2.0 : f32
  memref.store %a0, %A[%c0, %c0] : memref<1x2xf32>
  %c1 = arith.constant 1 : index
  memref.store %a1, %A[%c0, %c1] : memref<1x2xf32>

  // B[0, j] = j
  // B[1, j] = 100 + j
  affine.for %j = 0 to 10 {
    %jj = arith.index_cast %j : index to i64
    %b0 = arith.sitofp %jj : i64 to f32
    %hund = arith.constant 100 : i64
    %v1 = arith.addi %hund, %jj : i64
    %b1 = arith.sitofp %v1 : i64 to f32
    memref.store %b0, %B[%c0, %j] : memref<2x?xf32>
    memref.store %b1, %B[%c1, %j] : memref<2x?xf32>
  }

  // Zero-initialize C.
  affine.for %j = 0 to 10 {
    %z = arith.constant 0.0 : f32
    memref.store %z, %C[%c0, %j] : memref<1x?xf32>
  }

  linalg.matmul ins(%A, %B : memref<1x2xf32>, memref<2x?xf32>)
      outs(%C : memref<1x?xf32>)

  %printed = memref.cast %C : memref<1x?xf32> to memref<*xf32>
  call @printMemrefF32(%printed) : (memref<*xf32>) -> ()

  // Expected: C[0,j] = 1*j + 2*(100+j) = 200 + 3*j
  // CHECK: {{Unranked Memref base@ = 0x[0-9A-Fa-f]{1,} rank = 2 offset = 0 sizes = \[1, 10\] strides = \[10, 1\] data =}}
  // CHECK{LITERAL}: [[200, 203, 206, 209, 212, 215, 218, 221, 224, 227]]

  %ret = arith.constant 0 : i32
  return %ret : i32
}

