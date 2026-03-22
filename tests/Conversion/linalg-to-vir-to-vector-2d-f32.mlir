// RUN: buddy-opt %s -lower-linalg-to-vir -lower-vir-to-vector="vector-width=4" -cse \
// RUN:   --convert-vector-to-scf --lower-affine --expand-strided-metadata --convert-scf-to-cf --convert-cf-to-llvm --convert-vector-to-llvm \
// RUN:   --finalize-memref-to-llvm --convert-arith-to-llvm --convert-func-to-llvm --reconcile-unrealized-casts \
// RUN: | mlir-runner -O0 -e main -entry-point-result=i32 \
// RUN:   -shared-libs=%mlir_runner_utils_dir/libmlir_runner_utils%shlibext,%mlir_runner_utils_dir/libmlir_c_runner_utils%shlibext \
// RUN: | FileCheck %s

func.func private @printMemrefF32(memref<*xf32>) attributes { llvm.emit_c_interface }

func.func @main() -> i32 {
  %n = arith.constant 8 : index

  %A = memref.alloc(%n) : memref<4x?xf32>
  %B = memref.alloc(%n) : memref<4x?xf32>
  %C = memref.alloc(%n) : memref<4x?xf32>

  affine.for %i = 0 to 4 {
    affine.for %j = 0 to 8 {
      %ii = arith.index_cast %i : index to i64
      %jj = arith.index_cast %j : index to i64
      %ten = arith.constant 10 : i64
      %base = arith.muli %ii, %ten : i64
      %v = arith.addi %base, %jj : i64
      %a = arith.sitofp %v : i64 to f32
      %two = arith.constant 2.0 : f32
      %b = arith.mulf %a, %two : f32
      memref.store %a, %A[%i, %j] : memref<4x?xf32>
      memref.store %b, %B[%i, %j] : memref<4x?xf32>
    }
  }

  linalg.generic
      { indexing_maps = [affine_map<(i,j)->(i,j)>, affine_map<(i,j)->(i,j)>, affine_map<(i,j)->(i,j)>],
        iterator_types = ["parallel", "parallel"] }
      ins(%A, %B : memref<4x?xf32>, memref<4x?xf32>)
      outs(%C : memref<4x?xf32>) {
    ^bb0(%a: f32, %b: f32, %c: f32):
      %sum = arith.addf %a, %b : f32
      linalg.yield %sum : f32
  }

  %printed = memref.cast %C : memref<4x?xf32> to memref<*xf32>
  call @printMemrefF32(%printed) : (memref<*xf32>) -> ()
  // CHECK: {{Unranked Memref base@ = 0x[0-9A-Fa-f]{1,} rank = 2 offset = 0 sizes = \[4, 8\] strides = \[8, 1\] data =}}
  // CHECK{LITERAL}: [[0, 3, 6, 9, 12, 15, 18, 21],
  // CHECK{LITERAL}: [30, 33, 36, 39, 42, 45, 48, 51],
  // CHECK{LITERAL}: [60, 63, 66, 69, 72, 75, 78, 81],
  // CHECK{LITERAL}: [90, 93, 96, 99, 102, 105, 108, 111]]

  %ret = arith.constant 0 : i32
  return %ret : i32
}
