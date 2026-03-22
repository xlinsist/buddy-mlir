// RUN: buddy-opt %s -lower-linalg-to-vir -lower-vir-to-vector="vector-width=4" -cse \
// RUN:   --convert-vector-to-scf --lower-affine --expand-strided-metadata --convert-scf-to-cf --convert-cf-to-llvm --convert-vector-to-llvm \
// RUN:   --finalize-memref-to-llvm --convert-arith-to-llvm --convert-func-to-llvm --reconcile-unrealized-casts \
// RUN: | mlir-runner -O0 -e main -entry-point-result=i32 \
// RUN:   -shared-libs=%mlir_runner_utils_dir/libmlir_runner_utils%shlibext,%mlir_runner_utils_dir/libmlir_c_runner_utils%shlibext \
// RUN: | FileCheck %s

func.func private @printMemrefF32(memref<*xf32>) attributes { llvm.emit_c_interface }

func.func @main() -> i32 {
  %n = arith.constant 10 : index
  %A = memref.alloc(%n) : memref<?xf32>
  %C = memref.alloc(%n) : memref<?xf32>

  affine.for %i = 0 to 10 {
    %ii64 = arith.index_cast %i : index to i64
    %a = arith.sitofp %ii64 : i64 to f32
    memref.store %a, %A[%i] : memref<?xf32>
  }

  %cst = arith.constant 3.0 : f32
  linalg.generic
      { indexing_maps = [affine_map<(i)->(i)>, affine_map<(i)->(i)>],
        iterator_types = ["parallel"] }
      ins(%A : memref<?xf32>)
      outs(%C : memref<?xf32>) {
    ^bb0(%a: f32, %c: f32):
      %sum = arith.addf %a, %cst : f32
      linalg.yield %sum : f32
  }

  %printed = memref.cast %C : memref<?xf32> to memref<*xf32>
  call @printMemrefF32(%printed) : (memref<*xf32>) -> ()
  // CHECK: {{Unranked Memref base@ = 0x[0-9A-Fa-f]{1,} rank = 1 offset = 0 sizes = \[10\] strides = \[1\] data =}}
  // CHECK{LITERAL}: [3,  4,  5,  6,  7,  8,  9,  10,  11,  12]

  %ret = arith.constant 0 : i32
  return %ret : i32
}

