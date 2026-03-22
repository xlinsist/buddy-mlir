// RUN: buddy-opt %s -lower-linalg-to-vir -lower-vir-to-vector="vector-width=4" -cse \
// RUN:   --convert-vector-to-scf --lower-affine --convert-scf-to-cf --convert-cf-to-llvm --convert-vector-to-llvm \
// RUN:   --expand-strided-metadata --finalize-memref-to-llvm --convert-arith-to-llvm --convert-func-to-llvm --reconcile-unrealized-casts \
// RUN: | mlir-runner -O0 -e main -entry-point-result=i32 \
// RUN:   -shared-libs=%mlir_runner_utils_dir/libmlir_runner_utils%shlibext,%mlir_runner_utils_dir/libmlir_c_runner_utils%shlibext \
// RUN: | FileCheck %s

func.func private @printMemrefF32(memref<*xf32>) attributes { llvm.emit_c_interface }

func.func @main() -> i32 {
  %c0 = arith.constant 0 : index
  %c10 = arith.constant 10 : index

  %A = memref.alloc(%c10) : memref<?xf32>
  %B = memref.alloc(%c10) : memref<?xf32>
  %C = memref.alloc(%c10) : memref<?xf32>

  affine.for %i = 0 to 10 {
    %ii64 = arith.index_cast %i : index to i64
    %a = arith.sitofp %ii64 : i64 to f32
    %two = arith.constant 2.0 : f32
    %b = arith.mulf %a, %two : f32
    memref.store %a, %A[%i] : memref<?xf32>
    memref.store %b, %B[%i] : memref<?xf32>
  }

  linalg.generic
      { indexing_maps = [affine_map<(i)->(i)>, affine_map<(i)->(i)>, affine_map<(i)->(i)>],
        iterator_types = ["parallel"] }
      ins(%A, %B : memref<?xf32>, memref<?xf32>)
      outs(%C : memref<?xf32>) {
    ^bb0(%a: f32, %b: f32, %c: f32):
      %sum = arith.addf %a, %b : f32
      linalg.yield %sum : f32
  }

  %printed = memref.cast %C : memref<?xf32> to memref<*xf32>
  call @printMemrefF32(%printed) : (memref<*xf32>) -> ()
  // CHECK: {{Unranked Memref base@ = 0x[0-9A-Fa-f]{1,} rank = 1 offset = 0 sizes = \[10\] strides = \[1\] data =}}
  // CHECK{LITERAL}: [0,  3,  6,  9,  12,  15,  18,  21,  24,  27]

  %ret = arith.constant 0 : i32
  return %ret : i32
}
