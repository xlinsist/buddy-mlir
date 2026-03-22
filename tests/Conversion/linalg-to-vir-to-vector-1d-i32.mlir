// RUN: buddy-opt %s -lower-linalg-to-vir -lower-vir-to-vector="vector-width=4" -cse \
// RUN:   --convert-vector-to-scf --lower-affine --expand-strided-metadata --convert-scf-to-cf --convert-cf-to-llvm --convert-vector-to-llvm \
// RUN:   --finalize-memref-to-llvm --convert-arith-to-llvm --convert-func-to-llvm --reconcile-unrealized-casts \
// RUN: | mlir-runner -O0 -e main -entry-point-result=i32 \
// RUN:   -shared-libs=%mlir_runner_utils_dir/libmlir_runner_utils%shlibext,%mlir_runner_utils_dir/libmlir_c_runner_utils%shlibext \
// RUN: | FileCheck %s

func.func private @printMemrefI32(memref<*xi32>) attributes { llvm.emit_c_interface }

func.func @main() -> i32 {
  %c0 = arith.constant 0 : index
  %n = arith.constant 10 : index

  %A = memref.alloc(%n) : memref<?xi32>
  %B = memref.alloc(%n) : memref<?xi32>
  %C = memref.alloc(%n) : memref<?xi32>

  affine.for %i = 0 to 10 {
    %ii = arith.index_cast %i : index to i32
    %two = arith.constant 2 : i32
    %b = arith.muli %ii, %two : i32
    memref.store %ii, %A[%i] : memref<?xi32>
    memref.store %b, %B[%i] : memref<?xi32>
  }

  linalg.generic
      { indexing_maps = [affine_map<(i)->(i)>, affine_map<(i)->(i)>, affine_map<(i)->(i)>],
        iterator_types = ["parallel"] }
      ins(%A, %B : memref<?xi32>, memref<?xi32>)
      outs(%C : memref<?xi32>) {
    ^bb0(%a: i32, %b: i32, %c: i32):
      %sum = arith.addi %a, %b : i32
      linalg.yield %sum : i32
  }

  %printed = memref.cast %C : memref<?xi32> to memref<*xi32>
  call @printMemrefI32(%printed) : (memref<*xi32>) -> ()
  // CHECK: {{Unranked Memref base@ = 0x[0-9A-Fa-f]{1,} rank = 1 offset = 0 sizes = \[10\] strides = \[1\] data =}}
  // CHECK{LITERAL}: [0, 3, 6, 9, 12, 15, 18, 21, 24, 27]

  %ret = arith.constant 0 : i32
  return %ret : i32
}

