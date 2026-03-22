// RUN: buddy-opt %s -lower-linalg-to-vir -lower-vir-to-vector="vector-width=4" -cse \
// RUN:   --convert-vector-to-scf --lower-affine --expand-strided-metadata --convert-scf-to-cf --convert-cf-to-llvm --convert-vector-to-llvm \
// RUN:   --finalize-memref-to-llvm --convert-arith-to-llvm --convert-func-to-llvm --reconcile-unrealized-casts \
// RUN: | mlir-runner -O0 -e main -entry-point-result=i32 \
// RUN:   -shared-libs=%mlir_runner_utils_dir/libmlir_runner_utils%shlibext,%mlir_runner_utils_dir/libmlir_c_runner_utils%shlibext \
// RUN: | FileCheck %s

func.func private @printMemrefI32(memref<*xi32>) attributes { llvm.emit_c_interface }

// Exercises andi/ori/xori + shifts inside linalg.generic.
func.func @main() -> i32 {
  %n = arith.constant 10 : index
  %A = memref.alloc(%n) : memref<?xi32>
  %B = memref.alloc(%n) : memref<?xi32>

  // A[i] = i
  affine.for %i = 0 to 10 {
    %ii = arith.index_cast %i : index to i32
    memref.store %ii, %A[%i] : memref<?xi32>
  }

  // B[i] = ((((A[i] << 1) | 1) xor 15) & 15) >> 1
  // With i=0..9 => [7, 6, 5, 4, 3, 2, 1, 0, 7, 6]
  linalg.generic
      { indexing_maps = [affine_map<(i)->(i)>, affine_map<(i)->(i)>],
        iterator_types = ["parallel"] }
      ins(%A : memref<?xi32>)
      outs(%B : memref<?xi32>) {
    ^bb0(%a: i32, %b: i32):
      %one = arith.constant 1 : i32
      %mask = arith.constant 15 : i32
      %shl = arith.shli %a, %one : i32
      %or = arith.ori %shl, %one : i32
      %x = arith.xori %or, %mask : i32
      %and = arith.andi %x, %mask : i32
      %shr = arith.shrui %and, %one : i32
      linalg.yield %shr : i32
  }

  %printed = memref.cast %B : memref<?xi32> to memref<*xi32>
  call @printMemrefI32(%printed) : (memref<*xi32>) -> ()
  // CHECK: {{Unranked Memref base@ = 0x[0-9A-Fa-f]{1,} rank = 1 offset = 0 sizes = \[10\] strides = \[1\] data =}}
  // CHECK{LITERAL}: [7,  6,  5,  4,  3,  2,  1,  0,  7,  6]

  %ret = arith.constant 0 : i32
  return %ret : i32
}
