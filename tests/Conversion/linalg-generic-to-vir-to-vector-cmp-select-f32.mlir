// RUN: buddy-opt %s -lower-linalg-to-vir -lower-vir-to-vector="vector-width=4" -cse \
// RUN:   --convert-vector-to-scf --lower-affine --expand-strided-metadata --convert-scf-to-cf --convert-cf-to-llvm --convert-vector-to-llvm \
// RUN:   --finalize-memref-to-llvm --convert-arith-to-llvm --convert-func-to-llvm --reconcile-unrealized-casts \
// RUN: | mlir-runner -O0 -e main -entry-point-result=i32 \
// RUN:   -shared-libs=%mlir_runner_utils_dir/libmlir_runner_utils%shlibext,%mlir_runner_utils_dir/libmlir_c_runner_utils%shlibext \
// RUN: | FileCheck %s

func.func private @printMemrefF32(memref<*xf32>) attributes { llvm.emit_c_interface }

// Exercises cmpf/select inside linalg.generic (ReLU).
func.func @main() -> i32 {
  %n = arith.constant 10 : index
  %A = memref.alloc(%n) : memref<?xf32>
  %B = memref.alloc(%n) : memref<?xf32>

  // A = [-5, -4, ..., 4]
  affine.for %i = 0 to 10 {
    %ii32 = arith.index_cast %i : index to i32
    %five = arith.constant 5 : i32
    %x = arith.subi %ii32, %five : i32
    %xf = arith.sitofp %x : i32 to f32
    memref.store %xf, %A[%i] : memref<?xf32>
  }

  // B = relu(A)
  linalg.generic
      { indexing_maps = [affine_map<(i)->(i)>, affine_map<(i)->(i)>],
        iterator_types = ["parallel"] }
      ins(%A : memref<?xf32>)
      outs(%B : memref<?xf32>) {
    ^bb0(%a: f32, %b: f32):
      %zero = arith.constant 0.0 : f32
      %pred = arith.cmpf ogt, %a, %zero : f32
      %out = arith.select %pred, %a, %zero : f32
      linalg.yield %out : f32
  }

  %printed = memref.cast %B : memref<?xf32> to memref<*xf32>
  call @printMemrefF32(%printed) : (memref<*xf32>) -> ()
  // CHECK: {{Unranked Memref base@ = 0x[0-9A-Fa-f]{1,} rank = 1 offset = 0 sizes = \[10\] strides = \[1\] data =}}
  // CHECK{LITERAL}: [0,  0,  0,  0,  0,  0,  1,  2,  3,  4]

  %ret = arith.constant 0 : i32
  return %ret : i32
}

