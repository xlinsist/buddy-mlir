// RUN: buddy-opt %s -lower-linalg-to-vir -lower-vir-to-vector="vector-width=4" -cse \
// RUN:   --convert-vector-to-scf --lower-affine --expand-strided-metadata --convert-scf-to-cf --convert-cf-to-llvm --convert-vector-to-llvm \
// RUN:   --finalize-memref-to-llvm --convert-arith-to-llvm --convert-func-to-llvm --reconcile-unrealized-casts \
// RUN: | mlir-runner -O0 -e main -entry-point-result=i32 \
// RUN:   -shared-libs=%mlir_runner_utils_dir/libmlir_runner_utils%shlibext,%mlir_runner_utils_dir/libmlir_c_runner_utils%shlibext \
// RUN: | FileCheck %s

func.func private @printMemrefF32(memref<*xf32>) attributes { llvm.emit_c_interface }

// Exercises minimumf/maximumf inside linalg.generic (clamp to [-1, 1]).
func.func @main() -> i32 {
  %n = arith.constant 10 : index
  %A = memref.alloc(%n) : memref<?xf32>
  %B = memref.alloc(%n) : memref<?xf32>

  // A = [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]
  affine.for %i = 0 to 10 {
    %ii32 = arith.index_cast %i : index to i32
    %two = arith.constant 2 : i32
    %x = arith.subi %ii32, %two : i32
    %xf = arith.sitofp %x : i32 to f32
    %half = arith.constant 0.5 : f32
    %v = arith.mulf %xf, %half : f32
    memref.store %v, %A[%i] : memref<?xf32>
  }

  // B = clamp(A, -1, 1) = min(max(A, -1), 1)
  linalg.generic
      { indexing_maps = [affine_map<(i)->(i)>, affine_map<(i)->(i)>],
        iterator_types = ["parallel"] }
      ins(%A : memref<?xf32>)
      outs(%B : memref<?xf32>) {
    ^bb0(%a: f32, %b: f32):
      %lo = arith.constant -1.0 : f32
      %hi = arith.constant 1.0 : f32
      %m0 = arith.maximumf %a, %lo : f32
      %m1 = arith.minimumf %m0, %hi : f32
      linalg.yield %m1 : f32
  }

  %printed = memref.cast %B : memref<?xf32> to memref<*xf32>
  call @printMemrefF32(%printed) : (memref<*xf32>) -> ()
  // CHECK: {{Unranked Memref base@ = 0x[0-9A-Fa-f]{1,} rank = 1 offset = 0 sizes = \[10\] strides = \[1\] data =}}
  // CHECK{LITERAL}: [-1,  -0.5,  0,  0.5,  1,  1,  1,  1,  1,  1]

  %ret = arith.constant 0 : i32
  return %ret : i32
}
