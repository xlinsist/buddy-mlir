// RUN: buddy-opt %s -lower-linalg-to-vir -lower-vir-to-vector="vector-width=4" -cse \
// RUN:   --convert-vector-to-scf --lower-affine --expand-strided-metadata --convert-scf-to-cf --convert-cf-to-llvm --convert-vector-to-llvm \
// RUN:   --finalize-memref-to-llvm --convert-arith-to-llvm --convert-func-to-llvm --reconcile-unrealized-casts \
// RUN: | mlir-runner -O0 -e main -entry-point-result=i32 \
// RUN:   -shared-libs=%mlir_runner_utils_dir/libmlir_runner_utils%shlibext,%mlir_runner_utils_dir/libmlir_c_runner_utils%shlibext \
// RUN: | FileCheck %s

func.func private @printMemrefF32(memref<*xf32>) attributes { llvm.emit_c_interface }

// Exercises addf/mulf/subf/divf/negf inside linalg.generic.
func.func @main() -> i32 {
  %n = arith.constant 10 : index
  %A = memref.alloc(%n) : memref<?xf32>
  %B = memref.alloc(%n) : memref<?xf32>
  %C = memref.alloc(%n) : memref<?xf32>

  // A[i] = i+1, B[i] = 2*(i+1)
  affine.for %i = 0 to 10 {
    %ii64 = arith.index_cast %i : index to i64
    %one = arith.constant 1 : i64
    %v = arith.addi %ii64, %one : i64
    %a = arith.sitofp %v : i64 to f32
    %two = arith.constant 2.0 : f32
    %b = arith.mulf %a, %two : f32
    memref.store %a, %A[%i] : memref<?xf32>
    memref.store %b, %B[%i] : memref<?xf32>
  }

  // out = -(((a+b)*2 - a) / 2) = -(0.5*a + b)
  linalg.generic
      { indexing_maps = [affine_map<(i)->(i)>, affine_map<(i)->(i)>, affine_map<(i)->(i)>],
        iterator_types = ["parallel"] }
      ins(%A, %B : memref<?xf32>, memref<?xf32>)
      outs(%C : memref<?xf32>) {
    ^bb0(%a: f32, %b: f32, %c: f32):
      %sum = arith.addf %a, %b : f32
      %two = arith.constant 2.0 : f32
      %t0 = arith.mulf %sum, %two : f32
      %t1 = arith.subf %t0, %a : f32
      %t2 = arith.divf %t1, %two : f32
      %t3 = arith.negf %t2 : f32
      linalg.yield %t3 : f32
  }

  %printed = memref.cast %C : memref<?xf32> to memref<*xf32>
  call @printMemrefF32(%printed) : (memref<*xf32>) -> ()
  // Expected with A=i+1, B=2(i+1): out = -2.5*(i+1)
  // CHECK: {{Unranked Memref base@ = 0x[0-9A-Fa-f]{1,} rank = 1 offset = 0 sizes = \[10\] strides = \[1\] data =}}
  // CHECK{LITERAL}: [-2.5,  -5,  -7.5,  -10,  -12.5,  -15,  -17.5,  -20,  -22.5,  -25]

  %ret = arith.constant 0 : i32
  return %ret : i32
}

