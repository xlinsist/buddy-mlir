get_property(dialect_libs GLOBAL PROPERTY MLIR_DIALECT_LIBS)
get_property(conversion_libs GLOBAL PROPERTY MLIR_CONVERSION_LIBS)
get_property(extension_libs GLOBAL PROPERTY MLIR_EXTENSION_LIBS)

add_llvm_tool(buddy-opt
  buddy-opt.cpp
)

target_link_libraries(buddy-opt
  PRIVATE
  ${dialect_libs}
  ${conversion_libs}
  ${extension_libs}
  MLIROptLib
  CBConvVectorization
  BuddyBud
  LowerBudPass
  BuddyDIP
  LowerDIPPass
  BuddyDAP
  LowerDAPPass
  ExtendDAPPass
  DAPVectorization
  BuddyRVV
  LowerRVVPass
  MatMulOptimization
  BatchMatMulOptimization
  MatMulParallelVectorization
  TransposeOptimization
  GraphRedundancyElimination
  ConvOptimization
  DepthwiseConvOptimization
  VectorExp
  LowerVectorExpPass
  BuddyGemmini
  LowerGemminiPass
  LowerLinalgToGemminiPass
  LowerLinalgToIMEPass
  BuddyIME
  BuddyIMETransforms
  LowerIMEPass
  BuddyAME
  BuddyAMETransforms
  MLIRGPUPasses
  BuddyGPUTransformOPs
  MLIRTransforms
  MLIRTransformUtils
  MatMulTransposeBVec
  LinalgToVIRPass
  VIRToVectorPass
  TosaElementwiseFusion
  AssumeTightMemRefLayoutPass
  StaticizeMemRefLayoutPass
  EliminateMemRefCopyPass
  )

# These targets are only available when MLIR is built with tests enabled.
if (TARGET MLIRTestTransforms)
  target_link_libraries(buddy-opt PRIVATE MLIRTestTransforms)
endif()
if (TARGET MLIRTestTransformDialect)
  target_link_libraries(buddy-opt PRIVATE MLIRTestTransformDialect)
endif()
