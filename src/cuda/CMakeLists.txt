# Keep CUDA Driver and Runtime symbols in separate object libraries.  In
# passthrough/hybrid mode libcuda is preloaded while the real libcudart stays in
# use.  Exporting cudaMalloc/cudaLaunchKernel from libcuda would otherwise
# interpose the real Runtime API and turn real kernel launches into simulation
# stubs.
add_library(fake_gpu_cuda_driver OBJECT
    cuda_driver_stubs.cpp
    driver_model.cpp
    kernel_image.cpp
    vmm_stubs.cpp
)

target_include_directories(fake_gpu_cuda_driver PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(fake_gpu_cuda_driver PRIVATE ../core)
set_property(TARGET fake_gpu_cuda_driver PROPERTY POSITION_INDEPENDENT_CODE ON)

# CUDA Runtime API object library (CUDA 12 ABI)
add_library(fake_gpu_cudart OBJECT
    cudart_stubs.cpp
    graph_engine.cpp
)

target_include_directories(fake_gpu_cudart PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(fake_gpu_cudart PRIVATE ../core)
target_compile_definitions(fake_gpu_cudart PRIVATE FAKEGPU_CUDA_ABI_VERSION=12)
set_property(TARGET fake_gpu_cudart PROPERTY POSITION_INDEPENDENT_CODE ON)

if(UNIX AND NOT APPLE)
    # CUDA Runtime API object library (CUDA 13 ABI)
    add_library(fake_gpu_cudart13 OBJECT
        cudart_stubs.cpp
        graph_engine.cpp
    )
    target_include_directories(fake_gpu_cudart13 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
    target_include_directories(fake_gpu_cudart13 PRIVATE ../core)
    target_compile_definitions(fake_gpu_cudart13 PRIVATE FAKEGPU_CUDA_ABI_VERSION=13)
    set_property(TARGET fake_gpu_cudart13 PROPERTY POSITION_INDEPENDENT_CODE ON)
endif()
