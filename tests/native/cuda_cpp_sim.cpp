// CUDA Runtime and cuBLAS application flow, compiled without a CUDA toolkit.
#include "../../src/cuda/cudart_defs.hpp"
#include "../../src/cuda/cuda_driver_defs.hpp"
#include "../../src/cublas/cublas_defs.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

namespace {

void check(bool condition, const char* operation) {
    if (!condition) {
        std::fprintf(stderr, "FAILED: %s\n", operation);
        std::exit(1);
    }
}

#define CUDA_CHECK(call) check((call) == cudaSuccess, #call)
#define BLAS_CHECK(call) check((call) == CUBLAS_STATUS_SUCCESS, #call)

void check_launch_configuration(unsigned int id) {
    dim3 grid{}, block{};
    size_t shared_mem = 0;
    void* stream = nullptr;
    CUDA_CHECK(__cudaPopCallConfiguration(&grid, &block, &shared_mem, &stream));
    check(grid.x == id && grid.y == 2 && grid.z == 3, "launch grid");
    check(block.x == 32 && block.y == id && block.z == 1, "launch block");
    check(shared_mem == id * 128 && stream == nullptr, "launch memory and stream");
}

void test_registration_and_launch_configuration() {
    int image = 0;
    void** module = __cudaRegisterFatBinary(&image);
    check(module != nullptr && *module == &image, "fat binary registration handle");
    check(__cudaInitModule(module) != 0, "module registration initialization");
    __cudaRegisterFatBinaryEnd(module);
    __cudaUnregisterFatBinary(module);

    // Argument evaluation can nest another launch between the push and pop.
    CUDA_CHECK(__cudaPushCallConfiguration({1, 2, 3}, {32, 1, 1}, 128, nullptr));
    CUDA_CHECK(__cudaPushCallConfiguration({2, 2, 3}, {32, 2, 1}, 256, nullptr));
    check_launch_configuration(2);
    check_launch_configuration(1);
    check(__cudaPopCallConfiguration(nullptr, nullptr, nullptr, nullptr) ==
              cudaErrorInvalidValue, "empty launch configuration stack");

    // Both host threads push before either pops: a shared slot loses one launch.
    std::atomic<int> ready{0};
    auto worker = [&ready](unsigned int id) {
        CUDA_CHECK(__cudaPushCallConfiguration(
            {id, 2, 3}, {32, id, 1}, id * 128, nullptr));
        ready.fetch_add(1);
        while (ready.load() != 2) std::this_thread::yield();
        check_launch_configuration(id);
    };
    std::thread first(worker, 3);
    std::thread second(worker, 4);
    first.join();
    second.join();
}

void test_pitched_volume() {
    const cudaExtent extent{7, 3, 2};
    cudaPitchedPtr volume{};
    CUDA_CHECK(cudaMalloc3D(&volume, extent));
    check(volume.ptr && volume.pitch >= extent.width &&
          volume.xsize == extent.width && volume.ysize == extent.height,
          "pitched volume dimensions");
    size_t bytes = 0;
    check(cuMemGetAddressRange(nullptr, &bytes, reinterpret_cast<CUdeviceptr>(volume.ptr)) == CUDA_SUCCESS &&
          bytes >= volume.pitch * extent.height * extent.depth, "allocation covers every pitched slice");
    char source[] = "abcdef";
    char result[sizeof(source)]{};
    char* last_slice = static_cast<char*>(volume.ptr) + volume.pitch * extent.height;
    CUDA_CHECK(cudaMemcpy2D(last_slice, volume.pitch, source, 3, 3, 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy2D(result, 3, last_slice, volume.pitch, 3, 2, cudaMemcpyDeviceToHost));
    check(std::strcmp(result, source) == 0, "pitched row copy round trip");
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    check(cudaMemcpy2DAsync(result, 2, last_slice, volume.pitch, 3, 2, cudaMemcpyDeviceToHost, stream) ==
          cudaErrorInvalidValue, "copy width exceeds row pitch");
    CUDA_CHECK(cudaStreamQuery(stream));

    char host[2][4] = {"abc", "def"};
    cudaMemcpy3DParms upload{};
    upload.srcPtr = {host, 4, 4, 1};
    upload.srcPos = {1, 0, 0};
    upload.dstPtr = volume;
    upload.dstPos = {2, 2, 0};
    upload.extent = {2, 1, 2};
    upload.kind = cudaMemcpyHostToDevice;
    CUDA_CHECK(cudaMemcpy3D(&upload));

    char copied[2][3][7]{};
    cudaMemcpy3DParms download{};
    download.srcPtr = volume;
    download.dstPtr = {copied, 7, 7, 3};
    download.extent = extent;
    download.kind = cudaMemcpyDeviceToHost;
    CUDA_CHECK(cudaMemcpy3DAsync(&download, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    check(std::memcmp(&copied[0][2][2], "bc", 2) == 0 &&
          std::memcmp(&copied[1][2][2], "ef", 2) == 0, "positioned copies span both slices");
    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(volume.ptr));
}

void test_numerical_pipeline() {
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    check(count > 0, "simulated device discovery");
    void* entry = nullptr;
    int status = -1;
    CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuDeviceGetCount", &entry, 12000, 0, &status));
    check(entry != nullptr && status == 0, "driver entry point success status");
    CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuFakeGPUUnknown", &entry, 12000, 0, &status));
    check(entry == nullptr && status == 1, "missing driver entry point status");
    for (int device = 0; device < count; ++device) {
        char runtime_bus[32], driver_bus[32], expected_bus[32];
        CUDA_CHECK(cudaDeviceGetPCIBusId(runtime_bus, sizeof(runtime_bus), device));
        check(cuDeviceGetPCIBusId(driver_bus, sizeof(driver_bus), device) == CUDA_SUCCESS,
              "driver PCI bus query");
        cudaDevicePropV2 properties{};
        CUDA_CHECK(cudaGetDeviceProperties_v2(&properties, device));
        std::snprintf(expected_bus, sizeof(expected_bus), "%04X:%02X:%02X.0",
                      properties.pciDomainID, properties.pciBusID, properties.pciDeviceID);
        check(std::strcmp(runtime_bus, expected_bus) == 0 &&
              std::strcmp(runtime_bus, driver_bus) == 0, "runtime/driver PCI bus identity");
        int resolved = -1;
        CUDA_CHECK(cudaDeviceGetByPCIBusId(&resolved, runtime_bus));
        check(resolved == device, "runtime PCI device round trip");
        check(cuDeviceGetByPCIBusId(&resolved, runtime_bus) == CUDA_SUCCESS && resolved == device,
              "driver PCI device round trip");
    }
    CUDA_CHECK(cudaSetDevice(0));
    float* slice_base = nullptr;
    CUDA_CHECK(cudaSetDevice(count - 1));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&slice_base), 64));
    CUDA_CHECK(cudaSetDevice(0));
    cudaPointerAttributes slice{};
    CUDA_CHECK(cudaPointerGetAttributes(&slice, slice_base + 4));
    check(slice.type == cudaMemoryTypeDevice && slice.device == count - 1,
          "tensor slice retains its allocation device");
    CUdevice owner = -1;
    check(cuPointerGetAttribute(&owner, CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL,
          reinterpret_cast<CUdeviceptr>(slice_base + 4)) == CUDA_SUCCESS && owner == count - 1,
          "driver tensor slice device attribute");
    CUDA_CHECK(cudaFree(slice_base));
    struct {
        cudaDeviceProp properties;
        uint64_t sentinel = UINT64_C(0x12345678abcdef01);
    } legacy;
    CUDA_CHECK(cudaGetDeviceProperties(&legacy.properties, 0));
    check(legacy.sentinel == UINT64_C(0x12345678abcdef01), "legacy device property ABI bounds");
    cudaDevicePropV2 modern{};
    CUDA_CHECK(cudaGetDeviceProperties_v2(&modern, 0));
    check(modern.totalGlobalMem == legacy.properties.totalGlobalMem &&
          modern.multiProcessorCount == legacy.properties.multiProcessorCount,
          "legacy and v2 device properties agree");
    check(modern.hostRegisterSupported == 1 && modern.memoryPoolsSupported == 1,
          "v2 runtime capability properties");
    size_t free_before = 0, total = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_before, &total));

    cudaStream_t compute = nullptr, download = nullptr;
    cudaEvent_t start = nullptr, done = nullptr;
    CUDA_CHECK(cudaStreamCreate(&compute));
    CUDA_CHECK(cudaStreamCreate(&download));
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&done));

    constexpr size_t bytes = 4 * sizeof(float);
    const float a[] = {1, 2, 3, 4};  // Column-major matrices.
    const float b[] = {5, 6, 7, 8};
    const float expected[] = {23, 34, 31, 46};
    float *device_a = nullptr, *device_b = nullptr, *device_c = nullptr;
    float* result = nullptr;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&device_a), bytes));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&device_b), bytes));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&device_c), bytes));
    CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&result), bytes));
    CUDA_CHECK(cudaEventRecord(start, compute));
    CUDA_CHECK(cudaMemcpyAsync(device_a, a, bytes, cudaMemcpyHostToDevice, compute));
    CUDA_CHECK(cudaMemcpyAsync(device_b, b, bytes, cudaMemcpyHostToDevice, compute));
    CUDA_CHECK(cudaMemsetAsync(device_c, 0, bytes, compute));

    cublasHandle_t blas = nullptr;
    BLAS_CHECK(cublasCreate_v2(&blas));
    BLAS_CHECK(cublasSetStream_v2(blas, compute));
    const float alpha = 1, beta = 0;
    BLAS_CHECK(cublasSgemm_v2(blas, CUBLAS_OP_N, CUBLAS_OP_N,
        2, 2, 2, &alpha, device_a, 2, device_b, 2, &beta, device_c, 2));
    CUDA_CHECK(cudaEventRecord(done, compute));
    CUDA_CHECK(cudaStreamWaitEvent(download, done, 0));
    CUDA_CHECK(cudaMemcpyAsync(result, device_c, bytes, cudaMemcpyDeviceToHost, download));
    CUDA_CHECK(cudaStreamSynchronize(download));
    CUDA_CHECK(cudaEventSynchronize(done));
    CUDA_CHECK(cudaEventQuery(done));
    float milliseconds = -1;
    CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start, done));
    check(milliseconds >= 0 && std::isfinite(milliseconds), "logical event elapsed time");
    for (int i = 0; i < 4; ++i) {
        check(std::fabs(result[i] - expected[i]) < 1e-5f, "cuBLAS numerical result");
    }

    BLAS_CHECK(cublasDestroy_v2(blas));
    CUDA_CHECK(cudaFreeHost(result));
    CUDA_CHECK(cudaFree(device_c));
    CUDA_CHECK(cudaFree(device_b));
    CUDA_CHECK(cudaFree(device_a));
    CUDA_CHECK(cudaEventDestroy(done));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaStreamDestroy(download));
    CUDA_CHECK(cudaStreamDestroy(compute));
    size_t free_after = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_after, &total));
    check(free_after == free_before, "device allocations released");
}

}  // namespace

int main() {
    test_registration_and_launch_configuration();
    test_pitched_volume();
    test_numerical_pipeline();
    std::puts("CUDA C++: registration, host threads, copies, streams, events and CPU cuBLAS passed");
}
