#include "cudart_abi.hpp"
#include "cudart_defs.hpp"
#include "cuda_driver_defs.hpp"
#include "driver_model.hpp"
#include "graph_engine.hpp"
#include "kernel_executor.hpp"
#include "../core/global_state.hpp"
#include "../core/logging.hpp"
#include "../core/unsupported_api.hpp"
#include <atomic>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

// Thread-local error tracking. Assigning stores the status of the current call;
// only errors overwrite the value cudaGetLastError/cudaPeekAtLastError report
// (CUDA C++ Programming Guide 12.4, section 3.2.12 "Error Checking").
static cudaError_t convertDriverError(CUresult result);

namespace {
struct LastError {
    cudaError_t result = cudaSuccess;
    cudaError_t recorded = cudaSuccess;

    LastError& operator=(cudaError_t error) {
        result = error;
        if (error != cudaSuccess) recorded = error;
        return *this;
    }
    operator cudaError_t() const { return result; }
};
}  // namespace

static thread_local LastError last_error;

static cudaError_t convertDriverError(CUresult result);

namespace {

struct LoadedModule {
    CUmodule module = nullptr;
    CUresult status = CUDA_SUCCESS;
};

struct RegisteredModule {
    const void* image;
    std::unordered_map<int, LoadedModule> devices;
};

struct RegisteredEntry {
    RegisteredModule* owner;
    std::string name;
};

struct RuntimeRegistry {
    std::mutex mutex;
    std::unordered_map<const void*, RegisteredEntry> functions;
    std::unordered_map<const void*, RegisteredEntry> symbols;
};

RuntimeRegistry& runtimeRegistry() {
    static RuntimeRegistry registry;
    return registry;
}

// The caller holds the registry lock; CUDA globals belong to each device's module.
LoadedModule& currentModule(RegisteredModule& registered) {
    auto& state = fake_gpu::GlobalState::instance();
    state.initialize();
    auto [entry, inserted] = registered.devices.try_emplace(state.get_current_device());
    if (inserted)
        entry->second.status = cuModuleLoadData(&entry->second.module, registered.image);
    return entry->second;
}

CUresult lookupSymbol(const void* symbol, CUdeviceptr& pointer, size_t& size) {
    auto& registry = runtimeRegistry();
    std::lock_guard<std::mutex> lock(registry.mutex);
    const auto found = registry.symbols.find(symbol);
    if (found == registry.symbols.end()) return CUDA_ERROR_NOT_FOUND;
    const auto& entry = found->second;
    const auto& loaded = currentModule(*entry.owner);
    if (loaded.status != CUDA_SUCCESS) return loaded.status;
    return cuModuleGetGlobal(&pointer, &size, loaded.module, entry.name.c_str());
}

struct CaptureState {
    bool active = false;
    unsigned long long id = 0;
};

CaptureState lookupCaptureState(cudaStream_t stream) {
    const auto info = fake_gpu::cuda::graph::stream_capture_info(stream);
    return {info.active, info.id};
}

void clearCaptureState(cudaStream_t stream) {
    fake_gpu::cuda::graph::stream_clear_capture(stream);
}

cudaError_t launchRegisteredKernel(
    const void *func,
    dim3 gridDim,
    dim3 blockDim,
    void **args,
    size_t sharedMem,
    cudaStream_t stream) {
    auto& registry = runtimeRegistry();
    std::lock_guard<std::mutex> lock(registry.mutex);
    const auto found = registry.functions.find(func);
    if (found == registry.functions.end()) return last_error = cudaErrorInvalidDeviceFunction;
    const auto& entry = found->second;
    const auto& loaded = currentModule(*entry.owner);
    if (loaded.status != CUDA_SUCCESS) return last_error = ::convertDriverError(loaded.status);
    CUfunction function = nullptr;
    const CUresult resolved = cuModuleGetFunction(&function, loaded.module, entry.name.c_str());
    if (resolved != CUDA_SUCCESS) return last_error = ::convertDriverError(resolved);
    if (sharedMem > std::numeric_limits<unsigned>::max()) return last_error = cudaErrorInvalidValue;
    last_error = ::convertDriverError(cuLaunchKernel(
        function, gridDim.x, gridDim.y, gridDim.z, blockDim.x, blockDim.y, blockDim.z,
        static_cast<unsigned>(sharedMem), stream, args, nullptr));
    return last_error;
}

bool lookupRegisteredKernelParamSizes(const void *func, std::vector<std::size_t>& sizes) {
    auto& registry = runtimeRegistry();
    std::lock_guard<std::mutex> lock(registry.mutex);
    const auto found = registry.functions.find(func);
    if (found == registry.functions.end()) return false;
    const auto& entry = found->second;
    const auto& loaded = currentModule(*entry.owner);
    if (loaded.status != CUDA_SUCCESS) return false;
    CUfunction function = nullptr;
    if (cuModuleGetFunction(&function, loaded.module, entry.name.c_str()) != CUDA_SUCCESS) {
        return false;
    }
    return fake_gpu::kernel::function_param_sizes(function, sizes);
}

fake_gpu::cuda::graph::LaunchCallbacks graphCallbacks() {
    fake_gpu::cuda::graph::LaunchCallbacks cb;
    cb.launch_kernel = launchRegisteredKernel;
    cb.kernel_param_sizes = lookupRegisteredKernelParamSizes;
    cb.memcpy_1d = [](void* dst, const void* src, size_t count, cudaMemcpyKind kind) {
        return cudaMemcpy(dst, src, count, kind);
    };
    cb.memcpy_3d = [](const cudaMemcpy3DParms* parms) {
        return cudaMemcpy3D(parms);
    };
    cb.memset_1d = [](void* dst, int value, size_t count) {
        return cudaMemset(dst, value, count);
    };
    cb.event_record = [](cudaEvent_t event, cudaStream_t stream) {
        return cudaEventRecord(event, stream);
    };
    cb.stream_wait_event = [](cudaStream_t stream, cudaEvent_t event, unsigned int flags) {
        return cudaStreamWaitEvent(stream, event, flags);
    };
    return cb;
}

}  // namespace

static cudaError_t setLastError(cudaError_t error) {
    last_error = error;
    return error;
}

// The error every runtime call that initializes CUDA returns when
// CUDA_VISIBLE_DEVICES leaves no usable device. Measured on the real runtime:
// "", "-1" or "7,0" give cudaErrorNoDevice; a repeated device ("0,0") gives
// cudaErrorInvalidDevice.
static cudaError_t runtimeInitError() {
    fake_gpu::GlobalState& state = fake_gpu::GlobalState::instance();
    state.initialize();
    switch (state.cuda_visibility()) {
        case fake_gpu::GlobalState::CudaVisibility::NoDevice:
            return cudaErrorNoDevice;
        case fake_gpu::GlobalState::CudaVisibility::InvalidDevice:
            return cudaErrorInvalidDevice;
        case fake_gpu::GlobalState::CudaVisibility::Visible:
        default:
            return cudaSuccess;
    }
}

// Helper: Convert CUresult to cudaError_t
static cudaError_t convertDriverError(CUresult result) {
    switch (result) {
        case CUDA_SUCCESS:
            return cudaSuccess;
        case CUDA_ERROR_INVALID_VALUE:
            return cudaErrorInvalidValue;
        case CUDA_ERROR_OUT_OF_MEMORY:
            return cudaErrorMemoryAllocation;
        case CUDA_ERROR_INVALID_DEVICE:
            return cudaErrorInvalidDevice;
        case CUDA_ERROR_NO_DEVICE:
            return cudaErrorNoDevice;
        case CUDA_ERROR_INVALID_CONTEXT:
            return cudaErrorDeviceUninitialized;
        case CUDA_ERROR_UNSUPPORTED_LIMIT:
            return cudaErrorUnsupportedLimit;
        case CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED:
            return cudaErrorHostMemoryAlreadyRegistered;
        case CUDA_ERROR_HOST_MEMORY_NOT_REGISTERED:
            return cudaErrorHostMemoryNotRegistered;
        case CUDA_ERROR_NOT_PERMITTED:
            return cudaErrorNotPermitted;
        case CUDA_ERROR_NOT_INITIALIZED:
            return cudaErrorInitializationError;
        case CUDA_ERROR_NOT_READY:
            return cudaErrorNotReady;
        case CUDA_ERROR_NOT_SUPPORTED:
            return cudaErrorNotSupported;
        case CUDA_ERROR_PEER_ACCESS_UNSUPPORTED:
            return cudaErrorPeerAccessUnsupported;
        case CUDA_ERROR_INVALID_IMAGE:
            return cudaErrorInvalidKernelImage;
        case CUDA_ERROR_NO_BINARY_FOR_GPU:
            return cudaErrorNoKernelImageForDevice;
        case CUDA_ERROR_INVALID_PTX:
            return cudaErrorInvalidPtx;
        case CUDA_ERROR_INVALID_HANDLE:
            return cudaErrorInvalidResourceHandle;
        case CUDA_ERROR_NOT_FOUND:
            return cudaErrorInvalidDeviceFunction;
        case CUDA_ERROR_ILLEGAL_ADDRESS:
            return cudaErrorIllegalAddress;
        case CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES:
            return cudaErrorLaunchOutOfResources;
        case CUDA_ERROR_LAUNCH_FAILED:
            return cudaErrorLaunchFailure;
        default:
            return cudaErrorUnknown;
    }
}

// The runtime initializes CUDA on the first call that needs a device: it
// initializes the driver and retains the device's primary context once, so
// cuDevicePrimaryCtxGetState reports it active. Without a CUDA device those
// calls fail with cudaErrorNoDevice (measured with CUDA_VISIBLE_DEVICES="").
static cudaError_t retainRuntimePrimaryContext(int device) {
    static std::once_flag driver_init;
    std::call_once(driver_init, []() { cuInit(0); });
    namespace model = fake_gpu::cuda::model;
    model::SharedState& shared = model::shared_state();
    {
        std::lock_guard<std::mutex> lock(shared.mutex);
        model::DeviceContext& context = model::device_context_locked(shared, device);
        if (context.runtime_retained) return cudaSuccess;
        context.runtime_retained = true;
    }
    CUcontext context = nullptr;
    const CUresult result = cuDevicePrimaryCtxRetain(&context, device);
    if (result != CUDA_SUCCESS) {
        std::lock_guard<std::mutex> lock(shared.mutex);
        model::device_context_locked(shared, device).runtime_retained = false;
        return convertDriverError(result);
    }
    return cudaSuccess;
}

static cudaError_t runtimeActivate() {
    if (const cudaError_t error = runtimeInitError(); error != cudaSuccess) return error;
    return retainRuntimePrimaryContext(fake_gpu::GlobalState::instance().get_current_device());
}

static cudaError_t convertSymbolError(CUresult result) {
    return result == CUDA_ERROR_NOT_FOUND ? cudaErrorInvalidSymbol : convertDriverError(result);
}

static bool validateStreamArgument(cudaStream_t stream) {
    if (!fake_gpu::cuda::is_stream_handle_live((CUstream)stream)) {
        last_error = cudaErrorInvalidValue;
        return false;
    }
    return true;
}

static bool rejectUnsupportedApi(
    const char* operation,
    const char* behavior = "not_executed") {
    if (fake_gpu::record_unsupported_api(operation, behavior)) {
        last_error = cudaErrorNotSupported;
        return true;
    }
    last_error = cudaSuccess;
    return false;
}

// Stores a malloc'ed opaque handle for simulated graphs, graph nodes, execs and pools.
template <class T>
static cudaError_t newPlaceholder(T* out) {
    if (!out) return setLastError(cudaErrorInvalidValue);
    *out = (T)malloc(sizeof(void*));
    return setLastError(cudaSuccess);
}

struct ErrorDescription {
    int code;
    const char* name;
    const char* text;
};

// Names and descriptions as returned by libcudart.so.12 (CUDA 12.4).
static const ErrorDescription& describeError(cudaError_t error) {
    static const ErrorDescription kErrors[] = {
        {0, "cudaSuccess", "no error"},
        {1, "cudaErrorInvalidValue", "invalid argument"},
        {2, "cudaErrorMemoryAllocation", "out of memory"},
        {3, "cudaErrorInitializationError", "initialization error"},
        {4, "cudaErrorCudartUnloading", "driver shutting down"},
        {5, "cudaErrorProfilerDisabled", "profiler disabled while using external profiling tool"},
        {6, "cudaErrorProfilerNotInitialized", "profiler not initialized: call cudaProfilerInitialize()"},
        {7, "cudaErrorProfilerAlreadyStarted", "profiler already started"},
        {8, "cudaErrorProfilerAlreadyStopped", "profiler already stopped"},
        {9, "cudaErrorInvalidConfiguration", "invalid configuration argument"},
        {12, "cudaErrorInvalidPitchValue", "invalid pitch argument"},
        {13, "cudaErrorInvalidSymbol", "invalid device symbol"},
        {16, "cudaErrorInvalidHostPointer", "invalid host pointer"},
        {17, "cudaErrorInvalidDevicePointer", "invalid device pointer"},
        {18, "cudaErrorInvalidTexture", "invalid texture reference"},
        {19, "cudaErrorInvalidTextureBinding", "texture is not bound to a pointer"},
        {20, "cudaErrorInvalidChannelDescriptor", "invalid channel descriptor"},
        {21, "cudaErrorInvalidMemcpyDirection", "invalid copy direction for memcpy"},
        {22, "cudaErrorAddressOfConstant", "invalid address of constant"},
        {23, "cudaErrorTextureFetchFailed", "fetch from texture failed"},
        {24, "cudaErrorTextureNotBound", "cannot fetch from a texture that is not bound"},
        {25, "cudaErrorSynchronizationError", "incorrect use of __syncthreads()"},
        {26, "cudaErrorInvalidFilterSetting", "linear filtering not supported for non-float type"},
        {27, "cudaErrorInvalidNormSetting", "read as normalized float not supported for 32-bit non float type"},
        {28, "cudaErrorMixedDeviceExecution", "device emulation mode and device execution mode cannot be mixed"},
        {31, "cudaErrorNotYetImplemented", "feature not yet implemented"},
        {32, "cudaErrorMemoryValueTooLarge", "memory size or pointer value too large to fit in 32 bit"},
        {34, "cudaErrorStubLibrary", "CUDA driver is a stub library"},
        {35, "cudaErrorInsufficientDriver", "CUDA driver version is insufficient for CUDA runtime version"},
        {36, "cudaErrorCallRequiresNewerDriver", "API call is not supported in the installed CUDA driver"},
        {37, "cudaErrorInvalidSurface", "invalid surface reference"},
        {43, "cudaErrorDuplicateVariableName", "duplicate global variable looked up by string name"},
        {44, "cudaErrorDuplicateTextureName", "duplicate texture looked up by string name"},
        {45, "cudaErrorDuplicateSurfaceName", "duplicate surface looked up by string name"},
        {46, "cudaErrorDevicesUnavailable", "CUDA-capable device(s) is/are busy or unavailable"},
        {49, "cudaErrorIncompatibleDriverContext", "incompatible driver context"},
        {52, "cudaErrorMissingConfiguration", "__global__ function call is not configured"},
        {53, "cudaErrorPriorLaunchFailure", "unspecified launch failure in prior launch"},
        {65, "cudaErrorLaunchMaxDepthExceeded", "launch would exceed maximum depth of nested launches"},
        {66, "cudaErrorLaunchFileScopedTex", "launch failed because kernel uses unsupported, file-scoped textures (texture objects are supported)"},
        {67, "cudaErrorLaunchFileScopedSurf", "launch failed because kernel uses unsupported, file-scoped surfaces (surface objects are supported)"},
        {68, "cudaErrorSyncDepthExceeded", "cudaDeviceSynchronize failed because caller's grid depth exceeds cudaLimitDevRuntimeSyncDepth"},
        {69, "cudaErrorLaunchPendingCountExceeded", "launch failed because launch would exceed cudaLimitDevRuntimePendingLaunchCount"},
        {98, "cudaErrorInvalidDeviceFunction", "invalid device function"},
        {100, "cudaErrorNoDevice", "no CUDA-capable device is detected"},
        {101, "cudaErrorInvalidDevice", "invalid device ordinal"},
        {102, "cudaErrorDeviceNotLicensed", "device doesn't have valid Grid license"},
        {103, "cudaErrorSoftwareValidityNotEstablished", "integrity checks failed"},
        {127, "cudaErrorStartupFailure", "startup failure in cuda runtime"},
        {200, "cudaErrorInvalidKernelImage", "device kernel image is invalid"},
        {201, "cudaErrorDeviceUninitialized", "invalid device context"},
        {205, "cudaErrorMapBufferObjectFailed", "mapping of buffer object failed"},
        {206, "cudaErrorUnmapBufferObjectFailed", "unmapping of buffer object failed"},
        {207, "cudaErrorArrayIsMapped", "array is mapped"},
        {208, "cudaErrorAlreadyMapped", "resource already mapped"},
        {209, "cudaErrorNoKernelImageForDevice", "no kernel image is available for execution on the device"},
        {210, "cudaErrorAlreadyAcquired", "resource already acquired"},
        {211, "cudaErrorNotMapped", "resource not mapped"},
        {212, "cudaErrorNotMappedAsArray", "resource not mapped as array"},
        {213, "cudaErrorNotMappedAsPointer", "resource not mapped as pointer"},
        {214, "cudaErrorECCUncorrectable", "uncorrectable ECC error encountered"},
        {215, "cudaErrorUnsupportedLimit", "limit is not supported on this architecture"},
        {216, "cudaErrorDeviceAlreadyInUse", "exclusive-thread device already in use by a different thread"},
        {217, "cudaErrorPeerAccessUnsupported", "peer access is not supported between these two devices"},
        {218, "cudaErrorInvalidPtx", "a PTX JIT compilation failed"},
        {219, "cudaErrorInvalidGraphicsContext", "invalid OpenGL or DirectX context"},
        {220, "cudaErrorNvlinkUncorrectable", "uncorrectable NVLink error detected during the execution"},
        {221, "cudaErrorJitCompilerNotFound", "PTX JIT compiler library not found"},
        {222, "cudaErrorUnsupportedPtxVersion", "the provided PTX was compiled with an unsupported toolchain."},
        {223, "cudaErrorJitCompilationDisabled", "PTX JIT compilation was disabled"},
        {224, "cudaErrorUnsupportedExecAffinity", "the provided execution affinity is not supported"},
        {225, "cudaErrorUnsupportedDevSideSync", "the provided PTX contains unsupported call to cudaDeviceSynchronize"},
        {300, "cudaErrorInvalidSource", "device kernel image is invalid"},
        {301, "cudaErrorFileNotFound", "file not found"},
        {302, "cudaErrorSharedObjectSymbolNotFound", "shared object symbol not found"},
        {303, "cudaErrorSharedObjectInitFailed", "shared object initialization failed"},
        {304, "cudaErrorOperatingSystem", "OS call failed or operation not supported on this OS"},
        {400, "cudaErrorInvalidResourceHandle", "invalid resource handle"},
        {401, "cudaErrorIllegalState", "the operation cannot be performed in the present state"},
        {402, "cudaErrorLossyQuery", "attempted introspection would be semantically lossy"},
        {500, "cudaErrorSymbolNotFound", "named symbol not found"},
        {600, "cudaErrorNotReady", "device not ready"},
        {700, "cudaErrorIllegalAddress", "an illegal memory access was encountered"},
        {701, "cudaErrorLaunchOutOfResources", "too many resources requested for launch"},
        {702, "cudaErrorLaunchTimeout", "the launch timed out and was terminated"},
        {703, "cudaErrorLaunchIncompatibleTexturing", "launch uses incompatible texturing mode"},
        {704, "cudaErrorPeerAccessAlreadyEnabled", "peer access is already enabled"},
        {705, "cudaErrorPeerAccessNotEnabled", "peer access has not been enabled"},
        {708, "cudaErrorSetOnActiveProcess", "cannot set while device is active in this process"},
        {709, "cudaErrorContextIsDestroyed", "context is destroyed"},
        {710, "cudaErrorAssert", "device-side assert triggered"},
        {711, "cudaErrorTooManyPeers", "peer mapping resources exhausted"},
        {712, "cudaErrorHostMemoryAlreadyRegistered", "part or all of the requested memory range is already mapped"},
        {713, "cudaErrorHostMemoryNotRegistered", "pointer does not correspond to a registered memory region"},
        {714, "cudaErrorHardwareStackError", "hardware stack error"},
        {715, "cudaErrorIllegalInstruction", "an illegal instruction was encountered"},
        {716, "cudaErrorMisalignedAddress", "misaligned address"},
        {717, "cudaErrorInvalidAddressSpace", "operation not supported on global/shared address space"},
        {718, "cudaErrorInvalidPc", "invalid program counter"},
        {719, "cudaErrorLaunchFailure", "unspecified launch failure"},
        {720, "cudaErrorCooperativeLaunchTooLarge", "too many blocks in cooperative launch"},
        {800, "cudaErrorNotPermitted", "operation not permitted"},
        {801, "cudaErrorNotSupported", "operation not supported"},
        {802, "cudaErrorSystemNotReady", "system not yet initialized"},
        {803, "cudaErrorSystemDriverMismatch", "system has unsupported display driver / cuda driver combination"},
        {804, "cudaErrorCompatNotSupportedOnDevice", "forward compatibility was attempted on non supported HW"},
        {805, "cudaErrorMpsConnectionFailed", "MPS client failed to connect to the MPS control daemon or the MPS server"},
        {806, "cudaErrorMpsRpcFailure", "the remote procedural call between the MPS server and the MPS client failed"},
        {807, "cudaErrorMpsServerNotReady", "MPS server is not ready to accept new MPS client requests"},
        {808, "cudaErrorMpsMaxClientsReached", "the hardware resources required to create MPS client have been exhausted"},
        {809, "cudaErrorMpsMaxConnectionsReached", "the hardware resources required to support device connections have been exhausted"},
        {810, "cudaErrorMpsClientTerminated", "the MPS client has been terminated by the server"},
        {811, "cudaErrorCdpNotSupported", "is using CUDA Dynamic Parallelism, but the current configuration, like MPS, does not support it"},
        {812, "cudaErrorCdpVersionMismatch", "unsupported interaction between different versions of CUDA Dynamic Parallelism"},
        {900, "cudaErrorStreamCaptureUnsupported", "operation not permitted when stream is capturing"},
        {901, "cudaErrorStreamCaptureInvalidated", "operation failed due to a previous error during capture"},
        {902, "cudaErrorStreamCaptureMerge", "operation would result in a merge of separate capture sequences"},
        {903, "cudaErrorStreamCaptureUnmatched", "capture was not ended in the same stream as it began"},
        {904, "cudaErrorStreamCaptureUnjoined", "capturing stream has unjoined work"},
        {905, "cudaErrorStreamCaptureIsolation", "dependency created on uncaptured work in another stream"},
        {906, "cudaErrorStreamCaptureImplicit", "operation would make the legacy stream depend on a capturing blocking stream"},
        {907, "cudaErrorCapturedEvent", "operation not permitted on an event last recorded in a capturing stream"},
        {908, "cudaErrorStreamCaptureWrongThread", "attempt to terminate a thread-local capture sequence from another thread"},
        {909, "cudaErrorTimeout", "wait operation timed out"},
        {910, "cudaErrorGraphExecUpdateFailure", "the graph update was not performed because it included changes which violated constraints specific to instantiated graph update"},
        {911, "cudaErrorExternalDevice", "an async error has occured in external entity outside of CUDA"},
        {912, "cudaErrorInvalidClusterSize", "a kernel launch error has occurred due to cluster misconfiguration"},
        {999, "cudaErrorUnknown", "unknown error"},
        {10000, "cudaErrorApiFailureBase", "api failure base"},
    };
    // cuda_runtime_api.h: both functions return this text for unknown codes.
    static const ErrorDescription kUnrecognized = {-1, "unrecognized error code", "unrecognized error code"};
    for (const ErrorDescription& entry : kErrors) {
        if (entry.code == static_cast<int>(error)) return entry;
    }
    return kUnrecognized;
}

static cudaError_t allocDevice(void** out, size_t size) {
    if (const cudaError_t error = runtimeActivate(); error != cudaSuccess) return setLastError(error);
    // Measured: cudaMalloc(0) succeeds and returns NULL (cuMemAlloc(0) fails).
    if (size == 0) {
        *out = nullptr;
        return setLastError(cudaSuccess);
    }
    CUdeviceptr dptr;
    const CUresult result = cuMemAlloc(&dptr, size);
    if (result == CUDA_SUCCESS) *out = (void*)dptr;
    return setLastError(convertDriverError(result));
}

static cudaError_t allocManaged(void** out, size_t size, unsigned int flags) {
    if (const cudaError_t error = runtimeActivate(); error != cudaSuccess) return setLastError(error);
    CUdeviceptr dptr;
    const CUresult result = cuMemAllocManaged(&dptr, size, flags);
    if (result == CUDA_SUCCESS) *out = (void*)dptr;
    return setLastError(convertDriverError(result));
}

// Pinned host memory is page-aligned host memory tracked by the driver model.
static cudaError_t allocPinnedHost(void** out, size_t size, unsigned int flags) {
    if (const cudaError_t error = runtimeActivate(); error != cudaSuccess) return setLastError(error);
    // Measured: cudaMallocHost(0) succeeds and returns NULL.
    if (size == 0) {
        *out = nullptr;
        return setLastError(cudaSuccess);
    }
    return setLastError(convertDriverError(cuMemHostAlloc(out, size, flags)));
}

// Performs a synchronous copy in the given direction and sets last_error.
// Returns false only for an invalid direction.
static bool copyByKind(void* dst, const void* src, size_t count, cudaMemcpyKind kind) {
    CUresult result = CUDA_SUCCESS;
    switch (kind) {
        case cudaMemcpyHostToDevice:
            result = cuMemcpyHtoD((CUdeviceptr)dst, src, count);
            break;
        case cudaMemcpyDeviceToHost:
            result = cuMemcpyDtoH(dst, (CUdeviceptr)src, count);
            break;
        case cudaMemcpyDeviceToDevice:
            result = cuMemcpyDtoD((CUdeviceptr)dst, (CUdeviceptr)src, count);
            break;
        case cudaMemcpyDefault:
            result = cuMemcpy((CUdeviceptr)dst, (CUdeviceptr)src, count);
            break;
        case cudaMemcpyHostToHost:
            memcpy(dst, src, count);
            fake_gpu::GlobalState::instance().record_memcpy_h2h(count);
            break;
        default:
            last_error = cudaErrorInvalidMemcpyDirection;
            return false;
    }
    last_error = convertDriverError(result);
    return true;
}

static cudaError_t rejectKernelApi(const char* operation) {
    auto& state = fake_gpu::GlobalState::instance();
    state.initialize();
    state.record_unsupported_api(state.get_current_device(), operation, "not_executed", "error");
    return setLastError(cudaErrorNotSupported);
}

static bool submitAsyncStreamOperation(cudaStream_t stream) {
    const CUresult result = fake_gpu::cuda::submit_stream_operation((CUstream)stream);
    if (result != CUDA_SUCCESS) {
        last_error = convertDriverError(result);
        return false;
    }
    return true;
}

template <typename Properties>
static cudaError_t getDeviceProperties(Properties *prop, int device) {
    if (!prop) return setLastError(cudaErrorInvalidValue);

    // Zero out the structure
    memset(prop, 0, sizeof(Properties));

    // Get device name
    char name[256];
    CUresult result = cuDeviceGetName(name, 256, device);
    if (result != CUDA_SUCCESS) return setLastError(convertDriverError(result));
    strncpy(prop->name, name, 256);

    // Get total memory
    size_t totalMem;
    result = cuDeviceTotalMem(&totalMem, device);
    if (result == CUDA_SUCCESS) {
        prop->totalGlobalMem = totalMem;
    }

    // Get compute capability
    int major, minor;
    cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device);
    cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device);
    prop->major = major;
    prop->minor = minor;

    // Get other attributes
    cuDeviceGetAttribute(&prop->multiProcessorCount, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device);
    cuDeviceGetAttribute(&prop->maxThreadsPerBlock, CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK, device);
    cuDeviceGetAttribute(&prop->maxThreadsDim[0], CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X, device);
    cuDeviceGetAttribute(&prop->maxThreadsDim[1], CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y, device);
    cuDeviceGetAttribute(&prop->maxThreadsDim[2], CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z, device);
    cuDeviceGetAttribute(&prop->maxGridSize[0], CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X, device);
    cuDeviceGetAttribute(&prop->maxGridSize[1], CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y, device);
    cuDeviceGetAttribute(&prop->maxGridSize[2], CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z, device);
    cuDeviceGetAttribute(&prop->maxThreadsPerMultiProcessor, CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR, device);
    cuDeviceGetAttribute(&prop->warpSize, CU_DEVICE_ATTRIBUTE_WARP_SIZE, device);
    cuDeviceGetAttribute(&prop->clockRate, CU_DEVICE_ATTRIBUTE_CLOCK_RATE, device);
    cuDeviceGetAttribute(&prop->memoryClockRate, CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE, device);
    cuDeviceGetAttribute(&prop->memoryBusWidth, CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH, device);
    cuDeviceGetAttribute(&prop->l2CacheSize, CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE, device);
    cuDeviceGetAttribute((int*)&prop->sharedMemPerBlock, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK, device);
    cuDeviceGetAttribute(&prop->regsPerBlock, CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK, device);
    cuDeviceGetAttribute(&prop->pciBusID, CU_DEVICE_ATTRIBUTE_PCI_BUS_ID, device);
    cuDeviceGetAttribute(&prop->pciDeviceID, CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID, device);
    cuDeviceGetAttribute(&prop->pciDomainID, CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID, device);

    // The remaining fields mirror the cudaDevAttr values of the same name
    // (cuda_runtime_api.h, cudaGetDeviceProperties and cudaDeviceGetAttribute).
    auto attribute = [device](CUdevice_attribute attrib) {
        int value = 0;
        cuDeviceGetAttribute(&value, attrib, device);
        return value;
    };
    CUuuid uuid{};
    if (cuDeviceGetUuid(&uuid, device) == CUDA_SUCCESS) memcpy(prop->uuid, uuid.bytes, sizeof(prop->uuid));
    prop->totalConstMem = attribute(CU_DEVICE_ATTRIBUTE_TOTAL_CONSTANT_MEMORY);
    prop->memPitch = attribute(CU_DEVICE_ATTRIBUTE_MAX_PITCH);
    prop->textureAlignment = attribute(CU_DEVICE_ATTRIBUTE_TEXTURE_ALIGNMENT);
    prop->deviceOverlap = attribute(CU_DEVICE_ATTRIBUTE_GPU_OVERLAP);
    prop->kernelExecTimeoutEnabled = attribute(CU_DEVICE_ATTRIBUTE_KERNEL_EXEC_TIMEOUT);
    prop->integrated = attribute(CU_DEVICE_ATTRIBUTE_INTEGRATED);
    prop->canMapHostMemory = attribute(CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY);
    prop->computeMode = attribute(CU_DEVICE_ATTRIBUTE_COMPUTE_MODE);
    prop->concurrentKernels = attribute(CU_DEVICE_ATTRIBUTE_CONCURRENT_KERNELS);
    prop->ECCEnabled = attribute(CU_DEVICE_ATTRIBUTE_ECC_ENABLED);
    prop->tccDriver = attribute(CU_DEVICE_ATTRIBUTE_TCC_DRIVER);
    prop->asyncEngineCount = attribute(CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT);
    prop->unifiedAddressing = attribute(CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING);
    prop->persistingL2CacheMaxSize = attribute(CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE);
    prop->streamPrioritiesSupported = attribute(CU_DEVICE_ATTRIBUTE_STREAM_PRIORITIES_SUPPORTED);
    prop->globalL1CacheSupported = attribute(CU_DEVICE_ATTRIBUTE_GLOBAL_L1_CACHE_SUPPORTED);
    prop->localL1CacheSupported = attribute(CU_DEVICE_ATTRIBUTE_LOCAL_L1_CACHE_SUPPORTED);
    prop->sharedMemPerMultiprocessor = attribute(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR);
    prop->regsPerMultiprocessor = attribute(CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR);
    prop->managedMemory = attribute(CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY);
    prop->isMultiGpuBoard = attribute(CU_DEVICE_ATTRIBUTE_MULTI_GPU_BOARD);
    prop->multiGpuBoardGroupID = attribute(CU_DEVICE_ATTRIBUTE_MULTI_GPU_BOARD_GROUP_ID);
    prop->hostNativeAtomicSupported = attribute(CU_DEVICE_ATTRIBUTE_HOST_NATIVE_ATOMIC_SUPPORTED);
    prop->singleToDoublePrecisionPerfRatio = attribute(CU_DEVICE_ATTRIBUTE_SINGLE_TO_DOUBLE_PRECISION_PERF_RATIO);
    prop->pageableMemoryAccess = attribute(CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS);
    prop->concurrentManagedAccess = attribute(CU_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS);
    prop->computePreemptionSupported = attribute(CU_DEVICE_ATTRIBUTE_COMPUTE_PREEMPTION_SUPPORTED);
    prop->canUseHostPointerForRegisteredMem = attribute(CU_DEVICE_ATTRIBUTE_CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM);
    prop->cooperativeLaunch = attribute(CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH);
    prop->cooperativeMultiDeviceLaunch = attribute(CU_DEVICE_ATTRIBUTE_COOPERATIVE_MULTI_DEVICE_LAUNCH);
    prop->sharedMemPerBlockOptin = attribute(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN);
    prop->pageableMemoryAccessUsesHostPageTables =
        attribute(CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES);
    prop->directManagedMemAccessFromHost = attribute(CU_DEVICE_ATTRIBUTE_DIRECT_MANAGED_MEM_ACCESS_FROM_HOST);
    prop->maxBlocksPerMultiProcessor = attribute(CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR);
    prop->accessPolicyMaxWindowSize = attribute(CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE);
    prop->reservedSharedMemPerBlock = attribute(CU_DEVICE_ATTRIBUTE_RESERVED_SHARED_MEMORY_PER_BLOCK);

    last_error = cudaSuccess;
    FGPU_LOG("[FakeCUDART] cudaGetDeviceProperties(%d)\n", device);
    return last_error;
}

extern "C" {

// ============================================================================
// Device Management
// ============================================================================

cudaError_t cudaGetDeviceCount(int *count) {
    if (!count) return setLastError(cudaErrorInvalidValue);
    // With no visible device the real runtime returns cudaErrorNoDevice and
    // leaves *count unwritten.
    if (const cudaError_t error = runtimeInitError(); error != cudaSuccess) return setLastError(error);

    CUresult result = cuDeviceGetCount(count);
    last_error = convertDriverError(result);
    FGPU_LOG("[FakeCUDART] cudaGetDeviceCount returning %d\n", *count);
    return last_error;
}

cudaError_t cudaSetDevice(int device) {
    if (const cudaError_t error = runtimeInitError(); error != cudaSuccess) return setLastError(error);
    // Get device handle
    CUdevice cuDevice;
    CUresult result = cuDeviceGet(&cuDevice, device);
    if (result != CUDA_SUCCESS) return setLastError(convertDriverError(result));

    // CUDA 12 initializes the device's primary context here. The runtime
    // holds one reference per device however often it switches devices.
    if (const cudaError_t error = retainRuntimePrimaryContext(cuDevice); error != cudaSuccess) {
        return setLastError(error);
    }
    CUcontext context;
    result = cuDevicePrimaryCtxRetain(&context, cuDevice);
    if (result != CUDA_SUCCESS) return setLastError(convertDriverError(result));
    cuDevicePrimaryCtxRelease(cuDevice);

    // Set as current context
    result = cuCtxSetCurrent(context);
    last_error = convertDriverError(result);
    FGPU_LOG("[FakeCUDART] cudaSetDevice(%d)\n", device);
    return last_error;
}

cudaError_t cudaGetDevice(int *device) {
    if (!device) return setLastError(cudaErrorInvalidValue);
    if (const cudaError_t error = runtimeInitError(); error != cudaSuccess) return setLastError(error);

    // Get current context
    CUcontext context;
    CUresult result = cuCtxGetCurrent(&context);
    if (result != CUDA_SUCCESS) return setLastError(convertDriverError(result));

    // Get device from context
    CUdevice cuDevice;
    result = cuCtxGetDevice(&cuDevice);
    if (result != CUDA_SUCCESS) return setLastError(convertDriverError(result));

    *device = cuDevice;
    return setLastError(cudaSuccess);
}

cudaError_t cudaGetDeviceProperties(cudaDeviceProp *prop, int device) {
    return getDeviceProperties(prop, device);
}

cudaError_t cudaGetDeviceProperties_v2(cudaDevicePropV2 *prop, int device) {
    const cudaError_t result = getDeviceProperties(prop, device);
    if (result != cudaSuccess) return result;
    auto attribute = [device](CUdevice_attribute attrib) {
        int value = 0;
        cuDeviceGetAttribute(&value, attrib, device);
        return value;
    };
    prop->hostRegisterSupported = attribute(CU_DEVICE_ATTRIBUTE_HOST_REGISTER_SUPPORTED);
    prop->sparseCudaArraySupported = attribute(CU_DEVICE_ATTRIBUTE_SPARSE_CUDA_ARRAY_SUPPORTED);
    prop->hostRegisterReadOnlySupported = attribute(CU_DEVICE_ATTRIBUTE_READ_ONLY_HOST_REGISTER_SUPPORTED);
    prop->timelineSemaphoreInteropSupported = attribute(CU_DEVICE_ATTRIBUTE_TIMELINE_SEMAPHORE_INTEROP_SUPPORTED);
    prop->memoryPoolsSupported = attribute(CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED);
    prop->gpuDirectRDMASupported = attribute(CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_SUPPORTED);
    prop->gpuDirectRDMAFlushWritesOptions = attribute(CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_FLUSH_WRITES_OPTIONS);
    prop->gpuDirectRDMAWritesOrdering = attribute(CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WRITES_ORDERING);
    prop->memoryPoolSupportedHandleTypes = attribute(CU_DEVICE_ATTRIBUTE_MEMPOOL_SUPPORTED_HANDLE_TYPES);
    prop->deferredMappingCudaArraySupported = attribute(CU_DEVICE_ATTRIBUTE_DEFERRED_MAPPING_CUDA_ARRAY_SUPPORTED);
    prop->ipcEventSupported = attribute(CU_DEVICE_ATTRIBUTE_IPC_EVENT_SUPPORTED);
    prop->clusterLaunch = attribute(CU_DEVICE_ATTRIBUTE_CLUSTER_LAUNCH);
    prop->unifiedFunctionPointers = attribute(CU_DEVICE_ATTRIBUTE_UNIFIED_FUNCTION_POINTERS);
    return cudaSuccess;
}

cudaError_t cudaDeviceReset(void) {
    CUcontext context = nullptr;
    CUresult result = cuCtxGetCurrent(&context);
    if (result == CUDA_SUCCESS && context) {
        CUdevice device;
        result = cuCtxGetDevice(&device);
        if (result == CUDA_SUCCESS) result = cuDevicePrimaryCtxReset(device);
    }
    last_error = convertDriverError(result);
    FGPU_LOG("[FakeCUDART] cudaDeviceReset()\n");
    return last_error;
}

cudaError_t cudaDeviceSynchronize(void) {
    if (const cudaError_t error = runtimeActivate(); error != cudaSuccess) return setLastError(error);
    CUresult result = cuCtxSynchronize();
    last_error = convertDriverError(result);
    FGPU_LOG("[FakeCUDART] cudaDeviceSynchronize()\n");
    return last_error;
}

// ============================================================================
// Memory Management
// ============================================================================

cudaError_t cudaMalloc(void **devPtr, size_t size) {
    if (!devPtr) return setLastError(cudaErrorInvalidValue);

    if (allocDevice(devPtr, size) == cudaSuccess) {
        FGPU_LOG("[FakeCUDART] cudaMalloc allocated %zu bytes at %p\n", size, *devPtr);
    }
    return last_error;
}

cudaError_t cudaFree(void *devPtr) {
    // cudaFree(NULL) is the customary way to initialize the runtime.
    if (const cudaError_t error = runtimeActivate(); error != cudaSuccess) return setLastError(error);
    if (!devPtr) return setLastError(cudaSuccess);

    CUresult result = cuMemFree((CUdeviceptr)devPtr);
    last_error = convertDriverError(result);
    FGPU_LOG("[FakeCUDART] cudaFree(%p)\n", devPtr);
    return last_error;
}

cudaError_t cudaMallocAsync(void **devPtr, size_t size, cudaStream_t stream) {
    if (!devPtr) return setLastError(cudaErrorInvalidValue);
    if (!validateStreamArgument(stream)) {
        return last_error;
    }

    if (allocDevice(devPtr, size) == cudaSuccess) {
        FGPU_LOG("[FakeCUDART] cudaMallocAsync allocated %zu bytes at %p\n", size, *devPtr);
        submitAsyncStreamOperation(stream);
    }
    return last_error;
}

cudaError_t cudaFreeAsync(void *devPtr, cudaStream_t stream) {
    if (!validateStreamArgument(stream)) {
        return last_error;
    }
    if (!devPtr) return setLastError(cudaSuccess);

    CUresult result = cuMemFree((CUdeviceptr)devPtr);
    last_error = convertDriverError(result);
    if (last_error == cudaSuccess && !submitAsyncStreamOperation(stream)) {
        return last_error;
    }
    FGPU_LOG("[FakeCUDART] cudaFreeAsync(%p)\n", devPtr);
    return last_error;
}

cudaError_t cudaMemcpy(void *dst, const void *src, size_t count, cudaMemcpyKind kind) {
    if (!copyByKind(dst, src, count, kind)) return last_error;
    FGPU_LOG("[FakeCUDART] cudaMemcpy count=%zu kind=%d\n", count, kind);
    return last_error;
}

cudaError_t cudaMemcpyAsync(void *dst, const void *src, size_t count, cudaMemcpyKind kind, cudaStream_t stream) {
    if (!validateStreamArgument(stream)) {
        return last_error;
    }
    if (fake_gpu::cuda::graph::stream_is_capturing(stream)) {
        return setLastError(fake_gpu::cuda::graph::capture_memcpy_1d(stream, dst, src, count, kind));
    }

    // Simplified: execute synchronously after validating the stream handle.
    if (copyByKind(dst, src, count, kind) && last_error == cudaSuccess) {
        submitAsyncStreamOperation(stream);
    }
    return last_error;
}

cudaError_t cudaMemcpyPeer(void *dst, int dstDevice, const void *src, int srcDevice, size_t count) {
    last_error = convertDriverError(static_cast<CUresult>(fake_gpu::kernel::copy(dst, src, count)));
    if (last_error != cudaSuccess) return last_error;
    fake_gpu::GlobalState::instance().record_memcpy_peer(dstDevice, srcDevice, count);
    FGPU_LOG("[FakeCUDART] cudaMemcpyPeer count=%zu from device %d to device %d\n", count, srcDevice, dstDevice);
    return last_error;
}

cudaError_t cudaMemcpyPeerAsync(void *dst, int dstDevice, const void *src, int srcDevice, size_t count, cudaStream_t stream) {
    if (!validateStreamArgument(stream)) {
        return last_error;
    }

    last_error = convertDriverError(static_cast<CUresult>(fake_gpu::kernel::copy(dst, src, count)));
    if (last_error != cudaSuccess) return last_error;
    fake_gpu::GlobalState::instance().record_memcpy_peer(dstDevice, srcDevice, count);
    if (!submitAsyncStreamOperation(stream)) {
        return last_error;
    }
    FGPU_LOG("[FakeCUDART] cudaMemcpyPeerAsync count=%zu from device %d to device %d\n", count, srcDevice, dstDevice);
    return last_error;
}

cudaError_t cudaMemset(void *devPtr, int value, size_t count) {
    last_error = convertDriverError(cuMemsetD8((CUdeviceptr)devPtr, static_cast<unsigned char>(value), count));
    FGPU_LOG("[FakeCUDART] cudaMemset ptr=%p value=%d count=%zu\n", devPtr, value, count);
    return last_error;
}

cudaError_t cudaMemsetAsync(void *devPtr, int value, size_t count, cudaStream_t stream) {
    if (!validateStreamArgument(stream)) {
        return last_error;
    }
    if (fake_gpu::cuda::graph::stream_is_capturing(stream)) {
        return setLastError(fake_gpu::cuda::graph::capture_memset_1d(stream, devPtr, value, count));
    }

    last_error = convertDriverError(cuMemsetD8((CUdeviceptr)devPtr, static_cast<unsigned char>(value), count));
    if (last_error == cudaSuccess) submitAsyncStreamOperation(stream);
    return last_error;
}

cudaError_t cudaMemGetInfo(size_t *free, size_t *total) {
    if (const cudaError_t error = runtimeActivate(); error != cudaSuccess) return setLastError(error);
    CUresult result = cuMemGetInfo(free, total);
    return setLastError(convertDriverError(result));
}

// ============================================================================
// Stream Management
// ============================================================================

cudaError_t cudaStreamCreate(cudaStream_t *pStream) {
    if (!pStream) return setLastError(cudaErrorInvalidValue);
    if (const cudaError_t error = runtimeActivate(); error != cudaSuccess) return setLastError(error);

    CUresult result = cuStreamCreate((CUstream*)pStream, 0);
    last_error = convertDriverError(result);
    FGPU_LOG("[FakeCUDART] cudaStreamCreate\n");
    return last_error;
}

cudaError_t cudaStreamDestroy(cudaStream_t stream) {
    if (lookupCaptureState(stream).active) return setLastError(cudaErrorInvalidValue);
    CUresult result = cuStreamDestroy((CUstream)stream);
    last_error = convertDriverError(result);
    if (last_error == cudaSuccess) {
        clearCaptureState(stream);
    }
    FGPU_LOG("[FakeCUDART] cudaStreamDestroy\n");
    return last_error;
}

cudaError_t cudaStreamSynchronize(cudaStream_t stream) {
    CUresult result = cuStreamSynchronize((CUstream)stream);
    last_error = convertDriverError(result);
    FGPU_LOG("[FakeCUDART] cudaStreamSynchronize\n");
    return last_error;
}

cudaError_t cudaStreamQuery(cudaStream_t stream) {
    CUresult result = cuStreamQuery((CUstream)stream);
    return setLastError(convertDriverError(result));
}

// ============================================================================
// Event Management
// ============================================================================

cudaError_t cudaEventCreate(cudaEvent_t *event) {
    if (!event) return setLastError(cudaErrorInvalidValue);
    if (const cudaError_t error = runtimeActivate(); error != cudaSuccess) return setLastError(error);

    CUresult result = cuEventCreate((CUevent*)event, 0);
    last_error = convertDriverError(result);
    FGPU_LOG("[FakeCUDART] cudaEventCreate\n");
    return last_error;
}

cudaError_t cudaEventDestroy(cudaEvent_t event) {
    CUresult result = cuEventDestroy((CUevent)event);
    last_error = convertDriverError(result);
    FGPU_LOG("[FakeCUDART] cudaEventDestroy\n");
    return last_error;
}

cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream) {
    CUresult result = cuEventRecord((CUevent)event, (CUstream)stream);
    return setLastError(convertDriverError(result));
}

cudaError_t cudaEventSynchronize(cudaEvent_t event) {
    CUresult result = cuEventSynchronize((CUevent)event);
    return setLastError(convertDriverError(result));
}

cudaError_t cudaEventQuery(cudaEvent_t event) {
    CUresult result = cuEventQuery((CUevent)event);
    return setLastError(convertDriverError(result));
}

cudaError_t cudaEventElapsedTime(float *ms, cudaEvent_t start, cudaEvent_t end) {
    if (!ms) return setLastError(cudaErrorInvalidValue);

    CUresult result = cuEventElapsedTime(ms, (CUevent)start, (CUevent)end);
    return setLastError(convertDriverError(result));
}

cudaError_t cudaEventRecordWithFlags(cudaEvent_t event, cudaStream_t stream, unsigned int flags) {
    CUresult result = cuEventRecord((CUevent)event, (CUstream)stream);
    return setLastError(convertDriverError(result));
}

// ============================================================================
// Error Handling
// ============================================================================

cudaError_t cudaGetLastError(void) {
    const cudaError_t err = last_error.recorded;
    last_error.recorded = cudaSuccess;  // Clear error
    FGPU_LOG("[FakeCUDART] cudaGetLastError returning %d\n", err);
    return err;
}

cudaError_t cudaPeekAtLastError(void) {
    FGPU_LOG("[FakeCUDART] cudaPeekAtLastError returning %d\n", last_error.recorded);
    return last_error.recorded;
}

const char* cudaGetErrorString(cudaError_t error) {
    return describeError(error).text;
}

const char* cudaGetErrorName(cudaError_t error) {
    return describeError(error).name;
}

// ============================================================================
// Version Management
// ============================================================================

cudaError_t cudaRuntimeGetVersion(int *runtimeVersion) {
    if (!runtimeVersion) return setLastError(cudaErrorInvalidValue);

    *runtimeVersion = FAKEGPU_CUDA_RUNTIME_VERSION;
    last_error = cudaSuccess;
    FGPU_LOG("[FakeCUDART] cudaRuntimeGetVersion returning %d\n", *runtimeVersion);
    return last_error;
}

cudaError_t cudaDriverGetVersion(int *driverVersion) {
    if (!driverVersion) return setLastError(cudaErrorInvalidValue);

    CUresult result = cuDriverGetVersion(driverVersion);
    last_error = convertDriverError(result);
    FGPU_LOG("[FakeCUDART] cudaDriverGetVersion returning %d\n", *driverVersion);
    return last_error;
}

// ============================================================================
// Kernel Launch
// ============================================================================

cudaError_t cudaLaunchKernel(const void *func, dim3 gridDim, dim3 blockDim,
                             void **args, size_t sharedMem, cudaStream_t stream) {
    if (!validateStreamArgument(stream)) {
        return last_error;
    }
    if (fake_gpu::cuda::graph::stream_is_capturing(stream)) {
        return setLastError(fake_gpu::cuda::graph::capture_kernel(
            stream, func, gridDim, blockDim, args, sharedMem, graphCallbacks()));
    }
    return launchRegisteredKernel(func, gridDim, blockDim, args, sharedMem, stream);
}

// cuda_runtime_api.h: the driver function behind a registered kernel stub;
// cudaErrorInvalidDeviceFunction for anything else.
cudaError_t cudaGetFuncBySymbol(void **functionPtr, const void *symbolPtr) {
    if (!functionPtr) return setLastError(cudaErrorInvalidValue);
    if (const cudaError_t error = runtimeActivate(); error != cudaSuccess) return setLastError(error);
    auto& registry = runtimeRegistry();
    std::lock_guard<std::mutex> lock(registry.mutex);
    const auto found = registry.functions.find(symbolPtr);
    if (found == registry.functions.end()) return setLastError(cudaErrorInvalidDeviceFunction);
    const auto& loaded = currentModule(*found->second.owner);
    if (loaded.status != CUDA_SUCCESS) return setLastError(convertDriverError(loaded.status));
    CUfunction function = nullptr;
    const CUresult resolved = cuModuleGetFunction(&function, loaded.module, found->second.name.c_str());
    if (resolved != CUDA_SUCCESS) return setLastError(convertDriverError(resolved));
    *functionPtr = function;
    return cudaSuccess;
}

cudaError_t cudaConfigureCall(dim3 gridDim, dim3 blockDim, size_t sharedMem, cudaStream_t stream) {
    if (!validateStreamArgument(stream)) {
        return last_error;
    }
    FGPU_LOG("[FakeCUDART] cudaConfigureCall (stub)\n");
    if (rejectUnsupportedApi(
            "cudaConfigureCall", "launch_configuration_not_materialized")) {
        return last_error;
    }
    submitAsyncStreamOperation(stream);
    return last_error;
}

cudaError_t cudaSetupArgument(const void *arg, size_t size, size_t offset) {
    rejectUnsupportedApi("cudaSetupArgument", "launch_argument_not_materialized");
    return last_error;
}

cudaError_t cudaLaunch(const void *func) {
    return rejectKernelApi("cudaLaunch");
}

cudaError_t cudaLaunchKernelExC(const void *config, const void *func, void **args) {
    struct LaunchConfig {
        dim3 grid;
        dim3 block;
        size_t shared_bytes;
        cudaStream_t stream;
        const void* attributes;
        unsigned num_attributes;
    };
    if (!config) return last_error = cudaErrorInvalidValue;
    const auto& launch = *static_cast<const LaunchConfig*>(config);
    if (launch.num_attributes) return rejectKernelApi("cudaLaunchKernelExC.attributes");
    return cudaLaunchKernel(func, launch.grid, launch.block, args, launch.shared_bytes, launch.stream);
}

cudaError_t cudaLaunchHostFunc(cudaStream_t stream, void (*fn)(void *userData), void *userData) {
    if (!validateStreamArgument(stream)) {
        return last_error;
    }
    if (fake_gpu::cuda::graph::stream_is_capturing(stream)) {
        return setLastError(fake_gpu::cuda::graph::capture_host(stream, fn, userData));
    }

    // Simplified: just execute the function directly after validating the stream handle.
    if (fn) {
        fn(userData);
    }
    last_error = cudaSuccess;
    if (!submitAsyncStreamOperation(stream)) {
        return last_error;
    }
    FGPU_LOG("[FakeCUDART] cudaLaunchHostFunc (executed host function)\n");
    return last_error;
}

// ============================================================================
// Host Memory
// ============================================================================

cudaError_t cudaMallocHost(void **ptr, size_t size) {
    if (!ptr) return setLastError(cudaErrorInvalidValue);

    if (allocPinnedHost(ptr, size, 0) == cudaSuccess) {
        FGPU_LOG("[FakeCUDART] cudaMallocHost allocated %zu bytes\n", size);
    }
    return last_error;
}

cudaError_t cudaFreeHost(void *ptr) {
    // Only memory from cudaMallocHost/cudaHostAlloc is released; anything
    // else is rejected without being passed to free().
    last_error = convertDriverError(cuMemFreeHost(ptr));
    FGPU_LOG("[FakeCUDART] cudaFreeHost(%p)\n", ptr);
    return last_error;
}

cudaError_t cudaHostAlloc(void **pHost, size_t size, unsigned int flags) {
    if (!pHost) return setLastError(cudaErrorInvalidValue);

    if (allocPinnedHost(pHost, size, flags) == cudaSuccess) {
        FGPU_LOG("[FakeCUDART] cudaHostAlloc allocated %zu bytes\n", size);
    }
    return last_error;
}

cudaError_t cudaHostRegister(void *ptr, size_t size, unsigned int flags) {
    if (const cudaError_t error = runtimeActivate(); error != cudaSuccess) return setLastError(error);
    last_error = convertDriverError(cuMemHostRegister(ptr, size, flags));
    FGPU_LOG("[FakeCUDART] cudaHostRegister ptr=%p size=%zu flags=%u\n", ptr, size, flags);
    return last_error;
}

cudaError_t cudaHostUnregister(void *ptr) {
    last_error = convertDriverError(cuMemHostUnregister(ptr));
    FGPU_LOG("[FakeCUDART] cudaHostUnregister ptr=%p\n", ptr);
    return last_error;
}

cudaError_t cudaHostGetDevicePointer(void **pDevice, void *pHost, unsigned int flags) {
    if (!pDevice) return setLastError(cudaErrorInvalidValue);
    if (const cudaError_t error = runtimeActivate(); error != cudaSuccess) return setLastError(error);
    CUdeviceptr device = 0;
    last_error = convertDriverError(cuMemHostGetDevicePointer(&device, pHost, flags));
    if (last_error == cudaSuccess) *pDevice = reinterpret_cast<void*>(device);
    return last_error;
}

cudaError_t cudaHostGetFlags(unsigned int *pFlags, void *pHost) {
    return setLastError(convertDriverError(cuMemHostGetFlags(pFlags, pHost)));
}

// ============================================================================
// Peer Access
// ============================================================================

// Peer access follows the modeled NVLink/PCIe topology (FAKEGPU_SLOTS,
// FAKEGPU_NVLINK_FABRIC); without one every pair of devices has access.
static bool modeled_peer_access(int device, int peerDevice, cudaError_t& error) {
    fake_gpu::GlobalState& state = fake_gpu::GlobalState::instance();
    state.initialize();
    const int count = state.get_device_count();
    if (device < 0 || device >= count || peerDevice < 0 || peerDevice >= count) {
        error = cudaErrorInvalidDevice;
        return false;
    }
    error = cudaSuccess;
    // The topology is indexed by physical device, not CUDA ordinal.
    return state.snapshot_device_topology().can_access_peer(
        state.physical_index(device), state.physical_index(peerDevice));
}

cudaError_t cudaDeviceCanAccessPeer(int *canAccessPeer, int device, int peerDevice) {
    if (!canAccessPeer) return setLastError(cudaErrorInvalidValue);
    cudaError_t error = cudaSuccess;
    const bool allowed = modeled_peer_access(device, peerDevice, error);
    if (error != cudaSuccess) return setLastError(error);
    *canAccessPeer = allowed ? 1 : 0;
    return setLastError(cudaSuccess);
}

cudaError_t cudaDeviceEnablePeerAccess(int peerDevice, unsigned int flags) {
    (void)flags;
    cudaError_t error = cudaSuccess;
    const int device = fake_gpu::GlobalState::instance().get_current_device();
    const bool allowed = modeled_peer_access(device, peerDevice, error);
    last_error = error != cudaSuccess ? error : allowed ? cudaSuccess : cudaErrorPeerAccessUnsupported;
    FGPU_LOG("[FakeCUDART] cudaDeviceEnablePeerAccess(%d -> %d) = %d\n", device, peerDevice, last_error.result);
    return last_error;
}

cudaError_t cudaDeviceDisablePeerAccess(int peerDevice) {
    // Simplified: just succeed
    last_error = cudaSuccess;
    FGPU_LOG("[FakeCUDART] cudaDeviceDisablePeerAccess(%d)\n", peerDevice);
    return last_error;
}

// ============================================================================
// Driver Entry Point (CUDA 12+)
// ============================================================================

cudaError_t cudaGetDriverEntryPointByVersion(const char *symbol, void **funcPtr, unsigned int cudaVersion, unsigned long long flags, int *driverStatus) {
    if (!symbol || !funcPtr) return setLastError(cudaErrorInvalidValue);

    CUresult result = cuGetProcAddress_v2(symbol, funcPtr, cudaVersion, flags, driverStatus);

    return setLastError(convertDriverError(result));
}

// CUDA 12 added the optional driverStatus argument (cuda_runtime_api.h).
cudaError_t cudaGetDriverEntryPoint(const char *symbol, void **funcPtr, unsigned long long flags, int *driverStatus) {
    return cudaGetDriverEntryPointByVersion(symbol, funcPtr, 12000, flags, driverStatus);
}

// ============================================================================
// Additional Stream Management
// ============================================================================

cudaError_t cudaStreamCreateWithFlags(cudaStream_t *pStream, unsigned int flags) {
    if (!pStream) return setLastError(cudaErrorInvalidValue);
    if (const cudaError_t error = runtimeActivate(); error != cudaSuccess) return setLastError(error);

    CUresult result = cuStreamCreate((CUstream*)pStream, flags);
    last_error = convertDriverError(result);
    FGPU_LOG("[FakeCUDART] cudaStreamCreateWithFlags flags=%u\n", flags);
    return last_error;
}

cudaError_t cudaStreamCreateWithPriority(cudaStream_t *pStream, unsigned int flags, int priority) {
    if (!pStream) return setLastError(cudaErrorInvalidValue);
    if (const cudaError_t error = runtimeActivate(); error != cudaSuccess) return setLastError(error);

    // Priorities are clamped to cudaDeviceGetStreamPriorityRange.
    CUresult result = cuStreamCreateWithPriority((CUstream*)pStream, flags, priority);
    last_error = convertDriverError(result);
    FGPU_LOG("[FakeCUDART] cudaStreamCreateWithPriority flags=%u priority=%d\n", flags, priority);
    return last_error;
}

cudaError_t cudaStreamGetFlags(cudaStream_t hStream, unsigned int *flags) {
    if (!flags) return setLastError(cudaErrorInvalidValue);

    CUresult result = cuStreamGetFlags((CUstream)hStream, flags);
    return setLastError(convertDriverError(result));
}

cudaError_t cudaStreamGetPriority(cudaStream_t hStream, int *priority) {
    if (!priority) return setLastError(cudaErrorInvalidValue);

    CUresult result = cuStreamGetPriority((CUstream)hStream, priority);
    return setLastError(convertDriverError(result));
}

cudaError_t cudaStreamGetId(cudaStream_t hStream, unsigned long long *streamId) {
    return setLastError(convertDriverError(cuStreamGetId((CUstream)hStream, streamId)));
}

// cudaStreamAttrID and cudaStreamAttrValue are the launch attribute ids and
// the 64-byte value union the driver uses.
cudaError_t cudaStreamGetAttribute(cudaStream_t hStream, int attr, void *value_out) {
    return setLastError(convertDriverError(cuStreamGetAttribute(
        (CUstream)hStream, static_cast<CUlaunchAttributeID>(attr), static_cast<CUlaunchAttributeValue*>(value_out))));
}

cudaError_t cudaStreamSetAttribute(cudaStream_t hStream, int attr, const void *value) {
    return setLastError(convertDriverError(cuStreamSetAttribute(
        (CUstream)hStream, static_cast<CUlaunchAttributeID>(attr), static_cast<const CUlaunchAttributeValue*>(value))));
}

cudaError_t cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t event, unsigned int flags) {
    CUresult result = cuStreamWaitEvent((CUstream)stream, (CUevent)event, flags);
    return setLastError(convertDriverError(result));
}

cudaError_t cudaStreamAddCallback(cudaStream_t stream, void (*callback)(cudaStream_t stream, cudaError_t status, void *userData), void *userData, unsigned int flags) {
    if (!validateStreamArgument(stream)) {
        return last_error;
    }

    if (rejectUnsupportedApi("cudaStreamAddCallback", "callback_not_registered")) {
        return last_error;
    }
    FGPU_LOG("[FakeCUDART] cudaStreamAddCallback (stub)\n");
    return last_error;
}

cudaError_t cudaStreamUpdateCaptureDependencies(cudaStream_t stream, cudaGraphNode_t *dependencies, size_t numDependencies, unsigned int flags) {
    if (!validateStreamArgument(stream)) {
        return last_error;
    }
    const cudaError_t status = fake_gpu::cuda::graph::stream_update_capture_dependencies(
        stream, dependencies, numDependencies, flags);
    FGPU_LOG("[FakeCUDART] cudaStreamUpdateCaptureDependencies num=%zu flags=%u status=%d\n",
             numDependencies, flags, status);
    return setLastError(status);
}

// ============================================================================
// Additional Event Management
// ============================================================================

cudaError_t cudaEventCreateWithFlags(cudaEvent_t *event, unsigned int flags) {
    if (!event) return setLastError(cudaErrorInvalidValue);
    if (const cudaError_t error = runtimeActivate(); error != cudaSuccess) return setLastError(error);

    CUresult result = cuEventCreate((CUevent*)event, flags);
    last_error = convertDriverError(result);
    FGPU_LOG("[FakeCUDART] cudaEventCreateWithFlags flags=%u\n", flags);
    return last_error;
}

// ============================================================================
// Occupancy Calculation
// ============================================================================

// The same occupancy model as cuOccupancyMaxActiveBlocksPerMultiprocessor;
// the runtime and the driver agreed on every measured configuration.
cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(int *numBlocks, const void *func, int blockSize, size_t dynamicSMemSize) {
    return cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(numBlocks, func, blockSize, dynamicSMemSize, 0);
}

cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(int *numBlocks, const void *func, int blockSize, size_t dynamicSMemSize, unsigned int flags) {
    if (const cudaError_t error = runtimeActivate(); error != cudaSuccess) return setLastError(error);
    const int device = fake_gpu::GlobalState::instance().get_current_device();
    return setLastError(convertDriverError(
        fake_gpu::cuda::model_occupancy(numBlocks, device, blockSize, dynamicSMemSize, flags)));
}

// ============================================================================
// Device Attributes
// ============================================================================

cudaError_t cudaDeviceGetAttribute(int *value, int attr, int device) {
    if (!value) return setLastError(cudaErrorInvalidValue);

    CUresult result = cuDeviceGetAttribute(value, (CUdevice_attribute)attr, device);
    return setLastError(convertDriverError(result));
}

// The runtime and the driver share one set of context limits (measured: a
// cuCtxSetLimit is visible through cudaDeviceGetLimit).
cudaError_t cudaDeviceGetLimit(size_t *pValue, int limit) {
    if (!pValue) return setLastError(cudaErrorInvalidValue);
    if (const cudaError_t error = runtimeActivate(); error != cudaSuccess) return setLastError(error);
    return setLastError(convertDriverError(cuCtxGetLimit(pValue, static_cast<CUlimit>(limit))));
}

cudaError_t cudaDeviceSetLimit(int limit, size_t value) {
    if (const cudaError_t error = runtimeActivate(); error != cudaSuccess) return setLastError(error);
    return setLastError(convertDriverError(cuCtxSetLimit(static_cast<CUlimit>(limit), value)));
}

cudaError_t cudaDeviceGetCacheConfig(int *pCacheConfig) {
    if (!pCacheConfig) return setLastError(cudaErrorInvalidValue);

    *pCacheConfig = 0;  // cudaFuncCachePreferNone
    return setLastError(cudaSuccess);
}

cudaError_t cudaDeviceSetCacheConfig(int cacheConfig) {
    return setLastError(cudaSuccess);
}

cudaError_t cudaDeviceGetSharedMemConfig(int *pConfig) {
    if (!pConfig) return setLastError(cudaErrorInvalidValue);

    *pConfig = 0;
    return setLastError(cudaSuccess);
}

cudaError_t cudaDeviceSetSharedMemConfig(int config) {
    return setLastError(cudaSuccess);
}

// Same range as cuCtxGetStreamPriorityRange; either pointer may be NULL.
cudaError_t cudaDeviceGetStreamPriorityRange(int *leastPriority, int *greatestPriority) {
    return setLastError(convertDriverError(cuCtxGetStreamPriorityRange(leastPriority, greatestPriority)));
}

// ============================================================================
// Additional Memory Management
// ============================================================================

cudaError_t cudaMallocPitch(void **devPtr, size_t *pitch, size_t width, size_t height) {
    if (!devPtr || !pitch) return setLastError(cudaErrorInvalidValue);

    constexpr size_t alignment = 512;
    constexpr size_t max_size = std::numeric_limits<size_t>::max();
    if (width > max_size - (alignment - 1)) return setLastError(cudaErrorMemoryAllocation);
    const size_t row_bytes = (width + alignment - 1) & ~(alignment - 1);
    if (height && row_bytes > max_size / height) return setLastError(cudaErrorMemoryAllocation);

    const cudaError_t result = allocDevice(devPtr, row_bytes * height);
    if (result == cudaSuccess) *pitch = row_bytes;
    return result;
}

cudaError_t cudaMalloc3D(cudaPitchedPtr *pitchedDevPtr, cudaExtent extent) {
    if (!pitchedDevPtr) return setLastError(cudaErrorInvalidValue);
    if (extent.depth && extent.height > std::numeric_limits<size_t>::max() / extent.depth) {
        return setLastError(cudaErrorMemoryAllocation);
    }
    cudaPitchedPtr volume{nullptr, 0, extent.width, extent.height};
    const cudaError_t result = cudaMallocPitch(&volume.ptr, &volume.pitch, extent.width, extent.height * extent.depth);
    if (result == cudaSuccess) *pitchedDevPtr = volume;
    return result;
}

cudaError_t cudaMallocManaged(void **devPtr, size_t size, unsigned int flags) {
    if (!devPtr) return setLastError(cudaErrorInvalidValue);

    if (allocManaged(devPtr, size, flags) == cudaSuccess) {
        FGPU_LOG("[FakeCUDART] cudaMallocManaged allocated %zu bytes\n", size);
    }
    return last_error;
}

cudaError_t cudaMallocArray(void **array, const void *desc, size_t width, size_t height, unsigned int flags) {
    if (!array) return setLastError(cudaErrorInvalidValue);

    // Simplified: allocate linear memory
    size_t size = width * height * 4;  // Assume 4 bytes per element
    *array = malloc(size);
    if (!*array) return setLastError(cudaErrorMemoryAllocation);

    last_error = cudaSuccess;
    FGPU_LOG("[FakeCUDART] cudaMallocArray allocated %zu bytes\n", size);
    return last_error;
}

cudaError_t cudaFreeArray(void *array) {
    free(array);
    last_error = cudaSuccess;
    FGPU_LOG("[FakeCUDART] cudaFreeArray\n");
    return last_error;
}

cudaError_t cudaMemcpy2D(void *dst, size_t dpitch, const void *src, size_t spitch, size_t width, size_t height, cudaMemcpyKind kind) {
    if (!width || !height) return setLastError(cudaSuccess);
    if (width > dpitch || width > spitch) return setLastError(cudaErrorInvalidValue);
    for (size_t i = 0; i < height; i++) {
        const char *srcRow = (const char*)src + i * spitch;
        char *dstRow = (char*)dst + i * dpitch;
        const auto result = cudaMemcpy(dstRow, srcRow, width, kind);
        if (result != cudaSuccess) return result;
    }

    return setLastError(cudaSuccess);
}

cudaError_t cudaMemcpy2DAsync(void *dst, size_t dpitch, const void *src, size_t spitch, size_t width, size_t height, cudaMemcpyKind kind, cudaStream_t stream) {
    if (!validateStreamArgument(stream)) {
        return last_error;
    }

    if (cudaMemcpy2D(dst, dpitch, src, spitch, width, height, kind) == cudaSuccess) {
        submitAsyncStreamOperation(stream);
    }
    return last_error;
}

static cudaError_t validatePitchedRegion(const cudaPitchedPtr& ptr, cudaPos pos, cudaExtent extent) {
    if (!ptr.ptr) return cudaErrorInvalidValue;
    if (pos.x > ptr.pitch || extent.width > ptr.pitch - pos.x) return cudaErrorInvalidValue;
    if (!ptr.ysize && extent.depth > 1) return cudaErrorInvalidPitchValue;
    if (ptr.ysize && (pos.y > ptr.ysize || extent.height > ptr.ysize - pos.y)) return cudaErrorInvalidValue;

    // cudaPitchedPtr has no depth field. Check the last row against the backing
    // allocation when it is tracked, or against the addressable range for host memory.
    size_t available = std::numeric_limits<size_t>::max() - reinterpret_cast<uintptr_t>(ptr.ptr);
    int device = 0;
    fake_gpu::GlobalState::instance().get_allocation_info(ptr.ptr, available, device);
    const size_t row_end = pos.x + extent.width;
    if (available < row_end) return cudaErrorInvalidValue;
    const size_t max_row = (available - row_end) / ptr.pitch;
    if (pos.y > max_row || extent.height - 1 > max_row - pos.y) return cudaErrorInvalidValue;
    if (ptr.ysize) {
        const size_t max_z = (max_row - pos.y - (extent.height - 1)) / ptr.ysize;
        if (pos.z > max_z || extent.depth - 1 > max_z - pos.z) return cudaErrorInvalidValue;
    }
    return cudaSuccess;
}

static char* pitchedSlice(const cudaPitchedPtr& ptr, cudaPos pos, size_t slice) {
    return static_cast<char*>(ptr.ptr) + ((pos.z + slice) * ptr.ysize + pos.y) * ptr.pitch + pos.x;
}

static cudaError_t copyPitchedVolume(const cudaMemcpy3DParms *p) {
    if (!p) return setLastError(cudaErrorInvalidValue);
    const cudaExtent extent = p->extent;
    if (!extent.width || !extent.height || !extent.depth) return setLastError(cudaSuccess);
    const cudaError_t src_status = validatePitchedRegion(p->srcPtr, p->srcPos, extent);
    if (src_status != cudaSuccess) return setLastError(src_status);
    const cudaError_t dst_status = validatePitchedRegion(p->dstPtr, p->dstPos, extent);
    if (dst_status != cudaSuccess) return setLastError(dst_status);

    for (size_t z = 0; z < extent.depth; ++z) {
        const cudaError_t result = cudaMemcpy2D(
            pitchedSlice(p->dstPtr, p->dstPos, z), p->dstPtr.pitch,
            pitchedSlice(p->srcPtr, p->srcPos, z), p->srcPtr.pitch,
            extent.width, extent.height, p->kind);
        if (result != cudaSuccess) return result;
    }
    return setLastError(cudaSuccess);
}

cudaError_t cudaMemcpy3D(const cudaMemcpy3DParms *p) {
    if (p && (p->srcArray || p->dstArray)) {
        rejectUnsupportedApi("cudaMemcpy3D", "cuda_array_not_copied");
        return last_error;
    }
    return copyPitchedVolume(p);
}

cudaError_t cudaMemcpy3DAsync(const cudaMemcpy3DParms *p, cudaStream_t stream) {
    if (!validateStreamArgument(stream)) return last_error;
    if (p && (p->srcArray || p->dstArray)) {
        rejectUnsupportedApi("cudaMemcpy3DAsync", "cuda_array_not_copied");
    } else {
        copyPitchedVolume(p);
    }
    if (last_error == cudaSuccess) submitAsyncStreamOperation(stream);
    return last_error;
}

cudaError_t cudaMemcpyToSymbol(const void *symbol, const void *src, size_t count, size_t offset, cudaMemcpyKind kind) {
    if (kind != cudaMemcpyHostToDevice && kind != cudaMemcpyDeviceToDevice && kind != cudaMemcpyDefault)
        return last_error = cudaErrorInvalidMemcpyDirection;
    CUdeviceptr pointer = 0;
    size_t size = 0;
    last_error = convertSymbolError(lookupSymbol(symbol, pointer, size));
    if (last_error != cudaSuccess) return last_error;
    if (offset > size || count > size - offset) return last_error = cudaErrorInvalidValue;
    return cudaMemcpy(reinterpret_cast<void*>(pointer + offset), src, count, kind);
}

cudaError_t cudaMemcpyFromSymbol(void *dst, const void *symbol, size_t count, size_t offset, cudaMemcpyKind kind) {
    if (kind != cudaMemcpyDeviceToHost && kind != cudaMemcpyDeviceToDevice && kind != cudaMemcpyDefault)
        return last_error = cudaErrorInvalidMemcpyDirection;
    CUdeviceptr pointer = 0;
    size_t size = 0;
    last_error = convertSymbolError(lookupSymbol(symbol, pointer, size));
    if (last_error != cudaSuccess) return last_error;
    if (offset > size || count > size - offset) return last_error = cudaErrorInvalidValue;
    return cudaMemcpy(dst, reinterpret_cast<void*>(pointer + offset), count, kind);
}

// The copies run synchronously, like cudaMemcpyAsync, and are recorded on
// the stream. Errors match the synchronous calls (measured).
cudaError_t cudaMemcpyToSymbolAsync(const void *symbol, const void *src, size_t count, size_t offset,
                                    cudaMemcpyKind kind, cudaStream_t stream) {
    if (!validateStreamArgument(stream)) return last_error;
    if (cudaMemcpyToSymbol(symbol, src, count, offset, kind) == cudaSuccess) submitAsyncStreamOperation(stream);
    return last_error;
}

cudaError_t cudaMemcpyFromSymbolAsync(void *dst, const void *symbol, size_t count, size_t offset,
                                      cudaMemcpyKind kind, cudaStream_t stream) {
    if (!validateStreamArgument(stream)) return last_error;
    if (cudaMemcpyFromSymbol(dst, symbol, count, offset, kind) == cudaSuccess) submitAsyncStreamOperation(stream);
    return last_error;
}

cudaError_t cudaGetSymbolAddress(void** pointer, const void* symbol) {
    if (!pointer) return last_error = cudaErrorInvalidValue;
    CUdeviceptr address = 0;
    size_t size = 0;
    last_error = convertSymbolError(lookupSymbol(symbol, address, size));
    if (last_error == cudaSuccess) *pointer = reinterpret_cast<void*>(address);
    return last_error;
}

cudaError_t cudaGetSymbolSize(size_t* size, const void* symbol) {
    if (!size) return last_error = cudaErrorInvalidValue;
    CUdeviceptr address = 0;
    last_error = convertSymbolError(lookupSymbol(symbol, address, *size));
    return last_error;
}

cudaError_t cudaMemAdvise(const void *devPtr, size_t count, int advice, int device) {
    // Simplified: just succeed
    return setLastError(cudaSuccess);
}

cudaError_t cudaMemPrefetchAsync(const void *devPtr, size_t count, int dstDevice, cudaStream_t stream) {
    if (!validateStreamArgument(stream)) {
        return last_error;
    }

    // Simplified: just succeed after validating the stream handle.
    last_error = cudaSuccess;
    submitAsyncStreamOperation(stream);
    return last_error;
}

cudaError_t cudaMemRangeGetAttribute(void *data, size_t dataSize, int attribute, const void *devPtr, size_t count) {
    // Simplified: just succeed
    return setLastError(cudaSuccess);
}

cudaError_t cudaMemRangeGetAttributes(void **data, size_t *dataSizes, int *attributes, size_t numAttributes, const void *devPtr, size_t count) {
    // Simplified: just succeed
    return setLastError(cudaSuccess);
}

// ============================================================================
// Unified Memory
// ============================================================================

cudaError_t cudaMemAttachGlobal(void *devPtr) {
    return setLastError(cudaSuccess);
}

cudaError_t cudaMemAttach(void *devPtr, unsigned int flags) {
    return setLastError(cudaSuccess);
}

// ============================================================================
// Memory Pool Management
// ============================================================================

cudaError_t cudaMemPoolCreate(cudaMemPool_t *memPool, const void *poolProps) {
    if (newPlaceholder(memPool) == cudaSuccess) {
        FGPU_LOG("[FakeCUDART] cudaMemPoolCreate\n");
    }
    return last_error;
}

cudaError_t cudaMemPoolDestroy(cudaMemPool_t memPool) {
    free(memPool);
    last_error = cudaSuccess;
    FGPU_LOG("[FakeCUDART] cudaMemPoolDestroy\n");
    return last_error;
}

cudaError_t cudaMallocFromPoolAsync(void **ptr, size_t size, cudaMemPool_t memPool, cudaStream_t stream) {
    if (!ptr) return setLastError(cudaErrorInvalidValue);
    if (!validateStreamArgument(stream)) {
        return last_error;
    }

    if (allocDevice(ptr, size) == cudaSuccess) {
        submitAsyncStreamOperation(stream);
    }
    return last_error;
}

cudaError_t cudaMemPoolTrimTo(cudaMemPool_t memPool, size_t minBytesToKeep) {
    return setLastError(cudaSuccess);
}

cudaError_t cudaMemPoolSetAttribute(cudaMemPool_t memPool, int attr, void *value) {
    return setLastError(cudaSuccess);
}

cudaError_t cudaMemPoolGetAttribute(cudaMemPool_t memPool, int attr, void *value) {
    if (!value) return setLastError(cudaErrorInvalidValue);

    // Attributes 1-3 (the reuse policies) are int; the rest are cuuint64_t.
    if (attr >= 1 && attr <= 3) {
        *(int*)value = 0;
    } else {
        *(uint64_t*)value = 0;
    }
    return setLastError(cudaSuccess);
}

cudaError_t cudaMemPoolSetAccess(cudaMemPool_t memPool, const void *descList, size_t count) {
    return setLastError(cudaSuccess);
}

cudaError_t cudaMemPoolGetAccess(void *flags, cudaMemPool_t memPool, void *location) {
    if (!flags) return setLastError(cudaErrorInvalidValue);

    *(int*)flags = 1;  // Access granted
    return setLastError(cudaSuccess);
}

cudaError_t cudaDeviceGetDefaultMemPool(cudaMemPool_t *memPool, int device) {
    if (!memPool) return setLastError(cudaErrorInvalidValue);

    // Return a dummy default pool
    static cudaMemPool_t defaultPool = NULL;
    if (!defaultPool) {
        defaultPool = (cudaMemPool_t)malloc(sizeof(void*));
    }
    *memPool = defaultPool;
    return setLastError(cudaSuccess);
}

cudaError_t cudaDeviceSetMemPool(int device, cudaMemPool_t memPool) {
    return setLastError(cudaSuccess);
}

cudaError_t cudaDeviceGetMemPool(cudaMemPool_t *memPool, int device) {
    return cudaDeviceGetDefaultMemPool(memPool, device);
}

// ============================================================================
// Pointer Attributes
// ============================================================================

// Built on cuPointerGetAttributes. Measured for memory CUDA does not know
// (including NULL): cudaSuccess, type unregistered, device -1, the address
// as host pointer and, when the device has pageable memory access, as
// device pointer. Device memory has no host pointer.
cudaError_t cudaPointerGetAttributes(cudaPointerAttributes *attributes, const void *ptr) {
    if (!attributes) return setLastError(cudaErrorInvalidValue);

    CUpointer_attribute ids[] = {
        CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
        CU_POINTER_ATTRIBUTE_IS_MANAGED,
        CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL,
        CU_POINTER_ATTRIBUTE_DEVICE_POINTER,
        CU_POINTER_ATTRIBUTE_HOST_POINTER,
    };
    unsigned int memory_type = 0;
    unsigned int managed = 0;
    int device = -1;
    CUdeviceptr device_pointer = 0;
    void* host_pointer = nullptr;
    void* values[] = {&memory_type, &managed, &device, &device_pointer, &host_pointer};
    const CUresult result = cuPointerGetAttributes(5, ids, values, reinterpret_cast<CUdeviceptr>(ptr));
    if (result != CUDA_SUCCESS) return setLastError(convertDriverError(result));

    memset(attributes, 0, sizeof(cudaPointerAttributes));
    attributes->type = managed ? cudaMemoryTypeManaged
                       : memory_type == CU_MEMORYTYPE_HOST   ? cudaMemoryTypeHost
                       : memory_type == CU_MEMORYTYPE_DEVICE ? cudaMemoryTypeDevice
                                                             : cudaMemoryTypeUnregistered;
    attributes->device = device;
    attributes->devicePointer = reinterpret_cast<void*>(device_pointer);
    attributes->hostPointer = host_pointer;
    return setLastError(cudaSuccess);
}

// ============================================================================
// IPC (Inter-Process Communication)
// ============================================================================

// Simulated memory cannot be opened by another process: every IPC call
// returns cudaErrorNotSupported (see cuIpcGetMemHandle).
cudaError_t cudaIpcGetMemHandle(cudaIpcMemHandle_t *handle, void *devPtr) {
    if (!handle) return setLastError(cudaErrorInvalidValue);
    CUipcMemHandle driver_handle{};
    return setLastError(convertDriverError(cuIpcGetMemHandle(&driver_handle, reinterpret_cast<CUdeviceptr>(devPtr))));
}

cudaError_t cudaIpcOpenMemHandle(void **devPtr, cudaIpcMemHandle_t handle, unsigned int flags) {
    if (!devPtr) return setLastError(cudaErrorInvalidValue);
    CUipcMemHandle driver_handle{};
    memcpy(driver_handle.reserved, handle.reserved, sizeof(driver_handle.reserved));
    CUdeviceptr opened = 0;
    return setLastError(convertDriverError(cuIpcOpenMemHandle_v2(&opened, driver_handle, flags)));
}

cudaError_t cudaIpcCloseMemHandle(void *devPtr) {
    return setLastError(convertDriverError(cuIpcCloseMemHandle(reinterpret_cast<CUdeviceptr>(devPtr))));
}

cudaError_t cudaIpcGetEventHandle(cudaIpcEventHandle_t *handle, cudaEvent_t event) {
    if (!handle) return setLastError(cudaErrorInvalidValue);
    CUipcEventHandle driver_handle{};
    return setLastError(convertDriverError(cuIpcGetEventHandle(&driver_handle, (CUevent)event)));
}

cudaError_t cudaIpcOpenEventHandle(cudaEvent_t *event, cudaIpcEventHandle_t handle) {
    if (!event) return setLastError(cudaErrorInvalidValue);
    CUipcEventHandle driver_handle{};
    memcpy(driver_handle.reserved, handle.reserved, sizeof(driver_handle.reserved));
    CUevent opened = nullptr;
    return setLastError(convertDriverError(cuIpcOpenEventHandle(&opened, driver_handle)));
}

// ============================================================================
// Device flags and initialization
// ============================================================================

static constexpr unsigned int kDeviceMapHost = 0x08;  // cudaDeviceMapHost, always on

// cudaDeviceScheduleAuto/Spin/Yield/BlockingSync (one of them), MapHost,
// LmemResizeToMax and SyncMemops (cudaDeviceMask 0xff).
static bool validDeviceFlags(unsigned int flags) {
    const unsigned int schedule = flags & 0x07u;
    return (flags & ~0xFFu) == 0 && (schedule == 0 || schedule == 1 || schedule == 2 || schedule == 4);
}

// Measured: cudaSetDeviceFlags initializes the primary context and stores the
// flags on it; cudaGetDeviceFlags reports them with cudaDeviceMapHost set
// and does not initialize the context.
cudaError_t cudaSetDeviceFlags(unsigned int flags) {
    if (!validDeviceFlags(flags)) return setLastError(cudaErrorInvalidValue);
    fake_gpu::GlobalState& state = fake_gpu::GlobalState::instance();
    if (const cudaError_t error = runtimeInitError(); error != cudaSuccess) return setLastError(error);
    const int device = state.get_current_device();
    static std::once_flag driver_init;
    std::call_once(driver_init, []() { cuInit(0); });
    const CUresult result = cuDevicePrimaryCtxSetFlags(device, flags & ~kDeviceMapHost);
    if (result != CUDA_SUCCESS) return setLastError(convertDriverError(result));
    return setLastError(retainRuntimePrimaryContext(device));
}

cudaError_t cudaGetDeviceFlags(unsigned int *flags) {
    if (!flags) return setLastError(cudaErrorInvalidValue);
    fake_gpu::GlobalState& state = fake_gpu::GlobalState::instance();
    if (const cudaError_t error = runtimeInitError(); error != cudaSuccess) return setLastError(error);
    cuInit(0);
    unsigned int context_flags = 0;
    int active = 0;
    const CUresult result = cuDevicePrimaryCtxGetState(state.get_current_device(), &context_flags, &active);
    if (result != CUDA_SUCCESS) return setLastError(convertDriverError(result));
    *flags = context_flags | kDeviceMapHost;
    return setLastError(cudaSuccess);
}

// Measured: an invalid device returns cudaErrorInvalidDevice; deviceFlags
// apply only with cudaInitDeviceFlagsAreValid (0x1); other flag bits are
// accepted. The current device does not change.
cudaError_t cudaInitDevice(int device, unsigned int deviceFlags, unsigned int flags) {
    fake_gpu::GlobalState& state = fake_gpu::GlobalState::instance();
    if (const cudaError_t error = runtimeInitError(); error != cudaSuccess) return setLastError(error);
    if (device < 0 || device >= state.get_device_count()) return setLastError(cudaErrorInvalidDevice);
    cuInit(0);
    if (flags & 0x1u) {
        if (!validDeviceFlags(deviceFlags)) return setLastError(cudaErrorInvalidValue);
        const CUresult result = cuDevicePrimaryCtxSetFlags(device, deviceFlags & ~kDeviceMapHost);
        if (result != CUDA_SUCCESS) return setLastError(convertDriverError(result));
    }
    const int current = state.get_current_device();
    const cudaError_t error = retainRuntimePrimaryContext(device);
    if (current != device) {
        // cuDevicePrimaryCtxRetain binds the retained device; restore the caller's.
        CUcontext context = nullptr;
        if (cuDevicePrimaryCtxRetain(&context, current) == CUDA_SUCCESS) {
            cuDevicePrimaryCtxRelease(current);
            cuCtxSetCurrent(context);
        }
    }
    return setLastError(error);
}

// ============================================================================
// CUDA Graph API
// ============================================================================

cudaError_t cudaGraphCreate(cudaGraph_t *pGraph, unsigned int flags) {
    const cudaError_t status = fake_gpu::cuda::graph::create_graph(pGraph, flags);
    FGPU_LOG("[FakeCUDART] cudaGraphCreate status=%d\n", status);
    return setLastError(status);
}

cudaError_t cudaGraphDestroy(cudaGraph_t graph) {
    const cudaError_t status = fake_gpu::cuda::graph::destroy_graph(graph);
    FGPU_LOG("[FakeCUDART] cudaGraphDestroy status=%d\n", status);
    return setLastError(status);
}

cudaError_t cudaGraphAddKernelNode(cudaGraphNode_t *pGraphNode, cudaGraph_t graph, const cudaGraphNode_t *pDependencies, size_t numDependencies, const void *pNodeParams) {
    const cudaError_t status = fake_gpu::cuda::graph::add_kernel_node(
        pGraphNode, graph, pDependencies, numDependencies,
        static_cast<const cudaKernelNodeParams*>(pNodeParams), graphCallbacks());
    FGPU_LOG("[FakeCUDART] cudaGraphAddKernelNode status=%d\n", status);
    return setLastError(status);
}

cudaError_t cudaGraphAddMemcpyNode(cudaGraphNode_t *pGraphNode, cudaGraph_t graph, const cudaGraphNode_t *pDependencies, size_t numDependencies, const void *pCopyParams) {
    const cudaError_t status = fake_gpu::cuda::graph::add_memcpy_node(
        pGraphNode, graph, pDependencies, numDependencies,
        static_cast<const cudaMemcpy3DParms*>(pCopyParams));
    FGPU_LOG("[FakeCUDART] cudaGraphAddMemcpyNode status=%d\n", status);
    return setLastError(status);
}

cudaError_t cudaGraphAddMemsetNode(cudaGraphNode_t *pGraphNode, cudaGraph_t graph, const cudaGraphNode_t *pDependencies, size_t numDependencies, const void *pMemsetParams) {
    const cudaError_t status = fake_gpu::cuda::graph::add_memset_node(
        pGraphNode, graph, pDependencies, numDependencies,
        static_cast<const cudaMemsetParams*>(pMemsetParams));
    FGPU_LOG("[FakeCUDART] cudaGraphAddMemsetNode status=%d\n", status);
    return setLastError(status);
}

cudaError_t cudaGraphAddHostNode(cudaGraphNode_t *pGraphNode, cudaGraph_t graph, const cudaGraphNode_t *pDependencies, size_t numDependencies, const void *pNodeParams) {
    const cudaError_t status = fake_gpu::cuda::graph::add_host_node(
        pGraphNode, graph, pDependencies, numDependencies,
        static_cast<const cudaHostNodeParams*>(pNodeParams));
    FGPU_LOG("[FakeCUDART] cudaGraphAddHostNode status=%d\n", status);
    return setLastError(status);
}

cudaError_t cudaGraphAddChildGraphNode(cudaGraphNode_t *pGraphNode, cudaGraph_t graph, const cudaGraphNode_t *pDependencies, size_t numDependencies, cudaGraph_t childGraph) {
    const cudaError_t status = fake_gpu::cuda::graph::add_child_graph_node(
        pGraphNode, graph, pDependencies, numDependencies, childGraph);
    FGPU_LOG("[FakeCUDART] cudaGraphAddChildGraphNode status=%d\n", status);
    return setLastError(status);
}

cudaError_t cudaGraphAddEmptyNode(cudaGraphNode_t *pGraphNode, cudaGraph_t graph, const cudaGraphNode_t *pDependencies, size_t numDependencies) {
    const cudaError_t status = fake_gpu::cuda::graph::add_empty_node(
        pGraphNode, graph, pDependencies, numDependencies);
    FGPU_LOG("[FakeCUDART] cudaGraphAddEmptyNode status=%d\n", status);
    return setLastError(status);
}

cudaError_t cudaGraphAddEventRecordNode(cudaGraphNode_t *pGraphNode, cudaGraph_t graph, const cudaGraphNode_t *pDependencies, size_t numDependencies, cudaEvent_t event) {
    const cudaError_t status = fake_gpu::cuda::graph::add_event_record_node(
        pGraphNode, graph, pDependencies, numDependencies, event);
    FGPU_LOG("[FakeCUDART] cudaGraphAddEventRecordNode status=%d\n", status);
    return setLastError(status);
}

cudaError_t cudaGraphAddEventWaitNode(cudaGraphNode_t *pGraphNode, cudaGraph_t graph, const cudaGraphNode_t *pDependencies, size_t numDependencies, cudaEvent_t event) {
    const cudaError_t status = fake_gpu::cuda::graph::add_event_wait_node(
        pGraphNode, graph, pDependencies, numDependencies, event);
    FGPU_LOG("[FakeCUDART] cudaGraphAddEventWaitNode status=%d\n", status);
    return setLastError(status);
}

cudaError_t cudaGraphClone(cudaGraph_t *pGraphClone, cudaGraph_t originalGraph) {
    const cudaError_t status = fake_gpu::cuda::graph::clone_graph(pGraphClone, originalGraph);
    FGPU_LOG("[FakeCUDART] cudaGraphClone status=%d\n", status);
    return setLastError(status);
}

cudaError_t cudaGraphNodeFindInClone(cudaGraphNode_t *pNode, cudaGraphNode_t originalNode, cudaGraph_t clonedGraph) {
    return setLastError(fake_gpu::cuda::graph::find_node_in_clone(pNode, originalNode, clonedGraph));
}

cudaError_t cudaGraphNodeGetType(cudaGraphNode_t node, cudaGraphNodeType *pType) {
    return setLastError(fake_gpu::cuda::graph::node_get_type(node, pType));
}

cudaError_t cudaGraphGetNodes(cudaGraph_t graph, cudaGraphNode_t *nodes, size_t *numNodes) {
    return setLastError(fake_gpu::cuda::graph::get_nodes(graph, nodes, numNodes));
}

cudaError_t cudaGraphGetRootNodes(cudaGraph_t graph, cudaGraphNode_t *pRootNodes, size_t *pNumRootNodes) {
    return setLastError(fake_gpu::cuda::graph::get_root_nodes(graph, pRootNodes, pNumRootNodes));
}

cudaError_t cudaGraphGetEdges(cudaGraph_t graph, cudaGraphNode_t *from, cudaGraphNode_t *to, size_t *numEdges) {
    return setLastError(fake_gpu::cuda::graph::get_edges(graph, from, to, numEdges));
}

cudaError_t cudaGraphNodeGetDependencies(cudaGraphNode_t node, cudaGraphNode_t *pDependencies, size_t *pNumDependencies) {
    return setLastError(fake_gpu::cuda::graph::node_get_dependencies(node, pDependencies, pNumDependencies));
}

cudaError_t cudaGraphNodeGetDependentNodes(cudaGraphNode_t node, cudaGraphNode_t *pDependentNodes, size_t *pNumDependentNodes) {
    return setLastError(fake_gpu::cuda::graph::node_get_dependent_nodes(node, pDependentNodes, pNumDependentNodes));
}

cudaError_t cudaGraphAddDependencies(cudaGraph_t graph, const cudaGraphNode_t *from, const cudaGraphNode_t *to, size_t numDependencies) {
    return setLastError(fake_gpu::cuda::graph::add_dependencies(graph, from, to, numDependencies));
}

cudaError_t cudaGraphRemoveDependencies(cudaGraph_t graph, const cudaGraphNode_t *from, const cudaGraphNode_t *to, size_t numDependencies) {
    return setLastError(fake_gpu::cuda::graph::remove_dependencies(graph, from, to, numDependencies));
}

cudaError_t cudaGraphInstantiate(cudaGraphExec_t *pGraphExec, cudaGraph_t graph, cudaGraphNode_t *pErrorNode, char *pLogBuffer, size_t bufferSize) {
    if (pErrorNode) *pErrorNode = nullptr;
    if (pLogBuffer && bufferSize > 0) pLogBuffer[0] = '\0';
    const cudaError_t status = fake_gpu::cuda::graph::instantiate_graph(pGraphExec, graph, 0);
    FGPU_LOG("[FakeCUDART] cudaGraphInstantiate status=%d\n", status);
    return setLastError(status);
}

cudaError_t cudaGraphInstantiateWithFlags(cudaGraphExec_t *pGraphExec, cudaGraph_t graph, unsigned long long flags) {
    const cudaError_t status = fake_gpu::cuda::graph::instantiate_graph(pGraphExec, graph, flags);
    FGPU_LOG("[FakeCUDART] cudaGraphInstantiateWithFlags flags=%llu status=%d\n", flags, status);
    return setLastError(status);
}

cudaError_t cudaGraphExecKernelNodeSetParams(cudaGraphExec_t hGraphExec, cudaGraphNode_t node, const void *pNodeParams) {
    const cudaError_t status = fake_gpu::cuda::graph::exec_kernel_node_set_params(
        hGraphExec, node, static_cast<const cudaKernelNodeParams*>(pNodeParams), graphCallbacks());
    FGPU_LOG("[FakeCUDART] cudaGraphExecKernelNodeSetParams status=%d\n", status);
    return setLastError(status);
}

cudaError_t cudaGraphExecDestroy(cudaGraphExec_t graphExec) {
    const cudaError_t status = fake_gpu::cuda::graph::destroy_exec(graphExec);
    FGPU_LOG("[FakeCUDART] cudaGraphExecDestroy status=%d\n", status);
    return setLastError(status);
}

cudaError_t cudaGraphLaunch(cudaGraphExec_t graphExec, cudaStream_t stream) {
    if (!graphExec) return setLastError(cudaErrorInvalidValue);
    if (!validateStreamArgument(stream)) {
        return last_error;
    }
    const cudaError_t status = fake_gpu::cuda::graph::launch_exec(graphExec, stream, graphCallbacks());
    if (status == cudaSuccess) {
        submitAsyncStreamOperation(stream);
    }
    FGPU_LOG("[FakeCUDART] cudaGraphLaunch status=%d\n", status);
    return setLastError(status);
}

cudaError_t cudaGraphUpload(cudaGraphExec_t graphExec, cudaStream_t stream) {
    if (!graphExec) return setLastError(cudaErrorInvalidValue);
    if (!validateStreamArgument(stream)) {
        return last_error;
    }
    if (rejectUnsupportedApi("cudaGraphUpload", "state_not_materialized")) {
        return last_error;
    }
    if (!submitAsyncStreamOperation(stream)) {
        return last_error;
    }
    FGPU_LOG("[FakeCUDART] cudaGraphUpload (stub)\n");
    return last_error;
}

cudaError_t cudaGraphDebugDotPrint(cudaGraph_t graph, const char *path, unsigned int flags) {
    rejectUnsupportedApi("cudaGraphDebugDotPrint", "output_not_written");
    FGPU_LOG("[FakeCUDART] cudaGraphDebugDotPrint path=%s flags=%u (stub)\n", path ? path : "NULL", flags);
    return last_error;
}

cudaError_t cudaStreamBeginCapture(cudaStream_t stream, int mode) {
    if (!validateStreamArgument(stream)) {
        return last_error;
    }
    const cudaError_t status = fake_gpu::cuda::graph::stream_begin_capture(stream, mode);
    FGPU_LOG("[FakeCUDART] cudaStreamBeginCapture mode=%d status=%d\n", mode, status);
    return setLastError(status);
}

cudaError_t cudaStreamEndCapture(cudaStream_t stream, cudaGraph_t *pGraph) {
    if (!pGraph) return setLastError(cudaErrorInvalidValue);
    if (!validateStreamArgument(stream)) {
        return last_error;
    }

    unsigned long long capture_id = 0;
    const cudaError_t status = fake_gpu::cuda::graph::stream_end_capture(stream, pGraph, &capture_id);
    FGPU_LOG("[FakeCUDART] cudaStreamEndCapture capture_id=%llu status=%d\n", capture_id, status);
    return setLastError(status);
}

cudaError_t cudaStreamIsCapturing(cudaStream_t stream, int *pCaptureStatus) {
    if (!pCaptureStatus) return setLastError(cudaErrorInvalidValue);
    if (!validateStreamArgument(stream)) {
        return last_error;
    }

    const CaptureState state = lookupCaptureState(stream);
    *pCaptureStatus = state.active ? 1 : 0;
    return setLastError(cudaSuccess);
}

cudaError_t cudaStreamGetCaptureInfo(cudaStream_t stream, int *captureStatus, unsigned long long *id) {
    if (!captureStatus) return setLastError(cudaErrorInvalidValue);
    if (!validateStreamArgument(stream)) {
        return last_error;
    }

    const CaptureState state = lookupCaptureState(stream);
    *captureStatus = state.active ? 1 : 0;
    if (id) *id = state.active ? state.id : 0;
    return setLastError(cudaSuccess);
}

cudaError_t cudaThreadExchangeStreamCaptureMode(int *mode) {
    if (!mode) return setLastError(cudaErrorInvalidValue);

    static thread_local int current_mode = 0;
    int oldMode = current_mode;
    current_mode = *mode;
    *mode = oldMode;
    last_error = cudaSuccess;
    FGPU_LOG("[FakeCUDART] cudaThreadExchangeStreamCaptureMode old=%d new=%d\n", oldMode, current_mode);
    return last_error;
}

cudaError_t cudaStreamGetCaptureInfo_v2(cudaStream_t stream, int *captureStatus, unsigned long long *id, cudaGraph_t *graph, const cudaGraphNode_t **dependencies, size_t *numDependencies) {
    if (!captureStatus) return setLastError(cudaErrorInvalidValue);
    if (!validateStreamArgument(stream)) {
        return last_error;
    }

    const auto info = fake_gpu::cuda::graph::stream_capture_info(stream);
    *captureStatus = info.active ? 1 : 0;
    if (id) *id = info.active ? info.id : 0;
    if (graph) *graph = info.active ? info.graph : NULL;
    if (dependencies) *dependencies = info.active ? info.dependencies : NULL;
    if (numDependencies) *numDependencies = info.active ? info.num_dependencies : 0;
    return setLastError(cudaSuccess);
}

// ============================================================================
// Texture and Surface Object API
// ============================================================================

cudaError_t cudaCreateTextureObject(cudaTextureObject_t *pTexObject, const cudaResourceDesc *pResDesc, const cudaTextureDesc *pTexDesc, const cudaResourceViewDesc *pResViewDesc) {
    if (!pTexObject) return setLastError(cudaErrorInvalidValue);

    static cudaTextureObject_t nextTexId = 1;
    *pTexObject = nextTexId++;
    last_error = cudaSuccess;
    FGPU_LOG("[FakeCUDART] cudaCreateTextureObject id=%llu\n", *pTexObject);
    return last_error;
}

cudaError_t cudaDestroyTextureObject(cudaTextureObject_t texObject) {
    last_error = cudaSuccess;
    FGPU_LOG("[FakeCUDART] cudaDestroyTextureObject id=%llu\n", texObject);
    return last_error;
}

cudaError_t cudaGetTextureObjectResourceDesc(cudaResourceDesc *pResDesc, cudaTextureObject_t texObject) {
    if (!pResDesc) return setLastError(cudaErrorInvalidValue);

    memset(pResDesc, 0, sizeof(cudaResourceDesc));
    return setLastError(cudaSuccess);
}

cudaError_t cudaGetTextureObjectTextureDesc(cudaTextureDesc *pTexDesc, cudaTextureObject_t texObject) {
    if (!pTexDesc) return setLastError(cudaErrorInvalidValue);

    memset(pTexDesc, 0, sizeof(cudaTextureDesc));
    return setLastError(cudaSuccess);
}

cudaError_t cudaGetTextureObjectResourceViewDesc(cudaResourceViewDesc *pResViewDesc, cudaTextureObject_t texObject) {
    if (!pResViewDesc) return setLastError(cudaErrorInvalidValue);

    memset(pResViewDesc, 0, sizeof(cudaResourceViewDesc));
    return setLastError(cudaSuccess);
}

cudaError_t cudaCreateSurfaceObject(cudaSurfaceObject_t *pSurfObject, const cudaResourceDesc *pResDesc) {
    if (!pSurfObject) return setLastError(cudaErrorInvalidValue);

    static cudaSurfaceObject_t nextSurfId = 1;
    *pSurfObject = nextSurfId++;
    last_error = cudaSuccess;
    FGPU_LOG("[FakeCUDART] cudaCreateSurfaceObject id=%llu\n", *pSurfObject);
    return last_error;
}

cudaError_t cudaDestroySurfaceObject(cudaSurfaceObject_t surfObject) {
    last_error = cudaSuccess;
    FGPU_LOG("[FakeCUDART] cudaDestroySurfaceObject id=%llu\n", surfObject);
    return last_error;
}

cudaError_t cudaGetSurfaceObjectResourceDesc(cudaResourceDesc *pResDesc, cudaSurfaceObject_t surfObject) {
    if (!pResDesc) return setLastError(cudaErrorInvalidValue);

    memset(pResDesc, 0, sizeof(cudaResourceDesc));
    return setLastError(cudaSuccess);
}

// ============================================================================
// Cooperative Groups
// ============================================================================

cudaError_t cudaLaunchCooperativeKernel(const void *func, dim3 gridDim, dim3 blockDim, void **args, size_t sharedMem, cudaStream_t stream) {
    return rejectKernelApi("cudaLaunchCooperativeKernel");
}

cudaError_t cudaLaunchCooperativeKernelMultiDevice(void *launchParamsList, unsigned int numDevices, unsigned int flags) {
    return rejectKernelApi("cudaLaunchCooperativeKernelMultiDevice");
}

// ============================================================================
// Thread Management (Deprecated but still used)
// ============================================================================

cudaError_t cudaThreadSynchronize(void) {
    // Deprecated, maps to cudaDeviceSynchronize
    return cudaDeviceSynchronize();
}

cudaError_t cudaThreadExit(void) {
    // Deprecated, maps to cudaDeviceReset
    return cudaDeviceReset();
}

// ============================================================================
// Function Attributes
// ============================================================================

cudaError_t cudaFuncGetAttributes(void *attr, const void *func) {
    if (!attr) return setLastError(cudaErrorInvalidValue);

    // Simplified: zero out attributes
    memset(attr, 0, sizeof(cudaFuncAttributes));
    return setLastError(cudaSuccess);
}

cudaError_t cudaFuncSetCacheConfig(const void *func, int cacheConfig) {
    return setLastError(cudaSuccess);
}

cudaError_t cudaFuncSetSharedMemConfig(const void *func, int config) {
    return setLastError(cudaSuccess);
}

cudaError_t cudaFuncSetAttribute(const void *func, int attr, int value) {
    return setLastError(cudaSuccess);
}

// ============================================================================
// Launch Bounds
// ============================================================================

// Same identity as the driver API and NVML's busIdLegacy (four-digit domain,
// uppercase hex, as the real runtime prints it); lookups accept the spellings
// cuDeviceGetByPCIBusId does.
cudaError_t cudaDeviceGetByPCIBusId(int *device, const char *pciBusId) {
    if (!device || !pciBusId) return setLastError(cudaErrorInvalidValue);
    if (const cudaError_t error = runtimeInitError(); error != cudaSuccess) return setLastError(error);
    CUdevice found = 0;
    const CUresult result = cuDeviceGetByPCIBusId(&found, pciBusId);
    if (result == CUDA_SUCCESS) *device = found;
    return setLastError(convertDriverError(result));
}

cudaError_t cudaDeviceGetPCIBusId(char *pciBusId, int len, int device) {
    if (!pciBusId || len <= 0) return setLastError(cudaErrorInvalidValue);
    if (const cudaError_t error = runtimeInitError(); error != cudaSuccess) return setLastError(error);
    return setLastError(convertDriverError(cuDeviceGetPCIBusId(pciBusId, len, device)));
}

// ============================================================================
// External Resource Interop
// ============================================================================

cudaError_t cudaImportExternalMemory(void **extMem_out, const void *memHandleDesc) {
    if (!extMem_out) return setLastError(cudaErrorInvalidValue);

    if (rejectUnsupportedApi(
            "cudaImportExternalMemory", "synthetic_external_memory_handle")) {
        return last_error;
    }
    *extMem_out = malloc(sizeof(void*));
    last_error = cudaSuccess;
    FGPU_LOG("[FakeCUDART] cudaImportExternalMemory (stub)\n");
    return last_error;
}

cudaError_t cudaExternalMemoryGetMappedBuffer(void **devPtr, void *extMem, const void *bufferDesc) {
    if (!devPtr) return setLastError(cudaErrorInvalidValue);

    if (rejectUnsupportedApi(
            "cudaExternalMemoryGetMappedBuffer", "synthetic_fixed_size_buffer")) {
        return last_error;
    }
    *devPtr = malloc(1024);  // Dummy buffer
    last_error = cudaSuccess;
    FGPU_LOG("[FakeCUDART] cudaExternalMemoryGetMappedBuffer (stub)\n");
    return last_error;
}

cudaError_t cudaDestroyExternalMemory(void *extMem) {
    if (rejectUnsupportedApi(
            "cudaDestroyExternalMemory", "synthetic_external_memory_handle")) {
        return last_error;
    }
    free(extMem);
    last_error = cudaSuccess;
    FGPU_LOG("[FakeCUDART] cudaDestroyExternalMemory (stub)\n");
    return last_error;
}

cudaError_t cudaImportExternalSemaphore(void **extSem_out, const void *semHandleDesc) {
    if (!extSem_out) return setLastError(cudaErrorInvalidValue);

    if (rejectUnsupportedApi(
            "cudaImportExternalSemaphore", "synthetic_external_semaphore_handle")) {
        return last_error;
    }
    *extSem_out = malloc(sizeof(void*));
    last_error = cudaSuccess;
    FGPU_LOG("[FakeCUDART] cudaImportExternalSemaphore (stub)\n");
    return last_error;
}

cudaError_t cudaSignalExternalSemaphoresAsync(const void **extSemArray, const void **paramsArray, unsigned int numExtSems, cudaStream_t stream) {
    if (!validateStreamArgument(stream)) {
        return last_error;
    }
    if (rejectUnsupportedApi(
            "cudaSignalExternalSemaphoresAsync",
            "external_semaphore_signal_not_performed")) {
        return last_error;
    }
    if (!submitAsyncStreamOperation(stream)) {
        return last_error;
    }
    FGPU_LOG("[FakeCUDART] cudaSignalExternalSemaphoresAsync (stub)\n");
    return last_error;
}

cudaError_t cudaWaitExternalSemaphoresAsync(const void **extSemArray, const void **paramsArray, unsigned int numExtSems, cudaStream_t stream) {
    if (!validateStreamArgument(stream)) {
        return last_error;
    }
    if (rejectUnsupportedApi(
            "cudaWaitExternalSemaphoresAsync",
            "external_semaphore_wait_not_performed")) {
        return last_error;
    }
    if (!submitAsyncStreamOperation(stream)) {
        return last_error;
    }
    FGPU_LOG("[FakeCUDART] cudaWaitExternalSemaphoresAsync (stub)\n");
    return last_error;
}

cudaError_t cudaDestroyExternalSemaphore(void *extSem) {
    if (rejectUnsupportedApi(
            "cudaDestroyExternalSemaphore", "synthetic_external_semaphore_handle")) {
        return last_error;
    }
    free(extSem);
    last_error = cudaSuccess;
    FGPU_LOG("[FakeCUDART] cudaDestroyExternalSemaphore (stub)\n");
    return last_error;
}

// ============================================================================
// Profiling
// ============================================================================

cudaError_t cudaProfilerStart(void) {
    if (rejectUnsupportedApi("cudaProfilerStart", "profiler_not_started")) {
        return last_error;
    }
    FGPU_LOG("[FakeCUDART] cudaProfilerStart (stub)\n");
    return last_error;
}

cudaError_t cudaProfilerStop(void) {
    if (rejectUnsupportedApi("cudaProfilerStop", "profiler_not_started")) {
        return last_error;
    }
    FGPU_LOG("[FakeCUDART] cudaProfilerStop (stub)\n");
    return last_error;
}

// ============================================================================
// Internal CUDA Runtime Functions (Module/Variable Registration)
// ============================================================================

void __cudaRegisterFunction(void **fatCubinHandle, const char *hostFun, char *deviceFun, const char *deviceName, int thread_limit, void *tid, void *bid, void *bDim, void *gDim, int *wSize) {
    auto& registry = runtimeRegistry();
    std::lock_guard<std::mutex> lock(registry.mutex);
    registry.functions[hostFun] = {reinterpret_cast<RegisteredModule*>(fatCubinHandle), deviceName};
}

void __cudaRegisterVar(void **fatCubinHandle, char *hostVar, char *deviceAddress, const char *deviceName, int ext, size_t size, int constant, int global) {
    auto& registry = runtimeRegistry();
    std::lock_guard<std::mutex> lock(registry.mutex);
    registry.symbols[hostVar] = {reinterpret_cast<RegisteredModule*>(fatCubinHandle), deviceName};
}

void** __cudaRegisterFatBinary(void *fatCubin) {
    auto* module = new RegisteredModule{fatCubin, {}};
    return reinterpret_cast<void**>(module);
}

char __cudaInitModule(void **fatCubinHandle) {
    // Device code is loaded lazily for the selected device's context.
    return 1;
}

void __cudaRegisterFatBinaryEnd(void **fatCubinHandle) {
    FGPU_LOG("[FakeCUDART] __cudaRegisterFatBinaryEnd\n");
}

void __cudaUnregisterFatBinary(void **fatCubinHandle) {
    auto* module = reinterpret_cast<RegisteredModule*>(fatCubinHandle);
    auto& registry = runtimeRegistry();
    std::lock_guard<std::mutex> lock(registry.mutex);
    for (auto it = registry.functions.begin(); it != registry.functions.end();) {
        if (it->second.owner == module) it = registry.functions.erase(it);
        else ++it;
    }
    for (auto it = registry.symbols.begin(); it != registry.symbols.end();) {
        if (it->second.owner == module) it = registry.symbols.erase(it);
        else ++it;
    }
    for (const auto& [device, loaded] : module->devices)
        if (loaded.status == CUDA_SUCCESS) cuModuleUnload(loaded.module);
    delete module;
}

void** __cudaRegisterFatBinaryEnd_v2(void **fatCubinHandle) {
    FGPU_LOG("[FakeCUDART] __cudaRegisterFatBinaryEnd_v2\n");
    return fatCubinHandle;
}

struct LaunchConfiguration {
    dim3 grid;
    dim3 block;
    size_t shared_mem;
    void* stream;
};

static thread_local std::vector<LaunchConfiguration> launch_configurations;

cudaError_t __cudaPushCallConfiguration(dim3 gridDim, dim3 blockDim, size_t sharedMem, void *stream) {
    launch_configurations.push_back({gridDim, blockDim, sharedMem, stream});
    return cudaSuccess;
}

cudaError_t __cudaPopCallConfiguration(dim3 *gridDim, dim3 *blockDim, size_t *sharedMem, void **stream) {
    if (launch_configurations.empty()) return cudaErrorInvalidValue;
    const LaunchConfiguration config = launch_configurations.back();
    launch_configurations.pop_back();
    if (gridDim) *gridDim = config.grid;
    if (blockDim) *blockDim = config.block;
    if (sharedMem) *sharedMem = config.shared_mem;
    if (stream) *stream = config.stream;
    return cudaSuccess;
}

} // extern "C"
