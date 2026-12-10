#include "cublas_defs.hpp"
#include "../core/backend_config.hpp"
#include "../core/global_state.hpp"
#include "../core/gpu_profile.hpp"
#include "../core/logging.hpp"
#include "../core/unsupported_api.hpp"
#include <algorithm>
#include <cerrno>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <limits>
#include <new>
#include <random>
#include <map>
#include <mutex>

// Global state for cuBLAS handles
struct CublasHandle {
    void *stream;
    cublasPointerMode_t pointerMode;
    cublasMath_t mathMode;
    cublasAtomicsMode_t atomicsMode;

    CublasHandle() : stream(nullptr),
                     pointerMode(CUBLAS_POINTER_MODE_HOST),
                     mathMode(CUBLAS_DEFAULT_MATH),
                     atomicsMode(CUBLAS_ATOMICS_NOT_ALLOWED) {}
};

static std::map<cublasHandle_t, CublasHandle*> g_handles;
static std::mutex g_mutex;
static std::mt19937 g_rng(std::random_device{}());

// Helper: Fill output buffer with random values
template<typename T>
static void fillRandom(T *data, size_t count) {
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (size_t i = 0; i < count; i++) {
        data[i] = static_cast<T>(dist(g_rng));
    }
}

static void fillRandomBytes(void *data, size_t bytes) {
    unsigned char *ptr = static_cast<unsigned char*>(data);
    for (size_t i = 0; i < bytes; i++) {
        ptr[i] = std::uniform_int_distribution<int>(0, 255)(g_rng);
    }
}

// Element sizes of the cudaDataType_t values the CPU paths execute; nothing
// else ever reaches a size that is used.
static size_t getDataTypeSize(int dataType) {
    switch (dataType) {
        case CUDA_R_32F: return 4;
        case CUDA_R_64F: return 8;
        case CUDA_R_16F: return 2;
        case CUDA_R_8I: return 1;
        case CUDA_R_32I: return 4;
        case CUDA_R_16BF: return 2;
        case CUDA_R_8F_E4M3: return 1;
        case CUDA_R_8F_E5M2: return 1;
        default:
            return 4; // fallback to float size
    }
}

namespace {

uint64_t clamp_u128_to_u64(__int128 value) {
    if (value <= 0) return 0;
    const __int128 max_u64 = static_cast<__int128>(std::numeric_limits<uint64_t>::max());
    if (value >= max_u64) return std::numeric_limits<uint64_t>::max();
    return static_cast<uint64_t>(value);
}

uint64_t gemm_flops_u64(uint64_t m, uint64_t n, uint64_t k, uint64_t batch_count, bool complex = false) {
    if (m == 0 || n == 0 || k == 0 || batch_count == 0) return 0;
    const uint64_t factor = complex ? 8ull : 2ull;
    __int128 flops = static_cast<__int128>(m);
    flops *= static_cast<__int128>(n);
    flops *= static_cast<__int128>(k);
    flops *= static_cast<__int128>(batch_count);
    flops *= static_cast<__int128>(factor);
    return clamp_u128_to_u64(flops);
}

void record_gemm(const void* out, int m, int n, int k, int batch = 1, bool complex = false) {
    if (m > 0 && n > 0 && k > 0 && batch > 0) {
        fake_gpu::GlobalState::instance().record_cublas_gemm(
            out, gemm_flops_u64(static_cast<uint64_t>(m), static_cast<uint64_t>(n), static_cast<uint64_t>(k),
                                static_cast<uint64_t>(batch), complex));
    }
}

void record_gemm_typed(const void* out, int m, int n, int k, int batch, int dtype) {
    if (m > 0 && n > 0 && k > 0 && batch > 0) {
        fake_gpu::GlobalState::instance().record_cublas_gemm_typed(
            out, gemm_flops_u64(static_cast<uint64_t>(m), static_cast<uint64_t>(n), static_cast<uint64_t>(k),
                                static_cast<uint64_t>(batch)),
            dtype);
    }
}

bool ascii_iequals(const char* a, const char* b) {
    while (*a && *b) {
        const unsigned char ca = static_cast<unsigned char>(*a);
        const unsigned char cb = static_cast<unsigned char>(*b);
        if (std::tolower(ca) != std::tolower(cb)) return false;
        ++a;
        ++b;
    }
    return *a == '\0' && *b == '\0';
}

enum class CpuGemmSimMode : uint8_t {
    kAuto = 0,
    kExact = 1,
    kSkip = 2,
};

CpuGemmSimMode cpu_gemm_sim_mode() {
    static CpuGemmSimMode mode = [] {
        const char* env = std::getenv("FAKEGPU_CPU_GEMM_MODE");
        if (!env || !*env) return CpuGemmSimMode::kAuto;
        if (ascii_iequals(env, "exact")) return CpuGemmSimMode::kExact;
        if (ascii_iequals(env, "skip") || ascii_iequals(env, "fast")) return CpuGemmSimMode::kSkip;
        return CpuGemmSimMode::kAuto;
    }();
    return mode;
}

uint64_t cpu_gemm_max_ops() {
    static uint64_t max_ops = [] {
        constexpr uint64_t kDefaultMaxOps = 5'000'000ull;
        const char* env = std::getenv("FAKEGPU_CPU_GEMM_MAX_OPS");
        if (!env || !*env) return kDefaultMaxOps;
        errno = 0;
        char* end = nullptr;
        const unsigned long long parsed = std::strtoull(env, &end, 10);
        if (errno != 0 || end == env || *end != '\0') return kDefaultMaxOps;
        return static_cast<uint64_t>(parsed);
    }();
    return max_ops;
}

bool should_skip_cpu_gemm(uint64_t m, uint64_t n, uint64_t k, uint64_t batch_count) {
    const CpuGemmSimMode mode = cpu_gemm_sim_mode();
    if (mode == CpuGemmSimMode::kExact) return false;
    if (mode == CpuGemmSimMode::kSkip) return true;

    const uint64_t max_ops = cpu_gemm_max_ops();
    if (max_ops == 0) return false;

    __int128 ops = static_cast<__int128>(m);
    ops *= static_cast<__int128>(n);
    ops *= static_cast<__int128>(k);
    ops *= static_cast<__int128>(batch_count);
    return ops > static_cast<__int128>(max_ops);
}

const void* first_nonnull_ptr(const void* const* ptrs, int count) {
    for (int i = 0; i < count; ++i) {
        if (ptrs[i]) return ptrs[i];
    }
    return nullptr;
}

// Best-effort bounds checking against FakeGPU's tracked allocations.
bool ensure_allocation_at_least(const void* ptr, size_t required_bytes) {
    if (required_bytes == 0) return true;
    size_t size = 0;
    int device = -1;
    if (!fake_gpu::GlobalState::instance().get_allocation_info(const_cast<void*>(ptr), size, device)) {
        return true;
    }
    return size >= required_bytes;
}

size_t col_major_index(int row, int col, int leading_dimension) {
    return static_cast<size_t>(row) +
           static_cast<size_t>(col) *
               static_cast<size_t>(leading_dimension);
}

float half_to_float(__half h) {
    const uint16_t x = h.x;
    const uint16_t sign = (x >> 15) & 0x1;
    const uint16_t exp = (x >> 10) & 0x1F;
    const uint16_t mant = x & 0x3FF;

    uint32_t out_sign = static_cast<uint32_t>(sign) << 31;
    uint32_t out_exp = 0;
    uint32_t out_mant = 0;

    if (exp == 0) {
        if (mant != 0) {
            // Subnormal half -> normalized float
            int shift = 0;
            uint16_t m = mant;
            while ((m & 0x400) == 0) {
                m <<= 1;
                shift++;
            }
            m &= 0x3FF;
            const int32_t exp32 = (127 - 14) - shift;
            out_exp = static_cast<uint32_t>(exp32) << 23;
            out_mant = static_cast<uint32_t>(m) << 13;
        }
    } else if (exp == 0x1F) {
        // Inf/NaN; a NaN is made quiet.
        out_exp = 0xFFu << 23;
        out_mant = static_cast<uint32_t>(mant) << 13;
        if (mant) out_mant |= 0x400000u;
    } else {
        const int32_t exp32 = static_cast<int32_t>(exp) + (127 - 15);
        out_exp = static_cast<uint32_t>(exp32) << 23;
        out_mant = static_cast<uint32_t>(mant) << 13;
    }

    const uint32_t bits = out_sign | out_exp | out_mant;
    float out;
    static_assert(sizeof(out) == sizeof(bits), "float size unexpected");
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

__half float_to_half(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));

    const uint32_t sign = (bits >> 31) & 0x1;
    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFF);
    uint32_t mant = bits & 0x7FFFFF;

    __half out{};
    if (exp == 0xFF) {
        // Inf/NaN
        uint16_t out_exp = 0x1F;
        uint16_t out_mant = (mant != 0) ? 0x200 : 0;
        out.x = static_cast<uint16_t>((sign << 15) | (out_exp << 10) | out_mant);
        return out;
    }

    exp = exp - 127 + 15;
    if (exp >= 0x1F) {
        // Overflow -> Inf
        out.x = static_cast<uint16_t>((sign << 15) | (0x1F << 10));
        return out;
    }
    if (exp <= 0) {
        // Underflow -> subnormal/zero
        if (exp < -10) {
            out.x = static_cast<uint16_t>(sign << 15);
            return out;
        }
        mant |= 0x800000; // implicit leading 1
        const int shift = 1 - exp;
        uint32_t mant_half = mant >> (shift + 13);
        // Round to nearest even
        const uint32_t round_bit = (mant >> (shift + 12)) & 0x1;
        const uint32_t sticky = mant & ((1u << (shift + 12)) - 1u);
        if (round_bit && (sticky || (mant_half & 0x1))) mant_half++;
        out.x = static_cast<uint16_t>((sign << 15) | static_cast<uint16_t>(mant_half));
        return out;
    }

    // Normal
    uint32_t mant_half = mant >> 13;
    const uint32_t round_bit = (mant >> 12) & 0x1;
    const uint32_t sticky = mant & 0xFFF;
    if (round_bit && (sticky || (mant_half & 0x1))) mant_half++;
    if (mant_half == 0x400) {
        // mantissa overflow
        mant_half = 0;
        exp++;
        if (exp >= 0x1F) {
            out.x = static_cast<uint16_t>((sign << 15) | (0x1F << 10));
            return out;
        }
    }
    out.x = static_cast<uint16_t>((sign << 15) | (static_cast<uint32_t>(exp) << 10) | (mant_half & 0x3FF));
    return out;
}

float bf16_to_float(uint16_t bf16) {
    const uint32_t bits = static_cast<uint32_t>(bf16) << 16;
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

uint16_t float_to_bf16(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    // Round-to-nearest-even on truncation.
    const uint32_t lsb = (bits >> 16) & 1u;
    const uint32_t rounding_bias = 0x7FFFu + lsb;
    bits += rounding_bias;
    return static_cast<uint16_t>(bits >> 16);
}

// IEEE-like OCP FP8 E4M3FN (1 sign, 4 exponent bias=7, 3 mantissa; no Inf; 0x7F/0xFF = NaN; max = 448.0).
float fp8_e4m3_to_float(uint8_t bits) {
    const uint32_t sign = static_cast<uint32_t>(bits >> 7) << 31;
    const uint32_t exp = (bits >> 3) & 0xFu;
    const uint32_t mant = bits & 0x7u;

    uint32_t out_bits = 0;
    if (exp == 0xFu && mant == 0x7u) {
        // NaN
        out_bits = sign | 0x7FC00000u;
    } else if (exp == 0u) {
        if (mant == 0u) {
            out_bits = sign;
        } else {
            float val = std::ldexp(static_cast<float>(mant), -9);
            if (sign) val = -val;
            return val;
        }
    } else {
        const uint32_t exp32 = exp + (127u - 7u);
        out_bits = sign | (exp32 << 23) | (mant << 20);
    }

    float out = 0.0f;
    std::memcpy(&out, &out_bits, sizeof(out));
    return out;
}

// Saturating finite round-to-nearest-even conversion to FP8 E4M3FN (cuBLASLt SATFINITE semantics).
uint8_t float_to_fp8_e4m3(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint8_t sign = static_cast<uint8_t>((bits >> 24) & 0x80u);
    const uint32_t abs_bits = bits & 0x7FFFFFFFu;

    if (abs_bits > 0x7F800000u) {
        return static_cast<uint8_t>(sign | 0x7Fu); // NaN
    }
    // 448.0f = 0x43E00000; saturate overflow and Inf to max finite 0x7E.
    if (abs_bits >= 0x43E00000u) {
        return static_cast<uint8_t>(sign | 0x7Eu);
    }
    // Half of minimum subnormal (2^-10 = 0x3A800000) rounds to 0 (even).
    if (abs_bits <= 0x3A800000u) {
        return sign;
    }

    int32_t exp = static_cast<int32_t>((abs_bits >> 23) & 0xFFu) - 127 + 7;
    uint32_t mant = abs_bits & 0x7FFFFFu;

    if (exp <= 0) {
        mant |= 0x800000u;
        const int shift = 1 - exp;
        const int total_shift = shift + 20;
        uint32_t q = mant >> total_shift;
        const uint32_t round_bit = (mant >> (total_shift - 1)) & 1u;
        const uint32_t sticky = mant & ((1u << (total_shift - 1)) - 1u);
        if (round_bit && (sticky || (q & 1u))) {
            q++;
        }
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(q));
    }

    uint32_t m3 = mant >> 20;
    const uint32_t round_bit = (mant >> 19) & 1u;
    const uint32_t sticky = mant & 0x7FFFFu;
    if (round_bit && (sticky || (m3 & 1u))) {
        m3++;
    }
    if (m3 == 8u) {
        m3 = 0u;
        exp++;
    }
    uint8_t res = static_cast<uint8_t>((static_cast<uint32_t>(exp) << 3) | (m3 & 0x7u));
    if (res >= 0x7Fu) {
        res = 0x7Eu;
    }
    return static_cast<uint8_t>(sign | res);
}

// IEEE-754 FP8 E5M2 (1 sign, 5 exponent bias=15, 2 mantissa; 0x7C/0xFC = Inf; 0x7D..0x7F = NaN; max = 57344.0).
float fp8_e5m2_to_float(uint8_t bits) {
    const uint32_t sign = static_cast<uint32_t>(bits >> 7) << 31;
    const uint32_t exp = (bits >> 2) & 0x1Fu;
    const uint32_t mant = bits & 0x3u;

    uint32_t out_bits = 0;
    if (exp == 0x1Fu) {
        if (mant == 0u) {
            out_bits = sign | 0x7F800000u; // Inf
        } else {
            out_bits = sign | 0x7FC00000u | (mant << 21); // quiet NaN
        }
    } else if (exp == 0u) {
        if (mant == 0u) {
            out_bits = sign;
        } else {
            float val = std::ldexp(static_cast<float>(mant), -16);
            if (sign) val = -val;
            return val;
        }
    } else {
        const uint32_t exp32 = exp + (127u - 15u);
        out_bits = sign | (exp32 << 23) | (mant << 21);
    }

    float out = 0.0f;
    std::memcpy(&out, &out_bits, sizeof(out));
    return out;
}

// Saturating finite round-to-nearest-even conversion to FP8 E5M2 (cuBLASLt SATFINITE semantics).
uint8_t float_to_fp8_e5m2(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint8_t sign = static_cast<uint8_t>((bits >> 24) & 0x80u);
    const uint32_t abs_bits = bits & 0x7FFFFFFFu;

    if (abs_bits > 0x7F800000u) {
        return static_cast<uint8_t>(sign | 0x7Fu); // NaN
    }
    // 57344.0f = 0x47600000; saturate overflow and Inf to max finite 0x7B.
    if (abs_bits >= 0x47600000u) {
        return static_cast<uint8_t>(sign | 0x7Bu);
    }
    // Half of minimum subnormal (2^-17 = 0x37000000) rounds to 0 (even).
    if (abs_bits <= 0x37000000u) {
        return sign;
    }

    int32_t exp = static_cast<int32_t>((abs_bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = abs_bits & 0x7FFFFFu;

    if (exp <= 0) {
        mant |= 0x800000u;
        const int shift = 1 - exp;
        const int total_shift = shift + 21;
        uint32_t q = mant >> total_shift;
        const uint32_t round_bit = (mant >> (total_shift - 1)) & 1u;
        const uint32_t sticky = mant & ((1u << (total_shift - 1)) - 1u);
        if (round_bit && (sticky || (q & 1u))) {
            q++;
        }
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(q));
    }

    uint32_t m2 = mant >> 21;
    const uint32_t round_bit = (mant >> 20) & 1u;
    const uint32_t sticky = mant & 0xFFFFFu;
    if (round_bit && (sticky || (m2 & 1u))) {
        m2++;
    }
    if (m2 == 4u) {
        m2 = 0u;
        exp++;
    }
    if (exp >= 31) {
        return static_cast<uint8_t>(sign | 0x7Bu);
    }
    return static_cast<uint8_t>(sign | (static_cast<uint32_t>(exp) << 2) | (m2 & 0x3u));
}

double read_scalar_typed(const void* ptr, int dataType) {
    switch (dataType) {
        case CUDA_R_32F:
            return static_cast<double>(*reinterpret_cast<const float*>(ptr));
        case CUDA_R_64F:
            return *reinterpret_cast<const double*>(ptr);
        case CUDA_R_16F: {
            const __half h = *reinterpret_cast<const __half*>(ptr);
            return static_cast<double>(half_to_float(h));
        }
        case CUDA_R_8I:
            return static_cast<double>(*reinterpret_cast<const int8_t*>(ptr));
        case CUDA_R_32I:
            return static_cast<double>(*reinterpret_cast<const int32_t*>(ptr));
        case CUDA_R_16BF: {
            const uint16_t v = *reinterpret_cast<const uint16_t*>(ptr);
            return static_cast<double>(bf16_to_float(v));
        }
        case CUDA_R_8F_E4M3: {
            const uint8_t v = *reinterpret_cast<const uint8_t*>(ptr);
            return static_cast<double>(fp8_e4m3_to_float(v));
        }
        case CUDA_R_8F_E5M2: {
            const uint8_t v = *reinterpret_cast<const uint8_t*>(ptr);
            return static_cast<double>(fp8_e5m2_to_float(v));
        }
        default:
            return static_cast<double>(*reinterpret_cast<const float*>(ptr));
    }
}

int gemm_scale_type(int computeType) {
    switch (computeType) {
        case CUDA_R_16F:  // Legacy CUDA_R_16F compute type.
        case CUBLAS_COMPUTE_16F:
        case CUBLAS_COMPUTE_16F_PEDANTIC:
            return CUDA_R_16F;
        case CUDA_R_64F:  // Legacy CUDA_R_64F compute type.
        case CUBLAS_COMPUTE_64F:
        case CUBLAS_COMPUTE_64F_PEDANTIC:
            return CUDA_R_64F;
        case CUDA_R_32I:  // Legacy CUDA_R_32I compute type.
        case CUBLAS_COMPUTE_32I:
        case CUBLAS_COMPUTE_32I_PEDANTIC:
            return CUDA_R_32I;
        case CUDA_R_32F:  // Legacy CUDA_R_32F compute type.
        case CUBLAS_COMPUTE_32F:
        case CUBLAS_COMPUTE_32F_PEDANTIC:
        case CUBLAS_COMPUTE_32F_FAST_16F:
        case CUBLAS_COMPUTE_32F_FAST_16BF:
        case CUBLAS_COMPUTE_32F_FAST_TF32:
            return CUDA_R_32F;
        default:
            return -1;
    }
}

double read_elem(const void* base, int dataType, size_t idx) {
    const char* p = reinterpret_cast<const char*>(base) + idx * getDataTypeSize(dataType);
    return read_scalar_typed(p, dataType);
}

void write_elem(void* base, int dataType, size_t idx, double value) {
    char* p = reinterpret_cast<char*>(base) + idx * getDataTypeSize(dataType);
    switch (dataType) {
        case CUDA_R_32F: {
            float out = static_cast<float>(value);
            std::memcpy(p, &out, sizeof(out));
            return;
        }
        case CUDA_R_64F: {
            double out = value;
            std::memcpy(p, &out, sizeof(out));
            return;
        }
        case CUDA_R_16F: {
            __half out = float_to_half(static_cast<float>(value));
            std::memcpy(p, &out, sizeof(out));
            return;
        }
        case CUDA_R_8I: {
            int8_t out = 0;
            if (!std::isnan(value)) {
                const double rounded = std::nearbyint(value);
                if (rounded >= 127.0) {
                    out = 127;
                } else if (rounded <= -128.0) {
                    out = -128;
                } else {
                    out = static_cast<int8_t>(rounded);
                }
            }
            std::memcpy(p, &out, sizeof(out));
            return;
        }
        case CUDA_R_32I: {
            int32_t out = 0;
            if (!std::isnan(value)) {
                const double rounded = std::nearbyint(value);
                constexpr double kMinI32 = static_cast<double>(std::numeric_limits<int32_t>::min());
                constexpr double kMaxI32 = static_cast<double>(std::numeric_limits<int32_t>::max());
                if (rounded >= kMaxI32) {
                    out = std::numeric_limits<int32_t>::max();
                } else if (rounded <= kMinI32) {
                    out = std::numeric_limits<int32_t>::min();
                } else {
                    out = static_cast<int32_t>(rounded);
                }
            }
            std::memcpy(p, &out, sizeof(out));
            return;
        }
        case CUDA_R_16BF: {
            const uint16_t out = float_to_bf16(static_cast<float>(value));
            std::memcpy(p, &out, sizeof(out));
            return;
        }
        case CUDA_R_8F_E4M3: {
            const uint8_t out = float_to_fp8_e4m3(static_cast<float>(value));
            std::memcpy(p, &out, sizeof(out));
            return;
        }
        case CUDA_R_8F_E5M2: {
            const uint8_t out = float_to_fp8_e5m2(static_cast<float>(value));
            std::memcpy(p, &out, sizeof(out));
            return;
        }
        default: {
            float out = static_cast<float>(value);
            std::memcpy(p, &out, sizeof(out));
            return;
        }
    }
}

// Column-major GEMM kernel (best-effort correctness; no SIMD/BLAS).
// Computes: C = alpha * op(A) * op(B) + beta * C
// A,B,C use column-major with leading dimensions lda/ldb/ldc.
cublasStatus_t gemm_col_major(
    const char* operation,
    cublasOperation_t transa,
    cublasOperation_t transb,
    int m,
    int n,
    int k,
    double alpha,
    const void* A,
    int Atype,
    int lda,
    const void* B,
    int Btype,
    int ldb,
    double beta,
    void* C,
    int Ctype,
    int ldc
) {
    if (m <= 0 || n <= 0) return CUBLAS_STATUS_SUCCESS;
    if (should_skip_cpu_gemm(static_cast<uint64_t>(m), static_cast<uint64_t>(n), static_cast<uint64_t>(k), 1)) {
        if (fake_gpu::record_unsupported_api(operation, "cpu_compute_skipped")) {
            return CUBLAS_STATUS_NOT_SUPPORTED;
        }
        const size_t elem_size = getDataTypeSize(Ctype);
        const size_t c_max_idx = static_cast<size_t>(m - 1) + static_cast<size_t>(n - 1) * static_cast<size_t>(ldc);
        std::memset(C, 0, (c_max_idx + 1) * elem_size);
        return CUBLAS_STATUS_SUCCESS;
    }
    for (int col = 0; col < n; ++col) {
        for (int row = 0; row < m; ++row) {
            double acc = 0.0;
            for (int p = 0; p < k; ++p) {
                const int a_row = (transa == CUBLAS_OP_N) ? row : p;
                const int a_col = (transa == CUBLAS_OP_N) ? p : row;
                const int b_row = (transb == CUBLAS_OP_N) ? p : col;
                const int b_col = (transb == CUBLAS_OP_N) ? col : p;

                const size_t a_idx = static_cast<size_t>(a_row) + static_cast<size_t>(a_col) * static_cast<size_t>(lda);
                const size_t b_idx = static_cast<size_t>(b_row) + static_cast<size_t>(b_col) * static_cast<size_t>(ldb);
                acc += read_elem(A, Atype, a_idx) * read_elem(B, Btype, b_idx);
            }
            const size_t c_idx = static_cast<size_t>(row) + static_cast<size_t>(col) * static_cast<size_t>(ldc);
            const double c_prev = (beta == 0.0) ? 0.0 : read_elem(C, Ctype, c_idx);
            const double out = alpha * acc + beta * c_prev;
            write_elem(C, Ctype, c_idx, out);
        }
    }
    return CUBLAS_STATUS_SUCCESS;
}

double gelu(double x) {
    // cuBLASLt specifies the tanh approximation, not the erf-based GELU.
    constexpr double sqrt_two_over_pi = 0.7978845608028654;
    return 0.5 * x * (1.0 + std::tanh(sqrt_two_over_pi * (x + 0.044715 * x * x * x)));
}

template<class T>
T* strided_start(T* x, int n, int inc) {
    return inc < 0 ? x + static_cast<ptrdiff_t>((1 - n) * inc) : x;
}

// CPU kernels shared by the S and D entry points. Reductions accumulate in
// double for both precisions.
template<class T>
cublasStatus_t cpu_iamax(int n, const T* x, int incx, int* result, bool largest) {
    if (!x || incx == 0) return CUBLAS_STATUS_INVALID_VALUE;
    const T* x0 = strided_start(x, n, incx);
    int best = 0;
    T best_val = std::fabs(x0[0]);
    for (int i = 1; i < n; ++i) {
        const T v = std::fabs(x0[static_cast<ptrdiff_t>(i) * incx]);
        if (largest ? v > best_val : v < best_val) {
            best_val = v;
            best = i;
        }
    }
    // cuBLAS returns 1-based index.
    *result = best + 1;
    return CUBLAS_STATUS_SUCCESS;
}

template<class T>
cublasStatus_t cpu_asum(int n, const T* x, int incx, T* result) {
    if (!x || incx == 0) return CUBLAS_STATUS_INVALID_VALUE;
    const T* x0 = strided_start(x, n, incx);
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        sum += std::fabs(static_cast<double>(x0[static_cast<ptrdiff_t>(i) * incx]));
    }
    *result = static_cast<T>(sum);
    return CUBLAS_STATUS_SUCCESS;
}

// axpy and copy walk the elements in order, so an increment of 0 reuses one
// element: x broadcasts, and y accumulates (axpy) or keeps the last element
// written (copy). cuBLAS returns success for every increment (measured on an
// Ampere GPU with cuBLAS 12.4 and 12.8).
template<class T>
cublasStatus_t cpu_axpy(int n, T a, const T* x, int incx, T* y, int incy) {
    const T* x0 = strided_start(x, n, incx);
    T* y0 = strided_start(y, n, incy);
    for (int i = 0; i < n; ++i) {
        y0[static_cast<ptrdiff_t>(i) * incy] = a * x0[static_cast<ptrdiff_t>(i) * incx] + y0[static_cast<ptrdiff_t>(i) * incy];
    }
    return CUBLAS_STATUS_SUCCESS;
}

template<class T>
cublasStatus_t cpu_copy(int n, const T* x, int incx, T* y, int incy) {
    const T* x0 = strided_start(x, n, incx);
    T* y0 = strided_start(y, n, incy);
    for (int i = 0; i < n; ++i) {
        y0[static_cast<ptrdiff_t>(i) * incy] = x0[static_cast<ptrdiff_t>(i) * incx];
    }
    return CUBLAS_STATUS_SUCCESS;
}

template<class T>
cublasStatus_t cpu_dot(int n, const T* x, int incx, const T* y, int incy, T* result) {
    if (!x || !y || incx == 0 || incy == 0) return CUBLAS_STATUS_INVALID_VALUE;
    const T* x0 = strided_start(x, n, incx);
    const T* y0 = strided_start(y, n, incy);
    double acc = 0.0;
    for (int i = 0; i < n; ++i) {
        acc += static_cast<double>(x0[static_cast<ptrdiff_t>(i) * incx]) * static_cast<double>(y0[static_cast<ptrdiff_t>(i) * incy]);
    }
    *result = static_cast<T>(acc);
    return CUBLAS_STATUS_SUCCESS;
}

template<class T>
cublasStatus_t cpu_nrm2(int n, const T* x, int incx, T* result) {
    if (!x || incx == 0) return CUBLAS_STATUS_INVALID_VALUE;
    const T* x0 = strided_start(x, n, incx);
    double acc = 0.0;
    for (int i = 0; i < n; ++i) {
        const double v = static_cast<double>(x0[static_cast<ptrdiff_t>(i) * incx]);
        acc += v * v;
    }
    *result = static_cast<T>(std::sqrt(acc));
    return CUBLAS_STATUS_SUCCESS;
}

// scal leaves x untouched when incx <= 0, like the reference BLAS.
template<class T>
cublasStatus_t cpu_scal(int n, T a, T* x, int incx) {
    if (n <= 0 || incx <= 0) return CUBLAS_STATUS_SUCCESS;
    T* x0 = strided_start(x, n, incx);
    for (int i = 0; i < n; ++i) {
        x0[static_cast<ptrdiff_t>(i) * incx] *= a;
    }
    return CUBLAS_STATUS_SUCCESS;
}

template<class T>
cublasStatus_t cpu_gemv(cublasOperation_t trans, int m, int n, T a, const T* A, int lda, const T* x, int incx,
                        T b, T* y, int incy) {
    if (m < 0 || n < 0 || lda < std::max(1, m) || incx == 0 || incy == 0) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    const int input_size = trans == CUBLAS_OP_N ? n : m;
    const int output_size = trans == CUBLAS_OP_N ? m : n;
    const T* x0 = strided_start(x, input_size, incx);
    T* y0 = strided_start(y, output_size, incy);
    for (int output = 0; output < output_size; ++output) {
        double acc = 0.0;
        for (int input = 0; input < input_size; ++input) {
            const int row = trans == CUBLAS_OP_N ? output : input;
            const int col = trans == CUBLAS_OP_N ? input : output;
            acc += static_cast<double>(A[col_major_index(row, col, lda)]) *
                   static_cast<double>(x0[static_cast<ptrdiff_t>(input) * incx]);
        }
        T& destination = y0[static_cast<ptrdiff_t>(output) * incy];
        // With beta == 0, y is not read, so a stale NaN does not propagate.
        const double previous = b == 0.0 ? 0.0 : b * static_cast<double>(destination);
        destination = static_cast<T>(a * acc + previous);
    }
    return CUBLAS_STATUS_SUCCESS;
}

template<class T>
cublasStatus_t cpu_ger(int m, int n, T a, const T* x, int incx, const T* y, int incy, T* A, int lda) {
    if (m < 0 || n < 0 || lda < std::max(1, m) || incx == 0 || incy == 0) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    const T* x0 = strided_start(x, m, incx);
    const T* y0 = strided_start(y, n, incy);
    for (int col = 0; col < n; ++col) {
        for (int row = 0; row < m; ++row) {
            A[col_major_index(row, col, lda)] +=
                a * x0[static_cast<ptrdiff_t>(row) * incx] *
                y0[static_cast<ptrdiff_t>(col) * incy];
        }
    }
    return CUBLAS_STATUS_SUCCESS;
}

// The CUBLAS_STATUS_INVALID_VALUE conditions the cuBLAS reference lists for
// gemm, gemmBatched, gemmStridedBatched and their Ex variants.
cublasStatus_t check_gemm_arguments(cublasOperation_t transa, cublasOperation_t transb,
                                    int m, int n, int k, int lda, int ldb, int ldc) {
    const auto valid_op = [](cublasOperation_t op) {
        return op == CUBLAS_OP_N || op == CUBLAS_OP_T || op == CUBLAS_OP_C;
    };
    if (m < 0 || n < 0 || k < 0 || !valid_op(transa) || !valid_op(transb)) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (lda < std::max(1, transa == CUBLAS_OP_N ? m : k) ||
        ldb < std::max(1, transb == CUBLAS_OP_N ? k : n) ||
        ldc < std::max(1, m)) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    return CUBLAS_STATUS_SUCCESS;
}

// Checks the leading dimensions and, against FakeGPU's tracked allocations,
// the extent of every operand a column-major GEMM touches.
cublasStatus_t check_gemm_extents(
    cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k,
    const void* A, int lda, size_t a_elem_size,
    const void* B, int ldb, size_t b_elem_size,
    const void* C, int ldc, size_t c_elem_size) {
    const int a_rows = (transa == CUBLAS_OP_N) ? m : k;
    const int a_cols = (transa == CUBLAS_OP_N) ? k : m;
    const int b_rows = (transb == CUBLAS_OP_N) ? k : n;
    const int b_cols = (transb == CUBLAS_OP_N) ? n : k;
    if (a_rows > lda || b_rows > ldb || m > ldc) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    const size_t a_max_idx = static_cast<size_t>(a_rows - 1) + static_cast<size_t>(a_cols - 1) * static_cast<size_t>(lda);
    const size_t b_max_idx = static_cast<size_t>(b_rows - 1) + static_cast<size_t>(b_cols - 1) * static_cast<size_t>(ldb);
    const size_t c_max_idx = static_cast<size_t>(m - 1) + static_cast<size_t>(n - 1) * static_cast<size_t>(ldc);
    // With k == 0 no element of A or B is read.
    if ((k > 0 && (!ensure_allocation_at_least(A, (a_max_idx + 1) * a_elem_size) ||
                   !ensure_allocation_at_least(B, (b_max_idx + 1) * b_elem_size))) ||
        !ensure_allocation_at_least(C, (c_max_idx + 1) * c_elem_size)) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    return CUBLAS_STATUS_SUCCESS;
}

template<class T> constexpr int cuda_data_type();
template<> constexpr int cuda_data_type<float>() { return 0; }   // CUDA_R_32F
template<> constexpr int cuda_data_type<double>() { return 1; }  // CUDA_R_64F

// CPU paths of the S and D GEMM entry points; `name` is reported in logs
// and unsupported-API events.
template<class T>
cublasStatus_t cpu_gemm(const char* name, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k,
                        T alpha, const T* A, int lda, const T* B, int ldb, T beta, T* C, int ldc) {
    const cublasStatus_t arguments = check_gemm_arguments(transa, transb, m, n, k, lda, ldb, ldc);
    if (arguments != CUBLAS_STATUS_SUCCESS) return arguments;
    if (m == 0 || n == 0) {
        return CUBLAS_STATUS_SUCCESS;
    }
    const double a = static_cast<double>(alpha);
    const double b = static_cast<double>(beta);
    const cublasStatus_t extents = check_gemm_extents(
        transa, transb, m, n, k, A, lda, sizeof(T), B, ldb, sizeof(T), C, ldc, sizeof(T));
    if (extents != CUBLAS_STATUS_SUCCESS) return extents;

    constexpr int dtype = cuda_data_type<T>();
    cublasStatus_t status = gemm_col_major(name, transa, transb, m, n, k, a, A, dtype, lda, B, dtype, ldb, b, C, dtype, ldc);
    if (status != CUBLAS_STATUS_SUCCESS) return status;
    FGPU_LOG("[FakeCUBLAS] %s m=%d n=%d k=%d (cpu)\n", name, m, n, k);
    return CUBLAS_STATUS_SUCCESS;
}

template<class T>
cublasStatus_t cpu_gemm_strided_batched(
    const char* name, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k, T alpha,
    const T* A, int lda, long long strideA, const T* B, int ldb, long long strideB,
    T beta, T* C, int ldc, long long strideC, int batchCount) {
    const cublasStatus_t arguments = check_gemm_arguments(transa, transb, m, n, k, lda, ldb, ldc);
    if (arguments != CUBLAS_STATUS_SUCCESS) return arguments;
    if (batchCount < 0 || strideA < 0 || strideB < 0 || strideC < 0) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    const double a = static_cast<double>(alpha);
    const double b = static_cast<double>(beta);
    constexpr int dtype = cuda_data_type<T>();
    for (int batch = 0; batch < batchCount; ++batch) {
        const T* Ab = A + static_cast<ptrdiff_t>(batch) * strideA;
        const T* Bb = B + static_cast<ptrdiff_t>(batch) * strideB;
        T* Cb = C + static_cast<ptrdiff_t>(batch) * strideC;
        cublasStatus_t status = gemm_col_major(name, transa, transb, m, n, k, a, Ab, dtype, lda, Bb, dtype, ldb, b, Cb, dtype, ldc);
        if (status != CUBLAS_STATUS_SUCCESS) return status;
    }
    FGPU_LOG("[FakeCUBLAS] %s m=%d n=%d k=%d batchCount=%d (cpu)\n", name, m, n, k, batchCount);
    return CUBLAS_STATUS_SUCCESS;
}

template<class T>
cublasStatus_t cpu_gemm_batched(
    const char* name, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k, T alpha,
    const T* const Aarray[], int lda, const T* const Barray[], int ldb,
    T beta, T* const Carray[], int ldc, int batchCount) {
    const cublasStatus_t arguments = check_gemm_arguments(transa, transb, m, n, k, lda, ldb, ldc);
    if (arguments != CUBLAS_STATUS_SUCCESS) return arguments;
    const double a = static_cast<double>(alpha);
    const double b = static_cast<double>(beta);
    constexpr int dtype = cuda_data_type<T>();
    for (int batch = 0; batch < batchCount; ++batch) {
        const T* Ab = Aarray[batch];
        const T* Bb = Barray[batch];
        T* Cb = Carray[batch];
        if (!Ab || !Bb || !Cb) {
            return CUBLAS_STATUS_INVALID_VALUE;
        }
        cublasStatus_t status = gemm_col_major(name, transa, transb, m, n, k, a, Ab, dtype, lda, Bb, dtype, ldb, b, Cb, dtype, ldc);
        if (status != CUBLAS_STATUS_SUCCESS) return status;
    }
    FGPU_LOG("[FakeCUBLAS] %s m=%d n=%d k=%d batchCount=%d (cpu)\n", name, m, n, k, batchCount);
    return CUBLAS_STATUS_SUCCESS;
}

template<class F>
cublasStatus_t with_handle(cublasHandle_t handle, F&& f) {
    std::lock_guard<std::mutex> lock(g_mutex);
    auto it = g_handles.find(handle);
    if (it == g_handles.end()) {
        return CUBLAS_STATUS_NOT_INITIALIZED;
    }
    f(*it->second);
    return CUBLAS_STATUS_SUCCESS;
}

bool is_supported_gemm_datatype(int dataType) {
    switch (dataType) {
        case CUDA_R_32F:
        case CUDA_R_64F:
        case CUDA_R_16F:
        case CUDA_R_8I:
        case CUDA_R_32I:
        case CUDA_R_16BF:
        case CUDA_R_8F_E4M3:
        case CUDA_R_8F_E5M2:
            return true;
        default:
            return false;
    }
}

cublasStatus_t check_device_dtype_compat(int cuda_data_type, const char* op_name) {
    auto gpu_dtype = fake_gpu::cuda_dtype_to_gpu_dtype(cuda_data_type);
    if (!gpu_dtype.has_value() &&
        (cuda_data_type == CUDA_R_8F_E4M3 || cuda_data_type == CUDA_R_8F_E5M2)) {
        gpu_dtype = fake_gpu::GpuDataType::FP8;
    }
    if (!gpu_dtype.has_value()) {
        return CUBLAS_STATUS_SUCCESS;
    }

    auto& gs = fake_gpu::GlobalState::instance();
    const int dev_idx = gs.get_current_device();
    auto& device = gs.get_device(dev_idx);
    if (device.profile.supports(*gpu_dtype)) {
        return CUBLAS_STATUS_SUCCESS;
    }

    gs.record_compat_event(dev_idx, op_name, fake_gpu::to_string(*gpu_dtype));
    if (fake_gpu::BackendConfig::instance().strict_compat()) {
        FGPU_LOG("[FakeCUBLAS] %s: %s not supported on %s (%s) - returning NOT_SUPPORTED\n",
                 op_name,
                 fake_gpu::to_string(*gpu_dtype),
                 device.profile.name.c_str(),
                 fake_gpu::to_string(device.profile.architecture));
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }

    FGPU_LOG("[FakeCUBLAS] WARNING: %s: %s not supported on %s (%s), proceeding anyway (strict_compat=off)\n",
             op_name,
             fake_gpu::to_string(*gpu_dtype),
             device.profile.name.c_str(),
             fake_gpu::to_string(device.profile.architecture));
    return CUBLAS_STATUS_SUCCESS;
}

} // namespace

extern "C" {

// ============================================================================
// Handle Management
// ============================================================================

cublasStatus_t cublasCreate_v2(cublasHandle_t *handle) {
    if (!handle) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }

    std::lock_guard<std::mutex> lock(g_mutex);

    CublasHandle *h = new CublasHandle();
    *handle = reinterpret_cast<cublasHandle_t>(h);
    g_handles[*handle] = h;

    FGPU_LOG("[FakeCUBLAS] cublasCreate_v2 handle=%p\n", *handle);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasCreate(cublasHandle_t *handle) {
    return cublasCreate_v2(handle);
}

cublasStatus_t cublasDestroy_v2(cublasHandle_t handle) {
    std::lock_guard<std::mutex> lock(g_mutex);

    auto it = g_handles.find(handle);
    if (it == g_handles.end()) {
        return CUBLAS_STATUS_NOT_INITIALIZED;
    }

    delete it->second;
    g_handles.erase(it);

    FGPU_LOG("[FakeCUBLAS] cublasDestroy_v2 handle=%p\n", handle);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasDestroy(cublasHandle_t handle) {
    return cublasDestroy_v2(handle);
}

cublasStatus_t cublasGetVersion_v2(cublasHandle_t handle, int *version) {
    if (!version) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }

    *version = CUBLAS_VERSION;
    FGPU_LOG("[FakeCUBLAS] cublasGetVersion_v2 returning %d\n", *version);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasGetProperty(int type, int *value) {
    if (!value) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    // libraryPropertyType: MAJOR_VERSION, MINOR_VERSION, PATCH_LEVEL.
    switch (type) {
        case 0: *value = CUBLAS_VER_MAJOR; return CUBLAS_STATUS_SUCCESS;
        case 1: *value = CUBLAS_VER_MINOR; return CUBLAS_STATUS_SUCCESS;
        case 2: *value = CUBLAS_VER_PATCH; return CUBLAS_STATUS_SUCCESS;
        default: return CUBLAS_STATUS_INVALID_VALUE;
    }
}

// ============================================================================
// Stream Management
// ============================================================================

cublasStatus_t cublasSetStream_v2(cublasHandle_t handle, void *streamId) {
    return with_handle(handle, [&](CublasHandle& h) {
        h.stream = streamId;
        FGPU_LOG("[FakeCUBLAS] cublasSetStream_v2 stream=%p\n", streamId);
    });
}

cublasStatus_t cublasSetStream(cublasHandle_t handle, void *streamId) {
    return cublasSetStream_v2(handle, streamId);
}

cublasStatus_t cublasGetStream_v2(cublasHandle_t handle, void **streamId) {
    if (!streamId) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    return with_handle(handle, [&](const CublasHandle& h) { *streamId = h.stream; });
}

cublasStatus_t cublasGetStream(cublasHandle_t handle, void **streamId) {
    return cublasGetStream_v2(handle, streamId);
}

// ============================================================================
// Pointer Mode
// ============================================================================

cublasStatus_t cublasSetPointerMode_v2(cublasHandle_t handle, cublasPointerMode_t mode) {
    return with_handle(handle, [&](CublasHandle& h) {
        h.pointerMode = mode;
        FGPU_LOG("[FakeCUBLAS] cublasSetPointerMode_v2 mode=%d\n", mode);
    });
}

cublasStatus_t cublasGetPointerMode_v2(cublasHandle_t handle, cublasPointerMode_t *mode) {
    if (!mode) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    return with_handle(handle, [&](const CublasHandle& h) { *mode = h.pointerMode; });
}

// ============================================================================
// Math Mode
// ============================================================================

cublasStatus_t cublasSetMathMode(cublasHandle_t handle, cublasMath_t mode) {
    return with_handle(handle, [&](CublasHandle& h) {
        h.mathMode = mode;
        FGPU_LOG("[FakeCUBLAS] cublasSetMathMode mode=%d\n", mode);
    });
}

cublasStatus_t cublasGetMathMode(cublasHandle_t handle, cublasMath_t *mode) {
    if (!mode) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    return with_handle(handle, [&](const CublasHandle& h) { *mode = h.mathMode; });
}

// ============================================================================
// Atomics Mode
// ============================================================================

cublasStatus_t cublasSetAtomicsMode(cublasHandle_t handle, cublasAtomicsMode_t mode) {
    return with_handle(handle, [&](CublasHandle& h) {
        h.atomicsMode = mode;
        FGPU_LOG("[FakeCUBLAS] cublasSetAtomicsMode mode=%d\n", mode);
    });
}

cublasStatus_t cublasGetAtomicsMode(cublasHandle_t handle, cublasAtomicsMode_t *mode) {
    if (!mode) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    return with_handle(handle, [&](const CublasHandle& h) { *mode = h.atomicsMode; });
}

// ============================================================================
// BLAS Level 1: Vector Operations (Stubs - return random results)
// ============================================================================

cublasStatus_t cublasIsamax_v2(cublasHandle_t handle, int n, const float *x, int incx, int *result) {
    if (!result) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (n <= 0 || incx <= 0) {
        *result = 0;
        return CUBLAS_STATUS_SUCCESS;
    }
#if FAKEGPU_CPU_SIMULATION
    const cublasStatus_t status = cpu_iamax(n, x, incx, result, /*largest=*/true);
    if (status == CUBLAS_STATUS_SUCCESS) {
        FGPU_LOG("[FakeCUBLAS] cublasIsamax_v2 n=%d result=%d (cpu)\n", n, *result);
    }
    return status;
#else
    if (fake_gpu::record_unsupported_api("cublasIsamax_v2", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    *result = std::uniform_int_distribution<int>(1, n)(g_rng);
    FGPU_LOG("[FakeCUBLAS] cublasIsamax_v2 n=%d result=%d\n", n, *result);
    return CUBLAS_STATUS_SUCCESS;
#endif
}

cublasStatus_t cublasIdamax_v2(cublasHandle_t handle, int n, const double *x, int incx, int *result) {
    if (!result) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (n <= 0 || incx <= 0) {
        *result = 0;
        return CUBLAS_STATUS_SUCCESS;
    }
#if FAKEGPU_CPU_SIMULATION
    return cpu_iamax(n, x, incx, result, /*largest=*/true);
#else
    if (fake_gpu::record_unsupported_api("cublasIdamax_v2", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    *result = std::uniform_int_distribution<int>(1, n)(g_rng);
    return CUBLAS_STATUS_SUCCESS;
#endif
}

cublasStatus_t cublasIsamin_v2(cublasHandle_t handle, int n, const float *x, int incx, int *result) {
    if (!result) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (n <= 0 || incx <= 0) {
        *result = 0;
        return CUBLAS_STATUS_SUCCESS;
    }
#if FAKEGPU_CPU_SIMULATION
    return cpu_iamax(n, x, incx, result, /*largest=*/false);
#else
    if (fake_gpu::record_unsupported_api("cublasIsamin_v2", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    *result = std::uniform_int_distribution<int>(1, n)(g_rng);
    return CUBLAS_STATUS_SUCCESS;
#endif
}

cublasStatus_t cublasIdamin_v2(cublasHandle_t handle, int n, const double *x, int incx, int *result) {
    if (!result) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (n <= 0 || incx <= 0) {
        *result = 0;
        return CUBLAS_STATUS_SUCCESS;
    }
#if FAKEGPU_CPU_SIMULATION
    return cpu_iamax(n, x, incx, result, /*largest=*/false);
#else
    if (fake_gpu::record_unsupported_api("cublasIdamin_v2", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    *result = std::uniform_int_distribution<int>(1, n)(g_rng);
    return CUBLAS_STATUS_SUCCESS;
#endif
}

cublasStatus_t cublasSasum_v2(cublasHandle_t handle, int n, const float *x, int incx, float *result) {
    if (!result) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (n <= 0 || incx <= 0) {
        *result = 0;
        return CUBLAS_STATUS_SUCCESS;
    }
#if FAKEGPU_CPU_SIMULATION
    return cpu_asum(n, x, incx, result);
#else
    if (fake_gpu::record_unsupported_api("cublasSasum_v2", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    *result = std::uniform_real_distribution<float>(0.0f, static_cast<float>(n))(g_rng);
    return CUBLAS_STATUS_SUCCESS;
#endif
}

cublasStatus_t cublasDasum_v2(cublasHandle_t handle, int n, const double *x, int incx, double *result) {
    if (!result) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (n <= 0 || incx <= 0) {
        *result = 0;
        return CUBLAS_STATUS_SUCCESS;
    }
#if FAKEGPU_CPU_SIMULATION
    return cpu_asum(n, x, incx, result);
#else
    if (fake_gpu::record_unsupported_api("cublasDasum_v2", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    *result = std::uniform_real_distribution<double>(0.0, static_cast<double>(n))(g_rng);
    return CUBLAS_STATUS_SUCCESS;
#endif
}

cublasStatus_t cublasSaxpy_v2(cublasHandle_t handle, int n, const float *alpha, const float *x, int incx, float *y, int incy) {
    if (n <= 0) {
        return CUBLAS_STATUS_SUCCESS;
    }
    if (!alpha || !x || !y) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
#if FAKEGPU_CPU_SIMULATION
    const cublasStatus_t status = cpu_axpy(n, *alpha, x, incx, y, incy);
    if (status == CUBLAS_STATUS_SUCCESS) {
        FGPU_LOG("[FakeCUBLAS] cublasSaxpy_v2 n=%d (cpu)\n", n);
    }
    return status;
#else
    if (fake_gpu::record_unsupported_api("cublasSaxpy_v2", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    // y = alpha*x + y - just fill with random values
    fillRandom(y, n);
    FGPU_LOG("[FakeCUBLAS] cublasSaxpy_v2 n=%d\n", n);
    return CUBLAS_STATUS_SUCCESS;
#endif
}

cublasStatus_t cublasDaxpy_v2(cublasHandle_t handle, int n, const double *alpha, const double *x, int incx, double *y, int incy) {
    if (n <= 0) {
        return CUBLAS_STATUS_SUCCESS;
    }
    if (!alpha || !x || !y) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
#if FAKEGPU_CPU_SIMULATION
    return cpu_axpy(n, *alpha, x, incx, y, incy);
#else
    if (fake_gpu::record_unsupported_api("cublasDaxpy_v2", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    fillRandom(y, n);
    return CUBLAS_STATUS_SUCCESS;
#endif
}

cublasStatus_t cublasScopy_v2(cublasHandle_t handle, int n, const float *x, int incx, float *y, int incy) {
    if (n <= 0) {
        return CUBLAS_STATUS_SUCCESS;
    }
    if (!x || !y) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
#if FAKEGPU_CPU_SIMULATION
    return cpu_copy(n, x, incx, y, incy);
#else
    if (fake_gpu::record_unsupported_api("cublasScopy_v2", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    fillRandom(y, n);
    return CUBLAS_STATUS_SUCCESS;
#endif
}

cublasStatus_t cublasDcopy_v2(cublasHandle_t handle, int n, const double *x, int incx, double *y, int incy) {
    if (n <= 0) {
        return CUBLAS_STATUS_SUCCESS;
    }
    if (!x || !y) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
#if FAKEGPU_CPU_SIMULATION
    return cpu_copy(n, x, incx, y, incy);
#else
    if (fake_gpu::record_unsupported_api("cublasDcopy_v2", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    fillRandom(y, n);
    return CUBLAS_STATUS_SUCCESS;
#endif
}

cublasStatus_t cublasSdot_v2(cublasHandle_t handle, int n, const float *x, int incx, const float *y, int incy, float *result) {
    if (!result) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (n <= 0) {
        *result = 0;
        return CUBLAS_STATUS_SUCCESS;
    }
#if FAKEGPU_CPU_SIMULATION
    return cpu_dot(n, x, incx, y, incy, result);
#else
    if (fake_gpu::record_unsupported_api("cublasSdot_v2", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    *result = std::uniform_real_distribution<float>(-10.0f, 10.0f)(g_rng);
    return CUBLAS_STATUS_SUCCESS;
#endif
}

cublasStatus_t cublasDdot_v2(cublasHandle_t handle, int n, const double *x, int incx, const double *y, int incy, double *result) {
    if (!result) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (n <= 0) {
        *result = 0;
        return CUBLAS_STATUS_SUCCESS;
    }
#if FAKEGPU_CPU_SIMULATION
    return cpu_dot(n, x, incx, y, incy, result);
#else
    if (fake_gpu::record_unsupported_api("cublasDdot_v2", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    *result = std::uniform_real_distribution<double>(-10.0, 10.0)(g_rng);
    return CUBLAS_STATUS_SUCCESS;
#endif
}

cublasStatus_t cublasSnrm2_v2(cublasHandle_t handle, int n, const float *x, int incx, float *result) {
    if (!result) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (n <= 0 || incx <= 0) {
        *result = 0;
        return CUBLAS_STATUS_SUCCESS;
    }
#if FAKEGPU_CPU_SIMULATION
    return cpu_nrm2(n, x, incx, result);
#else
    if (fake_gpu::record_unsupported_api("cublasSnrm2_v2", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    *result = std::uniform_real_distribution<float>(0.0f, 10.0f)(g_rng);
    return CUBLAS_STATUS_SUCCESS;
#endif
}

cublasStatus_t cublasDnrm2_v2(cublasHandle_t handle, int n, const double *x, int incx, double *result) {
    if (!result) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (n <= 0 || incx <= 0) {
        *result = 0;
        return CUBLAS_STATUS_SUCCESS;
    }
#if FAKEGPU_CPU_SIMULATION
    return cpu_nrm2(n, x, incx, result);
#else
    if (fake_gpu::record_unsupported_api("cublasDnrm2_v2", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    *result = std::uniform_real_distribution<double>(0.0, 10.0)(g_rng);
    return CUBLAS_STATUS_SUCCESS;
#endif
}

cublasStatus_t cublasSscal_v2(cublasHandle_t handle, int n, const float *alpha, float *x, int incx) {
    if (n <= 0 || incx <= 0) {
        return CUBLAS_STATUS_SUCCESS;
    }
    if (!alpha || !x) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
#if FAKEGPU_CPU_SIMULATION
    return cpu_scal(n, *alpha, x, incx);
#else
    if (fake_gpu::record_unsupported_api("cublasSscal_v2", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    fillRandom(x, n);
    return CUBLAS_STATUS_SUCCESS;
#endif
}

cublasStatus_t cublasDscal_v2(cublasHandle_t handle, int n, const double *alpha, double *x, int incx) {
    if (n <= 0 || incx <= 0) {
        return CUBLAS_STATUS_SUCCESS;
    }
    if (!alpha || !x) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
#if FAKEGPU_CPU_SIMULATION
    return cpu_scal(n, *alpha, x, incx);
#else
    if (fake_gpu::record_unsupported_api("cublasDscal_v2", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    fillRandom(x, n);
    return CUBLAS_STATUS_SUCCESS;
#endif
}

// ============================================================================
// BLAS Level 2: Matrix-Vector Operations
// ============================================================================

cublasStatus_t cublasSgemv_v2(cublasHandle_t handle, cublasOperation_t trans, int m, int n, const float *alpha, const float *A, int lda, const float *x, int incx, const float *beta, float *y, int incy) {
    if (!A || !x || !y || !alpha || !beta) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
#if FAKEGPU_CPU_SIMULATION
    const cublasStatus_t status = cpu_gemv(trans, m, n, *alpha, A, lda, x, incx, *beta, y, incy);
    if (status == CUBLAS_STATUS_SUCCESS) {
        FGPU_LOG("[FakeCUBLAS] cublasSgemv_v2 trans=%d m=%d n=%d (cpu)\n", trans, m, n);
    }
    return status;
#else
    if (fake_gpu::record_unsupported_api("cublasSgemv_v2", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    int output_size = (trans == CUBLAS_OP_N) ? m : n;
    fillRandom(y, output_size);

    FGPU_LOG("[FakeCUBLAS] cublasSgemv_v2 trans=%d m=%d n=%d\n", trans, m, n);
    return CUBLAS_STATUS_SUCCESS;
#endif
}

cublasStatus_t cublasDgemv_v2(cublasHandle_t handle, cublasOperation_t trans, int m, int n, const double *alpha, const double *A, int lda, const double *x, int incx, const double *beta, double *y, int incy) {
    if (!A || !x || !y || !alpha || !beta) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
#if FAKEGPU_CPU_SIMULATION
    return cpu_gemv(trans, m, n, *alpha, A, lda, x, incx, *beta, y, incy);
#else
    if (fake_gpu::record_unsupported_api("cublasDgemv_v2", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    int output_size = (trans == CUBLAS_OP_N) ? m : n;
    fillRandom(y, output_size);

    return CUBLAS_STATUS_SUCCESS;
#endif
}

cublasStatus_t cublasSger_v2(cublasHandle_t handle, int m, int n, const float *alpha, const float *x, int incx, const float *y, int incy, float *A, int lda) {
    if (!A || !x || !y || !alpha) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
#if FAKEGPU_CPU_SIMULATION
    return cpu_ger(m, n, *alpha, x, incx, y, incy, A, lda);
#else
    if (fake_gpu::record_unsupported_api("cublasSger_v2", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    fillRandom(A, m * n);
    return CUBLAS_STATUS_SUCCESS;
#endif
}

cublasStatus_t cublasDger_v2(cublasHandle_t handle, int m, int n, const double *alpha, const double *x, int incx, const double *y, int incy, double *A, int lda) {
    if (!A || !x || !y || !alpha) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
#if FAKEGPU_CPU_SIMULATION
    return cpu_ger(m, n, *alpha, x, incx, y, incy, A, lda);
#else
    if (fake_gpu::record_unsupported_api("cublasDger_v2", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    fillRandom(A, m * n);
    return CUBLAS_STATUS_SUCCESS;
#endif
}

// ============================================================================
// BLAS Level 3: Matrix-Matrix Operations (GEMM)
// ============================================================================

cublasStatus_t cublasSgemm_v2(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k, const float *alpha, const float *A, int lda, const float *B, int ldb, const float *beta, float *C, int ldc) {
    if (!A || !B || !C || !alpha || !beta) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }

#if FAKEGPU_CPU_SIMULATION
    const cublasStatus_t status = cpu_gemm("cublasSgemm_v2", transa, transb, m, n, k, *alpha, A, lda, B, ldb, *beta, C, ldc);
    if (status != CUBLAS_STATUS_SUCCESS) return status;
#else
    if (fake_gpu::record_unsupported_api("cublasSgemm_v2", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    // C is m x n - fill with random values
    size_t total_elements = static_cast<size_t>(m) * n;
    fillRandom(C, total_elements);

    FGPU_LOG("[FakeCUBLAS] cublasSgemm_v2 m=%d n=%d k=%d (output %zu elements)\n", m, n, k, total_elements);
#endif
    record_gemm(C, m, n, k);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasDgemm_v2(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k, const double *alpha, const double *A, int lda, const double *B, int ldb, const double *beta, double *C, int ldc) {
    if (!A || !B || !C || !alpha || !beta) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }

#if FAKEGPU_CPU_SIMULATION
    const cublasStatus_t status = cpu_gemm("cublasDgemm_v2", transa, transb, m, n, k, *alpha, A, lda, B, ldb, *beta, C, ldc);
    if (status != CUBLAS_STATUS_SUCCESS) return status;
#else
    if (fake_gpu::record_unsupported_api("cublasDgemm_v2", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    size_t total_elements = static_cast<size_t>(m) * n;
    fillRandom(C, total_elements);

    FGPU_LOG("[FakeCUBLAS] cublasDgemm_v2 m=%d n=%d k=%d (output %zu elements)\n", m, n, k, total_elements);
#endif
    record_gemm(C, m, n, k);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasHgemm(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k, const __half *alpha, const __half *A, int lda, const __half *B, int ldb, const __half *beta, __half *C, int ldc) {
    if (!A || !B || !C || !alpha || !beta) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
#if FAKEGPU_CPU_SIMULATION
    const cublasStatus_t arguments = check_gemm_arguments(transa, transb, m, n, k, lda, ldb, ldc);
    if (arguments != CUBLAS_STATUS_SUCCESS) return arguments;
    const double a = half_to_float(*alpha);
    const double b = half_to_float(*beta);
    cublasStatus_t status = gemm_col_major("cublasHgemm", transa, transb, m, n, k, a, A, 2, lda, B, 2, ldb, b, C, 2, ldc);
    if (status != CUBLAS_STATUS_SUCCESS) return status;
    FGPU_LOG("[FakeCUBLAS] cublasHgemm m=%d n=%d k=%d (cpu)\n", m, n, k);
#else
    if (fake_gpu::record_unsupported_api("cublasHgemm", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    // Fill with random float16 values (simplified - just set random bits)
    size_t total_elements = static_cast<size_t>(m) * n;
    std::uniform_int_distribution<unsigned short> dist(0, 0xFFFF);
    for (size_t i = 0; i < total_elements; i++) {
        C[i].x = dist(g_rng);
    }

    FGPU_LOG("[FakeCUBLAS] cublasHgemm m=%d n=%d k=%d\n", m, n, k);
#endif
    record_gemm(C, m, n, k);
    return CUBLAS_STATUS_SUCCESS;
}

// ============================================================================
// Strided Batched GEMM
// ============================================================================

cublasStatus_t cublasSgemmStridedBatched(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k, const float *alpha, const float *A, int lda, long long int strideA, const float *B, int ldb, long long int strideB, const float *beta, float *C, int ldc, long long int strideC, int batchCount) {
    if (!A || !B || !C || !alpha || !beta) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
#if FAKEGPU_CPU_SIMULATION
    const cublasStatus_t status = cpu_gemm_strided_batched("cublasSgemmStridedBatched", transa, transb, m, n, k, *alpha,
        A, lda, strideA, B, ldb, strideB, *beta, C, ldc, strideC, batchCount);
    if (status != CUBLAS_STATUS_SUCCESS) return status;
#else
    if (fake_gpu::record_unsupported_api("cublasSgemmStridedBatched", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    size_t total_elements = static_cast<size_t>(m) * n * batchCount;
    fillRandom(C, total_elements);

    FGPU_LOG("[FakeCUBLAS] cublasSgemmStridedBatched m=%d n=%d k=%d batchCount=%d\n", m, n, k, batchCount);
#endif
    record_gemm(C, m, n, k, batchCount);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasDgemmStridedBatched(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k, const double *alpha, const double *A, int lda, long long int strideA, const double *B, int ldb, long long int strideB, const double *beta, double *C, int ldc, long long int strideC, int batchCount) {
    if (!A || !B || !C || !alpha || !beta) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
#if FAKEGPU_CPU_SIMULATION
    const cublasStatus_t status = cpu_gemm_strided_batched("cublasDgemmStridedBatched", transa, transb, m, n, k, *alpha,
        A, lda, strideA, B, ldb, strideB, *beta, C, ldc, strideC, batchCount);
    if (status != CUBLAS_STATUS_SUCCESS) return status;
#else
    if (fake_gpu::record_unsupported_api("cublasDgemmStridedBatched", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    size_t total_elements = static_cast<size_t>(m) * n * batchCount;
    fillRandom(C, total_elements);

    FGPU_LOG("[FakeCUBLAS] cublasDgemmStridedBatched m=%d n=%d k=%d batchCount=%d\n", m, n, k, batchCount);
#endif
    record_gemm(C, m, n, k, batchCount);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasHgemmStridedBatched(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k, const __half *alpha, const __half *A, int lda, long long int strideA, const __half *B, int ldb, long long int strideB, const __half *beta, __half *C, int ldc, long long int strideC, int batchCount) {
    if (!A || !B || !C || !alpha || !beta) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }

#if FAKEGPU_CPU_SIMULATION
    const cublasStatus_t arguments = check_gemm_arguments(transa, transb, m, n, k, lda, ldb, ldc);
    if (arguments != CUBLAS_STATUS_SUCCESS) return arguments;
    if (batchCount < 0 || strideA < 0 || strideB < 0 || strideC < 0) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    const double a = half_to_float(*alpha);
    const double b = half_to_float(*beta);
    for (int batch = 0; batch < batchCount; ++batch) {
        const __half* Ab = A + static_cast<ptrdiff_t>(batch) * strideA;
        const __half* Bb = B + static_cast<ptrdiff_t>(batch) * strideB;
        __half* Cb = C + static_cast<ptrdiff_t>(batch) * strideC;
        cublasStatus_t status = gemm_col_major("cublasHgemmStridedBatched", transa, transb, m, n, k, a, Ab, 2, lda, Bb, 2, ldb, b, Cb, 2, ldc);
        if (status != CUBLAS_STATUS_SUCCESS) return status;
    }
    FGPU_LOG("[FakeCUBLAS] cublasHgemmStridedBatched m=%d n=%d k=%d batchCount=%d (cpu)\n", m, n, k, batchCount);
#else
    if (fake_gpu::record_unsupported_api("cublasHgemmStridedBatched", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    size_t total_elements = static_cast<size_t>(m) * n * batchCount;
    std::uniform_int_distribution<unsigned short> dist(0, 0xFFFF);
    for (size_t i = 0; i < total_elements; i++) {
        C[i].x = dist(g_rng);
    }

    FGPU_LOG("[FakeCUBLAS] cublasHgemmStridedBatched m=%d n=%d k=%d batchCount=%d\n", m, n, k, batchCount);
#endif
    record_gemm(C, m, n, k, batchCount);
    return CUBLAS_STATUS_SUCCESS;
}

// ============================================================================
// Batched GEMM
// ============================================================================

cublasStatus_t cublasSgemmBatched(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k, const float *alpha, const float *const Aarray[], int lda, const float *const Barray[], int ldb, const float *beta, float *const Carray[], int ldc, int batchCount) {
    if (!Aarray || !Barray || !Carray || !alpha || !beta) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
#if FAKEGPU_CPU_SIMULATION
    const cublasStatus_t status = cpu_gemm_batched("cublasSgemmBatched", transa, transb, m, n, k, *alpha,
        Aarray, lda, Barray, ldb, *beta, Carray, ldc, batchCount);
    if (status != CUBLAS_STATUS_SUCCESS) return status;
#else
    if (fake_gpu::record_unsupported_api("cublasSgemmBatched", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    size_t matrix_elements = static_cast<size_t>(m) * n;
    for (int i = 0; i < batchCount; i++) {
        if (Carray[i]) {
            fillRandom(Carray[i], matrix_elements);
        }
    }

    FGPU_LOG("[FakeCUBLAS] cublasSgemmBatched m=%d n=%d k=%d batchCount=%d\n", m, n, k, batchCount);
#endif
    record_gemm(first_nonnull_ptr(reinterpret_cast<const void* const*>(Carray), batchCount), m, n, k, batchCount);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasDgemmBatched(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k, const double *alpha, const double *const Aarray[], int lda, const double *const Barray[], int ldb, const double *beta, double *const Carray[], int ldc, int batchCount) {
    if (!Aarray || !Barray || !Carray || !alpha || !beta) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
#if FAKEGPU_CPU_SIMULATION
    const cublasStatus_t status = cpu_gemm_batched("cublasDgemmBatched", transa, transb, m, n, k, *alpha,
        Aarray, lda, Barray, ldb, *beta, Carray, ldc, batchCount);
    if (status != CUBLAS_STATUS_SUCCESS) return status;
#else
    if (fake_gpu::record_unsupported_api("cublasDgemmBatched", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    size_t matrix_elements = static_cast<size_t>(m) * n;
    for (int i = 0; i < batchCount; i++) {
        if (Carray[i]) {
            fillRandom(Carray[i], matrix_elements);
        }
    }

    FGPU_LOG("[FakeCUBLAS] cublasDgemmBatched m=%d n=%d k=%d batchCount=%d\n", m, n, k, batchCount);
#endif
    record_gemm(first_nonnull_ptr(reinterpret_cast<const void* const*>(Carray), batchCount), m, n, k, batchCount);
    return CUBLAS_STATUS_SUCCESS;
}

// ============================================================================
// GEMMEx (Mixed Precision GEMM)
// ============================================================================

cublasStatus_t cublasGemmEx(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k, const void *alpha, const void *A, int Atype, int lda, const void *B, int Btype, int ldb, const void *beta, void *C, int Ctype, int ldc, int computeType, cublasGemmAlgo_t algo) {
    if (!A || !B || !C || !alpha || !beta) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    {
        cublasStatus_t compat = check_device_dtype_compat(Atype, "cublasGemmEx");
        if (compat != CUBLAS_STATUS_SUCCESS) {
            return compat;
        }
    }
    // Cross-device check: A, B, C must be on the same device
    {
        auto& gs = fake_gpu::GlobalState::instance();
        const int current = gs.get_current_device();
        int dev_a = gs.resolve_device_for_ptr(A, current);
        int dev_b = gs.resolve_device_for_ptr(B, current);
        int dev_c = gs.resolve_device_for_ptr(C, current);
        if (dev_a != dev_c || dev_b != dev_c) {
            FGPU_LOG("[FakeCUBLAS] cublasGemmEx: cross-device detected "
                     "(A@dev%d, B@dev%d, C@dev%d)\n", dev_a, dev_b, dev_c);
            return CUBLAS_STATUS_INVALID_VALUE;
        }
    }
#if FAKEGPU_CPU_SIMULATION
    if (!is_supported_gemm_datatype(Atype) || !is_supported_gemm_datatype(Btype) || !is_supported_gemm_datatype(Ctype)) {
        if (fake_gpu::record_unsupported_api("cublasGemmEx", "unsupported_dtype")) {
            return CUBLAS_STATUS_NOT_SUPPORTED;
        }
        FGPU_LOG("[FakeCUBLAS] cublasGemmEx unsupported types A=%d B=%d C=%d; skipping cpu compute\n", Atype, Btype, Ctype);
        record_gemm_typed(C, m, n, k, 1, Atype);
        return CUBLAS_STATUS_SUCCESS;
    }
    const cublasStatus_t arguments = check_gemm_arguments(transa, transb, m, n, k, lda, ldb, ldc);
    if (arguments != CUBLAS_STATUS_SUCCESS) return arguments;
    if (m == 0 || n == 0) {
        return CUBLAS_STATUS_SUCCESS;
    }

    const int scale_type = gemm_scale_type(computeType);
    if (scale_type < 0) {
        if (fake_gpu::record_unsupported_api("cublasGemmEx", "unsupported_compute_type")) {
            return CUBLAS_STATUS_NOT_SUPPORTED;
        }
        return CUBLAS_STATUS_SUCCESS;
    }
    const double a = read_scalar_typed(alpha, scale_type);
    const double b = read_scalar_typed(beta, scale_type);

    const cublasStatus_t extents = check_gemm_extents(
        transa, transb, m, n, k, A, lda, getDataTypeSize(Atype), B, ldb, getDataTypeSize(Btype),
        C, ldc, getDataTypeSize(Ctype));
    if (extents != CUBLAS_STATUS_SUCCESS) return extents;

    cublasStatus_t status = gemm_col_major("cublasGemmEx", transa, transb, m, n, k, a, A, Atype, lda, B, Btype, ldb, b, C, Ctype, ldc);
    if (status != CUBLAS_STATUS_SUCCESS) return status;
    FGPU_LOG("[FakeCUBLAS] cublasGemmEx m=%d n=%d k=%d Atype=%d Btype=%d Ctype=%d computeType=%d (cpu)\n",
           m, n, k, Atype, Btype, Ctype, computeType);
#else
    if (fake_gpu::record_unsupported_api("cublasGemmEx", "not_executed")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    // Don't fill output buffer - PyTorch manages memory and filling it with random data
    // can corrupt its internal state. Just return success to let PyTorch continue.

    FGPU_LOG("[FakeCUBLAS] cublasGemmEx m=%d n=%d k=%d Atype=%d Btype=%d Ctype=%d computeType=%d\n",
           m, n, k, Atype, Btype, Ctype, computeType);
#endif
    record_gemm_typed(C, m, n, k, 1, Atype);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasGemmStridedBatchedEx(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k, const void *alpha, const void *A, int Atype, int lda, long long int strideA, const void *B, int Btype, int ldb, long long int strideB, const void *beta, void *C, int Ctype, int ldc, long long int strideC, int batchCount, int computeType, cublasGemmAlgo_t algo) {
    if (!A || !B || !C || !alpha || !beta) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
#if FAKEGPU_CPU_SIMULATION
    if (!is_supported_gemm_datatype(Atype) || !is_supported_gemm_datatype(Btype) || !is_supported_gemm_datatype(Ctype)) {
        if (fake_gpu::record_unsupported_api("cublasGemmStridedBatchedEx", "unsupported_dtype")) {
            return CUBLAS_STATUS_NOT_SUPPORTED;
        }
        FGPU_LOG("[FakeCUBLAS] cublasGemmStridedBatchedEx unsupported types A=%d B=%d C=%d; skipping cpu compute\n", Atype, Btype, Ctype);
        record_gemm_typed(C, m, n, k, batchCount, Atype);
        return CUBLAS_STATUS_SUCCESS;
    }
    const cublasStatus_t arguments = check_gemm_arguments(transa, transb, m, n, k, lda, ldb, ldc);
    if (arguments != CUBLAS_STATUS_SUCCESS) return arguments;
    if (batchCount < 0 || strideA < 0 || strideB < 0 || strideC < 0) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    const size_t a_elem_size = getDataTypeSize(Atype);
    const size_t b_elem_size = getDataTypeSize(Btype);
    const size_t c_elem_size = getDataTypeSize(Ctype);

    const int scale_type = gemm_scale_type(computeType);
    if (scale_type < 0) {
        if (fake_gpu::record_unsupported_api("cublasGemmStridedBatchedEx", "unsupported_compute_type")) {
            return CUBLAS_STATUS_NOT_SUPPORTED;
        }
        return CUBLAS_STATUS_SUCCESS;
    }
    const double a = read_scalar_typed(alpha, scale_type);
    const double b = read_scalar_typed(beta, scale_type);

    for (int batch = 0; batch < batchCount; ++batch) {
        const void* Ab = reinterpret_cast<const char*>(A) + static_cast<long long>(batch) * strideA * static_cast<long long>(a_elem_size);
        const void* Bb = reinterpret_cast<const char*>(B) + static_cast<long long>(batch) * strideB * static_cast<long long>(b_elem_size);
        void* Cb = reinterpret_cast<char*>(C) + static_cast<long long>(batch) * strideC * static_cast<long long>(c_elem_size);
        cublasStatus_t status = gemm_col_major("cublasGemmStridedBatchedEx", transa, transb, m, n, k, a, Ab, Atype, lda, Bb, Btype, ldb, b, Cb, Ctype, ldc);
        if (status != CUBLAS_STATUS_SUCCESS) return status;
    }
    FGPU_LOG("[FakeCUBLAS] cublasGemmStridedBatchedEx m=%d n=%d k=%d batchCount=%d (cpu)\n", m, n, k, batchCount);
#else
    if (fake_gpu::record_unsupported_api("cublasGemmStridedBatchedEx", "not_executed")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    // Don't fill output buffer - PyTorch manages memory and filling it with random data
    // can corrupt its internal state. Just return success to let PyTorch continue.

    FGPU_LOG("[FakeCUBLAS] cublasGemmStridedBatchedEx m=%d n=%d k=%d batchCount=%d\n", m, n, k, batchCount);
#endif
    record_gemm_typed(C, m, n, k, batchCount, Atype);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasGemmBatchedEx(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k, const void *alpha, const void *const Aarray[], int Atype, int lda, const void *const Barray[], int Btype, int ldb, const void *beta, void *const Carray[], int Ctype, int ldc, int batchCount, int computeType, cublasGemmAlgo_t algo) {
    if (!Aarray || !Barray || !Carray || !alpha || !beta) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
#if FAKEGPU_CPU_SIMULATION
    if (!is_supported_gemm_datatype(Atype) || !is_supported_gemm_datatype(Btype) || !is_supported_gemm_datatype(Ctype)) {
        if (fake_gpu::record_unsupported_api("cublasGemmBatchedEx", "unsupported_dtype")) {
            return CUBLAS_STATUS_NOT_SUPPORTED;
        }
        FGPU_LOG("[FakeCUBLAS] cublasGemmBatchedEx unsupported types A=%d B=%d C=%d; skipping cpu compute\n", Atype, Btype, Ctype);
        record_gemm_typed(first_nonnull_ptr(reinterpret_cast<const void* const*>(Carray), batchCount), m, n, k, batchCount, Atype);
        return CUBLAS_STATUS_SUCCESS;
    }
    const cublasStatus_t arguments = check_gemm_arguments(transa, transb, m, n, k, lda, ldb, ldc);
    if (arguments != CUBLAS_STATUS_SUCCESS) return arguments;
    const int scale_type = gemm_scale_type(computeType);
    if (scale_type < 0) {
        if (fake_gpu::record_unsupported_api("cublasGemmBatchedEx", "unsupported_compute_type")) {
            return CUBLAS_STATUS_NOT_SUPPORTED;
        }
        return CUBLAS_STATUS_SUCCESS;
    }
    const double a = read_scalar_typed(alpha, scale_type);
    const double b = read_scalar_typed(beta, scale_type);

    for (int batch = 0; batch < batchCount; ++batch) {
        const void* Ab = Aarray[batch];
        const void* Bb = Barray[batch];
        void* Cb = Carray[batch];
        if (!Ab || !Bb || !Cb) {
            return CUBLAS_STATUS_INVALID_VALUE;
        }
        cublasStatus_t status = gemm_col_major("cublasGemmBatchedEx", transa, transb, m, n, k, a, Ab, Atype, lda, Bb, Btype, ldb, b, Cb, Ctype, ldc);
        if (status != CUBLAS_STATUS_SUCCESS) return status;
    }
    FGPU_LOG("[FakeCUBLAS] cublasGemmBatchedEx m=%d n=%d k=%d batchCount=%d (cpu)\n", m, n, k, batchCount);
#else
    if (fake_gpu::record_unsupported_api("cublasGemmBatchedEx", "not_executed")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    // Don't fill output buffer - PyTorch manages memory and filling it with random data
    // can corrupt its internal state. Just return success to let PyTorch continue.

    FGPU_LOG("[FakeCUBLAS] cublasGemmBatchedEx m=%d n=%d k=%d batchCount=%d\n", m, n, k, batchCount);
#endif
    record_gemm_typed(first_nonnull_ptr(reinterpret_cast<const void* const*>(Carray), batchCount), m, n, k, batchCount, Atype);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasGemmGroupedBatchedEx(
    cublasHandle_t handle,
    const cublasOperation_t transa_array[],
    const cublasOperation_t transb_array[],
    const int m_array[],
    const int n_array[],
    const int k_array[],
    const void *alpha_array,
    const void *const Aarray[],
    int Atype,
    const int lda_array[],
    const void *const Barray[],
    int Btype,
    const int ldb_array[],
    const void *beta_array,
    void *const Carray[],
    int Ctype,
    const int ldc_array[],
    int group_count,
    const int group_size[],
    int computeType
) {
    if (group_count < 0) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (group_count == 0) {
        return CUBLAS_STATUS_SUCCESS;
    }
    if (!transa_array || !transb_array || !m_array || !n_array || !k_array ||
        !alpha_array || !Aarray || !lda_array || !Barray || !ldb_array ||
        !beta_array || !Carray || !ldc_array || !group_size) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }

    {
        cublasStatus_t compat = check_device_dtype_compat(Atype, "cublasGemmGroupedBatchedEx");
        if (compat != CUBLAS_STATUS_SUCCESS) return compat;
        if (Btype != Atype) {
            compat = check_device_dtype_compat(Btype, "cublasGemmGroupedBatchedEx");
            if (compat != CUBLAS_STATUS_SUCCESS) return compat;
        }
        if (Ctype != Atype && Ctype != Btype) {
            compat = check_device_dtype_compat(Ctype, "cublasGemmGroupedBatchedEx");
            if (compat != CUBLAS_STATUS_SUCCESS) return compat;
        }
    }

    // Validate per-group dimensions and compute total FLOPs and output device anchor.
    uint64_t total_flops = 0;
    const void* first_c_ptr = nullptr;
    size_t total_batches = 0;
    for (int g = 0; g < group_count; ++g) {
        if (group_size[g] < 0) {
            return CUBLAS_STATUS_INVALID_VALUE;
        }
        const cublasStatus_t arguments = check_gemm_arguments(
            transa_array[g], transb_array[g], m_array[g], n_array[g], k_array[g],
            lda_array[g], ldb_array[g], ldc_array[g]);
        if (arguments != CUBLAS_STATUS_SUCCESS) {
            return arguments;
        }
        for (int j = 0; j < group_size[g]; ++j) {
            const size_t idx = total_batches + static_cast<size_t>(j);
            if (!Aarray[idx] || !Barray[idx] || !Carray[idx]) {
                return CUBLAS_STATUS_INVALID_VALUE;
            }
            if (!first_c_ptr) {
                first_c_ptr = Carray[idx];
            }
        }
        if (m_array[g] > 0 && n_array[g] > 0 && k_array[g] > 0 && group_size[g] > 0) {
            const uint64_t group_flops = gemm_flops_u64(
                static_cast<uint64_t>(m_array[g]),
                static_cast<uint64_t>(n_array[g]),
                static_cast<uint64_t>(k_array[g]),
                static_cast<uint64_t>(group_size[g]));
            total_flops = clamp_u128_to_u64(static_cast<__int128>(total_flops) + static_cast<__int128>(group_flops));
        }
        total_batches += static_cast<size_t>(group_size[g]);
    }

#if FAKEGPU_CPU_SIMULATION
    if (!is_supported_gemm_datatype(Atype) || !is_supported_gemm_datatype(Btype) || !is_supported_gemm_datatype(Ctype)) {
        if (fake_gpu::record_unsupported_api("cublasGemmGroupedBatchedEx", "unsupported_dtype")) {
            return CUBLAS_STATUS_NOT_SUPPORTED;
        }
        FGPU_LOG("[FakeCUBLAS] cublasGemmGroupedBatchedEx unsupported types A=%d B=%d C=%d; skipping cpu compute\n",
                 Atype, Btype, Ctype);
        if (total_flops > 0 && first_c_ptr) {
            fake_gpu::GlobalState::instance().record_cublas_gemm_typed(first_c_ptr, total_flops, Atype);
        }
        return CUBLAS_STATUS_SUCCESS;
    }

    const int scale_type = gemm_scale_type(computeType);
    if (scale_type < 0) {
        if (fake_gpu::record_unsupported_api("cublasGemmGroupedBatchedEx", "unsupported_compute_type")) {
            return CUBLAS_STATUS_NOT_SUPPORTED;
        }
        return CUBLAS_STATUS_SUCCESS;
    }

    const size_t scale_elem_size = getDataTypeSize(scale_type);
    const size_t a_elem_size = getDataTypeSize(Atype);
    const size_t b_elem_size = getDataTypeSize(Btype);
    const size_t c_elem_size = getDataTypeSize(Ctype);

    size_t idx = 0;
    for (int g = 0; g < group_count; ++g) {
        const double alpha = read_scalar_typed(
            reinterpret_cast<const char*>(alpha_array) + static_cast<size_t>(g) * scale_elem_size,
            scale_type);
        const double beta = read_scalar_typed(
            reinterpret_cast<const char*>(beta_array) + static_cast<size_t>(g) * scale_elem_size,
            scale_type);
        const cublasOperation_t transa = transa_array[g];
        const cublasOperation_t transb = transb_array[g];
        const int m = m_array[g];
        const int n = n_array[g];
        const int k = k_array[g];
        const int lda = lda_array[g];
        const int ldb = ldb_array[g];
        const int ldc = ldc_array[g];

        for (int j = 0; j < group_size[g]; ++j, ++idx) {
            if (m == 0 || n == 0) {
                continue;
            }
            const cublasStatus_t extents = check_gemm_extents(
                transa, transb, m, n, k,
                Aarray[idx], lda, a_elem_size,
                Barray[idx], ldb, b_elem_size,
                Carray[idx], ldc, c_elem_size);
            if (extents != CUBLAS_STATUS_SUCCESS) {
                return extents;
            }
            const cublasStatus_t status = gemm_col_major(
                "cublasGemmGroupedBatchedEx",
                transa, transb, m, n, k,
                alpha, Aarray[idx], Atype, lda,
                Barray[idx], Btype, ldb,
                beta, Carray[idx], Ctype, ldc);
            if (status != CUBLAS_STATUS_SUCCESS) {
                return status;
            }
        }
    }
    FGPU_LOG("[FakeCUBLAS] cublasGemmGroupedBatchedEx group_count=%d total_batches=%zu (cpu)\n",
             group_count, total_batches);
#else
    if (fake_gpu::record_unsupported_api("cublasGemmGroupedBatchedEx", "not_executed")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    FGPU_LOG("[FakeCUBLAS] cublasGemmGroupedBatchedEx group_count=%d total_batches=%zu\n",
             group_count, total_batches);
#endif
    if (total_flops > 0 && first_c_ptr) {
        fake_gpu::GlobalState::instance().record_cublas_gemm_typed(first_c_ptr, total_flops, Atype);
    }
    return CUBLAS_STATUS_SUCCESS;
}

// ============================================================================
// TRSM (Triangular Solve)
// ============================================================================

cublasStatus_t cublasStrsm_v2(cublasHandle_t handle, cublasSideMode_t side, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int m, int n, const float *alpha, const float *A, int lda, float *B, int ldb) {
    if (!A || !B || !alpha) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (fake_gpu::record_unsupported_api("cublasStrsm_v2", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }

    fillRandom(B, m * n);
    FGPU_LOG("[FakeCUBLAS] cublasStrsm_v2 m=%d n=%d\n", m, n);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasDtrsm_v2(cublasHandle_t handle, cublasSideMode_t side, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int m, int n, const double *alpha, const double *A, int lda, double *B, int ldb) {
    if (!A || !B || !alpha) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (fake_gpu::record_unsupported_api("cublasDtrsm_v2", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }

    fillRandom(B, m * n);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasStrsmBatched(cublasHandle_t handle, cublasSideMode_t side, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int m, int n, const float *alpha, const float *const A[], int lda, float *const B[], int ldb, int batchCount) {
    if (!A || !B || !alpha) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (fake_gpu::record_unsupported_api("cublasStrsmBatched", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }

    size_t matrix_elements = static_cast<size_t>(m) * n;
    for (int i = 0; i < batchCount; i++) {
        if (B[i]) {
            fillRandom(B[i], matrix_elements);
        }
    }

    FGPU_LOG("[FakeCUBLAS] cublasStrsmBatched m=%d n=%d batchCount=%d\n", m, n, batchCount);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasDtrsmBatched(cublasHandle_t handle, cublasSideMode_t side, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int m, int n, const double *alpha, const double *const A[], int lda, double *const B[], int ldb, int batchCount) {
    if (!A || !B || !alpha) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (fake_gpu::record_unsupported_api("cublasDtrsmBatched", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }

    size_t matrix_elements = static_cast<size_t>(m) * n;
    for (int i = 0; i < batchCount; i++) {
        if (B[i]) {
            fillRandom(B[i], matrix_elements);
        }
    }

    return CUBLAS_STATUS_SUCCESS;
}

// ============================================================================
// SYMM (Symmetric Matrix Multiplication)
// ============================================================================

cublasStatus_t cublasSsymm_v2(cublasHandle_t handle, cublasSideMode_t side, cublasFillMode_t uplo, int m, int n, const float *alpha, const float *A, int lda, const float *B, int ldb, const float *beta, float *C, int ldc) {
    if (!A || !B || !C || !alpha || !beta) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (fake_gpu::record_unsupported_api("cublasSsymm_v2", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }

    fillRandom(C, m * n);
    FGPU_LOG("[FakeCUBLAS] cublasSsymm_v2 m=%d n=%d\n", m, n);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasDsymm_v2(cublasHandle_t handle, cublasSideMode_t side, cublasFillMode_t uplo, int m, int n, const double *alpha, const double *A, int lda, const double *B, int ldb, const double *beta, double *C, int ldc) {
    if (!A || !B || !C || !alpha || !beta) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (fake_gpu::record_unsupported_api("cublasDsymm_v2", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }

    fillRandom(C, m * n);
    return CUBLAS_STATUS_SUCCESS;
}

// ============================================================================
// SYRK (Symmetric Rank-K Update)
// ============================================================================

cublasStatus_t cublasSsyrk_v2(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, int n, int k, const float *alpha, const float *A, int lda, const float *beta, float *C, int ldc) {
    if (!A || !C || !alpha || !beta) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (fake_gpu::record_unsupported_api("cublasSsyrk_v2", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }

    fillRandom(C, n * n);
    FGPU_LOG("[FakeCUBLAS] cublasSsyrk_v2 n=%d k=%d\n", n, k);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasDsyrk_v2(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, int n, int k, const double *alpha, const double *A, int lda, const double *beta, double *C, int ldc) {
    if (!A || !C || !alpha || !beta) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (fake_gpu::record_unsupported_api("cublasDsyrk_v2", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }

    fillRandom(C, n * n);
    return CUBLAS_STATUS_SUCCESS;
}

// ============================================================================
// SYR2K (Symmetric Rank-2K Update)
// ============================================================================

cublasStatus_t cublasSsyr2k_v2(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, int n, int k, const float *alpha, const float *A, int lda, const float *B, int ldb, const float *beta, float *C, int ldc) {
    if (!A || !B || !C || !alpha || !beta) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (fake_gpu::record_unsupported_api("cublasSsyr2k_v2", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }

    fillRandom(C, n * n);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasDsyr2k_v2(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, int n, int k, const double *alpha, const double *A, int lda, const double *B, int ldb, const double *beta, double *C, int ldc) {
    if (!A || !B || !C || !alpha || !beta) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (fake_gpu::record_unsupported_api("cublasDsyr2k_v2", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }

    fillRandom(C, n * n);
    return CUBLAS_STATUS_SUCCESS;
}

// ============================================================================
// SYRKX (Symmetric Rank-K Update with Different Input Matrices)
// ============================================================================

cublasStatus_t cublasSsyrkx(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, int n, int k, const float *alpha, const float *A, int lda, const float *B, int ldb, const float *beta, float *C, int ldc) {
    if (!A || !B || !C || !alpha || !beta) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (fake_gpu::record_unsupported_api("cublasSsyrkx", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }

    fillRandom(C, n * n);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasDsyrkx(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, int n, int k, const double *alpha, const double *A, int lda, const double *B, int ldb, const double *beta, double *C, int ldc) {
    if (!A || !B || !C || !alpha || !beta) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (fake_gpu::record_unsupported_api("cublasDsyrkx", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }

    fillRandom(C, n * n);
    return CUBLAS_STATUS_SUCCESS;
}

// ============================================================================
// TRMM (Triangular Matrix Multiplication)
// ============================================================================

cublasStatus_t cublasStrmm_v2(cublasHandle_t handle, cublasSideMode_t side, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int m, int n, const float *alpha, const float *A, int lda, const float *B, int ldb, float *C, int ldc) {
    if (!A || !B || !C || !alpha) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (fake_gpu::record_unsupported_api("cublasStrmm_v2", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }

    fillRandom(C, m * n);
    FGPU_LOG("[FakeCUBLAS] cublasStrmm_v2 m=%d n=%d\n", m, n);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasDtrmm_v2(cublasHandle_t handle, cublasSideMode_t side, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int m, int n, const double *alpha, const double *A, int lda, const double *B, int ldb, double *C, int ldc) {
    if (!A || !B || !C || !alpha) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (fake_gpu::record_unsupported_api("cublasDtrmm_v2", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }

    fillRandom(C, m * n);
    return CUBLAS_STATUS_SUCCESS;
}

} // extern "C"
// Complex dot products
cublasStatus_t cublasCdotu_v2(cublasHandle_t handle, int n, const void *x, int incx, const void *y, int incy, void *result) {
    if (!result || n <= 0) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (fake_gpu::record_unsupported_api("cublasCdotu_v2", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    float *res = (float*)result;
    res[0] = std::uniform_real_distribution<float>(-10.0f, 10.0f)(g_rng);
    res[1] = std::uniform_real_distribution<float>(-10.0f, 10.0f)(g_rng);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasCdotc_v2(cublasHandle_t handle, int n, const void *x, int incx, const void *y, int incy, void *result) {
    if (!result || n <= 0) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (fake_gpu::record_unsupported_api("cublasCdotc_v2", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    float *res = (float*)result;
    res[0] = std::uniform_real_distribution<float>(-10.0f, 10.0f)(g_rng);
    res[1] = std::uniform_real_distribution<float>(-10.0f, 10.0f)(g_rng);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasZdotu_v2(cublasHandle_t handle, int n, const void *x, int incx, const void *y, int incy, void *result) {
    if (!result || n <= 0) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (fake_gpu::record_unsupported_api("cublasZdotu_v2", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    double *res = (double*)result;
    res[0] = std::uniform_real_distribution<double>(-10.0, 10.0)(g_rng);
    res[1] = std::uniform_real_distribution<double>(-10.0, 10.0)(g_rng);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasZdotc_v2(cublasHandle_t handle, int n, const void *x, int incx, const void *y, int incy, void *result) {
    if (!result || n <= 0) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (fake_gpu::record_unsupported_api("cublasZdotc_v2", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    double *res = (double*)result;
    res[0] = std::uniform_real_distribution<double>(-10.0, 10.0)(g_rng);
    res[1] = std::uniform_real_distribution<double>(-10.0, 10.0)(g_rng);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasDotEx(cublasHandle_t handle, int n, const void *x, int xType, int incx, const void *y, int yType, int incy, void *result, int resultType, int executionType) {
    if (!result || n <= 0) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (fake_gpu::record_unsupported_api("cublasDotEx", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    float *res = (float*)result;
    *res = std::uniform_real_distribution<float>(-10.0f, 10.0f)(g_rng);
    return CUBLAS_STATUS_SUCCESS;
}

// Complex GEMV
cublasStatus_t cublasCgemv_v2(cublasHandle_t handle, cublasOperation_t trans, int m, int n, const void *alpha, const void *A, int lda, const void *x, int incx, const void *beta, void *y, int incy) {
    if (!A || !x || !y || !alpha || !beta) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (fake_gpu::record_unsupported_api("cublasCgemv_v2", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    int output_size = (trans == CUBLAS_OP_N) ? m : n;
    fillRandomBytes(y, static_cast<size_t>(std::max(output_size, 0)) * 8);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasZgemv_v2(cublasHandle_t handle, cublasOperation_t trans, int m, int n, const void *alpha, const void *A, int lda, const void *x, int incx, const void *beta, void *y, int incy) {
    if (!A || !x || !y || !alpha || !beta) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (fake_gpu::record_unsupported_api("cublasZgemv_v2", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    int output_size = (trans == CUBLAS_OP_N) ? m : n;
    fillRandomBytes(y, static_cast<size_t>(std::max(output_size, 0)) * 16);
    return CUBLAS_STATUS_SUCCESS;
}

// Complex GEMM
cublasStatus_t cublasCgemm_v2(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k, const void *alpha, const void *A, int lda, const void *B, int ldb, const void *beta, void *C, int ldc) {
    if (!A || !B || !C || !alpha || !beta) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (fake_gpu::record_unsupported_api("cublasCgemm_v2", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    fillRandomBytes(C, static_cast<size_t>(m) * n * 8);  // complex float = 8 bytes
    FGPU_LOG("[FakeCUBLAS] cublasCgemm_v2 m=%d n=%d k=%d\n", m, n, k);
    record_gemm(C, m, n, k, 1, /*complex=*/true);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasZgemm_v2(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k, const void *alpha, const void *A, int lda, const void *B, int ldb, const void *beta, void *C, int ldc) {
    if (!A || !B || !C || !alpha || !beta) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (fake_gpu::record_unsupported_api("cublasZgemm_v2", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    fillRandomBytes(C, static_cast<size_t>(m) * n * 16);  // complex double = 16 bytes
    FGPU_LOG("[FakeCUBLAS] cublasZgemm_v2 m=%d n=%d k=%d\n", m, n, k);
    record_gemm(C, m, n, k, 1, /*complex=*/true);
    return CUBLAS_STATUS_SUCCESS;
}

// Complex strided batched GEMM
cublasStatus_t cublasCgemmStridedBatched(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k, const void *alpha, const void *A, int lda, long long int strideA, const void *B, int ldb, long long int strideB, const void *beta, void *C, int ldc, long long int strideC, int batchCount) {
    if (!A || !B || !C || !alpha || !beta) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (fake_gpu::record_unsupported_api("cublasCgemmStridedBatched", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    fillRandomBytes(C, static_cast<size_t>(m) * n * batchCount * 8);
    FGPU_LOG("[FakeCUBLAS] cublasCgemmStridedBatched m=%d n=%d k=%d batchCount=%d\n", m, n, k, batchCount);
    record_gemm(C, m, n, k, batchCount, /*complex=*/true);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasZgemmStridedBatched(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k, const void *alpha, const void *A, int lda, long long int strideA, const void *B, int ldb, long long int strideB, const void *beta, void *C, int ldc, long long int strideC, int batchCount) {
    if (!A || !B || !C || !alpha || !beta) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (fake_gpu::record_unsupported_api("cublasZgemmStridedBatched", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    fillRandomBytes(C, static_cast<size_t>(m) * n * batchCount * 16);
    FGPU_LOG("[FakeCUBLAS] cublasZgemmStridedBatched m=%d n=%d k=%d batchCount=%d\n", m, n, k, batchCount);
    record_gemm(C, m, n, k, batchCount, /*complex=*/true);
    return CUBLAS_STATUS_SUCCESS;
}

// Complex TRSM
cublasStatus_t cublasCtrsm_v2(cublasHandle_t handle, cublasSideMode_t side, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int m, int n, const void *alpha, const void *A, int lda, void *B, int ldb) {
    if (!A || !B || !alpha) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (fake_gpu::record_unsupported_api("cublasCtrsm_v2", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    fillRandomBytes(B, static_cast<size_t>(m) * n * 8);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasZtrsm_v2(cublasHandle_t handle, cublasSideMode_t side, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int m, int n, const void *alpha, const void *A, int lda, void *B, int ldb) {
    if (!A || !B || !alpha) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (fake_gpu::record_unsupported_api("cublasZtrsm_v2", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    fillRandomBytes(B, static_cast<size_t>(m) * n * 16);
    return CUBLAS_STATUS_SUCCESS;
}

// Complex batched TRSM
cublasStatus_t cublasCtrsmBatched(cublasHandle_t handle, cublasSideMode_t side, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int m, int n, const void *alpha, const void *const A[], int lda, void *const B[], int ldb, int batchCount) {
    if (!A || !B || !alpha) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (fake_gpu::record_unsupported_api("cublasCtrsmBatched", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    const size_t matrix_bytes = static_cast<size_t>(m) * n * 8;
    for (int i = 0; i < batchCount; i++) {
        if (B[i]) fillRandomBytes(B[i], matrix_bytes);
    }
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasZtrsmBatched(cublasHandle_t handle, cublasSideMode_t side, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int m, int n, const void *alpha, const void *const A[], int lda, void *const B[], int ldb, int batchCount) {
    if (!A || !B || !alpha) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (fake_gpu::record_unsupported_api("cublasZtrsmBatched", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    const size_t matrix_bytes = static_cast<size_t>(m) * n * 16;
    for (int i = 0; i < batchCount; i++) {
        if (B[i]) fillRandomBytes(B[i], matrix_bytes);
    }
    return CUBLAS_STATUS_SUCCESS;
}

// Batched factorization functions
cublasStatus_t cublasSgetrfBatched(cublasHandle_t handle, int n, float *const Aarray[], int lda, int *PivotArray, int *infoArray, int batchSize) {
    if (!Aarray) return CUBLAS_STATUS_INVALID_VALUE;
    if (fake_gpu::record_unsupported_api("cublasSgetrfBatched", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    for (int i = 0; i < batchSize; i++) {
        if (Aarray[i]) fillRandom(Aarray[i], n * n);
        if (infoArray) infoArray[i] = 0;
    }
    FGPU_LOG("[FakeCUBLAS] cublasSgetrfBatched n=%d batchSize=%d\n", n, batchSize);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasDgetrfBatched(cublasHandle_t handle, int n, double *const Aarray[], int lda, int *PivotArray, int *infoArray, int batchSize) {
    if (!Aarray) return CUBLAS_STATUS_INVALID_VALUE;
    if (fake_gpu::record_unsupported_api("cublasDgetrfBatched", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    for (int i = 0; i < batchSize; i++) {
        if (Aarray[i]) fillRandom(Aarray[i], n * n);
        if (infoArray) infoArray[i] = 0;
    }
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasCgetrfBatched(cublasHandle_t handle, int n, void *const Aarray[], int lda, int *PivotArray, int *infoArray, int batchSize) {
    if (!Aarray) return CUBLAS_STATUS_INVALID_VALUE;
    if (fake_gpu::record_unsupported_api("cublasCgetrfBatched", "not_executed")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    for (int i = 0; i < batchSize; i++) {
        if (Aarray[i] && infoArray) infoArray[i] = 0;
    }
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasZgetrfBatched(cublasHandle_t handle, int n, void *const Aarray[], int lda, int *PivotArray, int *infoArray, int batchSize) {
    if (!Aarray) return CUBLAS_STATUS_INVALID_VALUE;
    if (fake_gpu::record_unsupported_api("cublasZgetrfBatched", "not_executed")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    for (int i = 0; i < batchSize; i++) {
        if (Aarray[i] && infoArray) infoArray[i] = 0;
    }
    return CUBLAS_STATUS_SUCCESS;
}

// Batched solve functions
cublasStatus_t cublasSgetrsBatched(cublasHandle_t handle, cublasOperation_t trans, int n, int nrhs, const float *const Aarray[], int lda, const int *devIpiv, float *const Barray[], int ldb, int *info, int batchSize) {
    if (!Aarray || !Barray) return CUBLAS_STATUS_INVALID_VALUE;
    if (fake_gpu::record_unsupported_api("cublasSgetrsBatched", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    for (int i = 0; i < batchSize; i++) {
        if (Barray[i]) fillRandom(Barray[i], n * nrhs);
    }
    if (info) *info = 0;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasDgetrsBatched(cublasHandle_t handle, cublasOperation_t trans, int n, int nrhs, const double *const Aarray[], int lda, const int *devIpiv, double *const Barray[], int ldb, int *info, int batchSize) {
    if (!Aarray || !Barray) return CUBLAS_STATUS_INVALID_VALUE;
    if (fake_gpu::record_unsupported_api("cublasDgetrsBatched", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    for (int i = 0; i < batchSize; i++) {
        if (Barray[i]) fillRandom(Barray[i], n * nrhs);
    }
    if (info) *info = 0;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasCgetrsBatched(cublasHandle_t handle, cublasOperation_t trans, int n, int nrhs, const void *const Aarray[], int lda, const int *devIpiv, void *const Barray[], int ldb, int *info, int batchSize) {
    if (!Aarray || !Barray) return CUBLAS_STATUS_INVALID_VALUE;
    if (fake_gpu::record_unsupported_api("cublasCgetrsBatched", "not_executed")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    if (info) *info = 0;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasZgetrsBatched(cublasHandle_t handle, cublasOperation_t trans, int n, int nrhs, const void *const Aarray[], int lda, const int *devIpiv, void *const Barray[], int ldb, int *info, int batchSize) {
    if (!Aarray || !Barray) return CUBLAS_STATUS_INVALID_VALUE;
    if (fake_gpu::record_unsupported_api("cublasZgetrsBatched", "not_executed")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    if (info) *info = 0;
    return CUBLAS_STATUS_SUCCESS;
}

// Batched QR factorization
cublasStatus_t cublasSgeqrfBatched(cublasHandle_t handle, int m, int n, float *const Aarray[], int lda, float *const TauArray[], int *info, int batchSize) {
    if (!Aarray || !TauArray) return CUBLAS_STATUS_INVALID_VALUE;
    if (fake_gpu::record_unsupported_api("cublasSgeqrfBatched", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    for (int i = 0; i < batchSize; i++) {
        if (Aarray[i]) fillRandom(Aarray[i], m * n);
        if (TauArray[i]) fillRandom(TauArray[i], std::min(m, n));
    }
    if (info) *info = 0;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasDgeqrfBatched(cublasHandle_t handle, int m, int n, double *const Aarray[], int lda, double *const TauArray[], int *info, int batchSize) {
    if (!Aarray || !TauArray) return CUBLAS_STATUS_INVALID_VALUE;
    if (fake_gpu::record_unsupported_api("cublasDgeqrfBatched", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    for (int i = 0; i < batchSize; i++) {
        if (Aarray[i]) fillRandom(Aarray[i], m * n);
        if (TauArray[i]) fillRandom(TauArray[i], std::min(m, n));
    }
    if (info) *info = 0;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasCgeqrfBatched(cublasHandle_t handle, int m, int n, void *const Aarray[], int lda, void *const TauArray[], int *info, int batchSize) {
    if (!Aarray || !TauArray) return CUBLAS_STATUS_INVALID_VALUE;
    if (fake_gpu::record_unsupported_api("cublasCgeqrfBatched", "not_executed")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    if (info) *info = 0;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasZgeqrfBatched(cublasHandle_t handle, int m, int n, void *const Aarray[], int lda, void *const TauArray[], int *info, int batchSize) {
    if (!Aarray || !TauArray) return CUBLAS_STATUS_INVALID_VALUE;
    if (fake_gpu::record_unsupported_api("cublasZgeqrfBatched", "not_executed")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    if (info) *info = 0;
    return CUBLAS_STATUS_SUCCESS;
}

// Batched least squares
cublasStatus_t cublasSgelsBatched(cublasHandle_t handle, cublasOperation_t trans, int m, int n, int nrhs, float *const Aarray[], int lda, float *const Carray[], int ldc, int *info, int *devInfoArray, int batchSize) {
    if (!Aarray || !Carray) return CUBLAS_STATUS_INVALID_VALUE;
    if (fake_gpu::record_unsupported_api("cublasSgelsBatched", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    for (int i = 0; i < batchSize; i++) {
        if (Aarray[i]) fillRandom(Aarray[i], m * n);
        if (Carray[i]) fillRandom(Carray[i], std::max(m, n) * nrhs);
        if (devInfoArray) devInfoArray[i] = 0;
    }
    if (info) *info = 0;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasDgelsBatched(cublasHandle_t handle, cublasOperation_t trans, int m, int n, int nrhs, double *const Aarray[], int lda, double *const Carray[], int ldc, int *info, int *devInfoArray, int batchSize) {
    if (!Aarray || !Carray) return CUBLAS_STATUS_INVALID_VALUE;
    if (fake_gpu::record_unsupported_api("cublasDgelsBatched", "synthetic_output")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    for (int i = 0; i < batchSize; i++) {
        if (Aarray[i]) fillRandom(Aarray[i], m * n);
        if (Carray[i]) fillRandom(Carray[i], std::max(m, n) * nrhs);
        if (devInfoArray) devInfoArray[i] = 0;
    }
    if (info) *info = 0;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasCgelsBatched(cublasHandle_t handle, cublasOperation_t trans, int m, int n, int nrhs, void *const Aarray[], int lda, void *const Carray[], int ldc, int *info, int *devInfoArray, int batchSize) {
    if (!Aarray || !Carray) return CUBLAS_STATUS_INVALID_VALUE;
    if (fake_gpu::record_unsupported_api("cublasCgelsBatched", "not_executed")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    for (int i = 0; i < batchSize; i++) {
        if (devInfoArray) devInfoArray[i] = 0;
    }
    if (info) *info = 0;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasZgelsBatched(cublasHandle_t handle, cublasOperation_t trans, int m, int n, int nrhs, void *const Aarray[], int lda, void *const Carray[], int ldc, int *info, int *devInfoArray, int batchSize) {
    if (!Aarray || !Carray) return CUBLAS_STATUS_INVALID_VALUE;
    if (fake_gpu::record_unsupported_api("cublasZgelsBatched", "not_executed")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    for (int i = 0; i < batchSize; i++) {
        if (devInfoArray) devInfoArray[i] = 0;
    }
    if (info) *info = 0;
    return CUBLAS_STATUS_SUCCESS;
}


// Workspace management
cublasStatus_t cublasSetWorkspace_v2(cublasHandle_t handle, void *workspace, size_t workspaceSizeInBytes) {
    FGPU_LOG("[FakeCUBLAS] cublasSetWorkspace_v2 workspaceSize=%zu\n", workspaceSizeInBytes);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasGetWorkspace_v2(cublasHandle_t handle, void **workspace, size_t *workspaceSizeInBytes) {
    if (!workspace || !workspaceSizeInBytes) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    *workspace = nullptr;
    *workspaceSizeInBytes = 0;
    return CUBLAS_STATUS_SUCCESS;
}

// GEMMEx variants for specific types
cublasStatus_t cublasSgemmEx(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k, const float *alpha, const void *A, int Atype, int lda, const void *B, int Btype, int ldb, const float *beta, void *C, int Ctype, int ldc) {
    if (!A || !B || !C || !alpha || !beta) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
#if FAKEGPU_CPU_SIMULATION
    if (!is_supported_gemm_datatype(Atype) || !is_supported_gemm_datatype(Btype) || !is_supported_gemm_datatype(Ctype)) {
        if (fake_gpu::record_unsupported_api("cublasSgemmEx", "unsupported_dtype")) {
            return CUBLAS_STATUS_NOT_SUPPORTED;
        }
        FGPU_LOG("[FakeCUBLAS] cublasSgemmEx unsupported types A=%d B=%d C=%d; skipping cpu compute\n", Atype, Btype, Ctype);
        record_gemm_typed(C, m, n, k, 1, Atype);
        return CUBLAS_STATUS_SUCCESS;
    }
    const cublasStatus_t arguments = check_gemm_arguments(transa, transb, m, n, k, lda, ldb, ldc);
    if (arguments != CUBLAS_STATUS_SUCCESS) return arguments;
    if (m == 0 || n == 0) {
        return CUBLAS_STATUS_SUCCESS;
    }
    const double a = static_cast<double>(*alpha);
    const double b = static_cast<double>(*beta);
    cublasStatus_t status = gemm_col_major("cublasSgemmEx", transa, transb, m, n, k, a, A, Atype, lda, B, Btype, ldb, b, C, Ctype, ldc);
    if (status != CUBLAS_STATUS_SUCCESS) return status;
    FGPU_LOG("[FakeCUBLAS] cublasSgemmEx m=%d n=%d k=%d (cpu)\n", m, n, k);
#else
    if (fake_gpu::record_unsupported_api("cublasSgemmEx", "not_executed")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    // Leave output buffer untouched; FakeGPU only needs to report success
    FGPU_LOG("[FakeCUBLAS] cublasSgemmEx m=%d n=%d k=%d\n", m, n, k);
#endif
    record_gemm_typed(C, m, n, k, 1, Atype);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasGemmEx_v2(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k, const void *alpha, const void *A, int Atype, int lda, const void *B, int Btype, int ldb, const void *beta, void *C, int Ctype, int ldc, int computeType, cublasGemmAlgo_t algo) {
    return cublasGemmEx(handle, transa, transb, m, n, k, alpha, A, Atype, lda, B, Btype, ldb, beta, C, Ctype, ldc, computeType, algo);
}

// ============================================================================
// cuBLASLt (Lightweight BLAS) Implementation
// ============================================================================

namespace {

// Keep these numeric values aligned with CUDA's cublasLt.h for interoperability.
static constexpr int32_t kLtOrderCol = 0;
static constexpr int32_t kLtOrderRow = 1;

static constexpr int32_t kLtMatrixLayoutType = 0;
static constexpr int32_t kLtMatrixLayoutOrder = 1;
static constexpr int32_t kLtMatrixLayoutRows = 2;
static constexpr int32_t kLtMatrixLayoutCols = 3;
static constexpr int32_t kLtMatrixLayoutLd = 4;
static constexpr int32_t kLtMatrixLayoutBatchCount = 5;
static constexpr int32_t kLtMatrixLayoutStridedBatchOffset = 6;
static constexpr int32_t kLtMatrixLayoutPlaneOffset = 7;

static constexpr int32_t kLtMatmulDescComputeType = 0;
static constexpr int32_t kLtMatmulDescScaleType = 1;
static constexpr int32_t kLtMatmulDescPointerMode = 2;
static constexpr int32_t kLtMatmulDescTransA = 3;
static constexpr int32_t kLtMatmulDescTransB = 4;
static constexpr int32_t kLtMatmulDescTransC = 5;
static constexpr int32_t kLtMatmulDescEpilogue = 7;
static constexpr int32_t kLtMatmulDescBiasPointer = 8;
static constexpr int32_t kLtMatmulDescBiasBatchStride = 10;
static constexpr int32_t kLtMatmulDescEpilogueAuxPointer = 11;
static constexpr int32_t kLtMatmulDescEpilogueAuxLd = 12;
static constexpr int32_t kLtMatmulDescEpilogueAuxBatchStride = 13;
static constexpr int32_t kLtMatmulDescAScalePointer = 17;
static constexpr int32_t kLtMatmulDescBScalePointer = 18;
static constexpr int32_t kLtMatmulDescCScalePointer = 19;
static constexpr int32_t kLtMatmulDescDScalePointer = 20;
static constexpr int32_t kLtMatmulDescAmaxDPointer = 21;
static constexpr int32_t kLtMatmulDescEpilogueAuxDataType = 22;
static constexpr int32_t kLtMatmulDescEpilogueAuxScalePointer = 23;
static constexpr int32_t kLtMatmulDescEpilogueAuxAmaxPointer = 24;
static constexpr int32_t kLtMatmulDescFastAccum = 25;
static constexpr int32_t kLtMatmulDescBiasDataType = 26;

static constexpr uint32_t kLtEpilogueDefault = 1;
static constexpr uint32_t kLtEpilogueRelu = 2;
static constexpr uint32_t kLtEpilogueBias = 4;
static constexpr uint32_t kLtEpilogueGelu = 32;
static constexpr uint32_t kLtEpilogueAuxBit = 128;
static constexpr uint32_t kLtEpilogueReluAux = kLtEpilogueRelu | kLtEpilogueAuxBit;
static constexpr uint32_t kLtEpilogueReluAuxBias = kLtEpilogueReluAux | kLtEpilogueBias;
static constexpr uint32_t kLtEpilogueGeluAux = kLtEpilogueGelu | kLtEpilogueAuxBit;
static constexpr uint32_t kLtEpilogueGeluAuxBias = kLtEpilogueGeluAux | kLtEpilogueBias;

struct LtMatmulDescState {
    int32_t computeType = 0;
    int32_t scaleType = 0;
    int32_t pointerMode = CUBLAS_POINTER_MODE_HOST;
    int32_t transa = CUBLAS_OP_N;
    int32_t transb = CUBLAS_OP_N;
    int32_t transc = CUBLAS_OP_N;
    uint32_t epilogue = kLtEpilogueDefault;
    const void* biasPointer = nullptr;
    int64_t biasBatchStride = 0;
    int32_t biasDataType = -1;
    void* epilogueAuxPointer = nullptr;
    int64_t epilogueAuxLd = 0;
    int64_t epilogueAuxBatchStride = 0;
    int32_t epilogueAuxDataType = -1;
    const void* aScalePointer = nullptr;
    const void* bScalePointer = nullptr;
    const void* cScalePointer = nullptr;
    const void* dScalePointer = nullptr;
    void* amaxDPointer = nullptr;
    const void* epilogueAuxScalePointer = nullptr;
    void* epilogueAuxAmaxPointer = nullptr;
    int8_t fastAccum = 0;
};

struct LtMatrixLayoutState {
    int32_t type = 0;
    int32_t order = kLtOrderCol;
    uint64_t rows = 0;
    uint64_t cols = 0;
    int64_t ld = 0;
    int32_t batchCount = 1;
    int64_t strideBatchOffset = 0;
    int64_t planeOffset = 0;
};

bool lt_order_supported(int32_t order) {
    return order == kLtOrderCol || order == kLtOrderRow;
}

size_t lt_index(const LtMatrixLayoutState& layout, uint64_t row, uint64_t col) {
    if (layout.order == kLtOrderRow) {
        return static_cast<size_t>(row * static_cast<uint64_t>(layout.ld) + col);
    }
    return static_cast<size_t>(row + col * static_cast<uint64_t>(layout.ld));
}

bool lt_valid_ld(const LtMatrixLayoutState& layout) {
    if (layout.rows == 0 || layout.cols == 0) return true;
    if (layout.ld <= 0) return false;
    if (layout.order == kLtOrderRow) {
        return static_cast<uint64_t>(layout.ld) >= layout.cols;
    }
    return static_cast<uint64_t>(layout.ld) >= layout.rows;
}

int64_t lt_default_batch_stride(const LtMatrixLayoutState& layout) {
    if (layout.batchCount <= 1) return 0;
    if (layout.strideBatchOffset != 0) return layout.strideBatchOffset;
    if (layout.order == kLtOrderRow) {
        return layout.ld * static_cast<int64_t>(layout.rows);
    }
    return layout.ld * static_cast<int64_t>(layout.cols);
}

template<class T>
cublasStatus_t set_attr(T& field, const void* buf, size_t sizeInBytes) {
    if (sizeInBytes != sizeof(T)) return CUBLAS_STATUS_INVALID_VALUE;
    std::memcpy(&field, buf, sizeof(T));
    return CUBLAS_STATUS_SUCCESS;
}

// A null buffer of size 0 only queries the attribute size.
template<class T>
cublasStatus_t get_attr(const T& field, void* buf, size_t sizeInBytes, size_t* sizeWritten) {
    if (sizeWritten) *sizeWritten = sizeof(T);
    if (sizeInBytes == 0) {
        return buf ? CUBLAS_STATUS_INVALID_VALUE : CUBLAS_STATUS_SUCCESS;
    }
    if (!buf || sizeInBytes != sizeof(T)) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    std::memcpy(buf, &field, sizeof(T));
    return CUBLAS_STATUS_SUCCESS;
}

} // namespace

// Global map to track cuBLASLt handles and descriptors
static std::map<cublasLtHandle_t, void*> g_lt_handles;
static std::map<cublasLtMatmulDesc_t, LtMatmulDescState*> g_lt_matmul_descs;
static std::map<cublasLtMatrixLayout_t, LtMatrixLayoutState*> g_lt_matrix_layouts;
static std::map<cublasLtMatmulPreference_t, void*> g_lt_preferences;

// Handle management
cublasStatus_t cublasLtCreate(cublasLtHandle_t *lightHandle) {
    if (!lightHandle) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }

    std::lock_guard<std::mutex> lock(g_mutex);
    void *handle = malloc(16);  // Dummy allocation
    *lightHandle = reinterpret_cast<cublasLtHandle_t>(handle);
    g_lt_handles[*lightHandle] = handle;

    FGPU_LOG("[FakeCUBLASLt] cublasLtCreate handle=%p\n", *lightHandle);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtDestroy(cublasLtHandle_t lightHandle) {
    std::lock_guard<std::mutex> lock(g_mutex);

    auto it = g_lt_handles.find(lightHandle);
    if (it == g_lt_handles.end()) {
        return CUBLAS_STATUS_NOT_INITIALIZED;
    }

    free(it->second);
    g_lt_handles.erase(it);

    FGPU_LOG("[FakeCUBLASLt] cublasLtDestroy handle=%p\n", lightHandle);
    return CUBLAS_STATUS_SUCCESS;
}

// Matmul descriptor management
cublasStatus_t cublasLtMatmulDescCreate(cublasLtMatmulDesc_t *matmulDesc, int computeType, int scaleType) {
    if (!matmulDesc) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }

    std::lock_guard<std::mutex> lock(g_mutex);
    auto* desc = new (std::nothrow) LtMatmulDescState();
    if (!desc) {
        return CUBLAS_STATUS_ALLOC_FAILED;
    }
    desc->computeType = computeType;
    desc->scaleType = scaleType;
    *matmulDesc = reinterpret_cast<cublasLtMatmulDesc_t>(desc);
    g_lt_matmul_descs[*matmulDesc] = desc;

    FGPU_LOG("[FakeCUBLASLt] cublasLtMatmulDescCreate desc=%p computeType=%d scaleType=%d\n", *matmulDesc, computeType, scaleType);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulDescDestroy(cublasLtMatmulDesc_t matmulDesc) {
    std::lock_guard<std::mutex> lock(g_mutex);

    auto it = g_lt_matmul_descs.find(matmulDesc);
    if (it == g_lt_matmul_descs.end()) {
        return CUBLAS_STATUS_NOT_INITIALIZED;
    }

    delete it->second;
    g_lt_matmul_descs.erase(it);

    FGPU_LOG("[FakeCUBLASLt] cublasLtMatmulDescDestroy desc=%p\n", matmulDesc);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulDescSetAttribute(cublasLtMatmulDesc_t matmulDesc, int attr, const void *buf, size_t sizeInBytes) {
    if (!matmulDesc) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    auto it = g_lt_matmul_descs.find(matmulDesc);
    if (it == g_lt_matmul_descs.end()) {
        return CUBLAS_STATUS_NOT_INITIALIZED;
    }
    LtMatmulDescState* desc = it->second;
    if (sizeInBytes > 0 && !buf) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }

    cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
    switch (attr) {
        case kLtMatmulDescComputeType: status = set_attr(desc->computeType, buf, sizeInBytes); break;
        case kLtMatmulDescScaleType: status = set_attr(desc->scaleType, buf, sizeInBytes); break;
        case kLtMatmulDescPointerMode: status = set_attr(desc->pointerMode, buf, sizeInBytes); break;
        case kLtMatmulDescTransA: status = set_attr(desc->transa, buf, sizeInBytes); break;
        case kLtMatmulDescTransB: status = set_attr(desc->transb, buf, sizeInBytes); break;
        case kLtMatmulDescTransC: status = set_attr(desc->transc, buf, sizeInBytes); break;
        case kLtMatmulDescEpilogue: status = set_attr(desc->epilogue, buf, sizeInBytes); break;
        case kLtMatmulDescBiasPointer: status = set_attr(desc->biasPointer, buf, sizeInBytes); break;
        case kLtMatmulDescBiasBatchStride: status = set_attr(desc->biasBatchStride, buf, sizeInBytes); break;
        case kLtMatmulDescEpilogueAuxPointer: status = set_attr(desc->epilogueAuxPointer, buf, sizeInBytes); break;
        case kLtMatmulDescEpilogueAuxLd: status = set_attr(desc->epilogueAuxLd, buf, sizeInBytes); break;
        case kLtMatmulDescEpilogueAuxBatchStride: status = set_attr(desc->epilogueAuxBatchStride, buf, sizeInBytes); break;
        case kLtMatmulDescAScalePointer: status = set_attr(desc->aScalePointer, buf, sizeInBytes); break;
        case kLtMatmulDescBScalePointer: status = set_attr(desc->bScalePointer, buf, sizeInBytes); break;
        case kLtMatmulDescCScalePointer: status = set_attr(desc->cScalePointer, buf, sizeInBytes); break;
        case kLtMatmulDescDScalePointer: status = set_attr(desc->dScalePointer, buf, sizeInBytes); break;
        case kLtMatmulDescAmaxDPointer: status = set_attr(desc->amaxDPointer, buf, sizeInBytes); break;
        case kLtMatmulDescEpilogueAuxDataType: status = set_attr(desc->epilogueAuxDataType, buf, sizeInBytes); break;
        case kLtMatmulDescEpilogueAuxScalePointer: status = set_attr(desc->epilogueAuxScalePointer, buf, sizeInBytes); break;
        case kLtMatmulDescEpilogueAuxAmaxPointer: status = set_attr(desc->epilogueAuxAmaxPointer, buf, sizeInBytes); break;
        case kLtMatmulDescFastAccum: status = set_attr(desc->fastAccum, buf, sizeInBytes); break;
        case kLtMatmulDescBiasDataType: status = set_attr(desc->biasDataType, buf, sizeInBytes); break;
        default: break;
    }
    if (status != CUBLAS_STATUS_SUCCESS) return status;
    FGPU_LOG("[FakeCUBLASLt] cublasLtMatmulDescSetAttribute desc=%p attr=%d size=%zu\n", matmulDesc, attr, sizeInBytes);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulDescGetAttribute(cublasLtMatmulDesc_t matmulDesc, int attr, void *buf, size_t sizeInBytes, size_t *sizeWritten) {
    if (sizeWritten) *sizeWritten = 0;
    if (!matmulDesc) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    auto it = g_lt_matmul_descs.find(matmulDesc);
    if (it == g_lt_matmul_descs.end()) {
        return CUBLAS_STATUS_NOT_INITIALIZED;
    }
    const LtMatmulDescState* desc = it->second;

    switch (attr) {
        case kLtMatmulDescComputeType:
            return get_attr(desc->computeType, buf, sizeInBytes, sizeWritten);
        case kLtMatmulDescScaleType:
            return get_attr(desc->scaleType, buf, sizeInBytes, sizeWritten);
        case kLtMatmulDescPointerMode:
            return get_attr(desc->pointerMode, buf, sizeInBytes, sizeWritten);
        case kLtMatmulDescTransA:
            return get_attr(desc->transa, buf, sizeInBytes, sizeWritten);
        case kLtMatmulDescTransB:
            return get_attr(desc->transb, buf, sizeInBytes, sizeWritten);
        case kLtMatmulDescTransC:
            return get_attr(desc->transc, buf, sizeInBytes, sizeWritten);
        case kLtMatmulDescEpilogue:
            return get_attr(desc->epilogue, buf, sizeInBytes, sizeWritten);
        case kLtMatmulDescBiasPointer:
            return get_attr(desc->biasPointer, buf, sizeInBytes, sizeWritten);
        case kLtMatmulDescBiasBatchStride:
            return get_attr(desc->biasBatchStride, buf, sizeInBytes, sizeWritten);
        case kLtMatmulDescEpilogueAuxPointer:
            return get_attr(desc->epilogueAuxPointer, buf, sizeInBytes, sizeWritten);
        case kLtMatmulDescEpilogueAuxLd:
            return get_attr(desc->epilogueAuxLd, buf, sizeInBytes, sizeWritten);
        case kLtMatmulDescEpilogueAuxBatchStride:
            return get_attr(desc->epilogueAuxBatchStride, buf, sizeInBytes, sizeWritten);
        case kLtMatmulDescAScalePointer:
            return get_attr(desc->aScalePointer, buf, sizeInBytes, sizeWritten);
        case kLtMatmulDescBScalePointer:
            return get_attr(desc->bScalePointer, buf, sizeInBytes, sizeWritten);
        case kLtMatmulDescCScalePointer:
            return get_attr(desc->cScalePointer, buf, sizeInBytes, sizeWritten);
        case kLtMatmulDescDScalePointer:
            return get_attr(desc->dScalePointer, buf, sizeInBytes, sizeWritten);
        case kLtMatmulDescAmaxDPointer:
            return get_attr(desc->amaxDPointer, buf, sizeInBytes, sizeWritten);
        case kLtMatmulDescEpilogueAuxDataType:
            return get_attr(desc->epilogueAuxDataType, buf, sizeInBytes, sizeWritten);
        case kLtMatmulDescEpilogueAuxScalePointer:
            return get_attr(desc->epilogueAuxScalePointer, buf, sizeInBytes, sizeWritten);
        case kLtMatmulDescEpilogueAuxAmaxPointer:
            return get_attr(desc->epilogueAuxAmaxPointer, buf, sizeInBytes, sizeWritten);
        case kLtMatmulDescFastAccum:
            return get_attr(desc->fastAccum, buf, sizeInBytes, sizeWritten);
        case kLtMatmulDescBiasDataType:
            return get_attr(desc->biasDataType, buf, sizeInBytes, sizeWritten);
        default:
            return CUBLAS_STATUS_SUCCESS;
    }
}

// Matrix layout management
cublasStatus_t cublasLtMatrixLayoutCreate(cublasLtMatrixLayout_t *matLayout, int type, uint64_t rows, uint64_t cols, int64_t ld) {
    if (!matLayout) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }

    std::lock_guard<std::mutex> lock(g_mutex);
    auto* layout = new (std::nothrow) LtMatrixLayoutState();
    if (!layout) {
        return CUBLAS_STATUS_ALLOC_FAILED;
    }
    layout->type = type;
    layout->rows = rows;
    layout->cols = cols;
    layout->ld = ld;
    *matLayout = reinterpret_cast<cublasLtMatrixLayout_t>(layout);
    g_lt_matrix_layouts[*matLayout] = layout;

    FGPU_LOG("[FakeCUBLASLt] cublasLtMatrixLayoutCreate layout=%p type=%d rows=%lu cols=%lu ld=%ld\n",
           *matLayout, type, rows, cols, ld);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatrixLayoutDestroy(cublasLtMatrixLayout_t matLayout) {
    std::lock_guard<std::mutex> lock(g_mutex);

    auto it = g_lt_matrix_layouts.find(matLayout);
    if (it == g_lt_matrix_layouts.end()) {
        return CUBLAS_STATUS_NOT_INITIALIZED;
    }

    delete it->second;
    g_lt_matrix_layouts.erase(it);

    FGPU_LOG("[FakeCUBLASLt] cublasLtMatrixLayoutDestroy layout=%p\n", matLayout);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatrixLayoutSetAttribute(cublasLtMatrixLayout_t matLayout, int attr, const void *buf, size_t sizeInBytes) {
    if (!matLayout) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    auto it = g_lt_matrix_layouts.find(matLayout);
    if (it == g_lt_matrix_layouts.end()) {
        return CUBLAS_STATUS_NOT_INITIALIZED;
    }
    LtMatrixLayoutState* layout = it->second;
    if (sizeInBytes > 0 && !buf) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }

    cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
    switch (attr) {
        case kLtMatrixLayoutType: status = set_attr(layout->type, buf, sizeInBytes); break;
        case kLtMatrixLayoutOrder: status = set_attr(layout->order, buf, sizeInBytes); break;
        case kLtMatrixLayoutRows: status = set_attr(layout->rows, buf, sizeInBytes); break;
        case kLtMatrixLayoutCols: status = set_attr(layout->cols, buf, sizeInBytes); break;
        case kLtMatrixLayoutLd: status = set_attr(layout->ld, buf, sizeInBytes); break;
        case kLtMatrixLayoutBatchCount: status = set_attr(layout->batchCount, buf, sizeInBytes); break;
        case kLtMatrixLayoutStridedBatchOffset: status = set_attr(layout->strideBatchOffset, buf, sizeInBytes); break;
        case kLtMatrixLayoutPlaneOffset: status = set_attr(layout->planeOffset, buf, sizeInBytes); break;
        default: break;
    }
    if (status != CUBLAS_STATUS_SUCCESS) return status;
    FGPU_LOG("[FakeCUBLASLt] cublasLtMatrixLayoutSetAttribute layout=%p attr=%d size=%zu\n", matLayout, attr, sizeInBytes);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatrixLayoutGetAttribute(cublasLtMatrixLayout_t matLayout, int attr, void *buf, size_t sizeInBytes, size_t *sizeWritten) {
    if (sizeWritten) *sizeWritten = 0;
    if (!matLayout) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    auto it = g_lt_matrix_layouts.find(matLayout);
    if (it == g_lt_matrix_layouts.end()) {
        return CUBLAS_STATUS_NOT_INITIALIZED;
    }
    const LtMatrixLayoutState* layout = it->second;

    switch (attr) {
        case kLtMatrixLayoutType:
            return get_attr(layout->type, buf, sizeInBytes, sizeWritten);
        case kLtMatrixLayoutOrder:
            return get_attr(layout->order, buf, sizeInBytes, sizeWritten);
        case kLtMatrixLayoutRows:
            return get_attr(layout->rows, buf, sizeInBytes, sizeWritten);
        case kLtMatrixLayoutCols:
            return get_attr(layout->cols, buf, sizeInBytes, sizeWritten);
        case kLtMatrixLayoutLd:
            return get_attr(layout->ld, buf, sizeInBytes, sizeWritten);
        case kLtMatrixLayoutBatchCount:
            return get_attr(layout->batchCount, buf, sizeInBytes, sizeWritten);
        case kLtMatrixLayoutStridedBatchOffset:
            return get_attr(layout->strideBatchOffset, buf, sizeInBytes, sizeWritten);
        case kLtMatrixLayoutPlaneOffset:
            return get_attr(layout->planeOffset, buf, sizeInBytes, sizeWritten);
        default:
            return CUBLAS_STATUS_SUCCESS;
    }
}

// Matmul preference management
cublasStatus_t cublasLtMatmulPreferenceCreate(cublasLtMatmulPreference_t *pref) {
    if (!pref) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }

    std::lock_guard<std::mutex> lock(g_mutex);
    void *preference = malloc(64);  // Dummy allocation
    *pref = reinterpret_cast<cublasLtMatmulPreference_t>(preference);
    g_lt_preferences[*pref] = preference;

    FGPU_LOG("[FakeCUBLASLt] cublasLtMatmulPreferenceCreate pref=%p\n", *pref);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulPreferenceDestroy(cublasLtMatmulPreference_t pref) {
    std::lock_guard<std::mutex> lock(g_mutex);

    auto it = g_lt_preferences.find(pref);
    if (it == g_lt_preferences.end()) {
        return CUBLAS_STATUS_NOT_INITIALIZED;
    }

    free(it->second);
    g_lt_preferences.erase(it);

    FGPU_LOG("[FakeCUBLASLt] cublasLtMatmulPreferenceDestroy pref=%p\n", pref);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulPreferenceSetAttribute(cublasLtMatmulPreference_t pref, int attr, const void *buf, size_t sizeInBytes) {
    FGPU_LOG("[FakeCUBLASLt] cublasLtMatmulPreferenceSetAttribute pref=%p attr=%d size=%zu\n", pref, attr, sizeInBytes);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulPreferenceGetAttribute(cublasLtMatmulPreference_t pref, int attr, void *buf, size_t sizeInBytes, size_t *sizeWritten) {
    if (sizeWritten) *sizeWritten = 0;
    return CUBLAS_STATUS_SUCCESS;
}

// Algorithm heuristic - THIS IS THE KEY FUNCTION THAT WAS FAILING
cublasStatus_t cublasLtMatmulAlgoGetHeuristic(
    cublasLtHandle_t lightHandle,
    cublasLtMatmulDesc_t operationDesc,
    cublasLtMatrixLayout_t Adesc,
    cublasLtMatrixLayout_t Bdesc,
    cublasLtMatrixLayout_t Cdesc,
    cublasLtMatrixLayout_t Ddesc,
    cublasLtMatmulPreference_t preference,
    int requestedAlgoCount,
    cublasLtMatmulHeuristicResult_t heuristicResultsArray[],
    int *returnAlgoCount
) {
    // cublasLt.h: INVALID_VALUE if requestedAlgoCount is less or equal to zero.
    if (!returnAlgoCount || !heuristicResultsArray || requestedAlgoCount <= 0) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }

    // One default algorithm that needs no workspace.
    const int algoCount = 1;
    heuristicResultsArray[0] = cublasLtMatmulHeuristicResult_t{};
    heuristicResultsArray[0].state = CUBLAS_STATUS_SUCCESS;
    heuristicResultsArray[0].wavesCount = 1.0f;

    *returnAlgoCount = algoCount;

    FGPU_LOG("[FakeCUBLASLt] cublasLtMatmulAlgoGetHeuristic requested=%d returned=%d\n",
           requestedAlgoCount, algoCount);
    return CUBLAS_STATUS_SUCCESS;
}

// Actual matmul execution
cublasStatus_t cublasLtMatmul(
    cublasLtHandle_t lightHandle,
    cublasLtMatmulDesc_t computeDesc,
    const void *alpha,
    const void *A,
    cublasLtMatrixLayout_t Adesc,
    const void *B,
    cublasLtMatrixLayout_t Bdesc,
    const void *beta,
    const void *C,
    cublasLtMatrixLayout_t Cdesc,
    void *D,
    cublasLtMatrixLayout_t Ddesc,
    const void *algo,
    void *workspace,
    size_t workspaceSizeInBytes,
    void *stream
) {
    if (!A || !B || !D || !alpha || !beta) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }

    LtMatmulDescState desc;
    LtMatrixLayoutState a_layout;
    LtMatrixLayoutState b_layout;
    LtMatrixLayoutState c_layout;
    LtMatrixLayoutState d_layout;
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        auto it_desc = g_lt_matmul_descs.find(computeDesc);
        auto it_a = g_lt_matrix_layouts.find(Adesc);
        auto it_b = g_lt_matrix_layouts.find(Bdesc);
        auto it_c = g_lt_matrix_layouts.find(Cdesc);
        auto it_d = g_lt_matrix_layouts.find(Ddesc);
        if (it_desc == g_lt_matmul_descs.end() || it_a == g_lt_matrix_layouts.end() || it_b == g_lt_matrix_layouts.end() || it_d == g_lt_matrix_layouts.end()) {
            return CUBLAS_STATUS_NOT_INITIALIZED;
        }
        desc = *it_desc->second;
        a_layout = *it_a->second;
        b_layout = *it_b->second;
        d_layout = *it_d->second;
        if (it_c != g_lt_matrix_layouts.end()) {
            c_layout = *it_c->second;
        } else {
            c_layout = d_layout;
        }
    }

    {
        cublasStatus_t compat = check_device_dtype_compat(a_layout.type, "cublasLtMatmul");
        if (compat != CUBLAS_STATUS_SUCCESS) {
            return compat;
        }
        if (b_layout.type != a_layout.type) {
            compat = check_device_dtype_compat(b_layout.type, "cublasLtMatmul");
            if (compat != CUBLAS_STATUS_SUCCESS) {
                return compat;
            }
        }
        if (d_layout.type != a_layout.type && d_layout.type != b_layout.type) {
            compat = check_device_dtype_compat(d_layout.type, "cublasLtMatmul");
            if (compat != CUBLAS_STATUS_SUCCESS) {
                return compat;
            }
        }
    }

    // cuBLASLt only supports the identity transform of C, even in permissive mode.
    if (desc.transc != CUBLAS_OP_N) {
        fake_gpu::record_unsupported_api("cublasLtMatmul", "unsupported_transc");
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }

#if !FAKEGPU_CPU_SIMULATION
    if (fake_gpu::record_unsupported_api("cublasLtMatmul", "not_executed")) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    FGPU_LOG("[FakeCUBLASLt] cublasLtMatmul A=%p B=%p D=%p workspace=%zu\n",
           A, B, D, workspaceSizeInBytes);
    const uint64_t k = desc.transa == CUBLAS_OP_N ? a_layout.cols : a_layout.rows;
    if (d_layout.rows > 0 && d_layout.cols > 0 && k > 0 && d_layout.batchCount > 0) {
        fake_gpu::GlobalState::instance().record_cublaslt_matmul_typed(
            D,
            gemm_flops_u64(d_layout.rows, d_layout.cols, k, static_cast<uint64_t>(d_layout.batchCount)),
            a_layout.type);
    }
    return CUBLAS_STATUS_SUCCESS;
#else
    if (!lt_order_supported(a_layout.order) || !lt_order_supported(b_layout.order) || !lt_order_supported(c_layout.order) || !lt_order_supported(d_layout.order)) {
        if (fake_gpu::record_unsupported_api("cublasLtMatmul", "unsupported_matrix_order")) {
            return CUBLAS_STATUS_NOT_SUPPORTED;
        }
        FGPU_LOG("[FakeCUBLASLt] cublasLtMatmul unsupported matrix order; skipping cpu compute\n");
        return CUBLAS_STATUS_SUCCESS;
    }
    if (!lt_valid_ld(a_layout) || !lt_valid_ld(b_layout) || !lt_valid_ld(c_layout) || !lt_valid_ld(d_layout)) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (!is_supported_gemm_datatype(a_layout.type) || !is_supported_gemm_datatype(b_layout.type) || !is_supported_gemm_datatype(d_layout.type) || (C && !is_supported_gemm_datatype(c_layout.type))) {
        if (fake_gpu::record_unsupported_api("cublasLtMatmul", "unsupported_dtype")) {
            return CUBLAS_STATUS_NOT_SUPPORTED;
        }
        FGPU_LOG("[FakeCUBLASLt] cublasLtMatmul unsupported types; skipping cpu compute\n");
        return CUBLAS_STATUS_SUCCESS;
    }

    if (desc.pointerMode != CUBLAS_POINTER_MODE_HOST && desc.pointerMode != CUBLAS_POINTER_MODE_DEVICE) {
        if (fake_gpu::record_unsupported_api("cublasLtMatmul", "unsupported_pointer_mode")) {
            return CUBLAS_STATUS_NOT_SUPPORTED;
        }
        FGPU_LOG("[FakeCUBLASLt] cublasLtMatmul unsupported pointerMode=%d; skipping cpu compute\n", desc.pointerMode);
        return CUBLAS_STATUS_SUCCESS;
    }

    // Epilogues are enum values, not arbitrary combinations of activation bits.
    switch (desc.epilogue) {
        case kLtEpilogueDefault:
        case kLtEpilogueRelu:
        case kLtEpilogueBias:
        case kLtEpilogueRelu | kLtEpilogueBias:
        case kLtEpilogueGelu:
        case kLtEpilogueGelu | kLtEpilogueBias:
        case kLtEpilogueReluAux:
        case kLtEpilogueReluAuxBias:
        case kLtEpilogueGeluAux:
        case kLtEpilogueGeluAuxBias:
            break;
        default:
            if (fake_gpu::record_unsupported_api("cublasLtMatmul", "unsupported_epilogue")) {
                return CUBLAS_STATUS_NOT_SUPPORTED;
            }
            FGPU_LOG("[FakeCUBLASLt] cublasLtMatmul unsupported epilogue=%u; skipping cpu compute\n", desc.epilogue);
            return CUBLAS_STATUS_SUCCESS;
    }

    const double a = read_scalar_typed(alpha, desc.scaleType);
    const double b = read_scalar_typed(beta, desc.scaleType);

    // Optional tensor scale factors (FP8/scaled GEMM; float32 by default, double for 64F compute).
    const int tensor_scale_type =
        (desc.computeType == CUBLAS_COMPUTE_64F || desc.computeType == CUBLAS_COMPUTE_64F_PEDANTIC ||
         desc.computeType == CUDA_R_64F)
            ? CUDA_R_64F
            : CUDA_R_32F;
    const double a_scale = desc.aScalePointer ? read_scalar_typed(desc.aScalePointer, tensor_scale_type) : 1.0;
    const double b_scale = desc.bScalePointer ? read_scalar_typed(desc.bScalePointer, tensor_scale_type) : 1.0;
    const double c_scale = desc.cScalePointer ? read_scalar_typed(desc.cScalePointer, tensor_scale_type) : 1.0;
    const double d_scale = desc.dScalePointer ? read_scalar_typed(desc.dScalePointer, tensor_scale_type) : 1.0;
    const double aux_scale =
        desc.epilogueAuxScalePointer ? read_scalar_typed(desc.epilogueAuxScalePointer, tensor_scale_type) : 1.0;

    const cublasOperation_t transa = static_cast<cublasOperation_t>(desc.transa);
    const cublasOperation_t transb = static_cast<cublasOperation_t>(desc.transb);

    const uint64_t opA_rows = (transa == CUBLAS_OP_N) ? a_layout.rows : a_layout.cols;
    const uint64_t opA_cols = (transa == CUBLAS_OP_N) ? a_layout.cols : a_layout.rows;
    const uint64_t opB_rows = (transb == CUBLAS_OP_N) ? b_layout.rows : b_layout.cols;
    const uint64_t opB_cols = (transb == CUBLAS_OP_N) ? b_layout.cols : b_layout.rows;

    if (opA_cols != opB_rows) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (d_layout.rows != opA_rows || d_layout.cols != opB_cols) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (C && (c_layout.rows != d_layout.rows || c_layout.cols != d_layout.cols)) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (d_layout.rows == 0 || d_layout.cols == 0 || opA_cols == 0) {
        return CUBLAS_STATUS_SUCCESS;
    }

    if (d_layout.batchCount <= 0) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    const int batchCount = d_layout.batchCount;
    auto batch_ok = [&](int32_t other) { return other == 1 || other == batchCount; };
    if (!batch_ok(a_layout.batchCount) || !batch_ok(b_layout.batchCount) || !batch_ok(c_layout.batchCount)) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }

    const int64_t strideA = lt_default_batch_stride(a_layout);
    const int64_t strideB = lt_default_batch_stride(b_layout);
    const int64_t strideC = lt_default_batch_stride(c_layout);
    const int64_t strideD = lt_default_batch_stride(d_layout);
    const size_t a_elem_size = getDataTypeSize(a_layout.type);
    const size_t b_elem_size = getDataTypeSize(b_layout.type);
    const size_t c_elem_size = getDataTypeSize(c_layout.type);
    const size_t d_elem_size = getDataTypeSize(d_layout.type);

    const uint32_t epilogue = desc.epilogue;
    const bool do_bias = (epilogue & kLtEpilogueBias) != 0;
    const bool do_relu = (epilogue & kLtEpilogueRelu) != 0;
    const bool do_gelu = (epilogue & kLtEpilogueGelu) != 0;
    const bool do_aux = (epilogue & kLtEpilogueAuxBit) != 0;
    const int biasType = (desc.biasDataType != -1) ? desc.biasDataType : d_layout.type;
    if (do_bias && (!desc.biasPointer || !is_supported_gemm_datatype(biasType))) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }

    const bool write_aux = do_aux && (desc.epilogueAuxPointer != nullptr);
    const int auxType = (desc.epilogueAuxDataType != -1) ? desc.epilogueAuxDataType : d_layout.type;
    int64_t aux_ld = 0;
    int64_t aux_batch_stride = 0;
    if (write_aux) {
        const uint64_t min_aux_ld = (d_layout.order == kLtOrderRow) ? d_layout.cols : d_layout.rows;
        if (desc.epilogueAuxLd < 0 ||
            (desc.epilogueAuxLd > 0 && static_cast<uint64_t>(desc.epilogueAuxLd) < min_aux_ld)) {
            return CUBLAS_STATUS_INVALID_VALUE;
        }
        if (do_gelu) {
            if (!is_supported_gemm_datatype(auxType)) {
                return CUBLAS_STATUS_INVALID_VALUE;
            }
            aux_ld = (desc.epilogueAuxLd > 0) ? desc.epilogueAuxLd : d_layout.ld;
        } else if (do_relu) {
            // ReLU aux bitmask leading dimension is in bits (padded to 32-bit word boundary if unset).
            aux_ld = (desc.epilogueAuxLd > 0)
                         ? desc.epilogueAuxLd
                         : static_cast<int64_t>(((min_aux_ld + 31ull) / 32ull) * 32ull);
        }
        if (batchCount > 1) {
            if (desc.epilogueAuxBatchStride != 0) {
                aux_batch_stride = desc.epilogueAuxBatchStride;
            } else if (d_layout.order == kLtOrderRow) {
                aux_batch_stride = aux_ld * static_cast<int64_t>(d_layout.rows);
            } else {
                aux_batch_stride = aux_ld * static_cast<int64_t>(d_layout.cols);
            }
        }
    }

    const size_t a_required = (lt_index(a_layout, a_layout.rows - 1, a_layout.cols - 1) + 1) * a_elem_size;
    const size_t b_required = (lt_index(b_layout, b_layout.rows - 1, b_layout.cols - 1) + 1) * b_elem_size;
    const size_t c_required = (lt_index(c_layout, c_layout.rows - 1, c_layout.cols - 1) + 1) * c_elem_size;
    const size_t d_required = (lt_index(d_layout, d_layout.rows - 1, d_layout.cols - 1) + 1) * d_elem_size;
    if (!ensure_allocation_at_least(A, a_required) || !ensure_allocation_at_least(B, b_required) || !ensure_allocation_at_least(D, d_required) || (C && !ensure_allocation_at_least(C, c_required))) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }

    if (should_skip_cpu_gemm(d_layout.rows, d_layout.cols, opA_cols, static_cast<uint64_t>(batchCount))) {
        if (fake_gpu::record_unsupported_api("cublasLtMatmul", "cpu_compute_skipped")) {
            return CUBLAS_STATUS_NOT_SUPPORTED;
        }
        for (int batch = 0; batch < batchCount; ++batch) {
            const int64_t d_batch = (d_layout.batchCount == 1) ? 0 : strideD * batch;
            void* Db = reinterpret_cast<char*>(D) + d_batch * static_cast<int64_t>(d_elem_size);
            std::memset(Db, 0, d_required);
        }
        FGPU_LOG("[FakeCUBLASLt] cublasLtMatmul skipped CPU compute (m=%llu n=%llu k=%llu batch=%d)\n",
               static_cast<unsigned long long>(d_layout.rows),
               static_cast<unsigned long long>(d_layout.cols),
               static_cast<unsigned long long>(opA_cols),
               batchCount);
        fake_gpu::GlobalState::instance().record_cublaslt_matmul_typed(
            D,
            gemm_flops_u64(d_layout.rows, d_layout.cols, opA_cols, static_cast<uint64_t>(batchCount)),
            a_layout.type);
        return CUBLAS_STATUS_SUCCESS;
    }

    double d_amax = 0.0;
    double aux_amax = 0.0;
    const size_t aux_elem_size = getDataTypeSize(auxType);

    for (int batch = 0; batch < batchCount; ++batch) {
        const int64_t a_batch = (a_layout.batchCount == 1) ? 0 : strideA * batch;
        const int64_t b_batch = (b_layout.batchCount == 1) ? 0 : strideB * batch;
        const int64_t c_batch = (c_layout.batchCount == 1) ? 0 : strideC * batch;
        const int64_t d_batch = (d_layout.batchCount == 1) ? 0 : strideD * batch;
        const int64_t aux_batch = aux_batch_stride * static_cast<int64_t>(batch);

        const void* Ab = reinterpret_cast<const char*>(A) + a_batch * static_cast<int64_t>(a_elem_size);
        const void* Bb = reinterpret_cast<const char*>(B) + b_batch * static_cast<int64_t>(b_elem_size);
        const void* Cb = C ? (reinterpret_cast<const char*>(C) + c_batch * static_cast<int64_t>(c_elem_size)) : nullptr;
        void* Db = reinterpret_cast<char*>(D) + d_batch * static_cast<int64_t>(d_elem_size);
        void* Auxb = (write_aux && do_gelu)
                         ? (reinterpret_cast<char*>(desc.epilogueAuxPointer) + aux_batch * static_cast<int64_t>(aux_elem_size))
                         : nullptr;
        uint32_t* AuxBits = (write_aux && do_relu)
                                ? reinterpret_cast<uint32_t*>(desc.epilogueAuxPointer)
                                : nullptr;

        const uint64_t m = d_layout.rows;
        const uint64_t n = d_layout.cols;
        const uint64_t kk = opA_cols;

        for (uint64_t col = 0; col < n; ++col) {
            for (uint64_t row = 0; row < m; ++row) {
                double acc = 0.0;
                for (uint64_t p = 0; p < kk; ++p) {
                    const uint64_t a_r = (transa == CUBLAS_OP_N) ? row : p;
                    const uint64_t a_c = (transa == CUBLAS_OP_N) ? p : row;
                    const uint64_t b_r = (transb == CUBLAS_OP_N) ? p : col;
                    const uint64_t b_c = (transb == CUBLAS_OP_N) ? col : p;

                    const size_t a_idx = lt_index(a_layout, a_r, a_c);
                    const size_t b_idx = lt_index(b_layout, b_r, b_c);
                    acc += read_elem(Ab, a_layout.type, a_idx) * read_elem(Bb, b_layout.type, b_idx);
                }

                const size_t out_idx = lt_index(d_layout, row, col);
                double c_prev = 0.0;
                if (Cb && b != 0.0) {
                    const size_t c_idx = lt_index(c_layout, row, col);
                    c_prev = read_elem(Cb, c_layout.type, c_idx);
                }
                double out = a * (a_scale * b_scale * acc) + b * (c_scale * c_prev);

                if (do_bias) {
                    const int64_t bias_base = (desc.biasBatchStride != 0) ? desc.biasBatchStride * static_cast<int64_t>(batch) : 0;
                    out += read_elem(desc.biasPointer, biasType, static_cast<size_t>(bias_base + static_cast<int64_t>(row)));
                }
                if (write_aux) {
                    const uint64_t aux_idx = (d_layout.order == kLtOrderRow)
                                                 ? (row * static_cast<uint64_t>(aux_ld) + col)
                                                 : (row + col * static_cast<uint64_t>(aux_ld));
                    if (do_gelu) {
                        aux_amax = std::max(aux_amax, std::fabs(out));
                        write_elem(Auxb, auxType, static_cast<size_t>(aux_idx), out * aux_scale);
                    } else if (do_relu) {
                        const uint64_t total_bit_idx = static_cast<uint64_t>(aux_batch) + aux_idx;
                        const size_t word_idx = static_cast<size_t>(total_bit_idx >> 5);
                        const uint32_t bit_mask = 1u << static_cast<uint32_t>(total_bit_idx & 31u);
                        if (out > 0.0) {
                            AuxBits[word_idx] |= bit_mask;
                        } else {
                            AuxBits[word_idx] &= ~bit_mask;
                        }
                    }
                }
                if (do_relu) {
                    out = std::max(0.0, out);
                }
                if (do_gelu) {
                    out = gelu(out);
                }
                d_amax = std::max(d_amax, std::fabs(out));
                out *= d_scale;
                write_elem(Db, d_layout.type, out_idx, out);
            }
        }
    }

    if (desc.amaxDPointer) {
        write_elem(desc.amaxDPointer, tensor_scale_type, 0, d_amax);
    }
    if (write_aux && do_gelu && desc.epilogueAuxAmaxPointer) {
        write_elem(desc.epilogueAuxAmaxPointer, tensor_scale_type, 0, aux_amax);
    }

    FGPU_LOG("[FakeCUBLASLt] cublasLtMatmul computed on CPU (epilogue=%u)\n", epilogue);
    fake_gpu::GlobalState::instance().record_cublaslt_matmul_typed(
        D,
        gemm_flops_u64(d_layout.rows, d_layout.cols, opA_cols, static_cast<uint64_t>(batchCount)),
        a_layout.type);
    return CUBLAS_STATUS_SUCCESS;
#endif
}
