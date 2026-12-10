#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace fake_gpu::kernel {

struct InstructionMix {
    std::uint64_t fp32_fma = 0;
    std::uint64_t fp16_hma = 0;
    std::uint64_t bf16 = 0;
    std::uint64_t fp64 = 0;
    std::uint64_t tensor_mma = 0;
    std::uint64_t int32 = 0;
    std::uint64_t sfu = 0;
    std::uint64_t ld_global = 0;
    std::uint64_t st_global = 0;
    std::uint64_t ld_shared = 0;
    std::uint64_t st_shared = 0;
    std::uint64_t atomic = 0;
    std::uint64_t barrier = 0;
    std::uint64_t branch = 0;
    std::uint64_t other = 0;

    std::uint64_t total() const noexcept {
        return fp32_fma + fp16_hma + bf16 + fp64 + tensor_mma + int32 + sfu +
               ld_global + st_global + ld_shared + st_shared + atomic +
               barrier + branch + other;
    }
};

struct DynamicKernelRecord {
    std::string kernel_name;
    std::array<unsigned, 3> grid_dim{1, 1, 1};
    std::array<unsigned, 3> block_dim{1, 1, 1};
    std::size_t shared_mem_bytes = 0;
    unsigned registers_per_thread = 0;
    int device_index = 0;
    std::string profile_id;
    std::string architecture;

    InstructionMix instruction_mix;

    double active_lane_efficiency = 1.0;
    double divergence_rate = 0.0;
    double global_transactions_per_request = 1.0;
    double smem_bank_conflict_factor = 1.0;
    std::uint64_t dynamic_warp_instructions = 0;

    std::uint64_t global_access_bytes_per_thread = 4;
    std::uint64_t shared_access_bytes_per_thread = 4;
    std::uint64_t tensor_mma_flops_per_warp_issue = 4096;
};

struct PtxEntryStaticSummary {
    std::string name;
    unsigned registers_per_thread = 0;
    std::size_t static_shared_mem_bytes = 0;
    InstructionMix static_mix;
    std::uint64_t predicated_instructions = 0;
    std::uint64_t global_bytes_sum = 0;
    std::uint64_t global_ops = 0;
    std::uint64_t shared_bytes_sum = 0;
    std::uint64_t shared_ops = 0;
    std::uint64_t tensor_mma_flops_sum = 0;
};

// Parse per-entry static PTX telemetry used to synthesize warp-scaled dynamic
// launch records when kernel profiling is enabled.
std::unordered_map<std::string, PtxEntryStaticSummary> parse_ptx_entry_summaries(
    const std::string& ptx_source);

// Build a warp-scaled DynamicKernelRecord for a kernel launch.
DynamicKernelRecord build_dynamic_record(
    const std::string& kernel_name,
    const unsigned grid[3],
    const unsigned block[3],
    std::size_t dynamic_shared_bytes,
    int device_index,
    const std::string& profile_id,
    const std::string& architecture,
    const PtxEntryStaticSummary* summary);

class KernelProfiler {
public:
    static KernelProfiler& instance();

    // Fast path: single atomic read after one-time environment initialization.
    // Returns false when FAKEGPU_KERNEL_PROFILE is unset or "0".
    static bool enabled() noexcept;

    // Optional explicit control (primarily for unit tests).
    static void set_enabled_for_testing(bool value) noexcept;

    void record_launch(DynamicKernelRecord record);
    std::vector<DynamicKernelRecord> snapshot() const;
    void clear();

    std::string to_json() const;
    bool flush_to_file(const std::string& path) const;

private:
    KernelProfiler();
    ~KernelProfiler();

    KernelProfiler(const KernelProfiler&) = delete;
    KernelProfiler& operator=(const KernelProfiler&) = delete;

    static int init_enabled_state() noexcept;

    mutable std::mutex mutex_;
    std::vector<DynamicKernelRecord> records_;
    std::string default_output_path_;
};

} // namespace fake_gpu::kernel
