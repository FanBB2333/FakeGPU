#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace fake_gpu {

// Opt-in modeled Virtual GPU Clock (fakegpu.virtual_trace.v1).
//
// Maintains per-device per-stream virtual nanosecond cursors, event timestamps,
// cross-stream wait barriers, and a bounded ring buffer of trace events that
// export to Perfetto / Chrome Trace Event JSON. Disabled unless
// FAKEGPU_VIRTUAL_CLOCK is truthy, FAKEGPU_PERF_TRACE is non-empty, or
// explicitly enabled via set_enabled(true).

struct VirtualTraceEvent {
    std::string name;
    std::string category;
    int device = 0;
    uint64_t stream_id = 0;
    uint64_t start_ns = 0;
    uint64_t duration_ns = 0;
    uint64_t event_id = 0;
    uint64_t bytes = 0;
    std::string detail;
};

struct DeviceClockSummary {
    int device = 0;
    uint64_t makespan_ns = 0;
    uint64_t compute_ns = 0;
    uint64_t communication_ns = 0;
    uint64_t overhead_ns = 0;
    uint64_t wait_ns = 0;
    uint64_t busy_ns = 0;
    uint64_t op_count = 0;
    std::size_t stream_count = 0;
    double utilization = 0.0;
};

class VirtualClock {
public:
    static constexpr const char* kSchemaVersion = "fakegpu.virtual_trace.v1";
    static constexpr const char* kReliabilityLabel = "Modeled (virtual_clock)";
    static constexpr std::size_t kDefaultMaxEvents = 100000;

    static VirtualClock& instance();

    // True if enabled via set_enabled(true) or FAKEGPU_VIRTUAL_CLOCK / FAKEGPU_PERF_TRACE.
    bool enabled() const;
    void set_enabled(bool value);
    void clear_enabled_override();

    void set_max_events(std::size_t max_events);
    std::size_t max_events() const;

    void reset();

    // Advance stream_time_ns[(device, stream_id)] by duration_ns and append an event.
    // Returns the updated stream cursor in nanoseconds.
    uint64_t record_op(
        int device,
        uint64_t stream_id,
        const std::string& name,
        const std::string& category,
        uint64_t duration_ns,
        uint64_t bytes = 0,
        const std::string& detail = "");

    // Snapshot stream_time_ns[(device, stream_id)] into event_time_ns[event_id].
    uint64_t record_event(uint64_t event_id, int device, uint64_t stream_id);

    // Advance stream_time_ns[(device, stream_id)] = max(cur, event_time_ns[event_id]).
    uint64_t wait_event(uint64_t event_id, int device, uint64_t stream_id);

    // Return the current virtual timestamp of (device, stream_id).
    uint64_t synchronize_stream(int device, uint64_t stream_id);

    // Align all streams on `device` to max(stream_time_ns on device).
    uint64_t synchronize_device(int device);

    // Modeled elapsed time in milliseconds: (event_time_ns[end] - event_time_ns[start]) / 1e6.
    double elapsed_ms(uint64_t start_event_id, uint64_t end_event_id) const;

    uint64_t stream_time_ns(int device, uint64_t stream_id) const;

    std::vector<DeviceClockSummary> summary() const;
    std::vector<VirtualTraceEvent> events() const;
    uint64_t dropped_events() const;

    // Export recorded events as Perfetto / Chrome Trace Event JSON (fakegpu.virtual_trace.v1).
    bool export_chrome_trace(const std::string& path) const;

private:
    VirtualClock() = default;

    struct StreamKey {
        int device = 0;
        uint64_t stream_id = 0;

        bool operator<(const StreamKey& other) const {
            if (device != other.device) return device < other.device;
            return stream_id < other.stream_id;
        }
    };

    struct DeviceStats {
        uint64_t op_count = 0;
        uint64_t compute_ns = 0;
        uint64_t communication_ns = 0;
        uint64_t overhead_ns = 0;
        uint64_t wait_ns = 0;
        std::vector<std::pair<uint64_t, uint64_t>> busy_intervals;

        void add_busy(uint64_t start_ns, uint64_t end_ns);
        uint64_t busy_ns() const;
    };

    void append_event_locked(VirtualTraceEvent ev);
    std::vector<DeviceClockSummary> summary_locked() const;

    mutable std::mutex mutex_;
    bool has_enabled_override_ = false;
    bool enabled_override_ = false;
    std::size_t max_events_ = kDefaultMaxEvents;
    uint64_t dropped_events_ = 0;

    std::map<StreamKey, uint64_t> stream_time_ns_;
    std::map<uint64_t, uint64_t> event_time_ns_;
    std::map<int, DeviceStats> device_stats_;
    std::deque<VirtualTraceEvent> events_;
};

} // namespace fake_gpu
