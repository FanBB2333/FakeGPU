#include "virtual_clock.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <set>
#include <sstream>

namespace fake_gpu {

namespace {

bool is_truthy_env(const char* name) {
    const char* raw = std::getenv(name);
    if (!raw || raw[0] == '\0') return false;
    std::string val(raw);
    for (char& ch : val) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return val == "1" || val == "true" || val == "yes" || val == "on";
}

bool is_nonempty_env(const char* name) {
    const char* raw = std::getenv(name);
    if (!raw) return false;
    while (*raw != '\0') {
        if (!std::isspace(static_cast<unsigned char>(*raw))) return true;
        ++raw;
    }
    return false;
}

std::string json_escape(const std::string& input) {
    std::ostringstream out;
    for (unsigned char ch : input) {
        switch (ch) {
            case '"': out << "\\\""; break;
            case '\\': out << "\\\\"; break;
            case '\b': out << "\\b"; break;
            case '\f': out << "\\f"; break;
            case '\n': out << "\\n"; break;
            case '\r': out << "\\r"; break;
            case '\t': out << "\\t"; break;
            default:
                if (ch < 0x20) {
                    out << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                        << static_cast<int>(ch) << std::dec;
                } else {
                    out << static_cast<char>(ch);
                }
                break;
        }
    }
    return out.str();
}

} // namespace

void VirtualClock::DeviceStats::add_busy(uint64_t start_ns, uint64_t end_ns) {
    if (end_ns <= start_ns) return;
    if (busy_intervals.empty() || start_ns > busy_intervals.back().second) {
        busy_intervals.emplace_back(start_ns, end_ns);
        return;
    }
    if (start_ns >= busy_intervals.back().first) {
        busy_intervals.back().second = std::max(busy_intervals.back().second, end_ns);
        return;
    }
    busy_intervals.emplace_back(start_ns, end_ns);
    std::sort(busy_intervals.begin(), busy_intervals.end());
    std::vector<std::pair<uint64_t, uint64_t>> merged;
    merged.reserve(busy_intervals.size());
    for (const auto& interval : busy_intervals) {
        if (merged.empty() || interval.first > merged.back().second) {
            merged.push_back(interval);
        } else {
            merged.back().second = std::max(merged.back().second, interval.second);
        }
    }
    busy_intervals.swap(merged);
}

uint64_t VirtualClock::DeviceStats::busy_ns() const {
    uint64_t total = 0;
    for (const auto& interval : busy_intervals) {
        if (interval.second > interval.first) {
            total += (interval.second - interval.first);
        }
    }
    return total;
}

VirtualClock& VirtualClock::instance() {
    static VirtualClock clock;
    return clock;
}

bool VirtualClock::enabled() const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (has_enabled_override_) {
        return enabled_override_;
    }
    return is_truthy_env("FAKEGPU_VIRTUAL_CLOCK") || is_nonempty_env("FAKEGPU_PERF_TRACE");
}

void VirtualClock::set_enabled(bool value) {
    std::lock_guard<std::mutex> lock(mutex_);
    has_enabled_override_ = true;
    enabled_override_ = value;
}

void VirtualClock::clear_enabled_override() {
    std::lock_guard<std::mutex> lock(mutex_);
    has_enabled_override_ = false;
    enabled_override_ = false;
}

void VirtualClock::set_max_events(std::size_t max_events) {
    std::lock_guard<std::mutex> lock(mutex_);
    max_events_ = max_events;
    while (events_.size() > max_events_) {
        events_.pop_front();
        ++dropped_events_;
    }
}

std::size_t VirtualClock::max_events() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return max_events_;
}

void VirtualClock::reset() {
    std::lock_guard<std::mutex> lock(mutex_);
    stream_time_ns_.clear();
    event_time_ns_.clear();
    device_stats_.clear();
    events_.clear();
    dropped_events_ = 0;
}

void VirtualClock::append_event_locked(VirtualTraceEvent ev) {
    if (max_events_ == 0) {
        ++dropped_events_;
        return;
    }
    if (events_.size() >= max_events_) {
        events_.pop_front();
        ++dropped_events_;
    }
    events_.push_back(std::move(ev));
}

uint64_t VirtualClock::record_op(
    int device,
    uint64_t stream_id,
    const std::string& name,
    const std::string& category,
    uint64_t duration_ns,
    uint64_t bytes,
    const std::string& detail) {
    std::lock_guard<std::mutex> lock(mutex_);
    const StreamKey key{device, stream_id};
    const uint64_t start_ns = stream_time_ns_[key];
    const uint64_t end_ns = start_ns + duration_ns;
    stream_time_ns_[key] = end_ns;

    const std::string cat = category.empty() ? "compute" : category;
    DeviceStats& stats = device_stats_[device];
    stats.op_count += 1;
    if (cat == "communication") {
        stats.communication_ns += duration_ns;
    } else if (cat == "overhead" || cat == "launch" || cat == "host") {
        stats.overhead_ns += duration_ns;
    } else if (cat == "wait" || cat == "sync") {
        stats.wait_ns += duration_ns;
    } else {
        stats.compute_ns += duration_ns;
    }
    if (duration_ns > 0 && cat != "wait" && cat != "sync") {
        stats.add_busy(start_ns, end_ns);
    }

    VirtualTraceEvent ev;
    ev.name = name;
    ev.category = cat;
    ev.device = device;
    ev.stream_id = stream_id;
    ev.start_ns = start_ns;
    ev.duration_ns = duration_ns;
    ev.bytes = bytes;
    ev.detail = detail;
    append_event_locked(std::move(ev));
    return end_ns;
}

uint64_t VirtualClock::record_event(uint64_t event_id, int device, uint64_t stream_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    const StreamKey key{device, stream_id};
    const uint64_t ts_ns = stream_time_ns_[key];
    event_time_ns_[event_id] = ts_ns;
    device_stats_[device];

    VirtualTraceEvent ev;
    ev.name = "cudaEventRecord";
    ev.category = "wait";
    ev.device = device;
    ev.stream_id = stream_id;
    ev.start_ns = ts_ns;
    ev.duration_ns = 0;
    ev.event_id = event_id;
    append_event_locked(std::move(ev));
    return ts_ns;
}

uint64_t VirtualClock::wait_event(uint64_t event_id, int device, uint64_t stream_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    const StreamKey key{device, stream_id};
    const uint64_t cur_ns = stream_time_ns_[key];
    const auto it = event_time_ns_.find(event_id);
    const uint64_t ev_ns = (it != event_time_ns_.end()) ? it->second : 0;
    const uint64_t new_ns = std::max(cur_ns, ev_ns);
    const uint64_t wait_ns = new_ns - cur_ns;
    stream_time_ns_[key] = new_ns;
    device_stats_[device].wait_ns += wait_ns;

    VirtualTraceEvent ev;
    ev.name = "cudaStreamWaitEvent";
    ev.category = "wait";
    ev.device = device;
    ev.stream_id = stream_id;
    ev.start_ns = new_ns;
    ev.duration_ns = 0;
    ev.event_id = event_id;
    append_event_locked(std::move(ev));
    return new_ns;
}

uint64_t VirtualClock::synchronize_stream(int device, uint64_t stream_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = stream_time_ns_.find(StreamKey{device, stream_id});
    return (it != stream_time_ns_.end()) ? it->second : 0;
}

uint64_t VirtualClock::synchronize_device(int device) {
    std::lock_guard<std::mutex> lock(mutex_);
    uint64_t max_ns = 0;
    bool found = false;
    for (const auto& entry : stream_time_ns_) {
        if (entry.first.device == device) {
            max_ns = std::max(max_ns, entry.second);
            found = true;
        }
    }
    if (!found) {
        return 0;
    }
    DeviceStats& stats = device_stats_[device];
    for (auto& entry : stream_time_ns_) {
        if (entry.first.device == device && entry.second < max_ns) {
            stats.wait_ns += (max_ns - entry.second);
            entry.second = max_ns;
        }
    }
    VirtualTraceEvent ev;
    ev.name = "device_sync_barrier";
    ev.category = "wait";
    ev.device = device;
    ev.stream_id = 0;
    ev.start_ns = max_ns;
    ev.duration_ns = 0;
    append_event_locked(std::move(ev));
    return max_ns;
}

double VirtualClock::elapsed_ms(uint64_t start_event_id, uint64_t end_event_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto start_it = event_time_ns_.find(start_event_id);
    const auto end_it = event_time_ns_.find(end_event_id);
    const int64_t start_ns = (start_it != event_time_ns_.end())
        ? static_cast<int64_t>(start_it->second)
        : 0;
    const int64_t end_ns = (end_it != event_time_ns_.end())
        ? static_cast<int64_t>(end_it->second)
        : 0;
    return static_cast<double>(end_ns - start_ns) / 1e6;
}

uint64_t VirtualClock::stream_time_ns(int device, uint64_t stream_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = stream_time_ns_.find(StreamKey{device, stream_id});
    return (it != stream_time_ns_.end()) ? it->second : 0;
}

std::vector<DeviceClockSummary> VirtualClock::summary_locked() const {
    std::set<int> devices;
    for (const auto& entry : device_stats_) {
        devices.insert(entry.first);
    }
    for (const auto& entry : stream_time_ns_) {
        devices.insert(entry.first.device);
    }

    std::vector<DeviceClockSummary> out;
    out.reserve(devices.size());
    for (int dev : devices) {
        DeviceClockSummary row;
        row.device = dev;
        for (const auto& entry : stream_time_ns_) {
            if (entry.first.device == dev) {
                row.makespan_ns = std::max(row.makespan_ns, entry.second);
                row.stream_count += 1;
            }
        }
        const auto st_it = device_stats_.find(dev);
        if (st_it != device_stats_.end()) {
            row.compute_ns = st_it->second.compute_ns;
            row.communication_ns = st_it->second.communication_ns;
            row.overhead_ns = st_it->second.overhead_ns;
            row.wait_ns = st_it->second.wait_ns;
            row.op_count = st_it->second.op_count;
            const uint64_t busy = st_it->second.busy_ns();
            row.busy_ns = std::min(row.makespan_ns, busy);
        }
        row.utilization = (row.makespan_ns > 0)
            ? static_cast<double>(row.busy_ns) / static_cast<double>(row.makespan_ns)
            : 0.0;
        out.push_back(row);
    }
    return out;
}

std::vector<DeviceClockSummary> VirtualClock::summary() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return summary_locked();
}

std::vector<VirtualTraceEvent> VirtualClock::events() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return std::vector<VirtualTraceEvent>(events_.begin(), events_.end());
}

uint64_t VirtualClock::dropped_events() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return dropped_events_;
}

bool VirtualClock::export_chrome_trace(const std::string& path) const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::ofstream out(path, std::ios::out | std::ios::trunc);
    if (!out.is_open()) {
        return false;
    }

    const auto devices = summary_locked();
    uint64_t max_makespan_ns = 0;
    uint64_t total_compute_ns = 0;
    uint64_t total_comm_ns = 0;
    uint64_t total_overhead_ns = 0;
    uint64_t total_wait_ns = 0;
    uint64_t total_ops = 0;
    for (const auto& d : devices) {
        max_makespan_ns = std::max(max_makespan_ns, d.makespan_ns);
        total_compute_ns += d.compute_ns;
        total_comm_ns += d.communication_ns;
        total_overhead_ns += d.overhead_ns;
        total_wait_ns += d.wait_ns;
        total_ops += d.op_count;
    }

    out << std::fixed << std::setprecision(4);
    out << "{\n";
    out << "  \"schema_version\": \"" << kSchemaVersion << "\",\n";
    out << "  \"modeled\": true,\n";
    out << "  \"reliability\": \"" << kReliabilityLabel << "\",\n";
    out << "  \"displayTimeUnit\": \"ms\",\n";
    out << "  \"summary\": {\n";
    out << "    \"schema_version\": \"" << kSchemaVersion << "\",\n";
    out << "    \"modeled\": true,\n";
    out << "    \"tag\": \"[modeled-clock]\",\n";
    out << "    \"reliability\": \"" << kReliabilityLabel << "\",\n";
    out << "    \"total_virtual_ms\": " << (static_cast<double>(max_makespan_ns) / 1e6) << ",\n";
    out << "    \"compute_ms\": " << (static_cast<double>(total_compute_ns) / 1e6) << ",\n";
    out << "    \"communication_ms\": " << (static_cast<double>(total_comm_ns) / 1e6) << ",\n";
    out << "    \"overhead_ms\": " << (static_cast<double>(total_overhead_ns) / 1e6) << ",\n";
    out << "    \"wait_ms\": " << (static_cast<double>(total_wait_ns) / 1e6) << ",\n";
    out << "    \"op_count\": " << total_ops << ",\n";
    out << "    \"recorded_events\": " << events_.size() << ",\n";
    out << "    \"dropped_events\": " << dropped_events_ << ",\n";
    out << "    \"devices\": [";
    for (std::size_t i = 0; i < devices.size(); ++i) {
        const auto& d = devices[i];
        if (i > 0) out << ", ";
        out << "{\"device\": " << d.device
            << ", \"total_virtual_ms\": " << (static_cast<double>(d.makespan_ns) / 1e6)
            << ", \"makespan_ns\": " << d.makespan_ns
            << ", \"compute_ms\": " << (static_cast<double>(d.compute_ns) / 1e6)
            << ", \"communication_ms\": " << (static_cast<double>(d.communication_ns) / 1e6)
            << ", \"overhead_ms\": " << (static_cast<double>(d.overhead_ns) / 1e6)
            << ", \"wait_ms\": " << (static_cast<double>(d.wait_ns) / 1e6)
            << ", \"busy_ns\": " << d.busy_ns
            << ", \"op_count\": " << d.op_count
            << ", \"stream_count\": " << d.stream_count
            << ", \"modeled_utilization\": " << d.utilization << "}";
    }
    out << "]\n";
    out << "  },\n";
    out << "  \"traceEvents\": [\n";
    for (std::size_t i = 0; i < events_.size(); ++i) {
        const auto& ev = events_[i];
        out << "    {\"name\": \"" << json_escape(ev.name)
            << "\", \"cat\": \"" << json_escape(ev.category)
            << "\", \"ph\": \"X\""
            << ", \"ts\": " << (static_cast<double>(ev.start_ns) / 1000.0)
            << ", \"dur\": " << (static_cast<double>(ev.duration_ns) / 1000.0)
            << ", \"pid\": " << ev.device
            << ", \"tid\": " << ev.stream_id
            << ", \"args\": {\"device\": " << ev.device
            << ", \"rank\": " << ev.device
            << ", \"stream\": \"" << ev.stream_id << "\""
            << ", \"modeled\": true";
        if (ev.event_id != 0) {
            out << ", \"event_id\": \"" << ev.event_id << "\"";
        }
        if (ev.bytes != 0) {
            out << ", \"bytes\": " << ev.bytes;
        }
        if (!ev.detail.empty()) {
            out << ", \"detail\": \"" << json_escape(ev.detail) << "\"";
        }
        out << "}}" << (i + 1 < events_.size() ? "," : "") << "\n";
    }
    out << "  ]\n";
    out << "}\n";
    out.flush();
    return out.good();
}

} // namespace fake_gpu
