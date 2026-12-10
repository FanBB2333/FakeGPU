#include "kernel_profile.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace fake_gpu::kernel {
namespace {

std::atomic<int> g_profile_enabled{-1};

bool parse_env_truthy(const char* value) noexcept {
    if (!value || value[0] == '\0') return false;
    std::string lowered;
    for (const unsigned char* p = reinterpret_cast<const unsigned char*>(value); *p; ++p) {
        lowered.push_back(static_cast<char>(std::tolower(*p)));
    }
    return lowered == "1" || lowered == "true" || lowered == "yes" || lowered == "on";
}

std::string strip_ptx_comments(const std::string& source) {
    std::string out;
    out.reserve(source.size());
    const std::size_t n = source.size();
    std::size_t i = 0;
    while (i < n) {
        if (i + 1 < n && source[i] == '/' && source[i + 1] == '/') {
            i += 2;
            while (i < n && source[i] != '\n') ++i;
            continue;
        }
        if (i + 1 < n && source[i] == '/' && source[i + 1] == '*') {
            i += 2;
            while (i + 1 < n && !(source[i] == '*' && source[i + 1] == '/')) ++i;
            if (i + 1 < n) i += 2;
            out.push_back(' ');
            continue;
        }
        out.push_back(source[i]);
        ++i;
    }
    return out;
}

std::string trim(const std::string& input) {
    std::size_t start = 0;
    while (start < input.size() && std::isspace(static_cast<unsigned char>(input[start]))) {
        ++start;
    }
    std::size_t end = input.size();
    while (end > start && std::isspace(static_cast<unsigned char>(input[end - 1]))) {
        --end;
    }
    return input.substr(start, end - start);
}

bool is_ident_char(char c) noexcept {
    const unsigned char uc = static_cast<unsigned char>(c);
    return std::isalnum(uc) != 0 || c == '_' || c == '$';
}

bool starts_with(const std::string& text, const char* prefix) noexcept {
    const std::size_t len = std::char_traits<char>::length(prefix);
    return text.size() >= len && text.compare(0, len, prefix) == 0;
}

bool contains_token(const std::string& text, const char* needle) noexcept {
    return text.find(needle) != std::string::npos;
}

std::size_t ptx_type_bytes(const std::string& type_token) {
    std::size_t i = type_token.size();
    while (i > 0 && std::isdigit(static_cast<unsigned char>(type_token[i - 1]))) {
        --i;
    }
    if (i == type_token.size()) return 4;
    const unsigned long bits = std::strtoul(type_token.c_str() + i, nullptr, 10);
    if (bits == 0) return 4;
    return std::max<std::size_t>(1, static_cast<std::size_t>(bits / 8));
}

std::uint64_t opcode_access_bytes(const std::string& opcode) {
    std::uint64_t vector_width = 1;
    if (contains_token(opcode, ".v4.")) vector_width = 4;
    else if (contains_token(opcode, ".v2.")) vector_width = 2;

    std::uint64_t elem_bytes = 4;
    if (contains_token(opcode, ".b64") || contains_token(opcode, ".u64") ||
        contains_token(opcode, ".s64") || contains_token(opcode, ".f64")) {
        elem_bytes = 8;
    } else if (contains_token(opcode, ".b16") || contains_token(opcode, ".u16") ||
               contains_token(opcode, ".s16") || contains_token(opcode, ".f16") ||
               contains_token(opcode, ".bf16")) {
        elem_bytes = 2;
    } else if (contains_token(opcode, ".b8") || contains_token(opcode, ".u8") ||
               contains_token(opcode, ".s8")) {
        elem_bytes = 1;
    } else if (contains_token(opcode, ".b128")) {
        elem_bytes = 16;
    }
    return vector_width * elem_bytes;
}

std::uint64_t parse_mma_flops(const std::string& opcode) {
    // Parse m<M>n<N>k<K> shape from PTX mma/wgmma opcode.
    for (std::size_t i = 0; i < opcode.size(); ++i) {
        if (opcode[i] != 'm') continue;
        if (i > 0 && opcode[i - 1] != '.') continue;
        std::size_t pos = i + 1;
        auto read_num = [&](std::uint64_t& out) -> bool {
            const std::size_t start = pos;
            while (pos < opcode.size() && std::isdigit(static_cast<unsigned char>(opcode[pos]))) {
                ++pos;
            }
            if (pos == start) return false;
            out = std::strtoull(opcode.c_str() + start, nullptr, 10);
            return out > 0;
        };
        std::uint64_t m = 0, n = 0, k = 0;
        if (!read_num(m)) continue;
        if (pos >= opcode.size() || opcode[pos] != 'n') continue;
        ++pos;
        if (!read_num(n)) continue;
        if (pos >= opcode.size() || opcode[pos] != 'k') continue;
        ++pos;
        if (!read_num(k)) continue;
        return 2ULL * m * n * k;
    }
    return 4096ULL;
}

void parse_reg_declaration(const std::string& stmt, PtxEntryStaticSummary& summary) {
    // Format: .reg .b32 %r<16>; or .reg .f32 %f0, %f1;
    std::uint64_t vector_total = 0;
    bool found_vector = false;
    for (std::size_t i = 0; i < stmt.size(); ++i) {
        if (stmt[i] == '<') {
            std::size_t j = i + 1;
            while (j < stmt.size() && std::isdigit(static_cast<unsigned char>(stmt[j]))) ++j;
            if (j > i + 1 && j < stmt.size() && stmt[j] == '>') {
                vector_total += std::strtoull(stmt.c_str() + i + 1, nullptr, 10);
                found_vector = true;
                i = j;
            }
        }
    }
    if (found_vector) {
        summary.registers_per_thread += static_cast<unsigned>(std::max<std::uint64_t>(1, vector_total));
        return;
    }
    // Count comma-separated register names after the second dot-token.
    std::size_t commas = 0;
    for (char c : stmt) {
        if (c == ',') ++commas;
    }
    summary.registers_per_thread += static_cast<unsigned>(commas + 1);
}

void parse_shared_declaration(const std::string& stmt, PtxEntryStaticSummary& summary) {
    // Format: .shared [.align N] .<type> <name>[<count>];
    std::istringstream iss(stmt);
    std::string token;
    std::string type_token;
    std::string decl_token;
    while (iss >> token) {
        if (token == ".shared") continue;
        if (token == ".align") {
            std::string align_val;
            iss >> align_val;
            continue;
        }
        if (type_token.empty() && !token.empty() && token[0] == '.') {
            type_token = token.substr(1);
            continue;
        }
        if (decl_token.empty()) {
            decl_token = token;
            break;
        }
    }
    if (type_token.empty()) return;
    std::size_t count = 1;
    const auto lbrack = decl_token.find('[');
    const auto rbrack = decl_token.find(']');
    if (lbrack != std::string::npos && rbrack != std::string::npos && rbrack > lbrack + 1) {
        const unsigned long parsed = std::strtoul(
            decl_token.substr(lbrack + 1, rbrack - lbrack - 1).c_str(), nullptr, 10);
        if (parsed > 0) count = static_cast<std::size_t>(parsed);
    }
    summary.static_shared_mem_bytes += count * ptx_type_bytes(type_token);
}

void classify_ptx_instruction(const std::string& statement, PtxEntryStaticSummary& summary) {
    std::string body = trim(statement);
    if (body.empty()) return;
    // Strip trailing semicolon.
    if (!body.empty() && body.back() == ';') body.pop_back();
    body = trim(body);
    if (body.empty()) return;

    // Strip optional label prefix (e.g. "$L__BB0_1: ...")
    const auto colon_pos = body.find(':');
    if (colon_pos != std::string::npos) {
        const auto first_space = body.find_first_of(" \t");
        if (first_space == std::string::npos || colon_pos < first_space) {
            body = trim(body.substr(colon_pos + 1));
            if (body.empty()) return;
        }
    }

    // Check predicate guard (@%p0 or @!%p0).
    if (!body.empty() && body[0] == '@') {
        summary.predicated_instructions += 1;
        const auto space = body.find_first_of(" \t");
        if (space == std::string::npos) return;
        body = trim(body.substr(space + 1));
        if (body.empty()) return;
    }

    if (body[0] == '.') {
        if (starts_with(body, ".reg")) {
            parse_reg_declaration(body, summary);
        } else if (starts_with(body, ".shared")) {
            parse_shared_declaration(body, summary);
        }
        return;
    }

    // Extract opcode token.
    const auto sep = body.find_first_of(" \t;");
    const std::string opcode = sep == std::string::npos ? body : body.substr(0, sep);
    if (opcode.empty() || !std::isalpha(static_cast<unsigned char>(opcode[0]))) return;

    const auto dot = opcode.find('.');
    const std::string base = dot == std::string::npos ? opcode : opcode.substr(0, dot);
    auto& mix = summary.static_mix;

    if (base == "mma" || base == "wgmma") {
        mix.tensor_mma += 1;
        summary.tensor_mma_flops_sum += parse_mma_flops(opcode);
        return;
    }
    if (base == "ld" || base == "ldu") {
        const std::uint64_t bytes = opcode_access_bytes(opcode);
        if (contains_token(opcode, ".shared")) {
            mix.ld_shared += 1;
            summary.shared_bytes_sum += bytes;
            summary.shared_ops += 1;
        } else if (contains_token(opcode, ".global") ||
                   (!contains_token(opcode, ".param") &&
                    !contains_token(opcode, ".local") &&
                    !contains_token(opcode, ".const"))) {
            mix.ld_global += 1;
            summary.global_bytes_sum += bytes;
            summary.global_ops += 1;
        } else {
            mix.other += 1;
        }
        return;
    }
    if (base == "st") {
        const std::uint64_t bytes = opcode_access_bytes(opcode);
        if (contains_token(opcode, ".shared")) {
            mix.st_shared += 1;
            summary.shared_bytes_sum += bytes;
            summary.shared_ops += 1;
        } else if (contains_token(opcode, ".global") || (!contains_token(opcode, ".param") &&
                                                         !contains_token(opcode, ".local"))) {
            mix.st_global += 1;
            summary.global_bytes_sum += bytes;
            summary.global_ops += 1;
        } else {
            mix.other += 1;
        }
        return;
    }
    if (base == "atom" || base == "red") {
        mix.atomic += 1;
        return;
    }
    if (base == "bar" || base == "barrier" || base == "membar") {
        mix.barrier += 1;
        return;
    }
    if (base == "bra" || base == "brx" || base == "call") {
        mix.branch += 1;
        return;
    }
    if (base == "sin" || base == "cos" || base == "ex2" || base == "lg2" ||
        base == "rcp" || base == "sqrt" || base == "rsqrt" || base == "tanh") {
        mix.sfu += 1;
        return;
    }

    const bool is_arith = (base == "fma" || base == "mad" || base == "add" ||
                           base == "sub" || base == "mul" || base == "div" ||
                           base == "rem" || base == "sad" || base == "dp4a" ||
                           base == "dp2a" || base == "min" || base == "max");
    if (is_arith) {
        if (contains_token(opcode, ".bf16")) {
            mix.bf16 += 1;
        } else if (contains_token(opcode, ".f16")) {
            mix.fp16_hma += 1;
        } else if (contains_token(opcode, ".f64")) {
            mix.fp64 += 1;
        } else if (contains_token(opcode, ".f32")) {
            mix.fp32_fma += 1;
        } else if (contains_token(opcode, ".s32") || contains_token(opcode, ".u32") ||
                   contains_token(opcode, ".s64") || contains_token(opcode, ".u64") ||
                   contains_token(opcode, ".s16") || contains_token(opcode, ".u16")) {
            mix.int32 += 1;
        } else {
            mix.other += 1;
        }
        return;
    }

    mix.other += 1;
}

std::string escape_json(const std::string& input) {
    std::string out;
    out.reserve(input.size() + 8);
    for (unsigned char c : input) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    std::ostringstream hex;
                    hex << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                        << static_cast<unsigned>(c);
                    out += hex.str();
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

double sanitize_finite(double value, double fallback) noexcept {
    return std::isfinite(value) ? value : fallback;
}

std::string serialize_records_json(const std::vector<DynamicKernelRecord>& records) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(6);
    oss << "{\n";
    oss << "  \"schema_version\": \"fakegpu.kernel_dynamic_profile.v1\",\n";
    oss << "  \"source\": \"native_kernel_profiler\",\n";
    oss << "  \"launch_count\": " << records.size() << ",\n";
    oss << "  \"kernels\": [\n";
    for (std::size_t idx = 0; idx < records.size(); ++idx) {
        const auto& r = records[idx];
        const auto& m = r.instruction_mix;
        oss << "    {\n";
        oss << "      \"kernel_name\": \"" << escape_json(r.kernel_name) << "\",\n";
        oss << "      \"grid_dim\": [" << r.grid_dim[0] << ", " << r.grid_dim[1] << ", " << r.grid_dim[2] << "],\n";
        oss << "      \"block_dim\": [" << r.block_dim[0] << ", " << r.block_dim[1] << ", " << r.block_dim[2] << "],\n";
        oss << "      \"shared_mem_bytes\": " << r.shared_mem_bytes << ",\n";
        oss << "      \"registers_per_thread\": " << r.registers_per_thread << ",\n";
        oss << "      \"device_index\": " << r.device_index << ",\n";
        oss << "      \"profile_id\": \"" << escape_json(r.profile_id) << "\",\n";
        oss << "      \"architecture\": \"" << escape_json(r.architecture) << "\",\n";
        oss << "      \"instruction_mix\": {\n";
        oss << "        \"fp32_fma\": " << m.fp32_fma << ",\n";
        oss << "        \"fp16_hma\": " << m.fp16_hma << ",\n";
        oss << "        \"bf16\": " << m.bf16 << ",\n";
        oss << "        \"fp64\": " << m.fp64 << ",\n";
        oss << "        \"tensor_mma\": " << m.tensor_mma << ",\n";
        oss << "        \"int32\": " << m.int32 << ",\n";
        oss << "        \"sfu\": " << m.sfu << ",\n";
        oss << "        \"ld_global\": " << m.ld_global << ",\n";
        oss << "        \"st_global\": " << m.st_global << ",\n";
        oss << "        \"ld_shared\": " << m.ld_shared << ",\n";
        oss << "        \"st_shared\": " << m.st_shared << ",\n";
        oss << "        \"atomic\": " << m.atomic << ",\n";
        oss << "        \"barrier\": " << m.barrier << ",\n";
        oss << "        \"branch\": " << m.branch << ",\n";
        oss << "        \"other\": " << m.other << "\n";
        oss << "      },\n";
        oss << "      \"active_lane_efficiency\": " << sanitize_finite(r.active_lane_efficiency, 1.0) << ",\n";
        oss << "      \"divergence_rate\": " << sanitize_finite(r.divergence_rate, 0.0) << ",\n";
        oss << "      \"global_transactions_per_request\": " << sanitize_finite(r.global_transactions_per_request, 1.0) << ",\n";
        oss << "      \"smem_bank_conflict_factor\": " << sanitize_finite(r.smem_bank_conflict_factor, 1.0) << ",\n";
        oss << "      \"dynamic_warp_instructions\": " << r.dynamic_warp_instructions << ",\n";
        oss << "      \"global_access_bytes_per_thread\": " << r.global_access_bytes_per_thread << ",\n";
        oss << "      \"shared_access_bytes_per_thread\": " << r.shared_access_bytes_per_thread << ",\n";
        oss << "      \"tensor_mma_flops_per_warp_issue\": " << r.tensor_mma_flops_per_warp_issue << "\n";
        oss << "    }" << (idx + 1 < records.size() ? "," : "") << "\n";
    }
    oss << "  ]\n";
    oss << "}\n";
    return oss.str();
}

} // namespace

std::unordered_map<std::string, PtxEntryStaticSummary> parse_ptx_entry_summaries(
    const std::string& ptx_source) {
    std::unordered_map<std::string, PtxEntryStaticSummary> summaries;
    const std::string cleaned = strip_ptx_comments(ptx_source);
    const std::size_t n = cleaned.size();
    std::size_t pos = 0;

    while (pos < n) {
        const auto entry_pos = cleaned.find(".entry", pos);
        if (entry_pos == std::string::npos) break;
        // Ensure .entry is a standalone directive token.
        if (entry_pos > 0 && is_ident_char(cleaned[entry_pos - 1])) {
            pos = entry_pos + 6;
            continue;
        }
        std::size_t cursor = entry_pos + 6;
        if (cursor < n && is_ident_char(cleaned[cursor])) {
            pos = cursor;
            continue;
        }
        while (cursor < n && std::isspace(static_cast<unsigned char>(cleaned[cursor]))) {
            ++cursor;
        }
        const std::size_t name_start = cursor;
        while (cursor < n && is_ident_char(cleaned[cursor])) {
            ++cursor;
        }
        if (cursor == name_start) {
            pos = cursor;
            continue;
        }
        const std::string name = cleaned.substr(name_start, cursor - name_start);

        // Advance to opening '{' of entry body (skipping parameter list and directives).
        const auto body_open = cleaned.find('{', cursor);
        if (body_open == std::string::npos) break;

        int depth = 1;
        std::size_t body_pos = body_open + 1;
        while (body_pos < n && depth > 0) {
            if (cleaned[body_pos] == '{') ++depth;
            else if (cleaned[body_pos] == '}') --depth;
            ++body_pos;
        }
        if (depth != 0) break;
        const std::size_t body_close = body_pos - 1;
        const std::string body = cleaned.substr(body_open + 1, body_close - body_open - 1);

        PtxEntryStaticSummary summary;
        summary.name = name;

        std::string pending;
        for (char c : body) {
            if (c == '{' || c == '}') {
                continue;
            }
            if (c == ';') {
                pending.push_back(';');
                classify_ptx_instruction(pending, summary);
                pending.clear();
            } else if (c == '\n' || c == '\r') {
                if (!pending.empty() && pending.back() != ' ') {
                    pending.push_back(' ');
                }
            } else {
                pending.push_back(c);
            }
        }
        if (!trim(pending).empty()) {
            classify_ptx_instruction(pending, summary);
        }

        summaries.emplace(name, std::move(summary));
        pos = body_pos;
    }

    return summaries;
}

DynamicKernelRecord build_dynamic_record(
    const std::string& kernel_name,
    const unsigned grid[3],
    const unsigned block[3],
    std::size_t dynamic_shared_bytes,
    int device_index,
    const std::string& profile_id,
    const std::string& architecture,
    const PtxEntryStaticSummary* summary) {
    DynamicKernelRecord record;
    record.kernel_name = kernel_name;
    record.grid_dim = {grid[0], grid[1], grid[2]};
    record.block_dim = {block[0], block[1], block[2]};
    record.device_index = device_index;
    record.profile_id = profile_id;
    record.architecture = architecture;

    const std::uint64_t total_blocks =
        static_cast<std::uint64_t>(std::max(1u, grid[0])) *
        static_cast<std::uint64_t>(std::max(1u, grid[1])) *
        static_cast<std::uint64_t>(std::max(1u, grid[2]));
    const std::uint64_t threads_per_block =
        static_cast<std::uint64_t>(std::max(1u, block[0])) *
        static_cast<std::uint64_t>(std::max(1u, block[1])) *
        static_cast<std::uint64_t>(std::max(1u, block[2]));
    const std::uint64_t warps_per_block = (threads_per_block + 31ULL) / 32ULL;
    const std::uint64_t total_warps = total_blocks * warps_per_block;

    const double geometry_lane_eff =
        static_cast<double>(threads_per_block) /
        static_cast<double>(warps_per_block * 32ULL);

    record.shared_mem_bytes = dynamic_shared_bytes;

    if (summary) {
        record.registers_per_thread = summary->registers_per_thread;
        record.shared_mem_bytes += summary->static_shared_mem_bytes;

        const auto& s = summary->static_mix;
        auto& d = record.instruction_mix;
        d.fp32_fma = s.fp32_fma * total_warps;
        d.fp16_hma = s.fp16_hma * total_warps;
        d.bf16 = s.bf16 * total_warps;
        d.fp64 = s.fp64 * total_warps;
        d.tensor_mma = s.tensor_mma * total_warps;
        d.int32 = s.int32 * total_warps;
        d.sfu = s.sfu * total_warps;
        d.ld_global = s.ld_global * total_warps;
        d.st_global = s.st_global * total_warps;
        d.ld_shared = s.ld_shared * total_warps;
        d.st_shared = s.st_shared * total_warps;
        d.atomic = s.atomic * total_warps;
        d.barrier = s.barrier * total_warps;
        d.branch = s.branch * total_warps;
        d.other = s.other * total_warps;

        record.dynamic_warp_instructions = d.total();

        if (summary->global_ops > 0) {
            record.global_access_bytes_per_thread =
                std::max<std::uint64_t>(1, summary->global_bytes_sum / summary->global_ops);
        }
        if (summary->shared_ops > 0) {
            record.shared_access_bytes_per_thread =
                std::max<std::uint64_t>(1, summary->shared_bytes_sum / summary->shared_ops);
        }
        if (s.tensor_mma > 0 && summary->tensor_mma_flops_sum > 0) {
            record.tensor_mma_flops_per_warp_issue =
                summary->tensor_mma_flops_sum / s.tensor_mma;
        }

        const std::uint64_t static_total = s.total();
        double branch_div = 0.0;
        if (static_total > 0) {
            const double branch_or_pred =
                static_cast<double>(s.branch + summary->predicated_instructions) /
                static_cast<double>(static_total);
            branch_div = std::min(0.5, branch_or_pred * 0.25);
        }
        const double raw_eff = geometry_lane_eff * (1.0 - branch_div);
        record.active_lane_efficiency = std::clamp(raw_eff, 1.0 / 32.0, 1.0);
        record.divergence_rate = std::clamp(1.0 - record.active_lane_efficiency, 0.0, 0.96875);
    } else {
        record.active_lane_efficiency = std::clamp(geometry_lane_eff, 1.0 / 32.0, 1.0);
        record.divergence_rate = std::clamp(1.0 - record.active_lane_efficiency, 0.0, 0.96875);
        record.dynamic_warp_instructions = total_warps;
    }

    return record;
}

int KernelProfiler::init_enabled_state() noexcept {
    const int initial = parse_env_truthy(std::getenv("FAKEGPU_KERNEL_PROFILE")) ? 1 : 0;
    int expected = -1;
    g_profile_enabled.compare_exchange_strong(expected, initial, std::memory_order_relaxed);
    return g_profile_enabled.load(std::memory_order_relaxed);
}

bool KernelProfiler::enabled() noexcept {
    int state = g_profile_enabled.load(std::memory_order_relaxed);
    if (state == -1) {
        state = init_enabled_state();
    }
    return state != 0;
}

void KernelProfiler::set_enabled_for_testing(bool value) noexcept {
    g_profile_enabled.store(value ? 1 : 0, std::memory_order_relaxed);
}

KernelProfiler& KernelProfiler::instance() {
    static KernelProfiler profiler;
    return profiler;
}

KernelProfiler::KernelProfiler() {
    if (const char* path = std::getenv("FAKEGPU_KERNEL_PROFILE_PATH")) {
        if (path[0] != '\0') {
            default_output_path_ = path;
        }
    }
}

KernelProfiler::~KernelProfiler() {
    if (!enabled()) return;
    std::string path = default_output_path_;
    if (path.empty()) {
        if (const char* env_path = std::getenv("FAKEGPU_KERNEL_PROFILE_PATH")) {
            if (env_path[0] != '\0') path = env_path;
        }
    }
    if (!path.empty()) {
        std::vector<DynamicKernelRecord> copy;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (records_.empty()) return;
            copy = records_;
        }
        std::ofstream out(path, std::ios::out | std::ios::trunc);
        if (out.is_open()) {
            out << serialize_records_json(copy);
            out.flush();
        }
    }
}

void KernelProfiler::record_launch(DynamicKernelRecord record) {
    std::lock_guard<std::mutex> lock(mutex_);
    records_.push_back(std::move(record));
}

std::vector<DynamicKernelRecord> KernelProfiler::snapshot() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return records_;
}

void KernelProfiler::clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    records_.clear();
}

std::string KernelProfiler::to_json() const {
    std::vector<DynamicKernelRecord> copy;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        copy = records_;
    }
    return serialize_records_json(copy);
}

bool KernelProfiler::flush_to_file(const std::string& path) const {
    if (path.empty()) return false;
    std::ofstream out(path, std::ios::out | std::ios::trunc);
    if (!out.is_open()) return false;
    out << to_json();
    out.flush();
    return out.good();
}

} // namespace fake_gpu::kernel
