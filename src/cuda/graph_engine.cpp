#include "graph_engine.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <queue>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace fake_gpu::cuda::graph {
namespace {

struct KernelPayload {
    const void* func = nullptr;
    dim3 grid_dim{1, 1, 1};
    dim3 block_dim{1, 1, 1};
    unsigned int shared_mem_bytes = 0;
    // Deep-copied argument values when parameter sizes are known, plus pointer fallback.
    bool owned_args = false;
    std::vector<std::vector<unsigned char>> arg_storage;
    std::vector<void*> raw_args;
};

struct MemcpyPayload {
    bool is_1d = false;
    void* dst_1d = nullptr;
    const void* src_1d = nullptr;
    size_t count_1d = 0;
    cudaMemcpyKind kind_1d = cudaMemcpyDefault;
    cudaMemcpy3DParms parms_3d{};
};

struct Graph;

struct GraphNode {
    cudaGraphNodeType type = cudaGraphNodeTypeEmpty;
    Graph* owner = nullptr;
    std::vector<GraphNode*> dependencies;
    std::vector<GraphNode*> dependents;

    KernelPayload kernel;
    MemcpyPayload memcpy;
    cudaMemsetParams memset{};
    cudaHostNodeParams host{};
    cudaEvent_t event = nullptr;
    std::shared_ptr<Graph> child_graph;
};

struct Graph {
    std::vector<std::unique_ptr<GraphNode>> nodes;
    std::unordered_map<GraphNode*, GraphNode*> clone_map;
};

struct ExecNode {
    GraphNode* source_node = nullptr;
    cudaGraphNodeType type = cudaGraphNodeTypeEmpty;
    KernelPayload kernel;
    MemcpyPayload memcpy;
    cudaMemsetParams memset{};
    cudaHostNodeParams host{};
    cudaEvent_t event = nullptr;
    std::vector<ExecNode> child_nodes;
};

struct GraphExec {
    std::vector<ExecNode> schedule;
};

struct StreamCapture {
    bool active = false;
    unsigned long long id = 0;
    int mode = 0;
    Graph* graph = nullptr;
    std::vector<cudaGraphNode_t> frontier;
};

std::mutex g_graph_mutex;
std::unordered_map<cudaGraph_t, std::shared_ptr<Graph>> g_live_graphs;
std::unordered_set<GraphNode*> g_live_nodes;
std::unordered_map<cudaGraphExec_t, std::unique_ptr<GraphExec>> g_live_execs;
std::unordered_map<cudaStream_t, StreamCapture> g_stream_captures;
std::atomic<unsigned long long> g_next_capture_id{1};

cudaGraph_t to_handle(Graph* g) {
    return reinterpret_cast<cudaGraph_t>(g);
}

cudaGraphNode_t to_handle(GraphNode* n) {
    return reinterpret_cast<cudaGraphNode_t>(n);
}

cudaGraphExec_t to_handle(GraphExec* e) {
    return reinterpret_cast<cudaGraphExec_t>(e);
}

Graph* lookup_graph_locked(cudaGraph_t handle) {
    auto it = g_live_graphs.find(handle);
    return it == g_live_graphs.end() ? nullptr : it->second.get();
}

GraphNode* lookup_node_locked(cudaGraphNode_t handle) {
    auto* node = reinterpret_cast<GraphNode*>(handle);
    return g_live_nodes.count(node) ? node : nullptr;
}

KernelPayload copy_kernel_payload(
    const void* func,
    dim3 grid_dim,
    dim3 block_dim,
    unsigned int shared_mem_bytes,
    void** args,
    const LaunchCallbacks& callbacks) {
    KernelPayload payload;
    payload.func = func;
    payload.grid_dim = grid_dim;
    payload.block_dim = block_dim;
    payload.shared_mem_bytes = shared_mem_bytes;
    if (!args) {
        return payload;
    }
    std::vector<std::size_t> sizes;
    if (callbacks.kernel_param_sizes && callbacks.kernel_param_sizes(func, sizes)) {
        payload.owned_args = true;
        payload.arg_storage.resize(sizes.size());
        for (size_t i = 0; i < sizes.size(); ++i) {
            payload.arg_storage[i].resize(sizes[i]);
            if (args[i] && sizes[i] > 0) {
                std::memcpy(payload.arg_storage[i].data(), args[i], sizes[i]);
            }
        }
    } else {
        // Fallback: retain pointer array until execution if parameter layout is unknown.
        payload.owned_args = false;
        // We cannot know the length of an arbitrary C array safely; keep raw pointer
        // only when caller invokes through kernelParams with known layout.
        payload.raw_args.push_back(reinterpret_cast<void*>(args));
    }
    return payload;
}

std::shared_ptr<Graph> clone_graph_locked(const Graph& src) {
    auto dst = std::make_shared<Graph>();
    std::unordered_map<const GraphNode*, GraphNode*> node_map;
    dst->nodes.reserve(src.nodes.size());
    for (const auto& orig : src.nodes) {
        auto copy = std::make_unique<GraphNode>();
        copy->type = orig->type;
        copy->owner = dst.get();
        copy->kernel = orig->kernel;
        copy->memcpy = orig->memcpy;
        copy->memset = orig->memset;
        copy->host = orig->host;
        copy->event = orig->event;
        if (orig->child_graph) {
            copy->child_graph = clone_graph_locked(*orig->child_graph);
        }
        GraphNode* raw = copy.get();
        node_map[orig.get()] = raw;
        dst->clone_map[orig.get()] = raw;
        g_live_nodes.insert(raw);
        dst->nodes.push_back(std::move(copy));
    }
    for (const auto& orig : src.nodes) {
        GraphNode* cloned = node_map[orig.get()];
        for (GraphNode* dep : orig->dependencies) {
            auto it = node_map.find(dep);
            if (it != node_map.end()) {
                cloned->dependencies.push_back(it->second);
            }
        }
        for (GraphNode* dep_on : orig->dependents) {
            auto it = node_map.find(dep_on);
            if (it != node_map.end()) {
                cloned->dependents.push_back(it->second);
            }
        }
    }
    return dst;
}

bool add_edge_locked(Graph* graph, GraphNode* from, GraphNode* to) {
    if (!from || !to || from->owner != graph || to->owner != graph || from == to) {
        return false;
    }
    if (std::find(to->dependencies.begin(), to->dependencies.end(), from) == to->dependencies.end()) {
        to->dependencies.push_back(from);
    }
    if (std::find(from->dependents.begin(), from->dependents.end(), to) == from->dependents.end()) {
        from->dependents.push_back(to);
    }
    return true;
}

bool attach_dependencies_locked(
    Graph* graph,
    GraphNode* node,
    const cudaGraphNode_t* deps,
    size_t num_deps) {
    if (num_deps > 0 && !deps) {
        return false;
    }
    for (size_t i = 0; i < num_deps; ++i) {
        GraphNode* dep = lookup_node_locked(deps[i]);
        if (!dep || dep->owner != graph) {
            return false;
        }
    }
    for (size_t i = 0; i < num_deps; ++i) {
        GraphNode* dep = lookup_node_locked(deps[i]);
        add_edge_locked(graph, dep, node);
    }
    return true;
}

bool build_schedule_locked(const Graph& graph, std::vector<ExecNode>& out_schedule) {
    std::unordered_map<const GraphNode*, size_t> indegree;
    indegree.reserve(graph.nodes.size());
    std::queue<const GraphNode*> ready;
    for (const auto& node : graph.nodes) {
        indegree[node.get()] = node->dependencies.size();
        if (node->dependencies.empty()) {
            ready.push(node.get());
        }
    }

    out_schedule.clear();
    out_schedule.reserve(graph.nodes.size());
    while (!ready.empty()) {
        const GraphNode* cur = ready.front();
        ready.pop();

        ExecNode en;
        en.source_node = const_cast<GraphNode*>(cur);
        en.type = cur->type;
        en.kernel = cur->kernel;
        en.memcpy = cur->memcpy;
        en.memset = cur->memset;
        en.host = cur->host;
        en.event = cur->event;
        if (cur->type == cudaGraphNodeTypeGraph && cur->child_graph) {
            if (!build_schedule_locked(*cur->child_graph, en.child_nodes)) {
                return false;
            }
        }
        out_schedule.push_back(std::move(en));

        for (GraphNode* next : cur->dependents) {
            auto it = indegree.find(next);
            if (it != indegree.end() && it->second > 0) {
                it->second -= 1;
                if (it->second == 0) {
                    ready.push(next);
                }
            }
        }
    }
    return out_schedule.size() == graph.nodes.size();
}

cudaError_t execute_memset_params(const cudaMemsetParams& params, const LaunchCallbacks& callbacks) {
    if (!params.dst) return cudaErrorInvalidValue;
    const unsigned int elem = params.elementSize == 0 ? 1u : params.elementSize;
    if (elem != 1u && elem != 2u && elem != 4u) {
        return cudaErrorInvalidValue;
    }
    const size_t height = params.height == 0 ? 1u : params.height;
    const size_t width = params.width;
    if (width == 0 || height == 0) {
        return cudaSuccess;
    }
    if (height == 1 && elem == 1 && callbacks.memset_1d) {
        return callbacks.memset_1d(params.dst, static_cast<int>(params.value & 0xFFu), width);
    }
    const size_t pitch = params.pitch ? params.pitch : width * elem;
    auto* base = static_cast<unsigned char*>(params.dst);
    for (size_t row = 0; row < height; ++row) {
        unsigned char* row_ptr = base + row * pitch;
        if (elem == 1u) {
            std::memset(row_ptr, static_cast<int>(params.value & 0xFFu), width);
        } else if (elem == 2u) {
            auto* p16 = reinterpret_cast<uint16_t*>(row_ptr);
            const uint16_t v16 = static_cast<uint16_t>(params.value & 0xFFFFu);
            std::fill_n(p16, width, v16);
        } else {
            auto* p32 = reinterpret_cast<uint32_t*>(row_ptr);
            const uint32_t v32 = static_cast<uint32_t>(params.value);
            std::fill_n(p32, width, v32);
        }
    }
    return cudaSuccess;
}

cudaError_t execute_schedule(
    const std::vector<ExecNode>& schedule,
    cudaStream_t stream,
    const LaunchCallbacks& callbacks) {
    for (const ExecNode& node : schedule) {
        cudaError_t status = cudaSuccess;
        switch (node.type) {
            case cudaGraphNodeTypeEmpty:
                break;
            case cudaGraphNodeTypeHost:
                if (node.host.fn) {
                    node.host.fn(node.host.userData);
                }
                break;
            case cudaGraphNodeTypeMemcpy:
                if (node.memcpy.is_1d) {
                    status = callbacks.memcpy_1d
                        ? callbacks.memcpy_1d(node.memcpy.dst_1d, node.memcpy.src_1d, node.memcpy.count_1d, node.memcpy.kind_1d)
                        : cudaErrorNotSupported;
                } else {
                    status = callbacks.memcpy_3d
                        ? callbacks.memcpy_3d(&node.memcpy.parms_3d)
                        : cudaErrorNotSupported;
                }
                break;
            case cudaGraphNodeTypeMemset:
                status = execute_memset_params(node.memset, callbacks);
                break;
            case cudaGraphNodeTypeEventRecord:
                status = callbacks.event_record
                    ? callbacks.event_record(node.event, stream)
                    : cudaSuccess;
                break;
            case cudaGraphNodeTypeWaitEvent:
                status = callbacks.stream_wait_event
                    ? callbacks.stream_wait_event(stream, node.event, 0)
                    : cudaSuccess;
                break;
            case cudaGraphNodeTypeGraph:
                status = execute_schedule(node.child_nodes, stream, callbacks);
                break;
            case cudaGraphNodeTypeKernel: {
                if (!callbacks.launch_kernel) {
                    return cudaErrorNotSupported;
                }
                std::vector<void*> arg_ptrs;
                void** args_ptr = nullptr;
                if (node.kernel.owned_args) {
                    arg_ptrs.reserve(node.kernel.arg_storage.size());
                    for (const auto& buf : node.kernel.arg_storage) {
                        arg_ptrs.push_back(const_cast<unsigned char*>(buf.data()));
                    }
                    args_ptr = arg_ptrs.empty() ? nullptr : arg_ptrs.data();
                } else if (!node.kernel.raw_args.empty()) {
                    args_ptr = reinterpret_cast<void**>(node.kernel.raw_args[0]);
                }
                status = callbacks.launch_kernel(
                    node.kernel.func,
                    node.kernel.grid_dim,
                    node.kernel.block_dim,
                    args_ptr,
                    node.kernel.shared_mem_bytes,
                    stream);
                break;
            }
            default:
                return cudaErrorNotSupported;
        }
        if (status != cudaSuccess) {
            return status;
        }
    }
    return cudaSuccess;
}

GraphNode* append_node_locked(
    Graph* graph,
    cudaGraphNodeType type,
    const cudaGraphNode_t* deps,
    size_t num_deps) {
    auto node = std::make_unique<GraphNode>();
    node->type = type;
    node->owner = graph;
    GraphNode* raw = node.get();
    if (!attach_dependencies_locked(graph, raw, deps, num_deps)) {
        return nullptr;
    }
    g_live_nodes.insert(raw);
    graph->nodes.push_back(std::move(node));
    return raw;
}

}  // namespace

cudaError_t create_graph(cudaGraph_t* out_graph, unsigned int /*flags*/) {
    if (!out_graph) return cudaErrorInvalidValue;
    std::lock_guard<std::mutex> lock(g_graph_mutex);
    auto graph = std::make_shared<Graph>();
    cudaGraph_t handle = to_handle(graph.get());
    g_live_graphs.emplace(handle, std::move(graph));
    *out_graph = handle;
    return cudaSuccess;
}

cudaError_t destroy_graph(cudaGraph_t graph) {
    if (!graph) return cudaSuccess;
    std::lock_guard<std::mutex> lock(g_graph_mutex);
    auto it = g_live_graphs.find(graph);
    if (it == g_live_graphs.end()) {
        return cudaErrorInvalidValue;
    }
    for (const auto& node : it->second->nodes) {
        g_live_nodes.erase(node.get());
    }
    g_live_graphs.erase(it);
    return cudaSuccess;
}

cudaError_t add_kernel_node(
    cudaGraphNode_t* out_node,
    cudaGraph_t graph,
    const cudaGraphNode_t* deps,
    size_t num_deps,
    const cudaKernelNodeParams* params,
    const LaunchCallbacks& callbacks) {
    if (!out_node || !graph || !params) return cudaErrorInvalidValue;
    KernelPayload payload = copy_kernel_payload(
        params->func,
        params->gridDim,
        params->blockDim,
        params->sharedMemBytes,
        params->kernelParams,
        callbacks);
    std::lock_guard<std::mutex> lock(g_graph_mutex);
    Graph* g = lookup_graph_locked(graph);
    if (!g) return cudaErrorInvalidValue;
    GraphNode* node = append_node_locked(g, cudaGraphNodeTypeKernel, deps, num_deps);
    if (!node) return cudaErrorInvalidValue;
    node->kernel = std::move(payload);
    *out_node = to_handle(node);
    return cudaSuccess;
}

cudaError_t add_memcpy_node(
    cudaGraphNode_t* out_node,
    cudaGraph_t graph,
    const cudaGraphNode_t* deps,
    size_t num_deps,
    const cudaMemcpy3DParms* params) {
    if (!out_node || !graph || !params) return cudaErrorInvalidValue;
    std::lock_guard<std::mutex> lock(g_graph_mutex);
    Graph* g = lookup_graph_locked(graph);
    if (!g) return cudaErrorInvalidValue;
    GraphNode* node = append_node_locked(g, cudaGraphNodeTypeMemcpy, deps, num_deps);
    if (!node) return cudaErrorInvalidValue;
    node->memcpy.is_1d = false;
    node->memcpy.parms_3d = *params;
    *out_node = to_handle(node);
    return cudaSuccess;
}

cudaError_t add_memcpy_1d_node(
    cudaGraphNode_t* out_node,
    cudaGraph_t graph,
    const cudaGraphNode_t* deps,
    size_t num_deps,
    void* dst,
    const void* src,
    size_t count,
    cudaMemcpyKind kind) {
    if (!out_node || !graph) return cudaErrorInvalidValue;
    std::lock_guard<std::mutex> lock(g_graph_mutex);
    Graph* g = lookup_graph_locked(graph);
    if (!g) return cudaErrorInvalidValue;
    GraphNode* node = append_node_locked(g, cudaGraphNodeTypeMemcpy, deps, num_deps);
    if (!node) return cudaErrorInvalidValue;
    node->memcpy.is_1d = true;
    node->memcpy.dst_1d = dst;
    node->memcpy.src_1d = src;
    node->memcpy.count_1d = count;
    node->memcpy.kind_1d = kind;
    *out_node = to_handle(node);
    return cudaSuccess;
}

cudaError_t add_memset_node(
    cudaGraphNode_t* out_node,
    cudaGraph_t graph,
    const cudaGraphNode_t* deps,
    size_t num_deps,
    const cudaMemsetParams* params) {
    if (!out_node || !graph || !params) return cudaErrorInvalidValue;
    std::lock_guard<std::mutex> lock(g_graph_mutex);
    Graph* g = lookup_graph_locked(graph);
    if (!g) return cudaErrorInvalidValue;
    GraphNode* node = append_node_locked(g, cudaGraphNodeTypeMemset, deps, num_deps);
    if (!node) return cudaErrorInvalidValue;
    node->memset = *params;
    *out_node = to_handle(node);
    return cudaSuccess;
}

cudaError_t add_host_node(
    cudaGraphNode_t* out_node,
    cudaGraph_t graph,
    const cudaGraphNode_t* deps,
    size_t num_deps,
    const cudaHostNodeParams* params) {
    if (!out_node || !graph || !params) return cudaErrorInvalidValue;
    std::lock_guard<std::mutex> lock(g_graph_mutex);
    Graph* g = lookup_graph_locked(graph);
    if (!g) return cudaErrorInvalidValue;
    GraphNode* node = append_node_locked(g, cudaGraphNodeTypeHost, deps, num_deps);
    if (!node) return cudaErrorInvalidValue;
    node->host = *params;
    *out_node = to_handle(node);
    return cudaSuccess;
}

cudaError_t add_child_graph_node(
    cudaGraphNode_t* out_node,
    cudaGraph_t graph,
    const cudaGraphNode_t* deps,
    size_t num_deps,
    cudaGraph_t child_graph) {
    if (!out_node || !graph || !child_graph) return cudaErrorInvalidValue;
    std::lock_guard<std::mutex> lock(g_graph_mutex);
    Graph* g = lookup_graph_locked(graph);
    Graph* child = lookup_graph_locked(child_graph);
    if (!g || !child) return cudaErrorInvalidValue;
    GraphNode* node = append_node_locked(g, cudaGraphNodeTypeGraph, deps, num_deps);
    if (!node) return cudaErrorInvalidValue;
    node->child_graph = clone_graph_locked(*child);
    *out_node = to_handle(node);
    return cudaSuccess;
}

cudaError_t add_empty_node(
    cudaGraphNode_t* out_node,
    cudaGraph_t graph,
    const cudaGraphNode_t* deps,
    size_t num_deps) {
    if (!out_node || !graph) return cudaErrorInvalidValue;
    std::lock_guard<std::mutex> lock(g_graph_mutex);
    Graph* g = lookup_graph_locked(graph);
    if (!g) return cudaErrorInvalidValue;
    GraphNode* node = append_node_locked(g, cudaGraphNodeTypeEmpty, deps, num_deps);
    if (!node) return cudaErrorInvalidValue;
    *out_node = to_handle(node);
    return cudaSuccess;
}

cudaError_t add_event_record_node(
    cudaGraphNode_t* out_node,
    cudaGraph_t graph,
    const cudaGraphNode_t* deps,
    size_t num_deps,
    cudaEvent_t event) {
    if (!out_node || !graph || !event) return cudaErrorInvalidValue;
    std::lock_guard<std::mutex> lock(g_graph_mutex);
    Graph* g = lookup_graph_locked(graph);
    if (!g) return cudaErrorInvalidValue;
    GraphNode* node = append_node_locked(g, cudaGraphNodeTypeEventRecord, deps, num_deps);
    if (!node) return cudaErrorInvalidValue;
    node->event = event;
    *out_node = to_handle(node);
    return cudaSuccess;
}

cudaError_t add_event_wait_node(
    cudaGraphNode_t* out_node,
    cudaGraph_t graph,
    const cudaGraphNode_t* deps,
    size_t num_deps,
    cudaEvent_t event) {
    if (!out_node || !graph || !event) return cudaErrorInvalidValue;
    std::lock_guard<std::mutex> lock(g_graph_mutex);
    Graph* g = lookup_graph_locked(graph);
    if (!g) return cudaErrorInvalidValue;
    GraphNode* node = append_node_locked(g, cudaGraphNodeTypeWaitEvent, deps, num_deps);
    if (!node) return cudaErrorInvalidValue;
    node->event = event;
    *out_node = to_handle(node);
    return cudaSuccess;
}

cudaError_t clone_graph(cudaGraph_t* out_clone, cudaGraph_t original) {
    if (!out_clone || !original) return cudaErrorInvalidValue;
    std::lock_guard<std::mutex> lock(g_graph_mutex);
    Graph* src = lookup_graph_locked(original);
    if (!src) return cudaErrorInvalidValue;
    auto cloned = clone_graph_locked(*src);
    cudaGraph_t handle = to_handle(cloned.get());
    g_live_graphs.emplace(handle, std::move(cloned));
    *out_clone = handle;
    return cudaSuccess;
}

cudaError_t find_node_in_clone(
    cudaGraphNode_t* out_node,
    cudaGraphNode_t original_node,
    cudaGraph_t cloned_graph) {
    if (!out_node || !original_node || !cloned_graph) return cudaErrorInvalidValue;
    std::lock_guard<std::mutex> lock(g_graph_mutex);
    Graph* cloned = lookup_graph_locked(cloned_graph);
    if (!cloned) return cudaErrorInvalidValue;
    auto it = cloned->clone_map.find(reinterpret_cast<GraphNode*>(original_node));
    if (it == cloned->clone_map.end()) return cudaErrorInvalidValue;
    *out_node = to_handle(it->second);
    return cudaSuccess;
}

cudaError_t node_get_type(cudaGraphNode_t node, cudaGraphNodeType* out_type) {
    if (!node || !out_type) return cudaErrorInvalidValue;
    std::lock_guard<std::mutex> lock(g_graph_mutex);
    GraphNode* n = lookup_node_locked(node);
    if (!n) return cudaErrorInvalidValue;
    *out_type = n->type;
    return cudaSuccess;
}

cudaError_t get_nodes(cudaGraph_t graph, cudaGraphNode_t* nodes, size_t* num_nodes) {
    if (!graph || !num_nodes) return cudaErrorInvalidValue;
    std::lock_guard<std::mutex> lock(g_graph_mutex);
    Graph* g = lookup_graph_locked(graph);
    if (!g) return cudaErrorInvalidValue;
    if (!nodes) {
        *num_nodes = g->nodes.size();
        return cudaSuccess;
    }
    const size_t count = std::min(*num_nodes, g->nodes.size());
    for (size_t i = 0; i < count; ++i) {
        nodes[i] = to_handle(g->nodes[i].get());
    }
    *num_nodes = count;
    return cudaSuccess;
}

cudaError_t get_root_nodes(cudaGraph_t graph, cudaGraphNode_t* roots, size_t* num_roots) {
    if (!graph || !num_roots) return cudaErrorInvalidValue;
    std::lock_guard<std::mutex> lock(g_graph_mutex);
    Graph* g = lookup_graph_locked(graph);
    if (!g) return cudaErrorInvalidValue;
    std::vector<cudaGraphNode_t> found;
    for (const auto& node : g->nodes) {
        if (node->dependencies.empty()) {
            found.push_back(to_handle(node.get()));
        }
    }
    if (!roots) {
        *num_roots = found.size();
        return cudaSuccess;
    }
    const size_t count = std::min(*num_roots, found.size());
    for (size_t i = 0; i < count; ++i) {
        roots[i] = found[i];
    }
    *num_roots = count;
    return cudaSuccess;
}

cudaError_t get_edges(
    cudaGraph_t graph,
    cudaGraphNode_t* from,
    cudaGraphNode_t* to,
    size_t* num_edges) {
    if (!graph || !num_edges) return cudaErrorInvalidValue;
    std::lock_guard<std::mutex> lock(g_graph_mutex);
    Graph* g = lookup_graph_locked(graph);
    if (!g) return cudaErrorInvalidValue;
    std::vector<std::pair<cudaGraphNode_t, cudaGraphNode_t>> edges;
    for (const auto& node : g->nodes) {
        for (GraphNode* dep : node->dependents) {
            edges.emplace_back(to_handle(node.get()), to_handle(dep));
        }
    }
    if (!from || !to) {
        *num_edges = edges.size();
        return cudaSuccess;
    }
    const size_t count = std::min(*num_edges, edges.size());
    for (size_t i = 0; i < count; ++i) {
        from[i] = edges[i].first;
        to[i] = edges[i].second;
    }
    *num_edges = count;
    return cudaSuccess;
}

cudaError_t node_get_dependencies(
    cudaGraphNode_t node,
    cudaGraphNode_t* deps,
    size_t* num_deps) {
    if (!node || !num_deps) return cudaErrorInvalidValue;
    std::lock_guard<std::mutex> lock(g_graph_mutex);
    GraphNode* n = lookup_node_locked(node);
    if (!n) return cudaErrorInvalidValue;
    if (!deps) {
        *num_deps = n->dependencies.size();
        return cudaSuccess;
    }
    const size_t count = std::min(*num_deps, n->dependencies.size());
    for (size_t i = 0; i < count; ++i) {
        deps[i] = to_handle(n->dependencies[i]);
    }
    *num_deps = count;
    return cudaSuccess;
}

cudaError_t node_get_dependent_nodes(
    cudaGraphNode_t node,
    cudaGraphNode_t* dependents,
    size_t* num_dependents) {
    if (!node || !num_dependents) return cudaErrorInvalidValue;
    std::lock_guard<std::mutex> lock(g_graph_mutex);
    GraphNode* n = lookup_node_locked(node);
    if (!n) return cudaErrorInvalidValue;
    if (!dependents) {
        *num_dependents = n->dependents.size();
        return cudaSuccess;
    }
    const size_t count = std::min(*num_dependents, n->dependents.size());
    for (size_t i = 0; i < count; ++i) {
        dependents[i] = to_handle(n->dependents[i]);
    }
    *num_dependents = count;
    return cudaSuccess;
}

cudaError_t add_dependencies(
    cudaGraph_t graph,
    const cudaGraphNode_t* from,
    const cudaGraphNode_t* to,
    size_t count) {
    if (!graph || (count > 0 && (!from || !to))) return cudaErrorInvalidValue;
    std::lock_guard<std::mutex> lock(g_graph_mutex);
    Graph* g = lookup_graph_locked(graph);
    if (!g) return cudaErrorInvalidValue;
    for (size_t i = 0; i < count; ++i) {
        if (!add_edge_locked(g, lookup_node_locked(from[i]), lookup_node_locked(to[i]))) {
            return cudaErrorInvalidValue;
        }
    }
    return cudaSuccess;
}

cudaError_t remove_dependencies(
    cudaGraph_t graph,
    const cudaGraphNode_t* from,
    const cudaGraphNode_t* to,
    size_t count) {
    if (!graph || (count > 0 && (!from || !to))) return cudaErrorInvalidValue;
    std::lock_guard<std::mutex> lock(g_graph_mutex);
    Graph* g = lookup_graph_locked(graph);
    if (!g) return cudaErrorInvalidValue;
    for (size_t i = 0; i < count; ++i) {
        GraphNode* src = lookup_node_locked(from[i]);
        GraphNode* dst = lookup_node_locked(to[i]);
        if (!src || !dst || src->owner != g || dst->owner != g) {
            return cudaErrorInvalidValue;
        }
        dst->dependencies.erase(
            std::remove(dst->dependencies.begin(), dst->dependencies.end(), src),
            dst->dependencies.end());
        src->dependents.erase(
            std::remove(src->dependents.begin(), src->dependents.end(), dst),
            src->dependents.end());
    }
    return cudaSuccess;
}

cudaError_t instantiate_graph(
    cudaGraphExec_t* out_exec,
    cudaGraph_t graph,
    unsigned long long /*flags*/) {
    if (!out_exec || !graph) return cudaErrorInvalidValue;
    std::lock_guard<std::mutex> lock(g_graph_mutex);
    Graph* g = lookup_graph_locked(graph);
    if (!g) return cudaErrorInvalidValue;
    auto exec = std::make_unique<GraphExec>();
    if (!build_schedule_locked(*g, exec->schedule)) {
        return cudaErrorInvalidValue;  // Cycle detected
    }
    cudaGraphExec_t handle = to_handle(exec.get());
    g_live_execs.emplace(handle, std::move(exec));
    *out_exec = handle;
    return cudaSuccess;
}

cudaError_t destroy_exec(cudaGraphExec_t exec) {
    if (!exec) return cudaSuccess;
    std::lock_guard<std::mutex> lock(g_graph_mutex);
    auto it = g_live_execs.find(exec);
    if (it == g_live_execs.end()) {
        return cudaErrorInvalidValue;
    }
    g_live_execs.erase(it);
    return cudaSuccess;
}

cudaError_t exec_kernel_node_set_params(
    cudaGraphExec_t exec,
    cudaGraphNode_t node,
    const cudaKernelNodeParams* params,
    const LaunchCallbacks& callbacks) {
    if (!exec || !node || !params) return cudaErrorInvalidValue;
    KernelPayload payload = copy_kernel_payload(
        params->func,
        params->gridDim,
        params->blockDim,
        params->sharedMemBytes,
        params->kernelParams,
        callbacks);
    std::lock_guard<std::mutex> lock(g_graph_mutex);
    auto it = g_live_execs.find(exec);
    if (it == g_live_execs.end()) return cudaErrorInvalidValue;
    GraphNode* target = reinterpret_cast<GraphNode*>(node);
    for (ExecNode& en : it->second->schedule) {
        if (en.source_node == target && en.type == cudaGraphNodeTypeKernel) {
            en.kernel = std::move(payload);
            return cudaSuccess;
        }
    }
    return cudaErrorInvalidValue;
}

cudaError_t launch_exec(
    cudaGraphExec_t exec,
    cudaStream_t stream,
    const LaunchCallbacks& callbacks) {
    if (!exec) return cudaErrorInvalidValue;
    std::vector<ExecNode> schedule_copy;
    {
        std::lock_guard<std::mutex> lock(g_graph_mutex);
        auto it = g_live_execs.find(exec);
        if (it == g_live_execs.end()) {
            return cudaErrorInvalidValue;
        }
        schedule_copy = it->second->schedule;
    }
    return execute_schedule(schedule_copy, stream, callbacks);
}

bool stream_is_capturing(cudaStream_t stream) {
    std::lock_guard<std::mutex> lock(g_graph_mutex);
    auto it = g_stream_captures.find(stream);
    return it != g_stream_captures.end() && it->second.active;
}

CaptureInfo stream_capture_info(cudaStream_t stream) {
    std::lock_guard<std::mutex> lock(g_graph_mutex);
    auto it = g_stream_captures.find(stream);
    if (it == g_stream_captures.end() || !it->second.active) {
        return {};
    }
    CaptureInfo info;
    info.active = true;
    info.id = it->second.id;
    info.mode = it->second.mode;
    info.graph = to_handle(it->second.graph);
    info.dependencies = it->second.frontier.empty() ? nullptr : it->second.frontier.data();
    info.num_dependencies = it->second.frontier.size();
    return info;
}

cudaError_t stream_begin_capture(cudaStream_t stream, int mode) {
    std::lock_guard<std::mutex> lock(g_graph_mutex);
    StreamCapture& cap = g_stream_captures[stream];
    if (cap.active) {
        return cudaErrorInvalidValue;
    }
    auto graph = std::make_shared<Graph>();
    Graph* raw = graph.get();
    g_live_graphs.emplace(to_handle(raw), std::move(graph));
    cap.active = true;
    cap.id = g_next_capture_id.fetch_add(1);
    cap.mode = mode;
    cap.graph = raw;
    cap.frontier.clear();
    return cudaSuccess;
}

cudaError_t stream_end_capture(
    cudaStream_t stream,
    cudaGraph_t* out_graph,
    unsigned long long* out_id) {
    if (!out_graph) return cudaErrorInvalidValue;
    std::lock_guard<std::mutex> lock(g_graph_mutex);
    auto it = g_stream_captures.find(stream);
    if (it == g_stream_captures.end() || !it->second.active || !it->second.graph) {
        return cudaErrorInvalidValue;
    }
    if (out_id) *out_id = it->second.id;
    *out_graph = to_handle(it->second.graph);
    it->second.active = false;
    it->second.id = 0;
    it->second.graph = nullptr;
    it->second.frontier.clear();
    return cudaSuccess;
}

void stream_clear_capture(cudaStream_t stream) {
    std::lock_guard<std::mutex> lock(g_graph_mutex);
    auto it = g_stream_captures.find(stream);
    if (it != g_stream_captures.end()) {
        if (it->second.active && it->second.graph) {
            cudaGraph_t handle = to_handle(it->second.graph);
            auto git = g_live_graphs.find(handle);
            if (git != g_live_graphs.end()) {
                for (const auto& node : git->second->nodes) {
                    g_live_nodes.erase(node.get());
                }
                g_live_graphs.erase(git);
            }
        }
        g_stream_captures.erase(it);
    }
}

cudaError_t stream_update_capture_dependencies(
    cudaStream_t stream,
    const cudaGraphNode_t* deps,
    size_t num_deps,
    unsigned int flags) {
    if (num_deps > 0 && !deps) return cudaErrorInvalidValue;
    std::lock_guard<std::mutex> lock(g_graph_mutex);
    auto it = g_stream_captures.find(stream);
    if (it == g_stream_captures.end() || !it->second.active || !it->second.graph) {
        return cudaErrorInvalidValue;
    }
    Graph* g = it->second.graph;
    for (size_t i = 0; i < num_deps; ++i) {
        GraphNode* n = lookup_node_locked(deps[i]);
        if (!n || n->owner != g) {
            return cudaErrorInvalidValue;
        }
    }
    // cudaStreamSetCaptureDependencies = 1, cudaStreamAddCaptureDependencies = 0
    if (flags == 1u) {
        it->second.frontier.assign(deps, deps + num_deps);
    } else {
        for (size_t i = 0; i < num_deps; ++i) {
            if (std::find(it->second.frontier.begin(), it->second.frontier.end(), deps[i]) ==
                it->second.frontier.end()) {
                it->second.frontier.push_back(deps[i]);
            }
        }
    }
    return cudaSuccess;
}

cudaError_t capture_kernel(
    cudaStream_t stream,
    const void* func,
    dim3 grid_dim,
    dim3 block_dim,
    void** args,
    size_t shared_mem,
    const LaunchCallbacks& callbacks) {
    KernelPayload payload = copy_kernel_payload(
        func, grid_dim, block_dim, static_cast<unsigned int>(shared_mem), args, callbacks);
    std::lock_guard<std::mutex> lock(g_graph_mutex);
    auto it = g_stream_captures.find(stream);
    if (it == g_stream_captures.end() || !it->second.active || !it->second.graph) {
        return cudaErrorInvalidValue;
    }
    GraphNode* node = append_node_locked(
        it->second.graph,
        cudaGraphNodeTypeKernel,
        it->second.frontier.data(),
        it->second.frontier.size());
    if (!node) return cudaErrorInvalidValue;
    node->kernel = std::move(payload);
    it->second.frontier = {to_handle(node)};
    return cudaSuccess;
}

cudaError_t capture_memcpy_1d(
    cudaStream_t stream,
    void* dst,
    const void* src,
    size_t count,
    cudaMemcpyKind kind) {
    std::lock_guard<std::mutex> lock(g_graph_mutex);
    auto it = g_stream_captures.find(stream);
    if (it == g_stream_captures.end() || !it->second.active || !it->second.graph) {
        return cudaErrorInvalidValue;
    }
    GraphNode* node = append_node_locked(
        it->second.graph,
        cudaGraphNodeTypeMemcpy,
        it->second.frontier.data(),
        it->second.frontier.size());
    if (!node) return cudaErrorInvalidValue;
    node->memcpy.is_1d = true;
    node->memcpy.dst_1d = dst;
    node->memcpy.src_1d = src;
    node->memcpy.count_1d = count;
    node->memcpy.kind_1d = kind;
    it->second.frontier = {to_handle(node)};
    return cudaSuccess;
}

cudaError_t capture_memcpy_3d(cudaStream_t stream, const cudaMemcpy3DParms* parms) {
    if (!parms) return cudaErrorInvalidValue;
    std::lock_guard<std::mutex> lock(g_graph_mutex);
    auto it = g_stream_captures.find(stream);
    if (it == g_stream_captures.end() || !it->second.active || !it->second.graph) {
        return cudaErrorInvalidValue;
    }
    GraphNode* node = append_node_locked(
        it->second.graph,
        cudaGraphNodeTypeMemcpy,
        it->second.frontier.data(),
        it->second.frontier.size());
    if (!node) return cudaErrorInvalidValue;
    node->memcpy.is_1d = false;
    node->memcpy.parms_3d = *parms;
    it->second.frontier = {to_handle(node)};
    return cudaSuccess;
}

cudaError_t capture_memset_1d(cudaStream_t stream, void* dst, int value, size_t count) {
    std::lock_guard<std::mutex> lock(g_graph_mutex);
    auto it = g_stream_captures.find(stream);
    if (it == g_stream_captures.end() || !it->second.active || !it->second.graph) {
        return cudaErrorInvalidValue;
    }
    GraphNode* node = append_node_locked(
        it->second.graph,
        cudaGraphNodeTypeMemset,
        it->second.frontier.data(),
        it->second.frontier.size());
    if (!node) return cudaErrorInvalidValue;
    node->memset.dst = dst;
    node->memset.pitch = count;
    node->memset.value = static_cast<unsigned int>(value & 0xFF);
    node->memset.elementSize = 1;
    node->memset.width = count;
    node->memset.height = 1;
    it->second.frontier = {to_handle(node)};
    return cudaSuccess;
}

cudaError_t capture_host(cudaStream_t stream, cudaHostFn_t fn, void* user_data) {
    std::lock_guard<std::mutex> lock(g_graph_mutex);
    auto it = g_stream_captures.find(stream);
    if (it == g_stream_captures.end() || !it->second.active || !it->second.graph) {
        return cudaErrorInvalidValue;
    }
    GraphNode* node = append_node_locked(
        it->second.graph,
        cudaGraphNodeTypeHost,
        it->second.frontier.data(),
        it->second.frontier.size());
    if (!node) return cudaErrorInvalidValue;
    node->host.fn = fn;
    node->host.userData = user_data;
    it->second.frontier = {to_handle(node)};
    return cudaSuccess;
}

cudaError_t capture_event_record(cudaStream_t stream, cudaEvent_t event) {
    std::lock_guard<std::mutex> lock(g_graph_mutex);
    auto it = g_stream_captures.find(stream);
    if (it == g_stream_captures.end() || !it->second.active || !it->second.graph) {
        return cudaErrorInvalidValue;
    }
    GraphNode* node = append_node_locked(
        it->second.graph,
        cudaGraphNodeTypeEventRecord,
        it->second.frontier.data(),
        it->second.frontier.size());
    if (!node) return cudaErrorInvalidValue;
    node->event = event;
    it->second.frontier = {to_handle(node)};
    return cudaSuccess;
}

cudaError_t capture_event_wait(cudaStream_t stream, cudaEvent_t event) {
    std::lock_guard<std::mutex> lock(g_graph_mutex);
    auto it = g_stream_captures.find(stream);
    if (it == g_stream_captures.end() || !it->second.active || !it->second.graph) {
        return cudaErrorInvalidValue;
    }
    GraphNode* node = append_node_locked(
        it->second.graph,
        cudaGraphNodeTypeWaitEvent,
        it->second.frontier.data(),
        it->second.frontier.size());
    if (!node) return cudaErrorInvalidValue;
    node->event = event;
    it->second.frontier = {to_handle(node)};
    return cudaSuccess;
}

}  // namespace fake_gpu::cuda::graph
