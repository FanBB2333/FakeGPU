#pragma once

#include "cudart_defs.hpp"

#include <cstddef>
#include <functional>
#include <vector>

namespace fake_gpu::cuda::graph {

struct LaunchCallbacks {
    std::function<cudaError_t(const void* func, dim3 gridDim, dim3 blockDim,
                              void** args, size_t sharedMem, cudaStream_t stream)>
        launch_kernel;
    std::function<bool(const void* func, std::vector<std::size_t>& sizes)>
        kernel_param_sizes;
    std::function<cudaError_t(void* dst, const void* src, size_t count, cudaMemcpyKind kind)>
        memcpy_1d;
    std::function<cudaError_t(const cudaMemcpy3DParms* parms)>
        memcpy_3d;
    std::function<cudaError_t(void* dst, int value, size_t count)>
        memset_1d;
    std::function<cudaError_t(cudaEvent_t event, cudaStream_t stream)>
        event_record;
    std::function<cudaError_t(cudaStream_t stream, cudaEvent_t event, unsigned int flags)>
        stream_wait_event;
};

struct CaptureInfo {
    bool active = false;
    unsigned long long id = 0;
    int mode = 0;
    cudaGraph_t graph = nullptr;
    const cudaGraphNode_t* dependencies = nullptr;
    size_t num_dependencies = 0;
};

// Graph construction & query
cudaError_t create_graph(cudaGraph_t* out_graph, unsigned int flags);
cudaError_t destroy_graph(cudaGraph_t graph);

cudaError_t add_kernel_node(
    cudaGraphNode_t* out_node,
    cudaGraph_t graph,
    const cudaGraphNode_t* deps,
    size_t num_deps,
    const cudaKernelNodeParams* params,
    const LaunchCallbacks& callbacks);
cudaError_t add_memcpy_node(
    cudaGraphNode_t* out_node,
    cudaGraph_t graph,
    const cudaGraphNode_t* deps,
    size_t num_deps,
    const cudaMemcpy3DParms* params);
cudaError_t add_memcpy_1d_node(
    cudaGraphNode_t* out_node,
    cudaGraph_t graph,
    const cudaGraphNode_t* deps,
    size_t num_deps,
    void* dst,
    const void* src,
    size_t count,
    cudaMemcpyKind kind);
cudaError_t add_memset_node(
    cudaGraphNode_t* out_node,
    cudaGraph_t graph,
    const cudaGraphNode_t* deps,
    size_t num_deps,
    const cudaMemsetParams* params);
cudaError_t add_host_node(
    cudaGraphNode_t* out_node,
    cudaGraph_t graph,
    const cudaGraphNode_t* deps,
    size_t num_deps,
    const cudaHostNodeParams* params);
cudaError_t add_child_graph_node(
    cudaGraphNode_t* out_node,
    cudaGraph_t graph,
    const cudaGraphNode_t* deps,
    size_t num_deps,
    cudaGraph_t child_graph);
cudaError_t add_empty_node(
    cudaGraphNode_t* out_node,
    cudaGraph_t graph,
    const cudaGraphNode_t* deps,
    size_t num_deps);
cudaError_t add_event_record_node(
    cudaGraphNode_t* out_node,
    cudaGraph_t graph,
    const cudaGraphNode_t* deps,
    size_t num_deps,
    cudaEvent_t event);
cudaError_t add_event_wait_node(
    cudaGraphNode_t* out_node,
    cudaGraph_t graph,
    const cudaGraphNode_t* deps,
    size_t num_deps,
    cudaEvent_t event);

cudaError_t clone_graph(cudaGraph_t* out_clone, cudaGraph_t original);
cudaError_t find_node_in_clone(cudaGraphNode_t* out_node, cudaGraphNode_t original_node, cudaGraph_t cloned_graph);
cudaError_t node_get_type(cudaGraphNode_t node, cudaGraphNodeType* out_type);
cudaError_t get_nodes(cudaGraph_t graph, cudaGraphNode_t* nodes, size_t* num_nodes);
cudaError_t get_root_nodes(cudaGraph_t graph, cudaGraphNode_t* roots, size_t* num_roots);
cudaError_t get_edges(cudaGraph_t graph, cudaGraphNode_t* from, cudaGraphNode_t* to, size_t* num_edges);
cudaError_t node_get_dependencies(cudaGraphNode_t node, cudaGraphNode_t* deps, size_t* num_deps);
cudaError_t node_get_dependent_nodes(cudaGraphNode_t node, cudaGraphNode_t* dependents, size_t* num_dependents);
cudaError_t add_dependencies(cudaGraph_t graph, const cudaGraphNode_t* from, const cudaGraphNode_t* to, size_t count);
cudaError_t remove_dependencies(cudaGraph_t graph, const cudaGraphNode_t* from, const cudaGraphNode_t* to, size_t count);

// Instantiation, update & execution
cudaError_t instantiate_graph(cudaGraphExec_t* out_exec, cudaGraph_t graph, unsigned long long flags);
cudaError_t destroy_exec(cudaGraphExec_t exec);
cudaError_t exec_kernel_node_set_params(
    cudaGraphExec_t exec,
    cudaGraphNode_t node,
    const cudaKernelNodeParams* params,
    const LaunchCallbacks& callbacks);
cudaError_t launch_exec(cudaGraphExec_t exec, cudaStream_t stream, const LaunchCallbacks& callbacks);

// Stream capture
bool stream_is_capturing(cudaStream_t stream);
CaptureInfo stream_capture_info(cudaStream_t stream);
cudaError_t stream_begin_capture(cudaStream_t stream, int mode);
cudaError_t stream_end_capture(cudaStream_t stream, cudaGraph_t* out_graph, unsigned long long* out_id);
void stream_clear_capture(cudaStream_t stream);
cudaError_t stream_update_capture_dependencies(
    cudaStream_t stream,
    const cudaGraphNode_t* deps,
    size_t num_deps,
    unsigned int flags);

cudaError_t capture_kernel(
    cudaStream_t stream,
    const void* func,
    dim3 grid_dim,
    dim3 block_dim,
    void** args,
    size_t shared_mem,
    const LaunchCallbacks& callbacks);
cudaError_t capture_memcpy_1d(cudaStream_t stream, void* dst, const void* src, size_t count, cudaMemcpyKind kind);
cudaError_t capture_memcpy_3d(cudaStream_t stream, const cudaMemcpy3DParms* parms);
cudaError_t capture_memset_1d(cudaStream_t stream, void* dst, int value, size_t count);
cudaError_t capture_host(cudaStream_t stream, cudaHostFn_t fn, void* user_data);
cudaError_t capture_event_record(cudaStream_t stream, cudaEvent_t event);
cudaError_t capture_event_wait(cudaStream_t stream, cudaEvent_t event);

}  // namespace fake_gpu::cuda::graph
