<a id="readme-top"></a>

<div align="center">

# FakeGPU

**无需生产级 GPU 集群，即可验证面向 CUDA 的应用、估算 GPU 显存并模拟分布式 GPU 工作流。**

[![测试][test-shield]][test-url]
[![版本][release-shield]][release-url]
[![Python][python-shield]][python-url]
[![许可证][license-shield]][license-url]

[English](README.md) · [简体中文](README.zh-CN.md) · [繁體中文](README.zh-TW.md)

[报告问题](https://github.com/FanBB2333/FakeGPU/issues/new?labels=bug) ·
[提出功能建议](https://github.com/FanBB2333/FakeGPU/issues/new?labels=enhancement)

</div>

> [!IMPORTANT]
> FakeGPU 用于开发、兼容性测试和容量规划，不能让任意 CUDA kernel 获得与真实
> GPU 相同的数值结果或性能。Passthrough、hybrid 和校准流程仍需要真实的
> CUDA 环境。

## 目录

1. [项目介绍](#项目介绍)
   - [FakeGPU 能回答哪些问题](#fakegpu-能回答哪些问题)
   - [典型使用场景](#use-cases)
   - [真实 GPU 显存估算验证](#memory-estimation-evidence)
   - [研究场景可靠性](#llm-reliability)
   - [工作方式](#工作方式)
   - [主要技术](#主要技术)
2. [快速开始](#快速开始)
   - [环境要求](#环境要求)
   - [安装](#安装)
   - [验证安装结果](#验证安装结果)
3. [使用方式](#使用方式)
   - [使用 FakeCUDA 运行 PyTorch](#使用-fakecuda-运行-pytorch)
   - [查看 FakeGPU 设备和进程](#查看-fakegpu-设备和进程)
   - [导出监控指标](#export-monitoring-metrics)
   - [拦截原生 CUDA 库](#拦截原生-cuda-库)
   - [运行前检查显存](#运行前检查显存)
   - [规划在线 LLM 服务容量](#plan-online-llm-serving-capacity)
   - [分析仓库或模型](#分析仓库或模型)
4. [命令参考](#命令参考)
5. [GPU profiles](#gpu-profiles)
6. [开发](#开发)
   - [构建](#构建)
   - [测试](#测试)
   - [可复用脚本](#可复用脚本)
7. [项目结构](#项目结构)
8. [限制](#限制)
9. [开发计划](#开发计划)
10. [参与贡献](#参与贡献)
11. [许可证](#许可证)
12. [致谢](#致谢)

## 项目介绍

FakeGPU 为开发、CI、兼容性检查和容量规划模拟面向 CUDA 的运行环境。应用可以
发现可配置的 NVIDIA 风格设备；已维护的运算在 CPU 上执行；模拟显存和通信会被
记录。对于不应直接加载的工作负载，FakeGPU 还提供静态估算工具。

模拟和分析功能不要求物理 GPU。只有 passthrough、hybrid 和校准流程需要兼容的
真实 CUDA 环境。

### FakeGPU 能回答哪些问题

| 问题 | 建议入口 | 需要物理 GPU |
|---|---|---:|
| PyTorch 代码能否按预期执行面向 CUDA 的控制流程？ | Python FakeCUDA runtime | 否 |
| 未修改的进程能否加载并调用 CUDA 系列动态库？ | 原生库拦截 | 否 |
| 某个工作负载能否放入选定的 GPU profile？ | Preflight 或静态显存估算器 | 否 |
| LLM 的 checkpoint、KV cache、adapter 或 MoE 需要多少显存？ | LLM 估算器 | 否 |
| 给定显存预算可以容纳哪些同构或混合长度的在线 LLM 请求？ | Serving 规划器 | 否 |
| Speculative decoding 的 target 和 draft 模型能否同时放入显存？ | Serving 规划器 | 否 |
| 分辨率、batch、CFG、VAE tiling 和 offload 会如何影响 diffusion 生成显存？ | Diffusion 估算器 | 否 |
| 仓库中有哪些仅支持 GPU 的入口和依赖？ | 仓库分析器 | 否 |
| 分布式训练配置对应多少单 rank 显存？ | 训练规划器 | 否 |
| Trace 中的计算、通信、等待和显存如何重叠？ | Trace 回放 | 否 |
| 估算结果与真实 CUDA 运行结果相差多少？ | Passthrough 或 hybrid 校准 | 是 |

<a id="use-cases"></a>

### 典型使用场景

| 适用场景 | FakeGPU 提供的能力 | 建议入口 |
|---|---|---|
| 在租用 GPU 或启动长时间任务前选择硬件 | 按 profile 估算 checkpoint、KV cache、activation、optimizer 和 workspace 显存 | `estimate-llm`、`preflight` |
| 部署 chat、RAG、completion、summarization 或 draft-assisted 服务前规划容量 | 按请求估算 prompt/生成长度、continuous batch 准入、chunked prefill 临时显存、共享 prefix 分组、speculative target/draft 显存和可用显存余量 | `plan-serving`、`validate` |
| 在笔记本电脑或无 GPU 的 CI 中开发面向 CUDA 的 PyTorch 代码 | 让程序看到 CUDA 设备，同时在 CPU 上执行已维护的 tensor 运算 | `fakegpu.init(...)`、`demo`、`validate` |
| 比较全量微调、LoRA、QLoRA、checkpointing、offload 或分片方案 | 在申请集群前估算各阶段和单 rank 显存 | `plan-training`、Python 显存估算器 |
| 比较 UNet 与 diffusion Transformer 的生成 shape 和显存优化选项 | 根据固定 profile 或本地 pipeline，按架构估算 text encoder、denoising 和 VAE decode 阶段 | `estimate-diffusion`、`validate` |
| 检查不熟悉的 GPU 仓库或原生扩展 | 统计 GPU 入口、依赖、kernel 和不支持的 API | `analyze-repo`、`analyze-kernel`、`capabilities` |
| 设计或排查分布式工作流 | 分析 collective 路由、链路竞争、rank 等待、显存时间线和 TCP payload | `simulate-topology`、`replay-trace`、`bandwidth` |
| 在 CI 或本地实验环境中观察模拟设备和进程 | 提供有数量上限的 Prometheus 指标、exporter 健康状态和短期内存历史 | `nvidia-smi`、`metrics` |
| 将小规模真实 GPU 试验用于后续重复任务 | 生成预测值与实测值的对比报告，并按工作负载签名保存校准数据 | `calibrate`、`preflight --memory-calibration` |

<a id="memory-estimation-evidence"></a>

### 真实 GPU 显存估算验证

> [!NOTE]
> 在以下已记录的验证范围内，使用对应软件栈校准后的静态估算器在 26 个受控
> GPU 观测上的误差不超过 **0.08%**；十个 Qwen 全量/LoRA SFT 用例的误差
> 不超过 **1.921%**。

绝对百分比误差按
`|预测值 - 实测值| / 实测值 × 100%` 计算。表中的“一致度”等于
`100% - 误差`，只是同一测量结果的直观表示。

| 已验证范围 | 真实 GPU 参考环境 | 证据规模 | 绝对百分比误差 | 一致度 |
|---|---|---:|---:|---:|
| [包含 backend 常驻显存校准的受控 ATen MLP 与 Transformer 参数网格][validation-static] | Ampere GPU 与 Blackwell GPU；PyTorch/CUDA 2.12/13.0 和 2.9/12.8 | 13 个工作负载，26 个观测 | **最大 0.08%** | **≥99.92%** |
| [Qwen3-8B BF16 SDPA 推理][validation-inference] | Blackwell GPU；PyTorch 2.9.1/CUDA 12.8 | 模型加载与推理峰值 | 加载 0.0129%；**峰值 0.0672%** | 99.9871%；**99.9328%** |
| [Qwen 0.8B/2B 全量与 LoRA SFT][validation-sft] | Blackwell GPU；PyTorch 2.8/CUDA 12.8 | 10 个训练用例 | **0.102%–1.921%** | **98.079%–99.898%** |
| [Qwen 0.8B/2B 原生 NF4 QLoRA][validation-qlora] | Blackwell GPU；PyTorch 2.8/CUDA 12.8 | 10 个量化训练用例 | **0.628%–1.732%** | **98.268%–99.372%** |

这些数字需要结合测量方式理解：

- Qwen 数据以 `torch.cuda.max_memory_allocated()` 为参考，不包含 CUDA context
  和 allocator 已预留但尚未使用的显存。
- 受控 ATen 数据加入了当前 GPU 与软件栈的 backend 常驻显存测量值，不能将该值
  用于其他环境。
- 区间表示所有用例中的最小和最大误差，不是平均值。评估 OOM 风险时应重点关注
  最大低估值。
- `99.x%` 一致度不表示还有相同比例的可用显存。容量规划仍应加入与工作负载
  对应的安全余量或系数。

这些数字来自固定工作负载，不能作为任意场景的通用准确率。模型、shape、
attention backend、量化 kernel、allocator、PyTorch/CUDA 版本或 GPU 发生变化时，
需要重新校准。表中链接指向不可变的验证快照，其中保留了完整配置和实测字节数。
CI 还会检查当前仓库中的
[结构化证据摘要](https://github.com/FanBB2333/FakeGPU/blob/main/tests/data/memory_validation_evidence.json)
与 README 是否一致。

在真实 CUDA 主机上，可以重新执行项目维护的受控对比：

```bash
python3 scripts/validation/static_memory_validation.py \
  --output build/static-memory-validation.json \
  --markdown build/static-memory-validation.md \
  --max-underestimate-percent 5
```

在无 GPU 主机上添加 `--static-only` 可以检查估算流程，但不会生成真实 GPU
准确性结果。对于 `plan-serving` 报告，可先将多次真实 GPU 阶段峰值整理为标准
观测报告：

```bash
python3 -m fakegpu calibrate observe-serving \
  build/speculative-serving-plan.json \
  --prefill-peak-bytes 24800000000,24900000000,25000000000 \
  --prefill-peak-bytes 24950000000,25050000000 \
  --decode-peak-bytes 25200000000,25300000000,25250000000 \
  --decode-peak-bytes 25350000000,25400000000 \
  --source torch.cuda.max_memory_reserved \
  --strict \
  --json build/serving-observation.json
```

该命令保留全部样本，并采用每个阶段的最大值。默认要求每个阶段至少五次观测；
样本不足时，`--strict` 返回状态码 1。`ready_for_comparison` 只表示样本数量符合
要求，不代表结果已经是 `GPU-validated`。Serving plan 必须包含
`--target-profile`，观测报告才能记录一致的 GPU 身份。

需要自动执行多次测量时，可以接入与框架对应的 runner：

```bash
python3 -m fakegpu calibrate collect-serving \
  build/speculative-serving-plan.json \
  --repetitions 5 \
  --timeout-seconds 900 \
  --strict \
  --json build/serving-observation.json \
  -- python3 benchmark_serving.py
```

对于同构、非 speculative 的 Transformers 工作负载，FakeGPU 已内置 runner，
不需要另外维护 benchmark 文件。Plan 必须采用相同的执行参数，并使用 dynamic
KV cache：

```bash
python3 -m fakegpu plan-serving \
  --model-dir /mnt/z/models/Qwen/Qwen3-0.6B \
  --active-sequences 4 \
  --max-batch-size 8 \
  --prompt-tokens 2048 \
  --generated-tokens 128 \
  --dtype bfloat16 \
  --attention-implementation sdpa \
  --kv-cache-strategy dynamic \
  --target-profile "$TARGET_GPU_PROFILE" \
  --json build/transformers-serving-plan.json

python3 -m fakegpu calibrate collect-serving \
  build/transformers-serving-plan.json \
  --repetitions 5 \
  --timeout-seconds 900 \
  --strict \
  --json build/transformers-serving-observation.json \
  -- python3 -m fakegpu calibrate sample-transformers
```

模型路径保留 Hugging Face 的 `owner/repository` 两级结构。主机没有
`/mnt/z` 时，只需替换 models 根目录，并保留 `Qwen/Qwen3-0.6B`。

`sample-transformers` 会重新核对本地模型配置、Safetensors header 与 plan，
随后测量完整 prefill 和复用 KV cache 的逐 token decode。默认指标是
`torch.cuda.max_memory_reserved`；如需张量分配峰值，可使用
`--metric allocated`。目前不接受混合请求集、speculative decoding、paged 或
quantized cache、共享前缀、chunked prefill、量化 checkpoint 和 adapter，原因是
这些执行路径还没有语义一致的测量实现。PyTorch 与 Transformers 仍是可选依赖，
需要预先安装在 CUDA benchmark 环境中。

如果 vLLM 或自定义测量程序已经取得可信的阶段峰值，可以用协议构建器补齐 CUDA
环境信息：

```bash
python3 -m fakegpu calibrate emit-serving-sample \
  build/vllm-serving-plan.json \
  --prefill-peak-bytes 24900000000 \
  --decode-peak-bytes 25300000000 \
  --metric nvml.process_family_peak_bytes \
  --framework vllm \
  --framework-version 0.10.2
```

Python benchmark 也可以调用 `fakegpu.build_cuda_serving_sample(...)`。vLLM 会按
配置的 GPU 预算预留 engine 与 KV cache 显存，而 cache usage 指标表示 block
使用比例，不是进程显存字节峰值。因此，vLLM benchmark 需要提供真实的阶段字节
数，FakeGPU 不会把 cache usage 标记成 prefill 或 decode 显存。

采集器每次都会启动新的子进程。Runner 需要输出一个
`fakegpu.serving_peak_sample.v1` JSON 对象。可以将它作为最后一行输出；
如果框架也会向 stdout 写入日志，则使用 `FAKEGPU_SERVING_SAMPLE=`
作为单行 JSON 的前缀：

```json
{
  "schema_version": "fakegpu.serving_peak_sample.v1",
  "workload_signature": "<FAKEGPU_SERVING_WORKLOAD_SIGNATURE>",
  "run_index": 1,
  "metric": "torch.cuda.max_memory_reserved",
  "phases": {
    "prefill": {"peak_bytes": 24900000000},
    "decode": {"peak_bytes": 25300000000}
  },
  "environment": {
    "backend": "cuda",
    "simulated": false,
    "gpu_name": "NVIDIA A100-SXM4-80GB",
    "gpu_uuid": "GPU-...",
    "compute_capability": [8, 0],
    "total_memory_bytes": 85899345920,
    "software": {
      "framework": "transformers",
      "framework_version": "...",
      "cuda_version": "...",
      "torch_version": "..."
    }
  }
}
```

FakeGPU 会通过 `FAKEGPU_SERVING_*` 环境变量提供 plan 路径、工作负载
签名、目标 profile、compute capability、当前次数和总次数。这套协议可以
包装 Transformers、vLLM 或自定义服务，无需将这些大型依赖加入 FakeGPU。
内置 Transformers runner 与 vLLM/自定义协议构建器会自动生成该对象。
Runner 报告模拟 CUDA、GPU 容量超出 profile 的 2% 容差、compute capability
不匹配、软件环境变化、超时或非零退出时，采集会失败。报告会记录实际容量
与 profile 容量的差值。报告不保存原始命令参数，只记录
可执行文件名和命令指纹。`simulated: false` 仍是 runner 提供的元数据，
不是独立的硬件证明；声明 `GPU-validated` 仍需保留 benchmark 日志并通过校准
门槛检查。

对于任意工作负载，可以对兼容的预测报告和观测报告执行：

```bash
python3 -m fakegpu calibrate compare \
  build/prediction.json \
  build/observation.json \
  --json build/calibration-comparison.json

python3 -m fakegpu calibrate verify \
  build/calibration-comparison.json \
  --max-underestimate-percent 5 \
  --max-absolute-percentage-error-percent 5 \
  --min-interval-coverage-percent 90 \
  --capacity-bytes 25769803776 \
  --json build/calibration-verification.json
```

对比报告包含各阶段的有符号误差、绝对误差、预测区间覆盖情况，以及建议的显存
安全余量和系数。`calibrate verify` 会检查最大低估、绝对百分比误差的中位数/
95 分位数/最大值、预测区间覆盖率、指定容量下的 false-safe 判断，以及工作负载
参数是否一致；任一门槛未通过时返回状态码 1。结果只适用于相同的工作负载签名、
shape、dtype、软件栈和 GPU profile。

<a id="llm-reliability"></a>

### 研究场景可靠性报告

FakeGPU 按工作负载和环境签名报告可靠性。`GPU-validated` 结果只适用于记录中的
模型 revision、shape、dtype、attention backend、allocator、软件栈和 GPU。
`CPU-validated` 表示已维护的执行或分析行为在无物理 GPU 的环境中通过验证。
`Modeled` 表示已有分析模型，但没有对应的真实 GPU 数据；`Planned` 表示尚未形成
可对外声明的准确率。
Serving 规划报告提供与路径无关的 `workload_signature`，避免校准数据在不同
服务配置之间被误用。
可使用 `calibrate observe-serving` 保存重复的阶段观测，再执行对比和可靠性门槛检查。
需要重复采集真实 CUDA 数据时，可将 `calibrate collect-serving` 与内置
`sample-transformers` runner 配合使用；vLLM 或自定义测量结果可先由
`build_cuda_serving_sample` 转成统一协议。

#### 仓库验证快照（2026-08-05）

当前仓库状态于 2026-08-05 在 macOS 26.5 arm64、Python 3.11.9 和 PyTorch
2.9.1 CPU 环境中执行了 `scripts/test.sh` 的全部测试组和两个声明式验证
manifest。Transformers 采样适配器还在 Blackwell GPU、PyTorch
2.11.0+cu128 和 Transformers 5.14.1 环境中完成了真实 CUDA 验证：

| 验证层 | 已维护的检查 | 结果 |
|---|---|---|
| Python runtime、估算器、CLI、schema 和 README 契约 | 完整 `pytest` 测试集 | **223 个通过** |
| 声明式验证矩阵 | 7 个 smoke 用例，加 39 个 research 架构、cache、generic/vLLM serving、训练、校准和 diffusion 用例 | **46 个通过** |
| 原生库拦截 | 构建、库边界、导出符号、preload、显存类型、coordinator 和不支持 API 策略 | **通过** |
| FakeGPU-SMI 诊断 | 有上限的状态发布、拓扑/NVLink/MIG 视图、NVML peer/MIG 查询、健康字段和事件报告 | **通过** |
| 监控 exporter | Prometheus/JSON 快照、历史和序列数量限制、异常状态降级及 HTTP 接口 | **通过** |
| 原生能力清单（2026-09-05 更新） | 5 个能力组、104 个显式 API、102 个强制执行策略的 API | **通过** |
| GPU profile 目录 | 82 个 profile，覆盖 15 种 compute capability | **通过** |
| CPU 数值模拟 | GEMM、cuBLASLt、批量 GEMM、BLAS1/2 和 FP16，共 8 组测试 | **通过** |
| CUDA 版 PyTorch 原生矩阵乘法 | 需要带 CUDA 的 PyTorch | **当前 CPU-only 主机未执行** |
| Transformers 真实 CUDA serving 采样器 | Qwen/Qwen3-0.6B、BF16 SDPA、2 × 128-token prefill + 8 个生成 token，每阶段 3 个独立样本 | **通过；`ready_for_comparison`** |

GitHub CI 还会在 Python 3.10–3.12 上执行 Python 测试，并在 Linux 和 macOS
上执行原生 smoke 与 CPU simulation。上文已发布的准确率来自对应的固定版本
验证快照。新增的 Transformers 结果验证了重复执行、CUDA 身份和报告采集；
由于尚未经过预测值与实测值的比较门槛，它不构成新的准确率声明。

#### 已维护的研究工作负载矩阵

| 工作负载类型 | 已覆盖变化 | 验证依据 | 状态 |
|---|---|---|---|
| 离线 decoder 推理 | Qwen3-8B、BF16、SDPA、模型加载、prefill 和 decode 峰值 | Blackwell GPU 预测值与实测值 | `GPU-validated` |
| 全量与 adapter SFT | Qwen 0.8B/2B 全量微调和 LoRA | 十个 Blackwell GPU 训练用例 | `GPU-validated` |
| 量化 adapter SFT | Qwen 0.8B/2B 原生 NF4 QLoRA | 十个 Blackwell GPU 训练用例 | `GPU-validated` |
| 通用 decoder 分析 | Dense/MoE 元数据；MHA、GQA、MQA 和压缩 latent MLA；adapter、量化 checkpoint、eager/SDPA attention、KV cache 和 expert-parallel 通信量 | 公式、fixture、CLI 回归测试和四种架构矩阵 | `CPU-validated` + `Modeled` |
| 分布式训练规划 | DeepSpeed、Accelerate、FSDP/FSDP2、分片、checkpointing 和 CPU/NVMe offload | 配置、字节计算、拓扑和 trace 测试 | `CPU-validated` + `Modeled` |
| KV cache 分配 | Dynamic 增长、static 预留、2/4/8-bit quantized 存储、paged block 取整和 sliding-window 上限 | 公式、API、`--kv-cache-strategy` CLI 和 `tests/data/research_validation.yaml` 矩阵测试 | `CPU-validated` + `Modeled` |
| 在线 serving 容量 | 面向同构与混合长度请求集的 continuous batching、顺序准入、chunked prefill、分组 prefix caching、paged KV block、generic 或 vLLM 运行时预算、profile 或显式 KV 容量，以及准入余量 | Checkpoint header、架构与 block 分配公式、`plan-serving --runtime vllm`、`--vllm-kv-cache-memory-bytes`、`--vllm-non-kv-cache-memory-bytes`、单元测试，以及 `tests/data/research_validation.yaml` 中的 generic/vLLM chat/RAG 用例 | `CPU-validated` + `Modeled` |
| Diffusion 图像生成 | Stable Diffusion v1.5、SDXL Base 和 PixArt-Sigma；本地 UNet、交叉注意力 DiT、SD3/Flux 类联合注意力 Transformer；CFG、offload、attention/VAE slicing 和 VAE tiling | 固定版本与本地组件 header、架构配置、阶段公式、CLI/单元测试和 `tests/data/research_validation.yaml` 中的三种本地架构矩阵 | `CPU-validated` + `Modeled` |
| Speculative decoding | 独立自回归 draft 模型权重和 KV cache、target lookahead KV、批量 verification 临时显存、可选的固定接受率假设，以及同构/混合请求准入 | Checkpoint header、架构公式、`plan-serving --draft-model-dir`、`--speculative-tokens`、`--speculative-acceptance-rate` 和单元测试；尚无项目维护的真实 GPU 观测 | `CPU-validated` + `Modeled` |
| 多 GPU LLM 执行 | TP、PP、CP、EP、MoE 负载不均衡，以及 FSDP/ZeRO 组合执行 | 目前只有分析拓扑和 coordinator 验证 | `Modeled` |
| Diffusion 训练 | 缓存特征 U-Net full/LoRA、FP32 AdamW/EMA、BF16 autocast 与实测 activation/allocator 包络 | 12 个 SD/SDXL 原生进程、独立 holdout 与重载检查 | 已记录场景为 `GPU-validated` |

<a id="research-scenario-effects"></a>

#### 架构感知估算对比

此前使用的“可复现的建模效果”只表示固定输入可以得到相同的公式结果，并不表示
估算值已经接近真实 GPU 观测。为避免混淆，本节改为“架构感知估算对比”。
下表由仓库中的公式生成，并由 README 契约测试检查；GiB 使用二进制单位。
它用于检查架构、shape 和优化选项带来的变化，不能替代同配置的真实 GPU 校准。

| Research 场景 | 对照条件 | 建模结果 | 验证方式 |
|---|---|---:|---|
| LLM 推理 KV cache | 32 层 GQA、8 个 KV head、head dim 128、batch 1、BF16；context 4K → 32K | **0.50 → 4.00 GiB**（cache 增长 8 倍） | 精确字节公式 |
| Attention cache 架构 | 32 层、8 个活跃请求、4K BF16 paged cache；标准 head dim 128；MHA 32 个 KV head / GQA 8 个 / MQA 1 个 / MLA latent 512 + RoPE 64 | **16.00 / 4.00 / 0.50 / 1.125 GiB** | 与架构对应的 cache layout 公式和四种 manifest 用例 |
| 在线 serving prefix cache | 同一 decoder、8 个活跃请求、4K prompt + 256 个生成 token、paged BF16 KV；独立 cache → 共享 1K prefix | **4.25 → 3.38 GiB**（减少 20.6%） | 共享/私有 paged block 公式 |
| 混合 chat/completion serving | 同一 decoder；prompt 为 4K/8K/2K，生成长度为 256/512/1024；独立 KV → 两个 chat 请求共享 1K system prefix | **1.97 → 1.84 GiB** decode KV（减少 6.3%） | 异构请求集公式和 chat/RAG 矩阵 |
| Speculative target 调用 | 每次 verification 生成 5 个 draft token，并假设单 token 独立接受率为 70% | 每个 target step 的预期输出 token 为 **1.00 → 2.94**；该数值不表示吞吐提升 | 几何接受率公式和双模型显存测试 |
| LLM 训练 | 8B BF16 参数、AdamW、4 张 GPU、activation checkpointing；replicated → full shard | **104.31 → 26.54 GiB**/rank（减少 74.6%） | 训练阶段模型 |
| Stable Diffusion v1.5 生成 | 512²、batch 1、FP16、CFG；全部权重常驻 → model offload | **2.61 → 1.72 GiB**（减少 34.3%） | 组件与阶段模型 |
| SDXL 批量生成 | 1024²、batch 4、FP16、CFG；普通 VAE decode → VAE slicing | **26.64 → 11.64 GiB**（减少 56.3%） | 顺序 VAE batch shape 模型 |
| SDXL 高分辨率生成 | 2048²、batch 1、FP16、CFG；整图 VAE → 512² VAE tile | **26.64 → 8.28 GiB**（减少 68.9%） | 顺序 VAE tile shape 模型 |
| PixArt-Sigma DiT 生成 | 1024²、batch 1、FP16、CFG、model offload；eager → SDPA 的 denoise 阶段 | **2.32 → 1.28 GiB**（减少 44.7%） | patch token、交叉注意力与阶段模型 |

Diffusion profile 中的组件参数量来自
[Stable Diffusion v1.5][diffusion-sd15] 和
[SDXL Base 1.0][diffusion-sdxl]、[PixArt-Sigma XL 2][diffusion-pixart]
的固定版本。上述数字不包含 runtime context、allocator 碎片、backend 私有
workspace 和传输重叠。
在取得匹配观测值之前，架构感知报告保持为 `Modeled`，`accuracy.status`
为 `uncalibrated`。
本地架构检查通过 `estimate-diffusion --model-dir` 使用。

Cache 公式参考
[Transformers cache strategies](https://huggingface.co/docs/transformers/kv_cache)
提供的工作负载形态。Serving 规划器支持同构 shape 和按清单排列的异构活跃
请求集。Speculative 模式按照
[原始 speculative decoding 论文](https://arxiv.org/abs/2211.17192)和
[Transformers assisted decoding](https://huggingface.co/docs/transformers/assisted_decoding)描述的独立
draft/target 流程建模：较小的模型提出多个 token，target 在一次 forward 中完成
验证。请求到达分布、cache eviction、preemption、自适应 draft 长度、KV 回退
workspace、端到端吞吐量和延迟不在当前估算范围内。相关术语参考
[vLLM serving](https://docs.vllm.ai/en/stable/)。CPU FakeCUDA 不执行二进制
CUDA 扩展或任意 kernel；这类工作负载需要分析结果，并通过 passthrough 或
hybrid 模式取得真实 GPU 观测值。

后续新增或更新的公开验证数据应包含：

- 至少五次隔离执行，以及其中最大的观测峰值；
- 每个报告阶段的预测字节数和实测字节数；
- 将最大低估作为主要 OOM 风险指标；标记为 `GPU-validated` 时，建议不超过
  5%；
- 绝对百分比误差的中位数、95 分位数和最大值；
- 预测区间覆盖率，以及 FakeGPU 判断可运行但真实工作负载发生 OOM 的
  false-safe 次数；
- 模型 revision、完整命令、shape、dtype、backend、allocator 设置、GPU、
  driver、CUDA、PyTorch 和框架版本。

公开结果前可使用 `calibrate verify` 对机器可读的对比报告执行这些门槛检查。

没有达到上述目标的数据继续标记为 `Modeled` 或 experimental，不作为已验证
准确率展示。“一致度”只作为辅助信息，最大低估和 false-safe OOM 判断更能反映
容量规划风险。

### 工作方式

| 路径 | 应用看到的内容 | 实际执行方式 |
|---|---|---|
| **Python FakeCUDA** | CUDA 设备、CUDA 风格 tensor、显存 API 和常见训练流程 | 已维护的 PyTorch 运算通过 `FakeCudaTensor` 在 CPU 上执行 |
| **原生库拦截** | `libcuda`、`libcudart`、`libcublas`、`libnvidia-ml` 和 `libnccl` 入口 | 选定的运算使用主机内存或 CPU 计算；不支持的行为会被分类并写入报告 |
| **分析与报告** | 显存、FLOP、Roofline、拓扑和通信报告 | 分析 ATen 图、safetensors 元数据、运行 trace、校准数据和 coordinator 事件 |

### 主要技术

- [Python](https://www.python.org/) 3.10+：runtime、估算器、CLI 和报告
- C++17 与 [CMake](https://cmake.org/)：原生拦截库和 coordinator
- [PyTorch](https://pytorch.org/)：CPU FakeCUDA 执行和 ATen 图捕获
- YAML 与 JSON Schema：GPU profiles、验证 manifest 和报告

<p align="right">(<a href="#readme-top">返回顶部</a>)</p>

## 快速开始

### 环境要求

- Linux 或 macOS
- Python 3.10 或更高版本
- CMake 3.14 或更高版本
- 支持 C++17 的编译器
- Python FakeCUDA runtime 需要 PyTorch

Debian 或 Ubuntu 可安装 `build-essential`，macOS 可安装 Xcode Command Line
Tools。

### 安装

克隆仓库：

```bash
git clone https://github.com/FanBB2333/FakeGPU.git
cd FakeGPU
```

构建原生库并安装 Python 包：

```bash
scripts/build.sh
FAKEGPU_BUILD_DIR="$PWD/build" python3 -m pip install .
```

直接从源码目录开发：

```bash
python3 -m pip install pytest PyYAML jsonschema ruff
export PYTHONPATH="$PWD"
```

### 验证安装结果

```bash
python3 -m fakegpu doctor --list-profiles
python3 -m fakegpu demo --profile l4
```

`doctor` 检查 profile 目录、原生库和 PyTorch 环境。`demo` 在 CPU 上完成一个
小型 forward、backward 和 optimizer step，同时让程序看到 CUDA 设备。

<p align="right">(<a href="#readme-top">返回顶部</a>)</p>

## 使用方式

### 使用 FakeCUDA 运行 PyTorch

请在导入 PyTorch 前初始化 FakeGPU：

```python
import fakegpu

fakegpu.init(runtime="fakecuda", profile="a100", device_count=2)

import torch

device = torch.device("cuda:0")
model = torch.nn.Linear(8, 4).to(device)
x = torch.randn(2, 8, device=device)
loss = model(x).square().mean()
loss.backward()

print(torch.cuda.device_count())      # 2
print(torch.cuda.get_device_name(0))  # NVIDIA A100
print(loss.item())
```

已维护的运算在 CPU 上执行，设备放置、显存限制、训练控制流程和错误处理使用
模拟的 CUDA 接口。

### 查看 FakeGPU 设备和进程

状态发布功能需要显式启用。请在工作负载调用 `fakegpu.init(...)` 或通过原生启动器
运行前设置状态目录；`build/` 已被 Git 忽略：

```bash
export FAKEGPU_SMI_STATE_DIR=build/smi

# Python FakeCUDA 工作负载。
python3 your_script.py

# 未修改的原生 CUDA/NVML 工作负载。
python3 -m fakegpu --build-dir build ./your_native_workload
```

在另一个终端中查看正在运行的工作负载：

```bash
# 紧凑的设备与进程表；添加 "-l 1" 可每秒刷新一次。
python3 -m fakegpu nvidia-smi --state-dir build/smi

# 设备列表，以及 runtime、profile 和 allocator 详细报告。
python3 -m fakegpu nvidia-smi --state-dir build/smi -L
python3 -m fakegpu nvidia-smi --state-dir build/smi -q

# 接近 NVIDIA 命令格式的建模拓扑和 NVLink 视图。
python3 -m fakegpu nvidia-smi topo -m --state-dir build/smi
python3 -m fakegpu nvidia-smi nvlink -s --state-dir build/smi

# 建模故障、兼容性警告、发布失败和过期状态。
python3 -m fakegpu nvidia-smi events --state-dir build/smi

# 建模 MIG GPU Instance 和 Compute Instance。
python3 -m fakegpu nvidia-smi mig -lgi --state-dir build/smi
python3 -m fakegpu nvidia-smi mig -lci --state-dir build/smi

# 适合脚本处理的 GPU 与进程查询。
python3 -m fakegpu nvidia-smi --state-dir build/smi \
  --query-gpu=index,name,uuid,pci.bus_id,profile.id,compute_cap,memory.total,memory.used,memory.free,allocator.model,native.kernel_launches,native.gemm_calls,native.io_bytes \
  --format=csv
python3 -m fakegpu nvidia-smi --state-dir build/smi \
  --query-compute-apps=pid,process_name,gpu_uuid,used_gpu_memory,peak_gpu_memory,stage,status \
  --format=csv,noheader,nounits
python3 -m fakegpu nvidia-smi --state-dir build/smi \
  --query-runtime=pid,fakegpu.version,runtime.backend,runtime.mode,policy.oom,tracking.dispatch,catalog.profiles,catalog.native_apis,dispatch.calls,publisher.failed_writes,status \
  --format=json
```

详细报告包含 FakeGPU 版本、runtime backend 与策略、Python/PyTorch/CUDA 版本、
状态更新时间、profile 目录和原生 API 覆盖情况、模拟设备标识、计算规格、显存
分类、allocator 活动、dispatch 跟踪和各进程峰值。`-i` 可以按设备索引、UUID、
PCI Bus ID 或 profile ID 筛选；`--json` 会输出完整的标准化数据。当前发布
state schema v2，同时仍可读取 v1 状态文件。
`--query-runtime` 可将相同的运行时、策略、软件、追踪、catalog、dispatch 和
publisher 健康信息输出为便于脚本处理的 CSV 或 JSON。使用
`--help-query-runtime` 可查看全部字段。

原生拦截还会发布 allocation 生命周期、传输量、kernel launch、GEMM 调用与
FLOP、兼容性事件和 unsupported API 次数。进程运行时会定期更新状态，退出时会
将状态标记为 exited。`FAKEGPU_SMI_DETAIL_LIMIT` 用于限制保留的明细数量，
`FAKEGPU_SMI_MAX_STATE_BYTES` 用于限制单个状态文件大小；`-q` 会显示发布次数、
失败次数、耗时和序列化大小。

NVLink 模型默认关闭。在工作负载启动前设置
`FAKEGPU_NVLINK_GROUPS="0,1;2,3"`，可为分号分隔的每组设备建立全连接关系。
`FAKEGPU_NVLINK_BANDWIDTH_GBPS` 是可选的带宽参数，默认值为 `900`。状态文件、
`topo -m`、`nvlink -s`、`topology.*`/`nvlink.*` 查询字段，以及原生 NVML
的链路状态、capability、远端设备类型和远端 PCI 查询共用同一模型。配置无效时，
所有链路都会保持 inactive，状态中会给出配置错误。

MIG 模型默认关闭。请在工作负载启动前使用
`FAKEGPU_MIG_LAYOUT="DEVICE:PROFILE:MEMORY_MIB[:COUNT];..."` 配置实例，例如
`FAKEGPU_MIG_LAYOUT="0:1g.10gb:10240:2;1:2g.20gb:20480"`。每个建模 GPU
Instance 对应一个 Compute Instance。状态文件、`-L`、`-q`、`mig -lgi`、
`mig -lci`、`mig.*` 查询字段，以及原生 NVML 的 MIG mode、handle、UUID、
父设备、实例 ID 和显存容量查询共用同一配置。单个设备最多包含 8 个实例和
8 个 slice，实例显存总量不能超过父设备；无效配置不会生成部分实例。当前还不能
将 runtime allocation 归属到具体 MIG 实例，因此状态文件会将实例 used/free
显存标记为 `unobserved`。

故障注入默认同样关闭。配置格式为
`FAKEGPU_FAULT_EVENTS="DEVICE:CODE:SEVERITY[:COUNT];..."`，例如
`FAKEGPU_FAULT_EVENTS="0:XID_79:critical;1:NVLINK_CRC:error:3"`。CODE 仅作为
标签，严重度支持 `info`、`warning`、`error` 和 `critical`。`events` 视图会
汇总配置的故障事件、原生 unsupported API 调用、状态发布失败、过期状态和模型
配置错误。`health.*` 查询字段会给出每个设备的建模状态、最高严重度、事件数，
并明确标注硬件健康状态不可观测。输入无效时不会激活任何故障，只会报告配置错误。

UUID 和 PCI Bus ID 是稳定的模拟标识。CPU runtime 无法观测温度、风扇转速、
实时功耗和硬件 GPU 利用率，因此这些字段显示为 `N/A`；profile 功耗与时钟频率
会作为静态规格单独展示。拓扑关系、配置带宽、故障代码和健康状态属于建模输入，
不是硬件测量结果，也不是观测到的 ECC/Xid 数据。

<a id="export-monitoring-metrics"></a>

### 导出监控指标

FakeGPU-SMI 的标准化状态无需安装监控依赖即可导出。单次命令默认输出
Prometheus 文本，也可以输出标准化 JSON 快照：

```bash
python3 -m fakegpu metrics --state-dir build/smi
python3 -m fakegpu metrics --state-dir build/smi --json
```

需要本地连续采集时，可启动带内存历史上限的 exporter：

```bash
python3 -m fakegpu metrics --state-dir build/smi --serve \
  --host 127.0.0.1 --port 9400 --interval 1 \
  --history-size 300 --max-process-series 128

curl http://127.0.0.1:9400/metrics
curl http://127.0.0.1:9400/healthz
curl http://127.0.0.1:9400/api/v1/history
```

`/metrics` 提供最新的设备、进程、runtime、MIG、拓扑、健康状态和发布器指标；
`/healthz` 显示数据源与采集状态；`/api/v1/history` 返回近期的标准化样本。
进程序列优先保留显存占用最高的进程，默认上限为 128，最大为 256；
`--max-process-series 0` 可以关闭进程序列。历史默认保留 300 个样本，最多
1,440 个。这些限制都在内存中执行，监控历史不会写入磁盘，也不会由 Git 管理。
如需长期留存，请使用 Prometheus 或其他采集系统。

服务默认只监听 `127.0.0.1`，自身不提供身份认证。绑定非本机地址前，应在前方
配置带身份认证的代理或网络访问策略。导出的数据沿用 FakeGPU-SMI 对“建模值”和
“观测值”的区分，不会把无法取得的硬件遥测数据表示为真实测量结果。

### 拦截原生 CUDA 库

构建原生库后，使用模块启动器为未修改的命令设置 `LD_PRELOAD` 或
`DYLD_INSERT_LIBRARIES`：

```bash
python3 -m fakegpu --build-dir build --profile a100 \
  python3 your_script.py

python3 -m fakegpu --build-dir build --devices "a100:2,h100:2" \
  python3 your_script.py

python3 -m fakegpu --build-dir build \
  --mode simulate \
  --unsupported-api error \
  python3 your_script.py
```

不支持的原生调用可以记录、显示警告，或返回 `cudaErrorNotSupported` 或
`CUDA_ERROR_NOT_SUPPORTED`。

### 运行前检查显存

将命令执行到指定阶段，并把报告写入 Git 忽略的构建目录：

```bash
python3 -m fakegpu preflight \
  --runtime fakecuda \
  --profile a100 \
  --stage forward \
  --report-dir build/preflight \
  --strict \
  -- python3 train.py
```

Preflight 跟踪已执行路径中的可见显存，并判断选定的 profile 能否容纳该工作负载。

<a id="plan-online-llm-serving-capacity"></a>

### 规划在线 LLM 服务容量

以下命令不会加载 checkpoint tensor，用于估算同构活跃请求池：

```bash
python3 -m fakegpu plan-serving \
  --model-dir /models/example \
  --active-sequences 16 \
  --max-batch-size 64 \
  --prompt-tokens 4096 \
  --generated-tokens 256 \
  --prefill-chunk-tokens 512 \
  --shared-prefix-tokens 1024 \
  --kv-cache-strategy paged \
  --kv-cache-block-tokens 16 \
  --target-profile a100 \
  --memory-utilization 0.9 \
  --json build/serving-plan.json
```

报告分别列出模型权重、prefill/decode 临时显存、共享与私有 KV segment、
runtime/scheduler 开销和设备可用余量。自定义容量可以用
`--device-memory-gib` 代替 `--target-profile`。Prefix 共享支持 dynamic 和
paged cache；paged 的共享与私有 segment 会分别按 block 取整。容量搜索不会
超过 `--max-batch-size`。

#### 对齐 vLLM 的运行时预留

vLLM 会预先分配 paged KV 池，不是只按当前活跃请求逐步增加 cache。部署目标为
vLLM 时，可以选择对应的显存策略：

```bash
python3 -m fakegpu plan-serving \
  --model-dir /mnt/z/models/Qwen/Qwen3-0.6B \
  --active-sequences 16 \
  --max-batch-size 64 \
  --prompt-tokens 4096 \
  --generated-tokens 256 \
  --runtime vllm \
  --kv-cache-strategy paged \
  --kv-cache-block-tokens 16 \
  --target-profile "$TARGET_GPU_PROFILE" \
  --memory-utilization 0.92 \
  --json build/vllm-serving-plan.json
```

自动模式采用 vLLM V1 的计算方式：model executor 申请的显存减去 profile
得到的非 KV 显存，再向下取整为完整 cache block。报告会区分请求实际需要的
KV 与预留池，并给出 `num_gpu_blocks`、cache token 容量、block 取整余量、
初始化是否可行，以及 `max_model_len` 下的并发容量。若已经取得同配置 vLLM
启动 profile，可用 `--vllm-non-kv-cache-memory-bytes` 传入权重、activation
峰值、非 PyTorch 分配和 CUDA graph 的合计值，替代 FakeGPU 的非 KV 建模值。
`--vllm-kv-cache-memory-bytes` 用于指定每张 GPU 的 cache 大小；与 vLLM
一致，该选项会使 `--memory-utilization` 不再参与 cache 大小计算。

未指定 `--memory-utilization` 时，vLLM 模式使用 `0.92`，与当前
[vLLM CacheConfig 文档](https://docs.vllm.ai/en/latest/api/vllm/config/cache/)
一致。需要固定软件版本时，建议显式填写该值。预算公式对应 vLLM 文档中的
[GPU worker profile 流程](https://docs.vllm.ai/en/latest/api/vllm/v1/worker/gpu_worker/)；
初始空闲显存、其他进程、tensor/pipeline parallelism、hybrid cache group、
allocator 碎片和版本相关 kernel 仍需在相同软件栈上观测。Research manifest
覆盖自动计算与显式 cache 两种模式。Speculative decoding 目前只适用于 generic
运行时模型；vLLM 专用的 speculative scheduler 和 cache manager 尚未纳入估算。

指定一个独立的自回归 draft checkpoint，即可估算 speculative decoding 显存：

```bash
python3 -m fakegpu plan-serving \
  --model-dir /models/target \
  --draft-model-dir /models/draft \
  --active-sequences 8 \
  --max-batch-size 32 \
  --prompt-tokens 4096 \
  --generated-tokens 256 \
  --speculative-tokens 5 \
  --speculative-acceptance-rate 0.7 \
  --kv-cache-strategy paged \
  --target-profile a100 \
  --json build/speculative-serving-plan.json
```

报告会同时保留 target 与 draft 权重和两套 KV cache，加入保守的 lookahead
slot，并比较 target verification 与 draft proposal 的临时显存。接受率用于计算
每次 target 调用的预期输出 token 数，不会改变显存峰值，也不表示端到端加速比。
两个模型必须具有相同的 vocabulary 大小；checkpoint header 无法证明 token ID
完全一致，因此 tokenizer identity 仍标记为未验证。

每份同构或混合请求的 serving 报告还会生成与路径无关的
`workload_signature`。该签名涵盖 target/draft 架构与权重存储、请求 shape、
KV/prefill 参数和 speculative 配置，不包含绝对模型路径与设备容量。使用
`calibrate verify` 前，可将同一字段写入观测报告；校准门禁会比较签名，并将
`target.profile` 作为独立维度检查，因此 proposal 长度或 GPU profile 不一致的
观测数据不会通过验证。

对于长度不同的 chat、RAG、completion 或 summarization 请求，可提供一个按
准入顺序排列的请求清单：

```json
{
  "schema_version": "fakegpu.serving_requests.v1",
  "requests": [
    {
      "id": "chat-a",
      "prompt_tokens": 4096,
      "generated_tokens": 256,
      "prefix_group": "system-prompt",
      "shared_prefix_tokens": 1024
    },
    {
      "id": "chat-b",
      "prompt_tokens": 8192,
      "generated_tokens": 512,
      "prefix_group": "system-prompt",
      "shared_prefix_tokens": 1024
    },
    {
      "id": "completion",
      "prompt_tokens": 2048,
      "generated_tokens": 1024
    }
  ]
}
```

```bash
python3 -m fakegpu plan-serving \
  --model-dir /models/example \
  --requests serving-requests.json \
  --max-batch-size 64 \
  --prefill-chunk-tokens 512 \
  --prefill-concurrency 2 \
  --kv-cache-strategy paged \
  --target-profile a100 \
  --memory-utilization 0.9 \
  --json build/mixed-serving-plan.json
```

清单模式会分别计算每个请求，同名 prefix 分组只保存一次，并在不改变请求顺序的
前提下接纳能够放入显存的最长清单前缀。报告包含已接纳和被拒绝的请求 ID、每个
请求的临时显存、并发 prefill 中各组件的显存上界、分组 KV segment 和容量余量。
同组请求必须使用相同且大于零的 `shared_prefix_tokens`；共享 prefix 只支持
dynamic 或 paged KV 存储。命名分组视为已经命中并驻留在 cache 中；报告不预测
cache 填充、命中概率或 eviction 行为。

请求到达时间、cache eviction、preemption 或调度器重排、tensor parallelism、
自适应 speculative 调度、KV 回退 workspace、吞吐量和延迟会列入未建模项。
取得同配置的在线服务观测前，`validation_status` 保持为 `Modeled`，
`accuracy.status` 保持为
`uncalibrated`。

### 分析仓库或模型

```bash
# 查找 GPU 入口、依赖、原生源码和兼容性风险。
python3 -m fakegpu analyze-repo .

# 估算 checkpoint、KV cache、临时 tensor、adapter 和 MoE 显存。
python3 -m fakegpu estimate-llm \
  --model-dir /models/example \
  --batch-size 1 \
  --prompt-tokens 128 \
  --generated-tokens 32 \
  --dtype bfloat16 \
  --kv-cache-strategy paged \
  --kv-cache-block-tokens 16 \
  --target-profile a100 \
  --json build/llm-estimate.json

# 比较 diffusion 生成阶段和显存优化选项。
python3 -m fakegpu estimate-diffusion --list-profiles
python3 -m fakegpu estimate-diffusion \
  --model-profile stable-diffusion-xl-base-1.0 \
  --height 1024 --width 1024 --batch-size 4 \
  --attention-backend sdpa --vae-slicing \
  --offload model --target-profile a100 \
  --json build/diffusion-estimate.json

# 检查本地 Diffusers pipeline，不加载 tensor payload。
python3 -m fakegpu estimate-diffusion \
  --model-dir /models/pixart-or-flux \
  --height 1024 --width 1024 --text-tokens 300 \
  --dtype bfloat16 --attention-backend sdpa \
  --offload model --target-profile a100 \
  --json build/local-diffusion-estimate.json

# 根据能力 manifest 检查源码和已构建原生库的导出符号。
python3 -m fakegpu capabilities \
  --source-root . \
  --build-dir build \
  --strict
```

LLM 估算器只读取 safetensors header，不会把 checkpoint 权重加载到内存。
`--kv-cache-strategy` 可选 `dynamic`、`static`、`quantized` 或 `paged`；
JSON 报告会分别列出逻辑存储量、量化节省量、static 预留、paged block 额外占用
和可选的 sliding-window 上限。量化 cache 默认将最近 128 个 token 保留为计算
dtype，可通过 `--kv-cache-residual-tokens` 调整。
MHA、GQA 和 MQA 使用独立的 key/value 存储。模型配置同时包含
`kv_lora_rank`、`qk_nope_head_dim`、`qk_rope_head_dim` 和 `v_head_dim`
时，估算器会识别 MLA，并按压缩 KV latent 与独立 RoPE 分量计算 cache 字节。
MLA backend workspace 和 projection absorption 与运行时有关，仍需校准。

Diffusion 估算器分别计算 text encoding、重复 denoising 和 VAE decode 阶段。
使用 `--model-dir` 时，它只读取 `model_index.json`、组件 `config.json` 和选定
safetensors 文件的 header，不会导入远端自定义代码，也不会读取 tensor payload。
checkpoint 存储字节和指定 dtype 下的运行时权重字节会分别报告。
本地声明的 Euler/PNDM scheduler 配置决定实际 denoiser 调用数；未覆盖或未指定
scheduler 时 `denoiser_evaluations` 为 `null`，请求的 inference steps 单独保留。
内置 `pixart-sigma-xl-2-1024-ms` profile 与两个 Stable Diffusion UNet profile
一起提供固定版本的 Transformer 示例。

估算器会区分 UNet、带交叉注意力的 patch Transformer（DiT/PixArt）以及
SD3/Flux 类联合注意力 Transformer。图像 token 数会结合 VAE 缩放、patch size
和 Flux latent packing 计算；CFG 只在需要正负分支批次的架构上使 denoiser batch
翻倍。`--weight-variant fp16|bf16|fp32` 可在本地目录包含多套权重时指定要检查的
文件族。

`--offload model`、`--attention-slicing`、`--vae-slicing` 和
`--vae-tiling` 对应 Diffusers 中常见的显存选项。获得同配置的真实 GPU
对比数据前，报告状态保持为 `Modeled`，`accuracy.status` 为 `uncalibrated`，
也不会生成没有观测依据的误差百分比或预测区间。

<p align="right">(<a href="#readme-top">返回顶部</a>)</p>

## 命令参考

### 微调总时间与显存预估

`estimate-finetune` 读取本地模型元数据，适配 Hugging Face Trainer/PEFT、
LLaMA-Factory 和 Axolotl 配置，无需加载模型权重或导入训练框架。支持单卡
全量、LoRA、4-bit QLoRA，输出 optimizer step 数、梯度累积、可训练/冻结参数、
激活与工作区显存，以及给定数据规模和 epochs 的**训练循环总耗时**。
`max_steps` 优先于 epochs。样本数指过滤、切分及 packing 后的训练序列数；
序列长度包括模板 token 与 padding，不能直接把原始文档行数当作 packed 序列数。
可用 `--max-steps -1` 清除配置中的步数限制，按指定 epochs 估算。

```bash
python -m fakegpu estimate-finetune \
  --config examples/finetuning/huggingface-lora.yaml \
  --model /path/to/Qwen3.5-0.8B --text-only \
  --profile "$TARGET_GPU_PROFILE" --num-samples 10000 --epochs 3 \
  --sequence-length 128 --json estimate.json
```

三类框架的估算示例见 [`examples/finetuning/`](examples/finetuning/)。配置适配经过 CPU
测试，不代表所有框架与运行环境组合都已完成真机基准测试。分布式/offload、尚未覆盖的
优化器或 adapter 策略会明确报错；分布式显存规划继续使用 `plan-training`。
Qwen3.5 的线性与完整 attention 分层计算，DeltaNet backward workspace、可选
快速内核和 MoE dispatch 仍属部分解析覆盖，未校准结果不能保证不会 OOM。
`--text-only` 显式选择多模态 checkpoint 的文本骨干。

`profile-finetune-data` 全量扫描本地 JSONL 的每条记录，统计内容摘要、token 长度、
截断、padding 与处理后的序列数。原始 `text` 或 `messages` 使用本地 tokenizer，
计数表示所选预处理情景；通用 `--packing concatenate` 只估算拼接后的 token 预算，
不复现框架的 packing 算法。要使用实际训练集计数，应导出最终 `input_ids` 并加上
`--processed`；此模式保留序列边界，拒绝超过长度上限的记录。可选的
`attention_mask` 和 `labels` 用于统计 padding 与监督 token。

```bash
python -m fakegpu profile-finetune-data \
  --data /path/to/processed-train.jsonl --format input_ids --processed \
  --sequence-length 128 --json dataset.json
python -m fakegpu estimate-finetune \
  --config examples/finetuning/huggingface-lora.yaml \
  --model /path/to/Qwen3.5-0.8B --text-only \
  --profile "$TARGET_GPU_PROFILE" --dataset-report dataset.json \
  --epochs 3 --max-steps -1 --json estimate.json
```

`--dataset-report` 同时绑定样本数和序列上限，替换配置中的预估样本数，并拒绝冲突的
显式覆盖；报告长度上限必须与训练配置一致。`--source-framework` 仅记录来源标签，
不能证明框架已执行。Packed 训练需要最终处理后的序列计数，不能使用原始行数或
通用拼接情景代替。

`run-finetune` 在一张物理 CUDA 显卡上调用已安装的 HF Trainer/PEFT、LLaMA-Factory 或 Axolotl
原生流水线，支持本地未量化文本 checkpoint、无 packing 的全量微调、LoRA 与
bitsandbytes 4-bit QLoRA。输入应为
包含数据和输出路径的完整原生配置，相对路径以配置文件目录解析。报告记录原生
预处理、有效训练数据、实际 batch、优化器更新、allocator 峰值、评估/保存事件与
最终模型保存。Warmup 不计入稳态步骤样本，但保留在总墙钟时间中；该命令会执行
原生配置要求的训练。

`observation.updates[].batches` 记录每个实际训练 microbatch 的形状、从 1 开始的
epoch 位置、token 槽位、非 padding tokens，以及常规因果移位前后的有效 labels。
`observation.batch_profile` 核对总数，并按完整且有序的梯度累积窗口分组耗时；混合
形状与不完整窗口分别保留。每组至少有两个稳态 update 才标记 `sufficient`，这仅
表示样本数量充足，不代表精度认证。缺失或非二值 attention mask 的 token 数保持未知，
position IDs 的重置也不代表原始 packed 样本边界。统计开销单独记录并从 update
耗时中扣除，总墙钟时间仍包含该开销；同步观测使用独立校准身份。

`validate-finetune-windows` 使用独立训练报告验证动态窗口耗时预测。至少提供两份
模型、数据、软件及原生执行设置相同的独立校准报告；每个完整有序窗口，在每份
校准报告中剔除全局 warmup 和该窗口首次出现后，仍须有两个样本。各进程均值
等权聚合，缺少覆盖的窗口直接拒绝。新报告记录 run UUID、PID 与 UTC 开始时间，
用于发现意外重复采样。

只预测 holdout 已记录的稳态窗口；holdout 耗时仅用于算误差，不参与校准。
该命令校验历史证据，不加载当前权重，也不认证当前环境。它不推断未来 shuffle
顺序、warmup、总墙钟时间或动态 VRAM；窗口统计相同不表示完整输入等价。
周期 evaluation/save 调度需要下方显式的事件上下文模式；原生 packing 与 MoE
窗口校准仍未支持。
```bash
python -m fakegpu validate-finetune-windows \
  --calibration-run calibration-1.json --calibration-run calibration-2.json \
  --holdout-run holdout.json --json window-validation.json
```


`observation.phase_events` 记录实际评估/保存调用树，包括训练开始评估、周期
checkpoint 和框架最终调用；阶段总量只累计根事件。账本区分原始墙钟时间与
事件统计开销，记录真实评估 batch/内容指纹和保存后存在的文件。文件清单不代表
实际磁盘写入量或持久化完成时间。update 的 `preceding_event_ids` 指向上次更新
之后发生的事件。

`validate-finetune-events` 用独立训练报告验证评估/保存子总时间。至少提供两份
校准报告；开始、首次、重复和最终事件分别匹配，重复事件在每份校准报告中至少
需要两个样本。进程均值等权聚合，缺少覆盖直接拒绝。首版限无 packing 的 dense
文本模型，支持 loss-only 且无自定义 metrics 的评估，以及本地模型/adapter 或
完整可恢复 checkpoint 保存。
它不推断未来事件次数或完整流水线时间：保存可能改变后续训练的 allocator/cache
状态。

```bash
python -m fakegpu validate-finetune-events \
  --calibration-run calibration-1.json --calibration-run calibration-2.json \
  --holdout-run holdout.json --json event-validation.json
```

`validate-finetune-windows --event-context` 还会匹配训练窗口之前的实际事件历史。
它分别保留最近的评估和 checkpoint 边界，包括有序调用、工作量、首次/重复阶段，
以及各边界之后已完成的 optimizer updates。新的评估不会抹去之前保存的上下文。
报告必须包含事件账本且实际硬件一致；事件支持范围与 `validate-finetune-events` 相同。

剔除全局 warmup 和每个“窗口＋上下文”组合的首次出现后，每份校准报告仍须有
至少两个样本。这验证周期事件后重复出现的窗口，不预测第一次保存的恢复耗时，
也不证明更早历史已无影响或完整训练时间可预测。评估/保存本身的耗时仍单独统计。

```bash
python -m fakegpu validate-finetune-windows --event-context \
  --calibration-run calibration-1.json --calibration-run calibration-2.json \
  --holdout-run holdout.json --json event-window-validation.json
```

增加 `--epoch-context` 可同时匹配每个 microbatch 在 epoch 内的实际位置，区分
包含新一轮取数或 worker 启动的同形窗口。它使用完整有序、从 1 开始的 microstep
位置，不绑定绝对 epoch 编号。报告必须有 epoch 元数据；仍剔除 warmup 和组合首次
出现，并要求足够的独立样本。无周期事件时可单独使用，有周期事件时与
`--event-context` 一起使用：

```bash
python -m fakegpu validate-finetune-windows --event-context --epoch-context \
  --calibration-run calibration-1.json --calibration-run calibration-2.json \
  --holdout-run holdout.json --json epoch-window-validation.json
```

`plan-finetune-pipeline` 从校准运行中完整观测到的 epoch 推导未来轮次或更新次数，
在目标训练启动前生成计划。`estimate-finetune-pipeline` 使用至少两次独立校准，
组合 setup、warmup、首次窗口、训练窗口、评估、checkpoint、Trainer 间隙与收尾。
新运行报告提供互不重叠的时间账本，分别保留原始墙钟时间及已测统计开销。计时止于
原生调用及最后 CUDA 同步，不包含 Python 进程启动、报告构造或 CLI 写盘。
时间区间由各部件进程均值的极值组合而成，不是置信区间；任一部件缺少独立覆盖
都会明确拒绝预测。

未来调度首版支持无 packing、保留尾批次的顺序文本数据：HF Trainer 5.6.0 和
LLaMA-Factory 0.9.5 / Transformers 5.6.0 要求 `disable_shuffling: true`；
Axolotl 0.18.0 / Transformers 5.14.1 要求 `curriculum_sampling: true`。
会核对实际 batch 顺序、评估/保存调度、小数轮次及末尾事件。数据、模型、硬件和
执行设置须匹配校准；改变数据行数需要新的匹配校准。日志须关闭或每次 update
记录；checkpoint 轮转删除和最佳模型重载仍需要独立支持。

```bash
python -m fakegpu plan-finetune-pipeline \
  --run-report calibration-1.json --epochs 30 --json future-plan.json
python -m fakegpu estimate-finetune-pipeline \
  --calibration-run calibration-1.json --calibration-run calibration-2.json \
  --plan future-plan.json --memory-budget-gib 24 --reserve-gib 1 --json budget.json
python -m fakegpu validate-finetune-pipeline \
  --calibration-run calibration-1.json --calibration-run calibration-2.json \
  --holdout-run holdout.json --json validation.json
```

默认随机采样和更换训练数据可使用显式的经验迁移预算。程序读取原生 prepared
dataloader，在 CPU 上计划目标轮次内的 sampler/collator 输出，并在校准训练中
逐批核对行号及输入张量 SHA256。上述 HF/Factory 版本配合 Accelerate 1.11.0，
Axolotl 配合 Accelerate 1.13.0；采样使用实际 data seed 加 epoch。
Axolotl 0.18.0 不会把 YAML 的 `data_seed` 转发给 Trainer。

```bash
python -m fakegpu calibrate-finetune \
  --config target-training.json --framework huggingface \
  --profile "$TARGET_GPU_PROFILE" --python /path/to/framework/python \
  --cuda-device 0 --workspace ./calibration-target \
  --calibration-steps 24 --warmup-steps 2 --epochs 3 \
  --timeout-seconds 600 --json calibration.json
python -m fakegpu budget-finetune-workspace \
  --workspace ./calibration-target --epochs 2 --json revised-budget.json
```

工作流固定启动两次独立原生进程，明确限制校准步数和运行时间，默认各自使用新的
空 kernel 缓存目录。保留所有尝试，用 SHA256 封存报告与预测，中断后可加 `--resume`。
复用前核验成功产物，不隐式增加校准次数，也不因误差较大而重跑。
纯 CPU 重预算无需 GPU 或框架环境，但不能超过已保存的采样计划范围。
工作区需保留原始绝对路径，并放在被整体读取的输入目录（如模型或本地数据目录）之外；
嵌套路径会在探测运行环境或训练之前拒绝。
首版支持有限本地数据，工作区依赖 POSIX 进程及文件锁语义。

通过重复的 `--reuse-calibration-run PATH` 可复用另一份数据的兼容训练证据。
启动和收尾仍由目标数据的两次新校准提供，不按样本数比例放大。
训练分组保留有序张量形状、累积尾窗、epoch 边界、warmup、形状首用及事件上下文；
不同 token、mask、监督分布之间的成本复用是**经验近似**，报告保留完整描述符分布。
每组至少两个独立进程，重复组在每进程至少两次；缺少覆盖时返回退出码 1 和缺口清单，
不生成总预算。缩短时长也可能引入未校准的终止位置，仍须重新检查覆盖。
显存独立报告完整校准进程峰值包络，不保证长跑组合或更小显卡不会 OOM。

也可用 `run-finetune --planning-epochs N` 或 `--planning-max-steps N` 保存 CPU 计划，
再分别调用 `plan-finetune-transfer`、`estimate-finetune-transfer`、
`validate-finetune-transfer` 生成计划、预算和独立 holdout 比较。
既有严格 pipeline 命令保持原匹配规则。streaming、自定义采样器及自动
batch size 调整仍未开放。

长度分组时，HF/LLaMA-Factory 配置 `train_sampling_strategy: group_by_length`，
Axolotl 配置 `group_by_length: true`，再向 `calibrate-finetune` 或 `run-finetune`
显式加入 `--length-grouping-seed 123`。它保留原生 Trainer 的分组算法，以独立 CPU
生成器使用 `123 + epoch` 种子；该选项会改变 sampler 的随机流。依赖全局 RNG 的原生
长度分组不能直接用于可复现未来计划。必须指定规划范围。可提供一个有限评估数据集：
评估使用独立生成器，每次调用都使用同一显式种子，persistent worker 同样保持固定顺序，
不推进训练 sampler。评估分组策略及长度 SHA 纳入校准身份；拒绝自定义评估 sampler
与提前准备的 dataloader。
sampler plan v2 将完整有序分组长度及分组 batch size 保留在校准身份中；不同长度序列
需有自己的证据。每组仍须有两个独立进程和足够重复观测，短校准可能无法覆盖多种形状。

[packing 语义审计](tests/native/finetune_packing_semantics.py) 在极小的真实 Qwen3.5 模型中
改变前一段，检查后一段的输出与梯度，并提供纯 attention 对照。实测普通 HF/Factory
混合路径在分块 mask 和重置位置后仍有跨段影响；所测 Axolotl patch 与 Transformers
5.14.1 的 decoder 接口不兼容。这是普通框架路径的内核诊断。版本与保留结果
见 [`refactor.md`](refactor.md)。

[分段参考审计](tests/native/finetune_segment_reference.py) 检查项目自有的 Qwen3.5
分段接口：每段 linear attention 使用空的卷积和递归状态，并校验分块 mask、padding
及 causal label 边界。逐层输出和梯度与独立原生序列对照，同时检查 checkpoint 重算
与模型保存恢复。对于 dense `qwen3_5_text` LoRA，可向 `run-finetune` 或
`calibrate-finetune` 显式加入 `--packing-seed 123` 选择此参考路径；必须指定规划范围、
关闭评估并启用原生 packing：Factory 设置 `packing: true` 和 `neat_packing: true`，
Axolotl 设置 `sample_packing: true`。HF processed 行另须提供 `position_ids`，
`attention_mask` 使用连续正整数 segment IDs，右侧 padding 为零；后续各段首 label 忽略，行首 label 本身由 causal shift 移除。
原生 source sampler 使用独立 seed＋epoch，原生 packer、尾批与丢弃行为保留。
sampler plan v3 记录完整 epoch bins、逻辑序列数、实际张量行数、分段几何、dtype
与消费输入 SHA。预算保留相同数据及 packing seed 的身份，不同数据需要独立校准。
此路径逐段执行递归计算，不承诺 varlen 内核吞吐；full/QLoRA packing 与 grouped
packing 未覆盖。PEFT 直接调用 forward 的回归见[原生审计](tests/native/finetune_segment_peft.py)。
[完整 packing 预算证据](tests/data/finetune_packing_budget_evidence.json) 保留四个原生场景、
预测误差与 allocator 低估。原生 packing 报告须使用 sampler-aware transfer 命令；
旧固定形状外推不能把其 source rows 当作实际训练行数。

校准工作区将 Axolotl prepared 数据及显式配置的 Factory tokenized 数据隔离到自身
`prepared/`，从已记录的原始输入生成，保留外部缓存。恢复时拒绝原始输入变更；
普通 `run-finetune` 保持原生缓存策略。

显存结果为同一 GPU 和 allocator 上已覆盖工作量的完整运行 allocated/reserved 峰值
包络，不相加各窗口峰值，也不代表已投射到一张更小的物理卡。
`--reserve-gib` 是用户指定的余量；落在包络内不保证不会 OOM。
`validate-finetune-pipeline` 单独报告 holdout 时间误差和显存低估；实际分配失败
通过另外的真实训练验证。

`run-finetune --cache-regime empty_kernel_cache` 要求显式设置五个互不重叠、已存在
且为空的目录：`TRITON_CACHE_DIR`、`TORCHINDUCTOR_CACHE_DIR`、`CUDA_CACHE_PATH`、
`TORCH_EXTENSIONS_DIR`、`PYTORCH_KERNEL_CACHE_PATH`。
`populated_kernel_cache` 记录其中全部文件的相对路径、大小和 SHA256；每次独立
运行应复制同一份种子到新目录。runner 不创建、清理或预热缓存。这仅控制指定
目录，不代表 OS 文件缓存或所有库缓存均受控；默认 `uncontrolled` 不作缓存状态
承诺，也不能与受控校准混用。文件清单不证明实际 cache 命中或外部依赖完整：
Triton group 元数据可能仍通过绝对路径引用原缓存，必须保留并固定这些文件；
本轮验证另外冻结、核验了该依赖。

Unpacked HF 原生入口接收平铺配置及每行恰好包含 `input_ids`、`attention_mask`、`labels` 的
processed JSONL：三个等长整数数组、二值 attention mask，padding 前长度为 2 到
`sequence_length`；本地 tokenizer 须已有 pad token，不隐式分词或截断。使用 [原生 LoRA 样例](examples/finetuning/huggingface-native-lora.yaml)
并向 `run-finetune` 传入 `--framework huggingface`；既有定长 `probe-finetune` 仍可使用。

[完整流水线验收记录](tests/data/finetune_pipeline_validation_evidence.json) 汇总三框架
30 个原生进程，包含独立的 allocator OOM 对照。分阶段误差、缓存条件及未覆盖范围
见 [`refactor.md`](refactor.md)。

[采样与迁移验收记录](tests/data/finetune_transfer_validation_evidence.json) 另含 Blackwell GPU
上的 18 个 Qwen3.5-0.8B 原生进程：三框架的 25 → 73 条数据迁移，以及随机采样和周期
eval/save 组合。每组仅一次独立 holdout，保留分阶段误差和覆盖不足记录，不能视为通用
精度或 OOM 安全保证。

[Qwen3.5-2B 验收](tests/data/finetune_qwen2b_evidence.json) 增加 512/1024-token LoRA
与 512-token NF4 QLoRA，均启用非重入梯度检查点；每条件两次校准、两次独立 holdout。
GPU 1 上六次总时间误差为 0.054%–1.578%，不推广为其他数据或设备的精度保证。

大型报告和计划可通过原有 `--json` 和输入路径选项使用 `.json.gz`。
压缩采用流式写入、原子替换和可重复字节；普通 JSON 与 stdout 格式保持兼容。
原生规划器复用刚完成的全量数据扫描，仍对每个计划批次独立核验两次。
这减少重复工作；精确计划的大小仍随声明的规划范围增长。

支持标准梯度检查点。LLaMA-Factory 使用 `disable_gradient_checkpointing: false`，
并通过 `use_reentrant_gc: true` 或 `false` 选择实现；Axolotl 使用
`gradient_checkpointing: true` 与 `gradient_checkpointing_kwargs: {use_reentrant: true}`
（也可将 `use_reentrant` 设为 `false`）。程序从加载后的模型核验实际检查点与量化设置，并纳入校准身份；
改变这些设置后需要重新校准。

原生文本训练需要文本 checkpoint，估算器的 `--text-only` 不会为原生训练转换原始
多模态权重。对于本地 Qwen3.5，先在 CPU 上导出并验证独立文本 checkpoint，
同时生成用于框架集成检查的合成 Alpaca 数据：

```bash
python tests/native/prepare_finetune_fixture.py \
  --model /path/to/Qwen3.5-0.8B \
  --output-dir /tmp/fakegpu-finetune/qwen35-text \
  --dataset-dir /tmp/fakegpu-finetune/data
```

导出时使用支持 `Qwen3_5ForCausalLM` 的 Transformers 环境。原生示例针对
LLaMA-Factory 0.9.5 / Transformers 5.6.0 和 Axolotl 0.18.0 / Transformers 5.14.1。
分别在独立环境安装对应框架及兼容的 CUDA PyTorch、PEFT、数据处理依赖。
配置使用上述路径，输出目录必须为新目录或空目录；再次运行前选择新的
`output_dir`。Axolotl 的预处理缓存单独保留在 `/tmp/fakegpu-finetune/axolotl-prepared`。

```bash
CUDA_VISIBLE_DEVICES=1 python -m fakegpu run-finetune \
  --config examples/finetuning/axolotl-native-lora.yaml --framework axolotl \
  --profile "$TARGET_GPU_PROFILE" --warmup-steps 2 --output run.json
python -m fakegpu estimate-finetune \
  --run-report run.json --epochs 3 --max-steps -1 --json estimate.json
```

LLaMA-Factory 使用 `--framework llamafactory` 和
[`llamafactory-native-lora.yaml`](examples/finetuning/llamafactory-native-lora.yaml)。应在**同一 Python
环境**复用 `--run-report`：CLI 会核对当前本地权重、模型配置及软件版本与执行记录
的身份一致性。有效数据内容摘要和实测形状仍绑定在报告中，GPU profile 默认沿用
报告值。上述旧 `estimate-finetune` 单报告接口要求固定形状的完整 batch；其原生
流水线总耗时仅在相同数据和本地
缓存状态、无周期性评估或 checkpoint 保存时，复用一次实测的启动、warmup 与最终
保存开销。改变 `--num-samples` 只提供训练循环情景，不外推未测量的数据准备与
加载时间。这些情景不是置信区间，也不包含 Python 进程启动或下载。

512-token NF4 QLoRA 与梯度检查点示例见
[`llamafactory-native-qlora.yaml`](examples/finetuning/llamafactory-native-qlora.yaml) 和
[`axolotl-native-qlora.yaml`](examples/finetuning/axolotl-native-qlora.yaml)。两者启用
double quantization 与 BF16 compute/storage，需要在对应框架环境安装 bitsandbytes。
使用已导出的 tokenizer 生成较长数据，无需再次导出模型：

```bash
python tests/native/prepare_finetune_fixture.py \
  --model /tmp/fakegpu-finetune/qwen35-text --dataset-only \
  --dataset-dir /tmp/fakegpu-finetune/data-long \
  --sequence-length 1024 --num-samples 64
```

fixture 参数指定并检查原始数据的最小长度；框架随后按配置截断到 512 或 1024
tokens，运行报告记录实际采用的序列和 batch。

独立校准与复测进程可通过
[`tests/native/finetune_framework_matrix.py`](tests/native/finetune_framework_matrix.py) 运行。
矩阵沿用原生配置的序列长度、microbatch、梯度累积与 seed；可分别指定校准与复测步数：

```bash
python tests/native/finetune_framework_matrix.py \
  --framework axolotl --config examples/finetuning/axolotl-native-qlora.yaml \
  --python /path/to/axolotl/venv/bin/python \
  --output-dir /tmp/fakegpu-finetune/axolotl-qlora-matrix \
  --gpu-index 1 --calibration-steps 6 --warmup-steps 2 \
  --holdout-runs 2 --holdout-steps 16
```

步数包含 warmup。默认仍为 6 次校准更新、2 次 warmup，以及三次各 32 次更新的复测。
每次训练使用独立输出目录；矩阵保留原 seed，复制配置前解析本地相对路径。
时间预测调用生产估算器，并使用实际 microstep 计数，包含 epoch 末尾不完整的累积窗口。

[原生框架验证归档](tests/data/finetune_framework_validation_evidence.json) 保留了
此前 128-token Qwen3.5-0.8B LoRA 在 Blackwell GPU 上的两框架结果，各含三次独立完整 epoch 复测。
整体时间最大误差为 Factory **3.931%**、已有编译缓存的 Axolotl **1.125%**。
归档也保留首次运行校准外推到后续缓存进程时 **364.885%** 的误差：首次 update 耗时
**66.542 秒**。目前不会自动核验 cache/JIT 状态；模型和软件签名相同不能保证这部分
固定开销可复用。精确配置、版本、显存结果及未覆盖范围见 [`refactor.md`](refactor.md)。

[扩展验证归档](tests/data/finetune_extended_validation_evidence.json) 覆盖两框架的六组
配置，包括 512/1024 tokens、batch 1/2、梯度检查点与原生 NF4 QLoRA。每组包含
一次 6-update 校准与两次独立 16-update 复测，每个进程前 2 次更新为 warmup，
共 18 个测量进程。各组均先短跑预热，并保留共享缓存。精确结果和配置适用范围
见 [`refactor.md`](refactor.md)。

已有真实显卡时，可在**同一 Python 环境**中先采样，再外推数据量与 epochs：

```bash
CUDA_VISIBLE_DEVICES=1 python -m fakegpu probe-finetune \
  --config examples/finetuning/huggingface-lora.yaml \
  --model /path/to/Qwen3.5-0.8B --text-only \
  --profile "$TARGET_GPU_PROFILE" --warmup-steps 2 --measure-steps 5 \
  --output observation.json
python -m fakegpu estimate-finetune \
  --config examples/finetuning/huggingface-lora.yaml \
  --model /path/to/Qwen3.5-0.8B --text-only \
  --profile "$TARGET_GPU_PROFILE" --num-samples 10000 --epochs 3 \
  --observation observation.json --json calibrated.json
```

内置 probe 使用 Hugging Face Trainer 和固定长度的合成算术文本，要求 CUDA
PyTorch、支持模型架构的 Transformers、Accelerate；adapter 另需 PEFT，QLoRA
另需 bitsandbytes。观测绑定模型、显卡、软件版本、精度、adapter、attention、
batch、长度与累积设置；保留启动/稳态显存峰值，计时包含取 batch 与优化器更新。
它不验证收敛，也不代替其他框架的实测。预测耗时不含数据准备、模型加载、评估与
保存 checkpoint；解析情景范围与实测样本极值均不是统计置信区间。
采样与复用观测时会对本地 checkpoint 文件计算内容摘要，同路径替换权重会使
旧校准失效；大模型因此会增加启动时的文件读取开销。

[Qwen3.5-0.8B 验证记录](tests/data/finetune_validation_evidence.json) 保留了
Blackwell GPU 上全量、LoRA、bitsandbytes QLoRA 的独立校准与复测，以及未校准
解析误差。这些短跑不能证明更长或不同配置的精度；复现入口为
[`tests/native/finetune_matrix.py`](tests/native/finetune_matrix.py)。

完整功能验收矩阵与后续阶段见 [`refactor.md`](refactor.md)。

`benchmark-serving` 测量已运行的 completion 服务，要求支持 vLLM 的 `ignore_eos`
和最终流式 usage 字段。显式 token-ID 清单指定到达时间与输出上限；报告保留 SSE 事件、
失败、客户端排队与首个非空文本延迟，不重试请求，也不推断设备阶段峰值。
`--model` 应填写服务端配置的模型名称。

```bash
python -m fakegpu benchmark-serving \
  --base-url http://127.0.0.1:8000/v1 --model local-model \
  --requests examples/serving/online-requests.json \
  --concurrency 4 --repetitions 3 --json build/online.json.gz
```

[真实 serving 验收](tests/data/serving_native_evidence.json) 包含 20 个 8K/32K Transformers
进程，以及 prefix cache 关闭/开启时的 72 个混合 vLLM 请求。32K 的 allocated 两阶段
误差为 2.02%/7.34%，reserved decode 低估 24.07%；张量公式不能据此保证 allocator 或
OOM 安全。缓存条件、首轮开销及所有样本均保留在记录中。

缓存特征 U-Net 训练支持 full、LoRA 和可选 `--ema-decay`。
`plan-diffusion-training` 绑定本地权重与 FP32 缓存张量的完整 SHA；
`run-diffusion-training` 使用一个真实 CUDA GPU、BF16 autocast、FP32 可训练参数和 AdamW。
VAE/text encoder 训练及原始图像预处理不在预算内。下面的 fixture 生成随机特征，
仅供集成验证；需要兼容的 Diffusers/PEFT 环境，已验证版本记录在证据中。

```bash
python tests/native/prepare_diffusion_fixture.py \
  --model-dir /path/to/stable-diffusion-v1-4 --output-dir /tmp/diff-fixture \
  --num-samples 5 --epochs 3 --method lora --gradient-checkpointing
CUDA_VISIBLE_DEVICES=1 python -m fakegpu run-diffusion-training \
  --plan /tmp/diff-fixture/plan.json --output-dir /tmp/diff-cal-1 \
  --json /tmp/diff-cal-1.json
CUDA_VISIBLE_DEVICES=1 python -m fakegpu run-diffusion-training \
  --plan /tmp/diff-fixture/plan.json --output-dir /tmp/diff-cal-2 \
  --json /tmp/diff-cal-2.json
python -m fakegpu estimate-diffusion-training --plan /tmp/diff-fixture/plan.json \
  --epochs 5 --calibration-run /tmp/diff-cal-1.json \
  --calibration-run /tmp/diff-cal-2.json --json /tmp/diff-budget.json.gz
```

缺少兼容原生观测时，activation 与 reserved 峰值保持未知。预算要求两个独立进程，
且未来每类窗口都有足够重复样本，首次形状开销单独计费。`--cache-regime` 记录 kernel
缓存状态，默认 `uncontrolled`；受控模式要求原生工作流中说明的五个显式缓存目录。
Allocator、GPU UUID、软件、输入内容和执行身份必须一致；实测包络不是物理 OOM 保证。

`validate-diffusion-training` 对照独立 `--holdout-run`；可用
`--max-total-time-error-percent` 和 `--max-memory-underestimate-percent` 设置门槛，
超限返回状态 1。[真实 diffusion 记录](tests/data/diffusion_native_evidence.json) 包含
SD/SDXL generation 和 12 个缓存特征训练进程。六次训练 holdout 的总时间误差为
0.044%–3.185%，allocator 包络未低估；generation VAE allocated 仍低估 12.0%–13.8%，
reserved 最多低估 31.6%，保留这些未通过的结果。

[后续显存精度验收](tests/data/phase_memory_evidence.json)修正了 VAE 上采样形状
缺项，四种分辨率的独立观测中 VAE allocated 误差为 0.045%–1.172%。六个条件各
五次校准后再五次 holdout，共 60 个新进程；显式原生预算的 allocated／reserved
门槛均通过，这组固定输入、BF16 条件的峰值与校准最大值一致。旧的未校准失败保留，
这些结果不代表可迁移到新形状，也不构成物理 OOM 保证。

[扩展显存验证](tests/data/memory_generalization_evidence.json)覆盖 25 个单卡条件、
74 个全新进程：SD 1.4／SDXL、Qwen3-0.6B／1.7B／Qwen2.5-0.5B，FP16／BF16／FP32、
不同 batch、矩形图像、guidance、eager attention、attention／VAE slicing 与 VAE tiling。
结构性修复涵盖 LLM 共享权重、U-Net GEGLU／attention 缓冲、VAE 混合精度升精度及
tile／slice 输出保留。全部解析式 allocated 比较通过预设的绝对误差 20%／低估 10%
门槛；最大绝对误差 10.93%，最大低估 3.58%。四个条件各五次校准后再三次 holdout，
其余 21 个条件各两次独立验证。精确匹配条件的 allocated／reserved 预算在十二次
holdout 中与实测一致；68 次跨条件复用预算均被拒绝。本轮为 experimental 泛化证据，
不新增 `GPU-validated` 行：21 个条件未达到公开结果的五次观测要求，也未评估预测
区间覆盖率与 OOM 边界。优化模式使用已归档的原生验证
探针；该批快照的公开 `phase-sample` diffusion 路径限 SDPA 且无 offload／slicing／
tiling，优化模式的 reserved 包络当时尚未验收；下文公开模式校准补充这部分覆盖。
结论限于已测 GPU、软件和负载。

Allocated 张量存储与 allocator reserved 是不同指标。`calibrate phase-sample`
在一个全新 CUDA 进程中同时采集两者；`phase-estimate` 用至少五个独立进程封存各阶段
实测最大值，`phase-validate` 对照稍后开始的独立运行。每份样本和预算均需新输出路径。

```bash
# plan.json: a compatible local plan-serving or estimate-diffusion report
for i in 1 2 3 4 5; do
  CUDA_VISIBLE_DEVICES=1 python -m fakegpu calibrate phase-sample plan.json \
    --json "/tmp/phase-cal-$i.json"
done
python -m fakegpu calibrate phase-estimate \
  --calibration-sample /tmp/phase-cal-1.json \
  --calibration-sample /tmp/phase-cal-2.json \
  --calibration-sample /tmp/phase-cal-3.json \
  --calibration-sample /tmp/phase-cal-4.json \
  --calibration-sample /tmp/phase-cal-5.json --json /tmp/phase-budget.json.gz
CUDA_VISIBLE_DEVICES=1 python -m fakegpu calibrate phase-sample plan.json \
  --json /tmp/phase-holdout.json
python -m fakegpu calibrate phase-validate --budget /tmp/phase-budget.json.gz \
  --holdout-sample /tmp/phase-holdout.json --max-absolute-error-percent 20 \
  --max-underestimate-percent 10 --json /tmp/phase-validation.json
```

采集支持同构 Transformers dynamic-cache serving，以及本地 SD／SDXL 的 eager／SDPA、
自动 attention slicing、VAE slicing／tiling 及其组合，要求无 offload。eager／SDPA
同时设置 U-Net 与 VAE processor；pipeline attention slicing 仅影响 U-Net。Tiling
将计划中的 `--vae-tile-size` 同时应用到原生 sample／latent tile 限制，不沿用模型
默认尺寸。实际 processor、VAE 开关与 tile 尺寸记录在原生身份中。
计划、所选完整权重和配置、GPU UUID、Torch／CUDA／cuDNN
版本、allocator 与执行实现须匹配。报告分别提供两项指标和原分析预测，不做形状迁移
或隐式安全系数；kernel cache 为 uncontrolled。离线预算／验证仅依赖标准库。默认
门槛为绝对误差 20%、低估 10%，未通过返回状态 1。实测包络不是物理 OOM 保证。

[公开优化模式验收](tests/data/optimized_phase_memory_evidence.json)通过这套 CLI 验证
七个 SD／SDXL 条件，各五次校准、封存预算后再五次 holdout，共 70 个全新原生进程。
210 项阶段×指标 holdout 比较均与 allocated／reserved 校准最大值一致；这组优化模式
的解析式 allocated 最大绝对误差为 6.69%，最大低估为 3.38%。42 次跨模式预算复用与
21 次实际执行配置不匹配均被拒绝。原生 CPU/meta 检查另覆盖 32 种配置与 16 种数值
VAE 解码。结果仍为 experimental：观测包络覆盖率仅描述固定输入和软件下的样本，
未评估 OOM 边界或统计预测区间。

VAE 形状模型计入了通道缩减前的高分辨率上采样卷积，其工作集可能大于后续 block
的输出。SD／SDXL 的 allocated／reserved 原生精度证据单独记录。

FSDP2 `full_shard` 可为 `plan-training` 提供 `--parameter-shapes layout.json`，
内容为 `{"shapes": [[12, 8], [12], [3, 12], [3]]}`，并给出一致的
`--parameter-bytes` 和统一 `--parameter-element-bytes`。按原生每参数第 0 维 chunk
计算各 rank 字节，预算使用最大 rank。未提供形状时保留总量均衡切分近似，不能覆盖
不均匀参数分区；optimizer dtype 和 workspace 假设仍适用，不覆盖自定义 placement。

[版本化原生验收矩阵](tests/data/research_native_evidence.json)记录六组
FP32/FP16/BF16 LoRA／attention CPU_SIM 数值、CPU／GPU 1 上 tiny Qwen3 MoE
路由与梯度，以及两个 CPU rank 的原生 DDP／FSDP2 检查。这些是有限数值与语义
覆盖；物理 TP／PP／CP／EP、多 GPU ZeRO／FSDP 和多机 collective 当前不纳入
项目验收范围，保持未验证。CPU_SIM 不执行任意 CUDA 设备代码，数值 probe 保留严格 unsupported API
检查。主机数值可用 `scripts/test.sh cpu` 重现，本机语义入口见
`tests/native/research_distributed.py --help`。

实验批量运行使用显式 argv、参数网格和重复次数。下面的 CPU 示例将 worker 脚本、
可执行文件、FakeGPU 源码和指定资源环境绑定到稳定运行 ID；顺序执行，每次尝试
保留日志、退出状态、错误、产物 SHA 和数值指标。

```bash
python -m fakegpu plan-experiments --config examples/experiments/cpu-sweep.json \
  --workspace /tmp/research-sweep --json /tmp/research-plan.json
python -m fakegpu run-experiments --config examples/experiments/cpu-sweep.json \
  --workspace /tmp/research-sweep --json /tmp/research-results.json.gz
python -m fakegpu run-experiments --config examples/experiments/cpu-sweep.json \
  --workspace /tmp/research-sweep --resume --json /tmp/research-resumed.json
python -m fakegpu compare-experiments --workspace /tmp/research-sweep \
  --plot /tmp/research-sweep.svg --x size --metric seconds \
  --json /tmp/research-comparison.json
```

恢复跳过已核验成功项；`--resume --retry-failed` 才会为失败或中断创建新尝试。
输入、源码或环境改变需要新工作区。比较可离线运行，各工作区分别统计。仅声明输入
参与核验，外部依赖版本需由实验作者固定，并在原生报告中记录运行环境。命令须在前台
运行。指标路径支持嵌套 JSON key/index；仅绘图需要 Matplotlib，误差棒是观测最小／
最大值，不是置信区间。示例测量 CPU 工作，不代表 GPU 训练吞吐。

[发布回归记录](tests/data/research_release_evidence.json)包含 1734 项通过的
Python 测试（跳过一个 CPU-only build 分支）、原生 CPU 套件、104 个打包模块、
42 个命令帮助和 68 次离线 CLI 功能检查；152 份历史预测逐字节保持一致。

| 命令 | 用途 |
|---|---|
| `fakegpu doctor` | 检查安装、原生库、PyTorch 和 profiles |
| `fakegpu demo` | 执行小型 CPU FakeCUDA 训练步骤 |
| `fakegpu preflight` | 将工作负载执行到指定阶段并判断 fit 或 OOM |
| `fakegpu analyze-repo` | 统计仓库入口和仅支持 GPU 的风险 |
| `fakegpu analyze-kernel` | 检查 CUDA、PTX 和 SASS 资源与运算 |
| `fakegpu estimate-llm` | 估算 decoder 显存、通信量和 FLOP |
| `fakegpu plan-serving` | 规划同构或混合请求准入、chunked prefill 和分组共享 prefix KV 存储 |
| `fakegpu benchmark-serving` | 测量混合流式请求，保留用量、延迟、SSE 事件和失败 |
| `fakegpu plan-experiments` | 展开限额参数网格并检查实际命令 |
| `fakegpu run-experiments` | 运行或显式恢复实验，保留每次尝试 |
| `fakegpu compare-experiments` | 核验原始产物、比较重复观测并可导出图表 |
| `fakegpu estimate-diffusion` | 估算 diffusion 的 text encode、denoise 和 VAE decode 阶段显存 |
| `fakegpu plan-diffusion-training` | 规划缓存特征 U-Net 训练与持久存储 |
| `fakegpu run-diffusion-training` | 在单个真实 GPU 执行缓存特征 U-Net full/LoRA 训练 |
| `fakegpu estimate-diffusion-training` | 用兼容原生观测预算缓存特征训练 |
| `fakegpu validate-diffusion-training` | 对照独立原生 diffusion 训练 holdout |
| `fakegpu estimate-roofline` | 生成与 profile 相关的分析延迟区间 |
| `fakegpu plan-training` | 统一分布式训练配置并估算单 rank 显存 |
| `fakegpu estimate-finetune` | 根据框架配置估算单卡全量/LoRA/QLoRA 的步数、时间与显存 |
| `fakegpu probe-finetune` | 在真实 CUDA 显卡上采集固定形状 Hugging Face Trainer 时间与显存 |
| `fakegpu profile-finetune-data` | 全量扫描本地 JSONL 的 token 长度、截断、padding 与处理后序列数 |
| `fakegpu run-finetune` | 执行 HF Trainer/PEFT、LLaMA-Factory 或 Axolotl 原生训练并记录数据、CUDA 时间、显存及最终保存 |
| `fakegpu validate-finetune-windows` | 使用独立校准与 holdout 训练验证动态窗口耗时 |
| `fakegpu validate-finetune-events` | 使用独立原生事件记录验证评估与 checkpoint 成本 |
| `fakegpu plan-finetune-pipeline` | 从校准顺序数据推导未来原生训练轮次或更新数 |
| `fakegpu estimate-finetune-pipeline` | 估算完整原生执行时间和已覆盖显存包络 |
| `fakegpu validate-finetune-pipeline` | 对照独立原生训练验证完整时间和显存预测 |
| `fakegpu plan-finetune-transfer` | 计划经核验的随机或顺序原生输入 |
| `fakegpu estimate-finetune-transfer` | 估算显式经验形状迁移预算 |
| `fakegpu validate-finetune-transfer` | 对照独立原生运行验证迁移预算 |
| `fakegpu calibrate-finetune` | 在可恢复工作区中运行限额原生校准 |
| `fakegpu budget-finetune-workspace` | 仅用 CPU 对保存的证据重预算 |
| `fakegpu simulate-topology` | 模拟 collective 路由和链路竞争 |
| `fakegpu replay-trace` | 汇总计算、通信、等待和显存时间线 |
| `fakegpu calibrate` | 整理 serving 观测、对比显存报告并执行可靠性门槛检查 |
| `fakegpu capabilities` | 列出或严格检查原生 API 分类 |
| `fakegpu nvidia-smi` | 查看设备、进程、建模拓扑/MIG、健康状态和可靠性事件 |
| `fakegpu metrics` | 导出有数量上限的 Prometheus/JSON 指标和短期内存历史 |
| `fakegpu workspace-profiles` | 验证并查看 workspace 估算 profiles |
| `fakegpu validate` | 执行 JSON、TOML 或 YAML 声明式验证矩阵 |
| `fakegpu coordinator` | 管理分布式模拟 coordinator |
| `fakegpu bandwidth` | 验证模拟 TCP payload 并报告吞吐量 |

使用 `python3 -m fakegpu --help` 查看完整列表，使用
`python3 -m fakegpu <command> --help` 查看各命令的选项。

<p align="right">(<a href="#readme-top">返回顶部</a>)</p>

## GPU profiles

目录包含 82 个 YAML profile，覆盖从 Maxwell 到 Blackwell 的消费级、工作站、
数据中心和嵌入式 NVIDIA GPU。Python 与原生 runtime 共用这些 profiles。

```bash
python3 -m fakegpu doctor --list-profiles
python3 -m fakegpu demo --profile rtx4090
python3 -m fakegpu --build-dir build --devices "t4,a100:2,h100" \
  python3 your_script.py
python3 scripts/update_nvidia_gpu_catalog.py --check
```

设置 `FAKEGPU_PROFILE` 或传入 `--profile` 可选择一个 profile。使用 `--devices`
可配置异构设备列表。

<p align="right">(<a href="#readme-top">返回顶部</a>)</p>

## 开发

### 构建

所有可复用的原生构建行为都由一个脚本提供：

```bash
scripts/build.sh
scripts/build.sh --release
scripts/build.sh --debug
scripts/build.sh --build-dir build-custom -- -DSOME_CMAKE_OPTION=value
```

构建目录和编译产物不会被 Git 管理。

### 测试

项目维护的回归测试分为四组命令：

```bash
scripts/test.sh python
scripts/test.sh smoke
scripts/test.sh cpu
scripts/test.sh all
```

| 测试组 | 覆盖内容 |
|---|---|
| `python` | 项目维护的 Python 回归测试 |
| `smoke` | 原生库加载、报告、能力检查、SMI 拓扑/健康状态和 coordinator |
| `cpu` | CPU cuBLAS 模拟 |
| `all` | 所有维护中的测试 |

需要时可以直接执行声明式验证 manifest：

```bash
python3 -m fakegpu validate \
  --manifest tests/data/validation_smoke.yaml \
  --report-dir build/validation-smoke \
  --strict

python3 -m fakegpu validate \
  --manifest tests/data/research_validation.yaml \
  --report-dir build/validation-research \
  --strict
```

### 可复用脚本

| 路径 | 用途 |
|---|---|
| `scripts/build.sh` | 配置并编译原生目标 |
| `scripts/test.sh` | 执行维护中的测试组 |
| `scripts/update_nvidia_gpu_catalog.py` | 检查或更新 profile 元数据 |
| `scripts/validation/` | 共用的报告和产物验证工具 |
| `scripts/linux/` | Linux GPU 管理工具 |
| `scripts/macos/` | macOS 到 Linux VM 的辅助工具 |

<p align="right">(<a href="#readme-top">返回顶部</a>)</p>

## 项目结构

```text
FakeGPU/
├── fakegpu/    Python 包、CLI、runtime 和估算器
├── profiles/   YAML GPU profile 目录
├── schemas/    JSON 报告和验证 schema
├── scripts/    可复用的构建、测试、平台和验证工具
├── src/        原生 C++ 拦截和 coordinator 实现
└── tests/      维护中的回归测试和最小原生测试 fixture
```

生成的构建目录、编译库、测试报告、缓存、本地环境、二进制资源和设计草稿均通过
`.gitignore` 排除。

<p align="right">(<a href="#readme-top">返回顶部</a>)</p>

## 限制

- 原生模拟不能执行任意 CUDA kernel。
- FakeCUDA 覆盖项目维护的 Python 和 PyTorch 行为，不支持二进制 CUDA 扩展。
- 静态分析无法解析所有动态 import、生成式 kernel、运行时 shape 或依赖数据的
  分支。
- 显存估算可能遗漏 backend 私有分配、自定义 operator、allocator 策略和未匹配的
  workspace。
- `estimate-llm` 与 `plan-serving` 对视觉模型计入 checkpoint 权重，但未覆盖
  vision/projector 激活与 FLOP；decoder token 数需要包含视觉 token，完整多模态
  显存必须另行验证。
- cuBLAS 未实现的算法、GEMM/Lt 不支持的 dtype、布局和指针模式，以及禁用或
  跳过 CPU 计算的分支，均受 `FAKEGPU_UNSUPPORTED_API` 控制。`warn` 会记录并
  警告；`error` 在写入模拟输出或成功元数据前返回 `CUBLAS_STATUS_NOT_SUPPORTED`。
  严格模式下，已支持的 CPU 运算仍正常执行，但不能据此认为任意 CUDA kernel
  都能执行。
- Diffusion profile 只描述固定的参考 pipeline。自定义 ControlNet、IP-Adapter、
  LoRA、safety checker、refiner、视频和 DiT 组件需要额外的组件数据及对应的
  真实 GPU 验证。
- 在线 serving 规划支持不同请求长度和独立的自回归 draft 模型，但不估算请求
  到达分布、cache eviction、preemption 或调度器重排、self-speculative、
  Medusa、EAGLE、tokenizer 重映射、tensor parallelism、吞吐量和延迟。
- Roofline 输出是分析区间，不是实测 kernel 延迟。
- 分布式耗时包含 coordinator、内存复制、socket 和进程调度，不能作为 NCCL、
  NVLink 或 RDMA benchmark。
- 建模故障事件仅用于检查控制面报告，不会改变 CUDA 执行，也不代表 NVML ECC
  计数、实际观测到的 Xid 或硬件故障。
- Hybrid 和 passthrough 模式需要兼容的物理 CUDA 环境。
- macOS System Integrity Protection 可能删除系统程序的 `DYLD_*` 环境变量。
  原生拦截建议使用 Homebrew、conda 或 pyenv Python。

<p align="right">(<a href="#readme-top">返回顶部</a>)</p>

## 开发计划

- [x] CPU PyTorch FakeCUDA runtime
- [x] 原生 CUDA、NVML、cuBLAS 和 NCCL 拦截
- [x] 可识别架构的 GPU profile 目录
- [x] 运行时、静态、LLM 和分布式显存分析
- [x] 分阶段估算 Stable Diffusion v1.5 和 SDXL 生成显存
- [x] 仓库、kernel、拓扑和 trace 分析
- [x] FakeGPU-SMI 设备、runtime、allocator 和进程详细查询
- [ ] 扩展可执行的原生 CUDA 运算和 cuBLAS 覆盖范围
- [x] 适配三类框架的单卡微调预估与同配置 Hugging Face Trainer 真机采样
- [x] 全量数据扫描与 LLaMA-Factory/Axolotl 单卡文本全量微调、LoRA、4-bit QLoRA 原生执行报告
- [x] 在已记录的 Qwen3.5 单卡场景中验证 LLaMA-Factory 与 Axolotl 原生入口
- [x] 通过 FakeGPU-SMI 发布原生 runtime 的实时状态和活动
- [x] 增加建模拓扑、NVLink 视图和 NVML peer 查询
- [x] 增加建模故障注入、健康状态和可靠性事件视图
- [x] 增加建模 MIG 视图和原生 NVML MIG handle 查询
- [x] 为设备、进程和 runtime 导出有数量上限的指标及 Prometheus 内存历史
- [x] 增加 continuous batching、混合请求长度、chunked prefill 和分组 prefix caching 的在线 serving 容量模型
- [x] 增加 draft-model speculative decoding 显存和准入模型
- [ ] 为长上下文和在线服务添加真实 GPU LLM 验证
- [x] 添加 SD/SDXL GPU 观测、缓存特征 U-Net full/LoRA/EMA 预算及按架构区分的 DiT 显存模型
- [ ] 在更多 GPU 和软件栈上验证分布式与 MoE 估算

提议功能和已知限制见
[GitHub Issues](https://github.com/FanBB2333/FakeGPU/issues)。

<p align="right">(<a href="#readme-top">返回顶部</a>)</p>

## 参与贡献

欢迎提交问题报告、针对性测试用例、profile 修正、文档改进和代码修改。

1. Fork 仓库。
2. 创建分支：`git checkout -b feat/your-change`。
3. 为修改的行为添加或更新测试。
4. 执行 `scripts/test.sh all`。
5. 使用清晰的
   [Conventional Commit](https://www.conventionalcommits.org/) 信息提交。
6. Push 分支并创建 pull request。

显存估算或兼容性问题应附带完整命令、选定的 profile、软件版本和生成的报告。

<p align="right">(<a href="#readme-top">返回顶部</a>)</p>

## 许可证

项目采用 MIT License，详情见 [LICENSE](LICENSE)。

<p align="right">(<a href="#readme-top">返回顶部</a>)</p>

## 致谢

- README 结构参考
  [Best-README-Template](https://github.com/othneildrew/Best-README-Template)
- 基于 [PyTorch](https://pytorch.org/) 验证 CPU 框架行为
- 使用 [CMake](https://cmake.org/) 构建原生库

<p align="right">(<a href="#readme-top">返回顶部</a>)</p>

[test-shield]: https://img.shields.io/github/actions/workflow/status/FanBB2333/FakeGPU/test.yml?branch=main&style=for-the-badge&label=tests
[test-url]: https://github.com/FanBB2333/FakeGPU/actions/workflows/test.yml
[release-shield]: https://img.shields.io/github/v/release/FanBB2333/FakeGPU?include_prereleases&sort=semver&style=for-the-badge
[release-url]: https://github.com/FanBB2333/FakeGPU/releases
[python-shield]: https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white
[python-url]: https://www.python.org/
[license-shield]: https://img.shields.io/github/license/FanBB2333/FakeGPU?style=for-the-badge
[license-url]: LICENSE
[validation-static]: https://github.com/FanBB2333/FakeGPU/blob/de7e99c44c57a319734a0138d0fb5074dbd472da/docs/ai-researcher-preflight.md#4-static-aten-storage-liveness-validation
[validation-inference]: https://github.com/FanBB2333/FakeGPU/blob/de7e99c44c57a319734a0138d0fb5074dbd472da/docs/llm-inference-estimation.md#maintained-qwen3-8b-result
[validation-sft]: https://github.com/FanBB2333/FakeGPU/blob/de7e99c44c57a319734a0138d0fb5074dbd472da/docs/llm-sft-memory-estimation.md#blackwell-gpu-matrix
[validation-qlora]: https://github.com/FanBB2333/FakeGPU/blob/de7e99c44c57a319734a0138d0fb5074dbd472da/docs/llm-sft-memory-estimation.md#native-nf4-qlora-matrices
[diffusion-sd15]: https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/451f4fe16113bff5a5d2269ed5ad43b0592e9a14
[diffusion-sdxl]: https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/462165984030d82259a11f4367a4eed129e94a7b
[diffusion-pixart]: https://huggingface.co/PixArt-alpha/PixArt-Sigma-XL-2-1024-MS/tree/e102b3591cc82e97071b8b4cb90d834d0c487207
