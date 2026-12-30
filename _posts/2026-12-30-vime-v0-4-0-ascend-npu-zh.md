---
layout: post
title: "vime v0.4.0 发布！昇腾 NPU 原生支持与强化学习训推性能优化"
author: "vime Contributors and the vLLM Team"
date: 2026-12-30
lang: zh-CN
summary: "vime v0.4.0 原生支持昇腾 NPU。本文介绍在线投机解码、增量权重同步和分布式全异步采样的实测收益，并提供 Qwen3.5-35B-A3B 的 GRPO 训练示例。"
image: /assets/figures/vime-v0-4-0-ascend-npu-zh/hero.png
social_image: /assets/figures/vime-v0-4-0-ascend-npu-zh/hero.png
tags:
  - reinforcement-learning
  - post-training
  - vllm-ascend
  - performance
---

## 引言

今年 6 月，vLLM 社区[正式开源了强化学习训练框架 vime](https://vllm.ai/blog/2026-06-09-announcing-vime)。昇腾团队深度参与了此次社区发布，并同步首发昇腾 NPU 适配版本，打通了基于 Megatron 和 vLLM Ascend 的端到端强化学习训练流程。

自首次发布以来，昇腾团队持续与 vLLM 社区紧密合作，围绕框架架构、训推效率和模型支持不断演进。随着 **vime v0.4.0 正式发布，昇腾 NPU 原生支持全面融入主线**。基于统一的 Accelerator 架构，vime 支持训推共置、训推分离及推理侧 P/D 分离，为稠密模型、MoE 模型和多模态模型提供灵活的强化学习训练方案。

本次发布进一步提升了昇腾平台上的训推性能。通过在线投机解码、稀疏增量权重同步和分布式全异步采样，vime 有效降低了长序列生成与权重更新开销。同时，一致性校验能力的增强，也为大规模强化学习训练提供了更可靠的保障。

## 核心亮点

- **昇腾 NPU 原生支持** — 基于统一的 Accelerator 架构，支持训推共置、训推分离及 P/D 分离。**通过将硬件适配与上层训练逻辑解耦，昇腾可直接复用 vime 主线的训练、采样和调度能力。**
- **在线投机解码** — 支持 EAGLE3 和 DSpark 草稿模型在线训练，使草稿模型持续适应策略更新。相比普通解码，DSpark 实现了 **1.78×** 的采样加速和 **1.22×** 的端到端单步加速。
- **原生在线权重更新** — 深度集成 vLLM 原生 Weight Transfer 框架，实现权重更新控制与数据传输解耦。支持 NPU IPC、HCCL 和共享存储等多种权重同步方式，并通过 Delta Disk 和 Sparse HCCL 大幅降低增量权重同步开销。Sparse HCCL 在 **Atlas 950 SuperPoD** 上训练 Qwen3-30B-A3B 时，首次同步后平均同步耗时降低 **23.20%**。
- **分布式全异步采样** — 支持多节点并行调度与跨节点动态组批。结合权重更新时的 KV Cache 复用，每步采样耗时缩短 **15.15%**，端到端有效吞吐量提升 **19.22%**。

## 1. 草稿模型在线训练与投机解码

vime 现已支持面向投机解码的在线外部草稿模型训练。草稿模型会随着 RL 策略变化，从 Actor 隐藏状态中持续学习；更新后的权重直接发布到正在运行的 vLLM 引擎，无需重启。该实现支持 Ascend 后端上的 DSpark 和 EAGLE3。

草稿模型采用独立的优化器，复用 Actor 的计算资源，基于 old-logprob 路径中收集的 Actor 中间特征进行训练。发布轮次中，新草稿模型快照会直接发送给运行中的引擎，Actor 训练继续正常进行。这样草稿模型能持续贴合变化的策略，而不是依赖一个固定 checkpoint。

为衡量 RL 训练中的服务性能收益和接受指标，我们在 Atlas 900 A3 SuperPoD 上使用 16 张 NPU 运行 Qwen3-30B-A3B，进行 30 轮 GRPO 训练，分别采用 DSpark `k=3` 与 EAGLE3 `k=3` 配置。Baseline、DSpark 与 EAGLE3 均使用 DAPO-Math-17k 与 global batch size 256，其他训练参数保持一致。

<p align="center">
<img src="/assets/figures/vime-v0-4-0-ascend-npu-zh/01-qwen3-30b-a3b-speculative-decoding.png" alt="Qwen3-30B-A3B 在 16 张 NPU 上使用普通解码、DSpark 和 EAGLE3 时的逐轮采样耗时、单步耗时和服务吞吐量。" width="100%">
<br>
<em>图 1　Qwen3-30B-A3B 上普通解码、DSpark 和 EAGLE3 的采样与训练性能对比（GRPO 第 2–29 轮，共 28 轮）</em>
</p>

采用普通解码时，30 轮 GRPO 的平均单步耗时为 480.7 s，其中采样耗时 315.9 s，占比接近三分之二。DSpark 将平均采样耗时缩短至 177.7 s（**1.78×**），EAGLE3 缩短至 222.2 s（**1.42×**）。两者的端到端单步耗时分别降至 394.6 s（**1.22×**）和 426.1 s（**1.13×**）。以普通解码的 5,335 tokens/s 为基线，DSpark 的服务吞吐量达到 9,487 tokens/s（1.78×），EAGLE3 达到 7,593 tokens/s（1.42×）。

<p align="center">
<img src="/assets/figures/vime-v0-4-0-ascend-npu-zh/02-qwen3-30b-a3b-draft-acceptance.png" alt="Qwen3-30B-A3B 在 30 轮 GRPO 训练中的平均接受长度和接受率。DSpark 的平均接受率为 65.9%，EAGLE3 为 55.1%。" width="100%">
<br>
<em>图 2　Qwen3-30B-A3B 训练过程中 DSpark 和 EAGLE3 的接受指标变化</em>
</p>

在 30 轮 GRPO 训练中，DSpark 的平均接受长度为 **2.98**，平均接受率为 **65.9%**，均高于 EAGLE3 的 **2.65** 和 **55.1%**。对比前五轮和后五轮，DSpark 的平均接受长度从 2.97 变为 2.96，平均接受率从 65.7% 变为 65.3%。EAGLE3 的平均接受长度从 2.67 变为 2.63，平均接受率从 55.6% 变为 54.5%。两种草稿模型的接受指标在训练过程中均保持相对稳定。

为评估在线更新对草稿模型接受指标的影响，我们比较全程冻结草稿模型和在线更新草稿模型两种策略。两者均在 Atlas 900 A3 SuperPoD 上使用 4 张 NPU 运行 Qwen3-4B，进行 30 轮 GRPO 训练，采用 EAGLE3 `k=3`，使用相同的 DAPO-Math-17k 负载、global batch size 256。冻结组保持初始草稿模型 checkpoint 不变，在线组每轮发布训练后的更新。

<p align="center">
<img src="/assets/figures/vime-v0-4-0-ascend-npu-zh/03-qwen3-4b-eagle3-online-vs-frozen.png" alt="在 Qwen3-4B 上比较在线更新与冻结的 EAGLE3 草稿模型，平均接受率分别为 36.8% 和 29.9%。" width="100%">
<br>
<em>图 3　在线更新对 EAGLE3 草稿模型接受指标的影响（Qwen3-4B）</em>
</p>

在线更新开始后，在线 EAGLE3 草稿的接受指标总体高于冻结草稿。随着训练推进，在线草稿的接受长度和接受率整体上升，冻结草稿则呈下降趋势。从前五轮到后五轮，两者的平均接受长度差距从 **0.11 扩大至 0.25**，平均接受率差距从 **3.7 个百分点扩大至 8.3 个百分点**。这表明，在线更新有助于草稿模型持续适应 RL 策略的变化。

## 2. 训推协同与端到端性能优化

在训推分离的场景下，采样端需要等待策略权重更新，训练端也可能因样本不足而等待。我们在昇腾上分别评估了稀疏权重同步的耗时，以及多节点全异步训练的端到端吞吐量。

### 原生在线权重更新

vime 深度集成 vLLM 原生 **Weight Transfer** 框架，将权重更新控制与数据传输解耦。vime 通过 HTTP 接口协调推理暂停与恢复、权重更新和版本管理，底层传输引擎负责传递和加载权重。

训练端与推理端可以采用不同的并行策略。vime 负责 Megatron 权重的分片重组和格式转换，vLLM Ascend 根据自身的并行布局加载更新后的权重，无需重启推理引擎。

在昇腾上，vime 支持多种权重同步方式。

- **NPU IPC** — 训推共置时，同一设备上的训练进程和采样进程通过共享设备内存更新权重。
- **HCCL** — 训推分离时，训练端通过集合通信向多个采样引擎广播权重。
- **Disk** — 跨集群部署时，训练端和采样端可通过共享存储发布和加载权重。

相邻两轮 RL 训练之间，权重更新往往具有稀疏性。利用这一特点，vime 在昇腾上进一步支持两种增量权重同步方式。

**Delta Disk**

针对跨集群训推分离场景，Delta Disk 支持基于共享存储的增量权重同步。首次同步时，训练端发布完整的模型权重并建立本地快照。后续同步通过 XOR 或 Overwrite 编码提取权重差异，使用 Zstandard 压缩后写入共享存储。

vLLM Ascend 在各推理节点拉取增量数据，更新本地检查点并完成逐张量校验，随后在线加载最新权重，减少共享存储的读写开销和跨集群数据传输量。

我们在 Atlas 900 A3 SuperPoD 上使用 4 张 NPU 运行 Qwen3-4B，统计首次同步后的 9 次更新。Delta Disk 将平均权重数据量从 8.04 GB 降至 0.14 GB（**−98.2%**），平均权重更新耗时从 6.54 秒降至 5.03 秒（**−23.1%**）。

**Sparse HCCL**

训练端在首次同步时保存本地权重分片的快照。此后每轮，训练端将当前分片与上一版快照逐位比较，通过 HCCL **仅广播变化的权重值及其索引**。采样端将索引映射到本地分片，原地更新对应参数。在 PPO 预热阶段，如果只更新 Critic，Actor 权重保持不变，vime 仍会推进权重版本，无需发送任何 Actor 权重。

我们在 Atlas 950 SuperPoD 上使用 6 张 NPU 运行 Qwen3-30B-A3B，统计首次同步后的 3 次更新。Sparse HCCL 的平均权重传输量（含索引）从 56.87 GiB 降至 0.38 GiB（**−99.32%**），平均同步耗时从 50.60 秒降至 38.87 秒（**−23.20%**）。

我们以加载同一训练步完整检查点的 vLLM 服务为参照，验证了稀疏同步的正确性。在主测试样本上，在线引擎与对照服务生成的 12 个 token ID、逐 token 对数概率和停止原因完全一致。当前稀疏同步采用 Unpacked 模式，后续通过引入 Packed 模式合并传输多个稀疏更新，有望进一步降低通信开销，缩短同步时间。

### 分布式全异步采样

在全异步 RL 训练中，vime 通过动态组批实现训练与采样的并行执行。随着推理集群规模扩大，单个 worker 需要处理越来越多的采样请求和返回结果，可能成为系统的调度瓶颈。

**分布式全异步采样**将请求调度、评分和样本筛选分散到多个 Ray 节点。各节点的 worker 按需领取任务，全局调度器跨节点收集样本组并动态组批。处理较快的节点可以承担更多采样任务，使调度能力随集群规模扩展。

训练与采样并行时，一条长回复可能跨越多次权重更新。默认情况下，权重同步会中止未完成的请求并清空 KV Cache，序列越长，恢复生成时的重算开销越大。启用 **PipelineRL** 后，vLLM 在权重同步期间暂停解码，保留请求状态和 KV Cache，新权重生效后即可继续生成，无需重算前缀。

我们在两个 Atlas 900 A3 SuperPoD 节点的 2×16 NPUs（16 Actor + 16 Rollout）上运行 GRPO，对比单 worker 和分布式两种全异步采样方式。两组的推理引擎数和总并发上限相同，回复长度上限均为 16K tokens。

<p align="center">
<img src="/assets/figures/vime-v0-4-0-ascend-npu-zh/04-qwen3.5-35b-a3b-async-rollout.png" alt="Qwen3.5-35B-A3B 的端到端吞吐量从 5,576 提升至 6,648 tokens/s，每步采样耗时从 451.65 秒降至 383.24 秒。" width="100%">
<br>
<em>图 4　Qwen3.5-35B-A3B 的端到端训练吞吐量与每步采样耗时</em>
</p>

在 Qwen3.5-35B-A3B 上，平均回复长度约为 14.6K tokens。每步采样耗时从 **451.65 s 降至 383.24 s（−15.15%）**，端到端有效吞吐量从 **5,576 提升至 6,648 tokens/s（+19.22%）**。

## 3. 一致性校验

在强化学习训练中，训练端与推理端的权重、计算内核、并行策略和数值精度差异，都可能带来训推偏差。vime 提供了 Weight Checker 和 Trace Replay，分别在采样前校验权重同步，在采样后定位概率偏差。

- **权重一致性校验（Weight Checker）** — 训推两端从同一检查点初始化后，vime 记录推理引擎中各参数的摘要，再将目标模型权重清零，避免原有权重掩盖漏传。首次全量同步后，vime 逐项比对摘要。在权重不一致的测试中，**vime 定位了异常参数，并阻止引擎使用错误权重生成样本**。
- **固定序列回放（Trace Replay）** — 回放已记录的输入和输出序列，在相同前缀下逐个 token 比较对数概率，定位偏差最早出现的位置。在文本生成测试中，**流式和非流式回放均复现了原始的逐 token 对数概率**。

## 4. 在昇腾上支持更多模型

- **稠密模型** — Qwen3-4B 支持 DSpark 和 EAGLE3 草稿模型在线训练。Qwen3.8-27B 提供单机 8 卡训推共置示例。
- **MoE 模型** — Qwen3-30B-A3B 和 GLM-4.7-Flash 均提供训推分离示例。
- **混合注意力模型** — Qwen3.5-35B-A3B 和 Qwen3.6-35B-A3B 均支持 Fused TP GDN。**[Qwen3.8-Flash-Next](https://github.com/vllm-project/vime/pull/635)** 已在 `ascend` 分支完成适配，后续计划合入 vime 主线。
- **多模态模型** — Qwen3-VL 系列支持在 Geo3K 数据集上开展单轮 GRPO 训练和多轮交互式 GRPO 训练。

更多模型配置及使用示例，请参阅[模型训练脚本](https://github.com/vllm-project/vime/tree/e7dfe3606f74d267a0b95936078a9cbd4fd23069/scripts)和[多模态训练示例](https://github.com/vllm-project/vime/blob/e7dfe3606f74d267a0b95936078a9cbd4fd23069/examples/geo3k_vlm/README.md#qwen3-vl-on-ascend)。

## 5. 快速上手

vime v0.4.0 支持昇腾 **A2/A3/950 系列产品**，并提供预构建的容器镜像。下面以 **Qwen3.5-35B-A3B** 为例，介绍在 Atlas 900 A3 SuperPoD 上使用 16 张 NPU 进行 GRPO 训练的完整流程。

### 启动昇腾 NPU 容器

确保宿主机已安装 Docker 和昇腾驱动，执行以下命令拉取镜像并启动容器。

```bash
export IMAGE=quay.io/ascend/vime:v0.4.0-a3
# A2:  export IMAGE=quay.io/ascend/vime:v0.4.0-a2
# A5:  export IMAGE=quay.io/ascend/vime:v0.4.0-a5

docker pull "$IMAGE"
mkdir -p npu-data

docker run --rm -it --shm-size=1024g \
  --device=/dev/davinci{0..15} \
  --device=/dev/davinci_manager \
  --device=/dev/devmm_svm --device=/dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  -v "$PWD/npu-data:/data" \
  "$IMAGE" bash
```

设备编号和驱动路径请按实际环境调整，详见[昇腾 NPU 教程](https://github.com/vllm-project/vime/blob/e7dfe3606f74d267a0b95936078a9cbd4fd23069/docs/zh/platform_support/npu_tutorial.md#环境准备)。

### 准备模型和数据

进入容器后，加载 CANN 环境并检查设备状态，然后下载 Qwen3.5-35B-A3B 模型、训练集 DAPO-Math-17k 和评测集 AIME 2024。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
npu-smi info

hf download Qwen/Qwen3.5-35B-A3B \
  --local-dir /data/models/Qwen3.5-35B-A3B
hf download --repo-type dataset zhuzilin/dapo-math-17k \
  --local-dir /data/datasets/dapo-math-17k
hf download --repo-type dataset zhuzilin/aime-2024 \
  --local-dir /data/datasets/aime-2024
```

### 启动 GRPO 训练

在同一容器内运行 [Qwen3.5-35B-A3B 的 NPU 训练脚本](https://github.com/vllm-project/vime/blob/e7dfe3606f74d267a0b95936078a9cbd4fd23069/scripts/run-qwen3.5-35B-A3B-npu.sh)。脚本启用 Fused TP GDN，训练端采用 2 路张量并行和 8 路专家并行，采样端启动两个 4 卡推理引擎。

```bash
cd /root/vime
DATA_ROOT=/data bash scripts/run-qwen3.5-35B-A3B-npu.sh
```

脚本默认运行 100 轮，每 25 轮评测并保存检查点。

### 100 步 GRPO 训练效果

在 Atlas 900 A3 SuperPoD 上的 100 步 GRPO 实验中，Qwen3.5-35B-A3B 的训练和采样各使用 8 张卡，回复长度上限为 8,192 tokens。

<p align="center">
<img src="/assets/figures/vime-v0-4-0-ascend-npu-zh/05-qwen3.5-35b-a3b-reward-consistency.png" alt="100 步 GRPO 训练中，前 20 步与后 20 步的平均原始奖励分别为 0.1414 和 0.7602，训推对数概率绝对差均值为 0.01052。" width="100%">
<br>
<em>图 5　Qwen3.5-35B-A3B 训练过程中的原始奖励与训推一致性变化</em>
</p>

训练过程中，原始奖励整体呈上升趋势。如图 5 所示，Qwen3.5-35B-A3B 的平均原始奖励从前 20 步的 **0.1414** 升至最后 20 步的 **0.7602**。训练端与采样端的对数概率绝对差在训练前期有所下降，随后在 0.01 附近波动，100 步均值为 **0.01052**。

<p align="center">
<img src="/assets/figures/vime-v0-4-0-ascend-npu-zh/06-qwen3.5-35b-a3b-step-time.png" alt="Qwen3.5-35B-A3B 的平均单步耗时为 278.06 秒，采样和训练平均耗时分别为 203.99 秒和 47.99 秒。" width="100%">
<br>
<em>图 6　Qwen3.5-35B-A3B 的采样、训练与端到端单步耗时变化</em>
</p>

如图 6 所示，Qwen3.5-35B-A3B 的单步耗时整体呈下降趋势，从训练前期的约 300 s 降至后期的约 250 s。100 步内，平均单步耗时为 **278.06 s**，其中采样和训练阶段的平均耗时分别为 **203.99 s** 和 **47.99 s**。

## 未来计划

随着模型规模扩大、Agent 交互日益复杂，我们将继续与 vLLM 社区紧密合作，持续提升 RL 训练的效率与可靠性。

- **提升训推效率** — 更多在线投机解码算法、分片级权重同步，以及面向长程 Agent 交互的大规模异步训练。
- **增强训推一致性** — 扩展专家路由和采样掩码回放的适用范围，探索稀疏注意力索引回放，进一步提升低精度和不同并行配置下的训推一致性。
- **支持更多模型** — 在昇腾 NPU 上支持更多 MoE 和多模态模型，进一步完善低精度训推、LoRA 在线更新和训推共置下的显存复用。

## 加入社区

欢迎大家在社区中交流 vime v0.4.0 的使用体验，分享自己的训练方案和性能测试结果。感谢每一位参与代码开发、评审、测试和文档建设的社区伙伴！

- [vime 社区](https://github.com/vllm-project/vime)
