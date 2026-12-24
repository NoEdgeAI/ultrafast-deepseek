# ultrafast-deepseek

**在无 NVLink / 无 P2P 的 10× RTX 4090 48GB 上实现 DeepSeek-V4.1-Flash 严格无损单路 500+ TPS 解码与 18,300+ TPS（最高 18,670 TPS，<55 秒）百万上下文冷预填充**

[English](README.md) | [中文说明](README_CN.md) | [AI Agent 复现指南](AGENTS.md)

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0%20(MIT%20No%20Claude)-blue.svg)](LICENSE)

---

## 核心实测成绩（`R530` 定版）

以下所有数据均严格遵循：**单并发 `batch=1`**、**原生 MXFP4/MXFP8 权重（不二次量化）**、**完整 129,280 词表精确拒绝采样**、**`temperature = 1.0`**（对齐 DeepSeek 官方思考模式规范）、**无 NVLink / 无非官方 P2P 驱动 / 256 MiB BAR1**，运行于 **10× RTX 4090 48GB（8 张主卡 TP8 + 2 张辅助卡 TP2）**。

| 测试场景（`Max 100` 思考模式，`T=1.0`） | `ultrafast-deepseek`（10× 4090 48GB） | DeepSeek 官方 API（`deepseek-flash`） | 说明 |
| :--- | :---: | :---: | :--- |
| **43 题官方同题编程配对**（固定编程 + 多轮工具 + 长历史 + 跨文件） | **498 – 505 TPS**（42–43/43 功能通过） | 262 – 264 TPS | 达到官方 **1.90× – 2.06×** 速度，严格无损 |
| **真实 90 次请求编程任务**（累计输出 66.8K tokens） | 整体引擎 **567 TPS**（单次长补丁 **616.7 TPS** / 窗口峰值 **717 TPS**） | ~250 – 310 TPS | 思考段 486.6 TPS；代码/工具段 536.2 TPS |
| **结构化 JSON 生成** | **693 – 737 TPS** | 382 TPS | 100% 校验通过 |
| **100 万 Token 冷预填充**（`1,000,427` tok，**0% 缓存命中**） | **18,300 – 18,670 TPS**（首字 **53.6 – 54.9 秒**） | ~5.3 秒（大集群） | 10 卡 4090 稳进 **60 秒内**，38 项百万跨文件功能检查全过 |
| **100 万 Token 热续问**（命中 `1,000,320` tok） | **1.31 – 1.43 秒** 首字 | ~2.6 秒 | 精确前缀缓存复用 |
| **224K – 845K 长历史工具续问** | **0.45 – 0.97 秒** 首字 | — | 修复 224K 缓存断点后 100% 命中 |
| **短会话多轮读文件追问** | **0.20 秒** 首字 | — | 从 0.80 秒降至 0.20 秒 |
| **超大规模多图 + 工具压测**（最高 **384 张截图 / 693 条工具记录**） | **488 – 513 TPS** 解码，0 OOM / 0 Xid | — | 38.5 万词 + 4 图冷预填 `33.0 s → 25.2 s`（+25%） |

> **如实说明边界**：在极高熵、低规律性的复杂 Max 自由思考请求上（`T=1.0` 下平均仅 `~2.70 词/步`），纯思考段实测均速在 **~395 – 413 TPS**（步时 `6.55 ms`）。我们已完成 410 万 token 的原生三层 DSpark 全量 On-Policy 蒸馏验证，证实这是原生 3 层草稿头在 `T=1.0` 下的信息论上限（详见 [`docs/WHAT_DID_NOT_WORK.md`](docs/WHAT_DID_NOT_WORK.md)）。

---

## 八大核心优化技术支柱

1. **无 P2P 主机锁页共享内存 AVX2 归约 + L2 权重预取重叠**：绕过 `NCCL_P2P_DISABLE=1` 的高延迟，用自研流式 DMA + 固定序 FP32 CPU AVX2 归约替代 NCCL，并把每步 79–87 次 PCIe 归约等待窗口全部用来并行预读下一层稠密投影、路由矩阵和动态预测的热门 MoE 专家到 L2 缓存（单步直降 **`-0.85 ms`**）。
2. **GPU 在线逐层衰减动态 MoE 专家预取**：按单请求隔离在 GPU 维护衰减频率表（新请求清零），跨卡归约窗口同时预热 W1/W2 权重。
3. **Ada SM89 定制 MXFP4/MXFP8 与 8 头混合稀疏注意力内核**：原生紧凑 MXFP8 `wo_a` 投影（每主卡省 `~160 MiB` 显存）、短 batch Split-K MXFP8 GEMM、专为 TP8 每卡 8 头定制的混合稀疏注意力（`libattn13`、`libmixed525`）、融合 mHC 残差与双查询滑窗复用（`FLASHINFER_DSV41_PAIRED_SWA=1`）。
4. **无损 13-bit 紧凑 LM Head + 全词表快速验证器**：利用 6.619 亿 BF16 词表权重指数全落在 `[96, 127]` 的特性实现逐位无损 13-bit 压缩，搭配 64-bit 打包跨卡选词、融合 DSpark Markov 内核（`libp102mark`）与严格 129,280 全词表拒绝采样。
5. **DSpark 7 词自适应块验证 + 全思考档位覆盖**：动态选择验证宽度 `M ∈ {4, 5, 6, 8}` 并全量覆盖 `off / low(50) / high(75) / max(100)` 与工具调用路径。
6. **`8 + 2` 异构主（TP8）辅（TP2）CED 百万预填充流水线**：利用 DeepSeek-V4.1-Flash 的 Layer-20 因果编解码切分，让 2 张辅助卡与 8 张主卡在 post-Engram 阶段双侧流水协同（单块耗时主侧 ~206ms、辅侧 ~204ms 高度重叠），将百万冷预填从早期 `~3,240 TPS` 一路推升至 **`18,670 TPS`（<55 秒）**，逐位校验零差异。
7. **短会话 / 224K 缓存边界修复 + 增量思考边界解析**：解决 224K 分流断点（`7.58 s → 0.60 s`）、短上下文追问（`0.80 s → 0.20 s`），并将 32K 长思考工具语法反向扫描从 `1.92 ms` 降至 `5 µs`。
8. **NUMA 绑核与锁页内存治理**：自动识别 PCIe ×16 / ×8 通道与双路 NUMA 拓扑，配合 `PYTORCH_ALLOC_CONF` 与页缓存治理，在 384 张图超长会话下实现零 OOM、零驱动锁停顿。

---

## 快速开始

```bash
# 1. 自动检测本机 GPU PCIe 通道宽度、NUMA 拓扑并生成最优 8+2 分卡配置
python3 scripts/detect_topology.py --write-env env.generated
source env.generated

# 2. 初始化上游 vLLM (vllm-deepseek-v4-sm89)、打补丁、部署 overlay 并从源码编译全部定制 CUDA 内核
export ULTRAFAST_MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1214
bash scripts/setup_env.sh --arch sm_89

# 3. 启动 8+2 异构推理服务（主 TP8 + 辅 TP2 预填）
bash scripts/service.sh start

# 4. 运行功能、全思考档位、工具调用与缓存隔离核验
python3 benchmarks/verify_stack.py --base-url http://127.0.0.1:12140

# 5. 复现单路 Coding 解码（500+ TPS）与百万上下文冷预填（18,300+ TPS）基准
python3 benchmarks/bench_decode.py --base-url http://127.0.0.1:12140 --effort max
python3 benchmarks/bench_prefill_1m.py --base-url http://127.0.0.1:12140 --effort max
```

### 让 AI Coding Agent 一键复现

直接把本仓库交给你的 Coding Agent，并提示：
> *“阅读 `AGENTS.md` 和 `docs/METHODOLOGY.md`，先运行 `scripts/detect_topology.py` 检查本机显卡和 NUMA 拓扑，按步骤构建并验证 `ultrafast-deepseek`，最后跑完单路 Max Decode 和 1M 冷 Prefill 基准汇报结果。”*

---

## 开源协议

本项目采用 **MIT + NO CLAUDE License (`MITNC-1.0`)**，完整协议见 [`LICENSE`](LICENSE)。

- 全球个人、高校、初创团队及独立开发者享有完整 MIT 自由使用、修改与商用权利；
- 第 2 条明示保留权利并排除 Anthropic, PBC 及其关联实体/爬虫/模型训练与评估使用。
