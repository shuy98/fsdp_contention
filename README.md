# 昇腾 950DT FSDP2 / CP / EP 通信竞争与错峰调度

本仓库用于整理 8 卡昇腾 950DT（96 GB HBM / 机内 FullMesh UB）环境下多维混合并行通信冲突复现、错峰调度架构设计、实测报告与单算子压测脚本。

---

## 背景与核心目标

- **多维并行共享链路劣化**：万亿至 20T 级稀疏 MoE 模型在长序列训练中需叠加 `Dense FSDP2 + eFSDP + EP + CP (Ulysses / KV-AllGather)` 并行。当背景权重同步（`AG` / `RS`）与计算关键路径上的 `CP` / `EP` 共享机内 UB 物理链路并发时，单算子压测已证实通信耗时膨胀 **`2.0×~2.4×`**，在端到端模型中甚至高达 **`1.7×~8.6×`**。
- **核心工程挑战**：包括小规模 8 卡直连下的非正交拓扑与稀疏短计算窗还原、前反向多流交织冲突（`AG` / `RS` 跨域互抢）、异步流「Future Event 失效悖论」与显存红线约束，以及对异构层、激活重算与通算融合（`MegaMoE` 等）场景的通用适配。
- **三阶段推进脉络**：① 单算子硬件带宽与 QoS 摸底压测（Round 1 / Round 2）→ ② 基于 `FSDPTurbo` 的双模型（`Qwen3-MoE` Ulysses CP + `DeepSeek-V4.1` 稀疏 KV-AG CP）基线冲突取证 → ③ 低侵入硬件 Event 门控错峰调度落地（M1→M6）。

---

## 核心文档与代码仓库导航

| 类别 | 资源名称 | 内容说明 |
| :--- | :--- | :--- |
| **总体设计方案** | [8卡950DT_FSDP2模拟训练与冲突构造设计方案.md](8卡950DT_FSDP2模拟训练与冲突构造设计方案.md) | 背景挑战、8 卡全维强冲突拓扑、20T 缩放双模型设计、零 Host 阻塞错峰架构、全场景流水图与 M1→M6 演进规划 |
| **基线实测报告** | [实验报告/8卡950DT_FSDP2通信冲突基线实测报告.md](实验报告/8卡950DT_FSDP2通信冲突基线实测报告.md) | Phase 1 `Qwen3-MoE`（`Exp 1~3`）与 Phase 1.5 `DeepSeek-V4.1-Flash`（`Exp D1~D4`）全量冲突基线与复现指令 |
| **错峰实测报告** | [实验报告/8卡950DT_M1前向AG错峰实测报告.md](实验报告/8卡950DT_M1前向AG错峰实测报告.md) | Phase 2 首阶段（M1 错峰底座 + 前向 AG 错峰）8 卡实机对比数据、Loss/显存校验与复现指令 |
| **框架与复现仓库** | [FSDPTurbo（fsdp_ep_cp_cc 分支）](https://gitcode.com/shuy98/FSDPTurbo/tree/fsdp_ep_cp_cc) | `comm_stagger` 错峰调度源码实现及 `examples/comm_contention_8p/` 下 8 卡端到端复现脚本与配置 |

---

## 仓库目录结构

```text
fsdp_cp_contention/
├── 8卡950DT_FSDP2模拟训练与冲突构造设计方案.md   # 总体设计方案（含冲突构造与错峰架构设计）
├── 实验报告/
│   ├── 8卡950DT_FSDP2通信冲突基线实测报告.md     # 双模型（Ulysses & KV-AG）基线冲突实测报告
│   └── 8卡950DT_M1前向AG错峰实测报告.md          # M1 前向 AG 错峰实机验收报告
├── 单算子压测/
│   ├── bench_fsdp_cp_contention.py               # Round 1：8 卡单算子通信并发冲突基准压测脚本
│   ├── run_round1.sh                             # Round 1 一键启动脚本
│   ├── bench_fsdp_cp_qos.py                      # Round 2：8 卡单算子流控 / QoS 摸底压测脚本
│   └── run_round2_qos.sh                         # Round 2 一键启动脚本
└── figures/                                      # 全场景冲突 vs 错峰对比流水图（SVG）
```

---

## 单算子压测快速运行

> 双模型全链路基线与 M1 错峰实机的复现脚本及执行命令位于 `FSDPTurbo/examples/comm_contention_8p/`，具体指令见对应[基线实测报告](实验报告/8卡950DT_FSDP2通信冲突基线实测报告.md#5-复现脚本与执行指令)与[M1 实测报告](实验报告/8卡950DT_M1前向AG错峰实测报告.md#5-复现脚本与执行指令)。

在 8 卡昇腾 950DT 环境（激活 CANN 与 `torch_npu` 后）运行单算子压测：

```bash
# 1. Round 1：单算子通信并发冲突验证（Serial vs Overlap）
bash 单算子压测/run_round1.sh

# 2. Round 2：单算子流控 / QoS 验证
bash 单算子压测/run_round2_qos.sh
```
