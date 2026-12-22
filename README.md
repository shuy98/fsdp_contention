# 昇腾 950DT FSDP2 与 MegaMoE 通信竞争分析与优化

本仓库用于整理昇腾 950DT 环境下 **FSDP2 与 MegaMoE** 通信竞争分析、优化设计方案、单算子实测报告与压测脚本。

---

## 范围变更说明

- ~~`CP (Ulysses / KV-AllGather)` 通信竞争分析与错峰调度~~：结合超大规模稀疏 MoE 训练分析，**CP 通信不构成主要瓶颈、优化收益有限**，因此本仓库已全面切换为 **`FSDP2 + MegaMoE`** 通信竞争分析与优化主线，并清理了历史 CP 相关设计文档、实测报告、流水图与压测脚本。

---

## 背景与三条优化主线

- **核心问题**：在万亿至 20T 级稀疏 MoE 训练中，MegaMoE 将 Token 分发、专家计算与结果汇聚深度融合，压缩了层内纯计算空窗；执行期间与 FSDP2 的 `AllGather`（`prefetch`）和 `ReduceScatter` 并发抢占机内互联带宽。大体积专家分片、短稀疏 Attention 窗口与整层重计算会进一步加剧并发冲突。
- **8 卡模拟构造方案**：基于 `FSDPTurbo` 挂载 `MegaMoE`，采用 `DeepSeek-V4.1-Flash` 外推的 6 层裁剪版（`S1` 快速验证档 / `S2` 10T 主力档 / `S3` 20T 高压档），覆盖三组 8 卡并行拓扑：`FSDP=8 + EP=8`、`FSDP=8 + eFSDP=2 + EP=4`、`FSDP=8 + eFSDP=4 + EP=2`。
- **三条优化主线**：
  1. **多流错峰调度**（反向与整层重计算）：通过设备侧 `event` 延迟下发（不阻塞 CPU），延后 `ReduceScatter` 前先释放未切分权重，将可挪动的 `prefetch` 与 `ReduceScatter` 移入较宽的反向 Attention 窗内串行执行。
  2. **细粒度切分与小包通信**（前向短 Attention 窗重叠段）：通过通信域小 `hccl_buffer_size` 或上层 `chunk` 拆分（不插入占用计算核的额外等待算子），降低无法避开的重叠段对 MegaMoE 的耗时放大。
  3. **SO / SU 双平面隔离**（百卡至千卡超节点集群）：将时延敏感的 `MegaMoE EP` 收敛在 SU 平面，将大体积 `eFSDP` 切分轴优先放到跨超节点的 SO 平面，框架初始化时自动识别物理平面并放行纯 SO 流量。

---

## 核心文档导航

| 类别 | 资源名称 | 内容说明 |
| :--- | :--- | :--- |
| **优化设计方案** | [MegaMoE与FSDP通信竞争分析与优化设计方案.md](MegaMoE与FSDP通信竞争分析与优化设计方案.md) | 问题背景、前/反向/重计算默认冲突分析、8 卡模拟构造方案及三条优化主线设计 |
| **单算子实测报告** | [实验报告/8卡950DT_MegaMoE与FSDP单算子并发及切分实测报告.md](实验报告/8卡950DT_MegaMoE与FSDP单算子并发及切分实测报告.md) | 8 卡昇腾 950DT 上 `MegaMoE` 与 `FSDP` 单算子并发竞争、多拓扑对比与细粒度切分/小 `buffer` 实测结果 |
| **8 卡端到端实测** | 待后续上卡补充 | 基于 `FSDPTurbo` 挂载 `MegaMoE` 的 8 卡端到端基线与优化验收报告（当前尚未上卡执行） |
| **框架仓库** | [FSDPTurbo（fsdp_megamoe_cc 分支）](https://gitcode.com/shuy98/FSDPTurbo/tree/fsdp_megamoe_cc) | 挂载 `MegaMoE` 的模拟训练与优化框架 |

---

## 仓库目录结构

```text
fsdp_cp_contention/
├── README.md                                                     # 仓库说明与快速开始
├── MegaMoE与FSDP通信竞争分析与优化设计方案.md                      # 总体分析与优化设计方案
├── 实验报告/
│   └── 8卡950DT_MegaMoE与FSDP单算子并发及切分实测报告.md           # 8 卡 950DT 单算子并发与切分实测报告
├── 单算子压测/
│   ├── bench_fsdp_megamoe_contention.py                          # FSDP vs MegaMoE 单算子并发与切分压测脚本
│   ├── run_round1_contention.sh                                  # Round 1：基线并发冲突一键启动脚本
│   ├── run_round2_chunking.sh                                    # Round 2：小 buffer / chunk 切分对比启动脚本
│   └── analyze_profiler.py                                       # Ascend Profiler 通信与 MegaMoE 内核解析脚本
└── figures/
    ├── gen_megamoe_contention_svgs.py                            # MegaMoE + FSDP 流水图与架构图生成脚本
    ├── fig_megamoe_fwd_default.svg                               # 前向默认调度冲突流水图
    ├── fig_megamoe_bwd_default.svg                               # 反向默认调度冲突流水图
    ├── fig_megamoe_recomp_default.svg                            # 整层重计算默认调度冲突流水图
    ├── fig_megamoe_bwd_stagger_opt.svg                           # 反向多流错峰优化对比图
    ├── fig_megamoe_recomp_stagger_opt.svg                        # 整层重计算多流错峰优化对比图
    ├── fig_megamoe_fwd_chunking_opt.svg                          # 前向细粒度切分优化对比图
    └── fig_megamoe_dual_plane_arch.svg                           # SO / SU 双平面物理隔离架构图
```

---

## 单算子压测快速运行

在 8 卡昇腾 950DT 环境（激活 CANN 9.2.0 与 `torch_npu` 后）运行单算子压测：

```bash
# 1. Round 1：8 卡 FSDP vs MegaMoE 基线并发冲突压测（默认 fsdp8_ep8）
bash 单算子压测/run_round1_contention.sh

# 1b. Round 1 扩展：8 卡多拓扑对比
bash 单算子压测/run_round1_contention.sh --topologies fsdp8_ep8,fsdp8_ep4,fsdp8_ep2,efsdp2_ep4,efsdp4_ep2

# 2. Round 2：8 卡细粒度切分与小 hccl_buffer_size 对比压测
bash 单算子压测/run_round2_chunking.sh

# 3. 解析 Ascend Profiler 输出（需配合 --enable-profiler 使用）
python3 单算子压测/analyze_profiler.py <results_dir>/profiler <results_dir>
```
